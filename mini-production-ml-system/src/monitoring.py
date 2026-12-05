"""Drift monitoring: PSI and Kolmogorov-Smirnov checks against training reference statistics."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import ART, CATEGORICAL, NUMERIC
from src.data_pipeline import prepare_features

PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_STAT_ALERT, KS_P = 0.10, 0.01
EPS = 1e-4


def _psi(ref_frac, cur_frac):
    r, c = np.clip(ref_frac, EPS, None), np.clip(cur_frac, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def build_reference(X: pd.DataFrame, scores: np.ndarray) -> dict:
    ref = {"numeric": {}, "categorical": {}}
    rng = np.random.default_rng(0)
    for c in NUMERIC:
        v = X[c].dropna().values
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        frac = np.histogram(v, bins=edges)[0] / len(v)
        sample = rng.choice(v, size=min(2000, len(v)), replace=False)
        ref["numeric"][c] = {"edges": [float(e) if np.isfinite(e) else None for e in edges],
                             "fractions": frac.tolist(), "sample": sample.tolist()}
    for c in CATEGORICAL:
        vc = X[c].value_counts(normalize=True)
        ref["categorical"][c] = {k: float(v) for k, v in vc.items()}
    edges = np.quantile(scores, np.linspace(0, 1, 11))
    edges = np.unique(edges)
    edges[0], edges[-1] = -np.inf, np.inf
    ref["score"] = {"edges": [float(e) if np.isfinite(e) else None for e in edges],
                    "fractions": (np.histogram(scores, bins=edges)[0] / len(scores)).tolist()}
    return ref


def _edges(lst):
    return np.array([-np.inf if (i == 0) else (np.inf if i == len(lst) - 1 else e) for i, e in enumerate(lst)], dtype=float)


def drift_report(X: pd.DataFrame, scores=None, ref=None) -> dict:
    """X must already be passed through prepare_features."""
    ref = ref or json.load(open(ART / "reference_stats.json"))
    rep = {"features": {}, "n": int(len(X))}
    for c in NUMERIC:
        v = X[c].dropna().values
        r = ref["numeric"][c]
        frac = np.histogram(v, bins=_edges(r["edges"]))[0] / max(len(v), 1)
        psi = _psi(np.array(r["fractions"]), frac)
        ks = ks_2samp(np.array(r["sample"]), v)
        status = "ALERT" if (psi > PSI_ALERT or (ks.statistic > KS_STAT_ALERT and ks.pvalue < KS_P)) else ("WARN" if psi > PSI_WARN else "OK")
        rep["features"][c] = {"psi": round(psi, 4), "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
                              "missing_rate": round(float(X[c].isna().mean()), 4), "status": status}
    for c in CATEGORICAL:
        r = ref["categorical"][c]
        cats = sorted(set(r) | set(X[c].dropna().unique()))
        cur = X[c].value_counts(normalize=True)
        psi = _psi(np.array([r.get(k, 0) for k in cats]), np.array([cur.get(k, 0) for k in cats]))
        unseen = [k for k in X[c].dropna().unique() if k not in r]
        status = "ALERT" if (psi > PSI_ALERT or unseen) else ("WARN" if psi > PSI_WARN else "OK")
        rep["features"][c] = {"psi": round(psi, 4), "unseen_categories": unseen,
                              "missing_rate": round(float(X[c].isna().mean()), 4), "status": status}
    if scores is not None:
        e = _edges(ref["score"]["edges"])
        frac = np.histogram(scores, bins=e)[0] / len(scores)
        psi = _psi(np.array(ref["score"]["fractions"]), frac)
        rep["score_psi"] = round(psi, 4)
        rep["score_status"] = "ALERT" if psi > PSI_ALERT else ("WARN" if psi > PSI_WARN else "OK")
    flags = [v["status"] for v in rep["features"].values()]
    rep["n_alert"], rep["n_warn"] = flags.count("ALERT"), flags.count("WARN")
    rep["retrain_trigger"] = rep["n_alert"] >= 2 or rep.get("score_status") == "ALERT"
    return rep


def simulate_shift(X: pd.DataFrame, seed=1) -> pd.DataFrame:
    """Synthetic drift scenario: 25% price rise, younger customer base, more month-to-month contracts."""
    rng = np.random.default_rng(seed)
    Z = X.copy()
    Z["MonthlyCharges"] = Z["MonthlyCharges"] * 1.25
    Z["tenure"] = np.floor(Z["tenure"] * 0.6)
    flip = rng.random(len(Z)) < 0.30
    Z.loc[flip, "Contract"] = "Month-to-month"
    return Z


def main():
    ap = argparse.ArgumentParser(description="Drift report for a new scoring batch")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=str(ART / "drift_report.json"))
    a = ap.parse_args()
    X = prepare_features(pd.read_csv(a.input))
    rep = drift_report(X)
    json.dump(rep, open(a.output, "w"), indent=2)
    print(f"alerts={rep['n_alert']} warns={rep['n_warn']} retrain={rep['retrain_trigger']} -> {a.output}")


if __name__ == "__main__":
    main()
