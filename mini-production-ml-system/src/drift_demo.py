"""Drift-monitoring demonstration: no-drift control (validation) vs a simulated drift scenario."""
import json

import joblib
import matplotlib
import numpy as np

from src.config import ART, FIG
from src.data_pipeline import get_xy, load_raw, split_data
from src.monitoring import drift_report, simulate_shift

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    pre, model = joblib.load(ART / "preprocessor.joblib"), joblib.load(ART / "model.joblib")
    _, val, test = split_data(load_raw())
    Xte, _ = get_xy(test)
    Xdr = simulate_shift(Xte)
    ctl = drift_report(Xte, model.predict_proba(pre.transform(Xte))[:, 1])
    dr = drift_report(Xdr, model.predict_proba(pre.transform(Xdr))[:, 1])
    json.dump({"control_test": ctl, "simulated_drift": dr}, open(ART / "drift_demo.json", "w"), indent=2)
    feats = sorted(dr["features"], key=lambda f: -dr["features"][f]["psi"])[:8]
    y = np.arange(len(feats))
    plt.figure(figsize=(5.6, 3.4))
    plt.barh(y + .2, [dr["features"][f]["psi"] for f in feats], .4, label="Simulated drift", color="#c53030")
    plt.barh(y - .2, [ctl["features"][f]["psi"] for f in feats], .4, label="Control (no drift)", color="#2b6cb0")
    plt.axvline(.10, color="orange", ls="--", lw=1); plt.axvline(.25, color="red", ls="--", lw=1)
    plt.yticks(y, feats); plt.gca().invert_yaxis(); plt.xlabel("PSI (dashed: 0.10 warn / 0.25 alert)")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(FIG / "drift_psi.png", dpi=170); plt.close()
    for name, r in [("control", ctl), ("drift", dr)]:
        print(name, "alerts", r["n_alert"], "warns", r["n_warn"], "score_psi", r["score_psi"], r["score_status"], "retrain", r["retrain_trigger"])
    for f in feats:
        print(f, dr["features"][f]["psi"], dr["features"][f]["status"], "| control", ctl["features"][f]["psi"], ctl["features"][f]["status"])


if __name__ == "__main__":
    main()
