"""Metric calculations, threshold selection and plots.

The held-out TEST partition is touched only by `python -m src.evaluate`.
"""
import json

import joblib
import matplotlib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)

from src.baseline import heuristic_score
from src.config import ART, COST_FN, COST_FP, FIG, PRECISION_FLOOR, SEED
from src.data_pipeline import get_xy, load_raw, split_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def cost_per_customer(y, flag):
    y, flag = np.asarray(y), np.asarray(flag)
    fn = ((y == 1) & (flag == 0)).sum()
    fp = ((y == 0) & (flag == 1)).sum()
    return float((COST_FN * fn + COST_FP * fp) / len(y))


def best_cost_threshold(y, p):
    grid = np.linspace(0.0, 1.0, 501)
    costs = [cost_per_customer(y, p >= t) for t in grid]
    return float(grid[int(np.argmin(costs))])


def recall_at_precision(y, p, floor=PRECISION_FLOOR):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= floor
    return float(rec[ok].max()) if ok.any() else 0.0


def compute_metrics(y, p, thr):
    y = np.asarray(y)
    flag = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(p)) > 1 else 0.5,
        "recall_at_precision_60": recall_at_precision(y, p),
        "threshold": float(thr),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1_churn": float(f1_score(y, flag, zero_division=0)),
        "f1_macro": float(f1_score(y, flag, average="macro", zero_division=0)),
        "cost_per_customer": cost_per_customer(y, flag),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def bootstrap_pr_auc(y, p, n=300, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(average_precision_score(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    meta = json.load(open(ART / "metadata.json"))
    pre = joblib.load(ART / "preprocessor.joblib")
    df = load_raw()
    train, _, test = split_data(df)
    Xtr, ytr = get_xy(train)
    Xte, yte = get_xy(test)
    thr = meta["thresholds"]
    scores = {}
    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    scores["dummy_prior"] = dummy.predict_proba(Xte)[:, 1]
    scores["heuristic_rules"] = heuristic_score(Xte).values
    Zte = pre.transform(Xte)
    scores["logistic_regression"] = joblib.load(ART / "logreg.joblib").predict_proba(Zte)[:, 1]
    scores["lightgbm"] = joblib.load(ART / "lightgbm.joblib").predict_proba(Zte)[:, 1]
    thr_map = {"dummy_prior": 1.0, "heuristic_rules": thr["heuristic_rules"],
               "logistic_regression": thr["logistic_regression"], "lightgbm": thr["lightgbm"]}
    out = {k: compute_metrics(yte, v, thr_map[k]) for k, v in scores.items()}
    out["dummy_prior"]["threshold"] = None
    sel = meta["selected_model"]
    out["selected_model"] = sel
    out["selected_pr_auc_ci95"] = bootstrap_pr_auc(yte, scores[sel])
    out["n_test"] = int(len(yte))
    out["test_prevalence"] = float(yte.mean())
    out["cost_never_flag"] = cost_per_customer(yte, np.zeros(len(yte)))
    out["cost_flag_all"] = cost_per_customer(yte, np.ones(len(yte)))
    json.dump(out, open(ART / "metrics_test.json", "w"), indent=2)

    FIG.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5.2, 4))
    for k, lab in [("heuristic_rules", "Rule baseline"), ("logistic_regression", "Logistic regression"), ("lightgbm", "LightGBM")]:
        pr, rc, _ = precision_recall_curve(yte, scores[k])
        plt.plot(rc, pr, label=f"{lab} (AP={out[k]['pr_auc']:.3f})")
    plt.axhline(yte.mean(), color="grey", ls="--", label=f"Prior ({yte.mean():.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall curves (test)")
    plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(FIG / "pr_curve.png", dpi=170); plt.close()

    m = out[sel]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    plt.figure(figsize=(3.6, 3.2))
    plt.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks([0, 1], ["Stay", "Churn"]); plt.yticks([0, 1], ["Stay", "Churn"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion matrix (thr={m['threshold']:.2f})", fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / "confusion_matrix.png", dpi=170); plt.close()

    if sel == "lightgbm":
        names = np.array(pre.get_feature_names_out())
        imp = joblib.load(ART / "lightgbm.joblib").booster_.feature_importance(importance_type="gain")
        top = np.argsort(imp)[-12:]
        plt.figure(figsize=(5.2, 3.6))
        plt.barh(names[top], imp[top] / imp.sum()); plt.xlabel("Share of total gain")
        plt.title("Top LightGBM features"); plt.tight_layout()
        plt.savefig(FIG / "feature_importance.png", dpi=170); plt.close()
    print(json.dumps({k: (v if not isinstance(v, dict) else {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()}) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
