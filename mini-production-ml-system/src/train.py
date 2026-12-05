"""Model fitting, hyper-parameter tuning, threshold selection and artifact export.

Only TRAIN (fit) and VALIDATION (model/threshold selection) are used here.
The TEST partition is evaluated once, in src/evaluate.py.
"""
import json
import time

import joblib
import lightgbm as lgb
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler

from src.baseline import heuristic_score
from src.config import ART, CATEGORICAL, FEATURES, NUMERIC, SEED
from src.data_pipeline import build_preprocessor, get_xy, load_raw, split_data
from src.evaluate import best_cost_threshold, compute_metrics
from src.monitoring import build_reference


def main():
    ART.mkdir(exist_ok=True)
    df = load_raw()
    train, val, _test = split_data(df)  # test is intentionally ignored here
    Xtr, ytr = get_xy(train)
    Xva, yva = get_xy(val)

    pre = build_preprocessor().fit(Xtr)  # fitted on TRAIN only
    Ztr, Zva = pre.transform(Xtr), pre.transform(Xva)
    pos_w = float((ytr == 0).sum() / (ytr == 1).sum())

    val_metrics, thresholds = {}, {}

    s = heuristic_score(Xva).values
    thresholds["heuristic_rules"] = best_cost_threshold(yva, s)
    val_metrics["heuristic_rules"] = compute_metrics(yva, s, thresholds["heuristic_rules"])

    best_lr, best_ap = None, -1
    for C in [0.01, 0.03, 0.1, 0.3, 1, 3]:
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED).fit(Ztr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Zva)[:, 1])
        if ap > best_ap:
            best_lr, best_ap, best_C = m, ap, C
    p = best_lr.predict_proba(Zva)[:, 1]
    thresholds["logistic_regression"] = best_cost_threshold(yva, p)
    val_metrics["logistic_regression"] = compute_metrics(yva, p, thresholds["logistic_regression"])

    space = {"num_leaves": [7, 15, 31], "learning_rate": [0.02, 0.05, 0.1], "min_child_samples": [10, 20, 40, 80],
            "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [0.0, 1.0, 5.0, 10.0],
            "max_depth": [-1, 4, 6]}
    best_gb, best_gap, best_params = None, -1, None
    for prm in ParameterSampler(space, n_iter=30, random_state=SEED):
        gb = lgb.LGBMClassifier(n_estimators=800, scale_pos_weight=pos_w, subsample_freq=1, random_state=SEED,
                                verbose=-1, n_jobs=1, **prm)
        gb.fit(Ztr, ytr, eval_X=Zva, eval_y=yva, eval_metric="average_precision",
               callbacks=[lgb.early_stopping(50, verbose=False)])
        ap = average_precision_score(yva, gb.predict_proba(Zva)[:, 1])
        if ap > best_gap:
            best_gb, best_gap, best_params = gb, ap, prm
    p_gb = best_gb.predict_proba(Zva)[:, 1]
    thresholds["lightgbm"] = best_cost_threshold(yva, p_gb)
    val_metrics["lightgbm"] = compute_metrics(yva, p_gb, thresholds["lightgbm"])

    selected = max(["logistic_regression", "lightgbm"], key=lambda k: val_metrics[k]["pr_auc"])
    model = best_gb if selected == "lightgbm" else best_lr
    p_sel = p_gb if selected == "lightgbm" else p

    joblib.dump(pre, ART / "preprocessor.joblib")
    joblib.dump(best_lr, ART / "logreg.joblib")
    joblib.dump(best_gb, ART / "lightgbm.joblib")
    joblib.dump(model, ART / "model.joblib")
    meta = {
        "model_version": time.strftime("%Y.%m.%d") + f"-{selected}",
        "selected_model": selected,
        "threshold": thresholds[selected],
        "thresholds": thresholds,
        "fallback_threshold": thresholds["heuristic_rules"],
        "train_positive_rate": float(ytr.mean()),
        "n_train": int(len(ytr)), "n_val": int(len(yva)),
        "scale_pos_weight": pos_w,
        "lightgbm_params": {**best_params, "best_iteration": int(best_gb.best_iteration_)},
        "logreg_C": best_C,
        "numeric": NUMERIC, "categorical": CATEGORICAL, "features": FEATURES,
        "known_categories": {c: sorted(Xtr[c].dropna().unique().tolist()) for c in CATEGORICAL},
        "numeric_train_median": {c: float(Xtr[c].median()) for c in NUMERIC},
        "library_versions": {"scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__},
        "seed": SEED,
    }
    json.dump(meta, open(ART / "metadata.json", "w"), indent=2)
    json.dump(val_metrics, open(ART / "metrics_val.json", "w"), indent=2)
    json.dump(build_reference(Xtr, model.predict_proba(Ztr)[:, 1]), open(ART / "reference_stats.json", "w"))
    for k, v in val_metrics.items():
        print(f"{k:22s} val PR-AUC={v['pr_auc']:.4f}  thr={v['threshold']:.3f}  cost={v['cost_per_customer']:.3f}")
    print("selected:", selected)


if __name__ == "__main__":
    main()
