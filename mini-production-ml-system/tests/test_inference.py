import json

import numpy as np
import pandas as pd

from src.config import ART
from src.data_pipeline import get_xy, load_raw, prepare_features, split_data
from src.inference import Predictor
from src.monitoring import _psi, drift_report


def test_split_is_disjoint_and_stratified():
    df = load_raw()
    tr, va, te = split_data(df)
    ids = [set(x["customerID"]) for x in (tr, va, te)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    rates = [(x["Churn"] == "Yes").mean() for x in (tr, va, te)]
    assert max(rates) - min(rates) < 0.01


def test_preprocessor_fitted_on_train_only():
    import joblib
    pre = joblib.load(ART / "preprocessor.joblib")
    df = load_raw()
    tr, _, _ = split_data(df)
    Xtr, _ = get_xy(tr)
    Xall = prepare_features(df)
    scaler = pre.named_transformers_["num"].named_steps["scale"]
    i = 1  # MonthlyCharges
    assert np.isclose(scaler.mean_[i], Xtr["MonthlyCharges"].mean())
    assert not np.isclose(scaler.mean_[i], Xall["MonthlyCharges"].mean(), atol=1e-9)


def test_scores_unseen_missing_and_outlier(good):
    p = Predictor()
    row = {**good, "Contract": "Lifetime", "TotalCharges": None, "MonthlyCharges": 999.0, "TechSupport": None}
    out = p.score(pd.DataFrame([row]))
    assert out["scoring_mode"].iloc[0] == "model"
    assert 0 <= out["churn_probability"].iloc[0] <= 1
    assert any("unseen category" in w for w in out["warnings"].iloc[0])


def test_scoring_deterministic_and_ids_preserved():
    p = Predictor()
    raw = load_raw().drop(columns=["Churn"]).head(50)
    a, b = p.score(raw), p.score(raw)
    assert (a["churn_probability"] == b["churn_probability"]).all()
    assert list(a["customerID"]) == list(raw["customerID"])


def test_fallback_when_model_breaks(good):
    p = Predictor()
    p.model = object()  # no predict_proba -> scoring raises
    out = p.score(pd.DataFrame([good]))
    assert out["scoring_mode"].iloc[0] == "fallback_heuristic"


def test_psi_identity_and_drift():
    r = np.array([.25, .25, .25, .25])
    assert _psi(r, r) < 1e-9
    assert _psi(r, np.array([.7, .1, .1, .1])) > 0.25


def test_drift_report_on_training_like_data_is_quiet():
    _, val, _ = split_data(load_raw())
    rep = drift_report(prepare_features(val))
    assert rep["n_alert"] == 0
