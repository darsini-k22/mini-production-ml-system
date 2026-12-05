"""Model loading and scoring, decoupled from training. Shared by the API and the batch CLI.

Degradation ladder: model -> rule-based heuristic -> training-prior constant.
"""
import json
import logging
import os

import joblib
import numpy as np
import pandas as pd

from src.baseline import heuristic_score
from src.config import ART, ID_COL
from src.data_pipeline import prepare_features

log = logging.getLogger("churn.inference")


class Predictor:
    def __init__(self, art_dir=ART):
        self.meta = json.load(open(f"{art_dir}/metadata.json"))
        self.pre = joblib.load(f"{art_dir}/preprocessor.joblib")
        self.model = joblib.load(f"{art_dir}/model.joblib")
        self.threshold = self.meta["threshold"]
        self.version = self.meta["model_version"]
        self.force_fallback = os.getenv("CHURN_FORCE_FALLBACK") == "1"  # failure-injection switch for tests/benchmarks

    def warnings_for(self, X: pd.DataFrame) -> list:
        """Per-row warnings for unseen categories and imputed (missing) values."""
        out = [[] for _ in range(len(X))]
        for c, known in self.meta["known_categories"].items():
            bad = X[c].notna() & ~X[c].isin(known)
            for i in np.flatnonzero(bad.values):
                out[i].append(f"unseen category in {c}: {X[c].iloc[i]!r}")
        miss = X[self.meta["features"]].isna()
        for i in np.flatnonzero(miss.any(axis=1).values):
            out[i].append("imputed missing: " + ",".join(miss.columns[miss.iloc[i].values]))
        return out

    def score(self, raw: pd.DataFrame) -> pd.DataFrame:
        X = prepare_features(raw)
        n = len(X)
        mode, thr = "model", self.threshold
        try:
            if self.force_fallback:
                raise RuntimeError("fallback forced")
            prob = self.model.predict_proba(self.pre.transform(X))[:, 1]
        except Exception as e:  # noqa: BLE001 - any scoring failure degrades gracefully
            log.error("model scoring failed (%s); using heuristic fallback", e)
            try:
                prob, mode, thr = heuristic_score(X).values, "fallback_heuristic", self.meta["fallback_threshold"]
            except Exception as e2:  # noqa: BLE001
                log.error("heuristic failed (%s); using prior", e2)
                prob, mode, thr = np.full(n, self.meta["train_positive_rate"]), "fallback_prior", 1.0
        ids = raw[ID_COL].values if ID_COL in raw else np.arange(n).astype(str)
        return pd.DataFrame({
            ID_COL: ids,
            "churn_probability": np.round(prob, 6),
            "churn_flag": (prob >= thr).astype(int),
            "threshold": thr,
            "scoring_mode": mode,
            "warnings": self.warnings_for(X),
        })
