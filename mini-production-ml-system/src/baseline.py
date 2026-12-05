"""Interpretable rule-based baseline (also used as the runtime fallback scorer)."""
import pandas as pd

MAX_POINTS = 7.0


def heuristic_score(X: pd.DataFrame) -> pd.Series:
    """Risk score in [0,1] from five well-known churn drivers. NaN inputs earn no points."""
    pts = 2.0 * (X["Contract"] == "Month-to-month")
    pts = pts + 2.0 * (X["tenure"] < 12) + 1.0 * ((X["tenure"] >= 12) & (X["tenure"] < 24))
    pts = pts + 1.0 * (X["InternetService"] == "Fiber optic")
    pts = pts + 1.0 * (X["PaymentMethod"] == "Electronic check")
    pts = pts + 1.0 * (X["TechSupport"] == "No")
    return (pts / MAX_POINTS).astype(float)
