"""Edge-case evaluation through the live API contract. Writes artifacts/robustness.json."""
import json
import os

from fastapi.testclient import TestClient

from src.config import ART
from src.serving.app import app

BASE = {"customerID": "R-1", "tenure": 5, "MonthlyCharges": 80.5, "TotalCharges": 400.0, "SeniorCitizen": 0,
        "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"}

CASES = [
    ("Baseline valid record", {}),
    ("Missing TotalCharges", {"TotalCharges": None}),
    ("Missing tenure and Contract", {"tenure": None, "Contract": None}),
    ("Only customerID supplied", "ONLY_ID"),
    ("Unseen category (Contract='Lifetime')", {"Contract": "Lifetime"}),
    ("Unseen payment method", {"PaymentMethod": "Crypto"}),
    ("Extreme but plausible MonthlyCharges=999", {"MonthlyCharges": 999.0}),
    ("Extreme tenure=500 (out of range)", {"tenure": 500}),
    ("Negative MonthlyCharges", {"MonthlyCharges": -20}),
    ("Wrong type: tenure='abc'", {"tenure": "abc"}),
    ("Unknown extra field", {"foo": 1}),
]


def main():
    rows = []
    with TestClient(app) as c:
        for name, patch in CASES:
            body = {"customerID": "R-1"} if patch == "ONLY_ID" else {**BASE, **patch}
            r = c.post("/predict", json=body)
            j = r.json()
            rows.append({"case": name, "http_status": r.status_code,
                         "outcome": (f"p={j['churn_probability']:.3f} mode={j['scoring_mode']}" + (f" warn={len(j['warnings'])}" if j.get('warnings') else ""))
                         if r.status_code == 200 else "rejected (422 validation error)"})
    os.environ["CHURN_FORCE_FALLBACK"] = "1"
    with TestClient(app) as c:
        r = c.post("/predict", json=BASE).json()
        rows.append({"case": "Model scoring failure injected", "http_status": 200,
                     "outcome": f"p={r['churn_probability']:.3f} mode={r['scoring_mode']}"})
    json.dump(rows, open(ART / "robustness.json", "w"), indent=2)
    for r in rows:
        print(f"{r['case']:48s} {r['http_status']}  {r['outcome']}")


if __name__ == "__main__":
    main()
