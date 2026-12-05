import pytest
from fastapi.testclient import TestClient

from src.serving.app import app

GOOD = {"customerID": "T-1", "tenure": 5, "MonthlyCharges": 80.5, "TotalCharges": 400.0, "SeniorCitizen": 0,
        "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def good():
    return dict(GOOD)
