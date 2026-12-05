import pytest
from pydantic import ValidationError

from src.serving.schemas import CustomerFeatures


def test_valid_payload(good):
    assert CustomerFeatures(**good).tenure == 5


@pytest.mark.parametrize("patch", [
    {"tenure": -1}, {"tenure": "abc"}, {"MonthlyCharges": -5}, {"MonthlyCharges": 1e9},
    {"MonthlyCharges": float("nan")}, {"SeniorCitizen": 2}, {"customerID": ""}, {"unknown_field": 1},
])
def test_malformed_rejected(good, patch):
    with pytest.raises(ValidationError):
        CustomerFeatures(**{**good, **patch})


def test_missing_optional_features_allowed():
    assert CustomerFeatures(customerID="x").tenure is None
