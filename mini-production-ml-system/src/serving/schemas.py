"""Pydantic request/response contracts for the REST API."""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Cat = Optional[str]


class CustomerFeatures(BaseModel):
    """One customer snapshot. Unknown fields are rejected; missing features are imputed and flagged."""
    model_config = ConfigDict(extra="forbid")

    customerID: str = Field(min_length=1, max_length=64)
    tenure: Optional[int] = Field(default=None, ge=0, le=120, description="Months with the company")
    MonthlyCharges: Optional[float] = Field(default=None, ge=0, le=1000, allow_inf_nan=False)
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=100000, allow_inf_nan=False)
    SeniorCitizen: Optional[Literal[0, 1]] = None
    Partner: Cat = Field(default=None, max_length=40)
    Dependents: Cat = Field(default=None, max_length=40)
    PhoneService: Cat = Field(default=None, max_length=40)
    MultipleLines: Cat = Field(default=None, max_length=40)
    InternetService: Cat = Field(default=None, max_length=40)
    OnlineSecurity: Cat = Field(default=None, max_length=40)
    OnlineBackup: Cat = Field(default=None, max_length=40)
    DeviceProtection: Cat = Field(default=None, max_length=40)
    TechSupport: Cat = Field(default=None, max_length=40)
    StreamingTV: Cat = Field(default=None, max_length=40)
    StreamingMovies: Cat = Field(default=None, max_length=40)
    Contract: Cat = Field(default=None, max_length=40)
    PaperlessBilling: Cat = Field(default=None, max_length=40)
    PaymentMethod: Cat = Field(default=None, max_length=60)


class Prediction(BaseModel):
    customerID: str
    churn_probability: float
    churn_flag: int
    threshold: float
    scoring_mode: Literal["model", "fallback_heuristic", "fallback_prior"]
    model_version: str
    warnings: List[str] = []


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: List[CustomerFeatures] = Field(min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: List[Prediction]


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
