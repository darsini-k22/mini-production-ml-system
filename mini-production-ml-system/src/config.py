"""Central configuration: paths, schema, seeds and the business cost model."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
ART = ROOT / "artifacts"
FIG = ART / "figures"

SEED = 42
TARGET = "Churn"
ID_COL = "customerID"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
# 'gender' is deliberately excluded: it is a protected attribute with no business justification.
CATEGORICAL = [
    "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL

# Business cost model (relative units; see report Section 2.3).
# Missing a churner (FN) forfeits ~5 months of margin; a wasted retention offer (FP) costs 1 unit.
COST_FN = 5.0
COST_FP = 1.0
PRECISION_FLOOR = 0.60  # for Recall@Precision
