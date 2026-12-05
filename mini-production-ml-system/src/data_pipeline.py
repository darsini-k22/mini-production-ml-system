"""Ingestion, cleaning, leak-free splitting and the preprocessing pipeline.

`prepare_features` is the single cleaning routine shared by training, the REST API
and the batch CLI, which removes train/serve skew.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL, DATA_PATH, FEATURES, ID_COL, NUMERIC, SEED, TARGET

_SENIOR = {0: "No", 1: "Yes", "0": "No", "1": "Yes", False: "No", True: "Yes"}


def _clean_cat(s: pd.Series) -> pd.Series:
    def f(v):
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        v = str(v).strip()
        return np.nan if v == "" else v
    return s.astype(object).map(f)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a frame with exactly FEATURES columns; absent/invalid values become NaN."""
    out = pd.DataFrame(index=df.index)
    for c in NUMERIC:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    for c in CATEGORICAL:
        s = df[c] if c in df else pd.Series(np.nan, index=df.index, dtype=object)
        if c == "SeniorCitizen":
            s = s.astype(object).map(lambda v: _SENIOR.get(v, v))
        out[c] = _clean_cat(s)
    return out[FEATURES]


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=ID_COL).reset_index(drop=True)
    return df


def make_target(df: pd.DataFrame) -> pd.Series:
    return (df[TARGET].astype(str).str.strip() == "Yes").astype(int)


def split_data(df: pd.DataFrame, seed: int = SEED):
    """Stratified 60/20/20 train/validation/test split.

    The snapshot has no event timestamp (tenure is an account-age attribute, not a
    calendar index), so a time cutoff is impossible; stratification preserves the
    ~26.5% churn rate in every partition.
    """
    y = make_target(df)
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.40, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y.iloc[rest], random_state=seed)
    return df.iloc[tr].reset_index(drop=True), df.iloc[va].reset_index(drop=True), df.iloc[te].reset_index(drop=True)


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ct = ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)], verbose_feature_names_out=False)
    ct.set_output(transform="default")
    return ct


def get_xy(df: pd.DataFrame):
    return prepare_features(df), make_target(df)
