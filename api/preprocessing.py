

from __future__ import annotations

import pandas as pd

BINARY_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
CATEGORICAL_COLS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]


def preprocess_training_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Full pipeline: returns (X, y) with y as 0/1 int."""
    df = df.copy()
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].mean())
    df["PaperlessBilling"] = df["PaperlessBilling"].fillna(
        df["PaperlessBilling"].mode().iloc[0]
    )
    df["gender"] = df["gender"].fillna(df["gender"].mode().iloc[0])

    for col in BINARY_COLS:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    df["gender"] = df["gender"].map({"Female": 0, "Male": 1})
    y = df["Churn"].map({"Yes": 1, "No": 0})
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)
    df = df.drop(columns=["TotalCharges"])
    X = df.drop(columns=["Churn"])
    return X, y


def raw_row_to_feature_vector(
    row: dict,
    feature_names: list[str],
    totalcharges_mean: float,
    gender_mode: str,
    paperless_mode: str,
) -> pd.DataFrame:
    """Turn one customer dict (raw Telco-style) into a single-row X frame."""
    df = pd.DataFrame([row])
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])

    if "TotalCharges" not in df.columns:
        df["TotalCharges"] = totalcharges_mean
    else:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(totalcharges_mean)
    if "PaperlessBilling" in df.columns:
        df["PaperlessBilling"] = df["PaperlessBilling"].fillna(paperless_mode)
    if "gender" in df.columns:
        df["gender"] = df["gender"].fillna(gender_mode)

    for col in BINARY_COLS:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    df["gender"] = df["gender"].map({"Female": 0, "Male": 1})

    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=True)
    if "TotalCharges" in df.columns:
        df = df.drop(columns=["TotalCharges"])

    for c in feature_names:
        if c not in df.columns:
            df[c] = 0
    return df[feature_names].astype(float)
