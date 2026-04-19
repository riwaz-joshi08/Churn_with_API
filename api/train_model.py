"""Train logistic regression (same as notebook) and save artifacts for the API."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from preprocessing import preprocess_training_frame

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "Data_Sets" / "Telco-Customer-Churn.csv"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "churn_model.joblib"


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    X, y = preprocess_training_frame(df)

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    model.fit(X_train_scaled, y_train)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    tc_num = pd.to_numeric(df["TotalCharges"], errors="coerce")
    meta = {
        "feature_names": list(X.columns),
        "totalcharges_mean": float(tc_num.mean()),
        "gender_mode": str(df["gender"].mode().iloc[0]),
        "paperless_mode": str(df["PaperlessBilling"].mode().iloc[0]),
    }
    joblib.dump(
        {"model": model, "scaler": scaler, "meta": meta},
        ARTIFACT_PATH,
    )
    (ARTIFACT_DIR / "model_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"Saved: {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
