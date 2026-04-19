from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from preprocessing import raw_row_to_feature_vector

ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "churn_model.joblib"


class CustomerFeatures(BaseModel):
    """Raw Telco-style fields (same names as CSV, without customerID/Churn)."""

    model_config = ConfigDict(extra="ignore")

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: Optional[float] = None


class PredictionResponse(BaseModel):
    churn_probability: float
    predicted_churn: bool


@lru_cache(maxsize=1)
def load_artifacts():
    if not ARTIFACT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {ARTIFACT_PATH}. Run: python train_model.py"
        )
    return joblib.load(ARTIFACT_PATH)


app = FastAPI(title="Churn prediction API", version="1.0.0")


@app.get("/", include_in_schema=False)
def root():
    """Browser default URL: send users to interactive API docs."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(body: CustomerFeatures):
    try:
        bundle = load_artifacts()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    meta = bundle["meta"]
    row = body.model_dump()
    X = raw_row_to_feature_vector(
        row,
        feature_names=meta["feature_names"],
        totalcharges_mean=meta["totalcharges_mean"],
        gender_mode=meta["gender_mode"],
        paperless_mode=meta["paperless_mode"],
    )
    Xs = bundle["scaler"].transform(X)
    proba = float(bundle["model"].predict_proba(Xs)[0, 1])
    return PredictionResponse(
        churn_probability=round(proba, 4),
        predicted_churn=proba >= 0.5,
    )
