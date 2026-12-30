import json
import joblib
import pandas as pd
from pathlib import Path
from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path("models/fraud_model.joblib")
META_PATH = Path("models/metadata.json")

model = joblib.load(MODEL_PATH)
with open(META_PATH) as f:
    meta = json.load(f)
THRESHOLD = meta["threshold"]

app = FastAPI(title="Fraud Risk ML Service", version="1.0.0")

class TransactionRequest(BaseModel):
    TransactionAmt: float = Field(..., gt=0)
    card1: float
    addr1: Optional[float] = None
    has_identity: int = Field(..., ge=0, le=1)
    card1_tx_count_24h: int = Field(..., ge=0)
    card1_spend_24h: float = Field(..., ge=0)
    card1_hist_avg_amt: float = Field(..., gt=0)
    amt_to_hist_avg_ratio: float = Field(..., gt=0)
    ProductCD: str
    card4: Optional[str] = None
    card6: Optional[str] = None
    P_emaildomain: Optional[str] = None
    DeviceType: Optional[str] = None

class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    decision_threshold: float

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "threshold": THRESHOLD}

@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionRequest):
    df = pd.DataFrame([tx.model_dump()])
    prob = float(model.predict_proba(df)[:, 1][0])
    return PredictionResponse(
        fraud_probability=round(prob, 6),
        is_fraud=prob >= THRESHOLD,
        decision_threshold=THRESHOLD,
    )
