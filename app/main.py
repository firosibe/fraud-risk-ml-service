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
FP_COST = meta.get("fp_cost", 15.0)

app = FastAPI(title="Fraud Risk ML Service", version="2.0.0")

class TransactionRequest(BaseModel):
    TransactionAmt: float = Field(..., gt=0)
    card1: float
    addr1: Optional[float] = None
    has_identity: int = Field(..., ge=0, le=1)
    card1_tx_count_1h: int = Field(0, ge=0)
    card1_tx_count_24h: int = Field(0, ge=0)
    card1_spend_24h: float = Field(0.0, ge=0)
    card1_tx_count_7d: int = Field(0, ge=0)
    card1_secs_since_last_tx: float = -1.0
    addr1_tx_count_24h: int = Field(0, ge=0)
    card1_hist_avg_amt: float = Field(..., gt=0)
    amt_to_hist_avg_ratio: float = Field(..., gt=0)
    ProductCD: str
    card4: Optional[str] = None
    card6: Optional[str] = None
    P_emaildomain: Optional[str] = None
    DeviceType: Optional[str] = None
    C1: Optional[float] = None
    C2: Optional[float] = None
    C4: Optional[float] = None
    C5: Optional[float] = None
    C6: Optional[float] = None
    C7: Optional[float] = None
    C8: Optional[float] = None
    C9: Optional[float] = None
    C10: Optional[float] = None
    C11: Optional[float] = None
    C12: Optional[float] = None
    C13: Optional[float] = None
    C14: Optional[float] = None
    D1: Optional[float] = None
    D2: Optional[float] = None
    D3: Optional[float] = None
    D4: Optional[float] = None
    D10: Optional[float] = None
    D15: Optional[float] = None

class PredictionResponse(BaseModel):
    fraud_probability: float
    expected_fraud_loss: float
    effective_threshold: float
    is_fraud: bool

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "decision_rule": "expected_value", "fp_cost": FP_COST}

@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionRequest):
    df = pd.DataFrame([tx.model_dump()])
    prob = float(model.predict_proba(df)[:, 1][0])
    expected_loss = prob * tx.TransactionAmt
    effective_thresh = min(FP_COST / tx.TransactionAmt, 1.0)
    return PredictionResponse(
        fraud_probability=round(prob, 6),
        expected_fraud_loss=round(expected_loss, 2),
        effective_threshold=round(effective_thresh, 6),
        is_fraud=expected_loss > FP_COST,
    )
