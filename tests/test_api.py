from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True

def test_predict_valid():
    payload = {
        "TransactionAmt": 250.0,
        "card1": 9500,
        "addr1": 315,
        "has_identity": 1,
        "card1_tx_count_1h": 1,
        "card1_tx_count_24h": 3,
        "card1_spend_24h": 600.0,
        "card1_tx_count_7d": 5,
        "card1_secs_since_last_tx": 1200.0,
        "addr1_tx_count_24h": 2,
        "card1_hist_avg_amt": 100.0,
        "amt_to_hist_avg_ratio": 2.5,
        "ProductCD": "W",
        "card4": "visa",
        "card6": "debit",
        "P_emaildomain": "gmail.com",
        "DeviceType": "desktop"
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)
    assert "expected_fraud_loss" in body

def test_predict_rejects_negative_amount():
    payload = {
        "TransactionAmt": -50.0,
        "card1": 9500,
        "has_identity": 0,
        "card1_hist_avg_amt": 100.0,
        "amt_to_hist_avg_ratio": 1.0,
        "ProductCD": "W"
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 422
