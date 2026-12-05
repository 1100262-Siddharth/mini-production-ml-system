"""
Unit Tests for API Schema Validation, Edge Cases, and Inference Integrity.
Author: Siddharth Sharma (1100262)
"""
from fastapi.testclient import TestClient
from serving.app import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_valid_prediction_and_missing_values():
    payload = {
        "transaction_id": "TXN_TEST_01",
        "amount": 540.00,
        "merchant_category": "unseen_new_merchant_type",
        "channel": "web_3ds",
        "tx_velocity_1h": 5,
        "tx_velocity_24h": 9,
        "distance_from_home_km": None,
        "account_age_days": 20,
        "is_international": 1,
        "device_trust_score": None,
        "hour_of_day": 3,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["is_fraud"] in (0, 1)


def test_malformed_payload_rejected():
    bad_payload = {
        "transaction_id": "TXN_BAD",
        "amount": -50.0,
        "merchant_category": "grocery",
        "channel": "pos_chip",
        "tx_velocity_1h": 1,
        "tx_velocity_24h": 2,
        "account_age_days": 100,
        "is_international": 0,
        "hour_of_day": 12,
    }
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
