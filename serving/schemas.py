"""
Pydantic Schemas for Strict Input Validation and Structured API Responses.
Author: Siddharth Sharma (1100262)
"""
from typing import Optional
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., min_length=3, max_length=64, examples=["TXN_990001"])
    amount: float = Field(..., gt=0.0, le=1_000_000.0, description="Transaction amount in USD")
    merchant_category: str = Field(..., min_length=2, max_length=50, examples=["crypto_exchange"])
    channel: str = Field(..., min_length=2, max_length=32, examples=["web_3ds"])
    tx_velocity_1h: int = Field(..., ge=0, le=500)
    tx_velocity_24h: int = Field(..., ge=0, le=5000)
    distance_from_home_km: Optional[float] = Field(default=None, ge=0.0, le=25_000.0)
    account_age_days: int = Field(..., ge=0, le=36_500)
    is_international: int = Field(..., ge=0, le=1)
    device_trust_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    hour_of_day: int = Field(..., ge=0, le=23)


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud: int
    decision: str
    threshold_used: float
    model_version: str
    fallback_triggered: bool = False
    latency_ms: float
