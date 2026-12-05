"""
Data Ingestion, Cleaning, and Leak-Free Temporal Splitting Module.
Author: Siddharth Sharma (1100262)
"""
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM_COLS = [
    "amount",
    "tx_velocity_1h",
    "tx_velocity_24h",
    "distance_from_home_km",
    "account_age_days",
    "is_international",
    "device_trust_score",
    "hour_of_day",
]

CAT_COLS = ["merchant_category", "channel"]
FEATURE_COLS = NUM_COLS + CAT_COLS
TARGET_COL = "is_fraud"


def generate_synthetic_transactions(n_samples: int = 60000, seed: int = 42) -> pd.DataFrame:
    """Generates realistic imbalanced financial transaction logs (~0.80% fraud)."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-06-01", periods=n_samples, freq="20s")

    merchant_cats = rng.choice(
        ["grocery", "fuel", "online_retail", "electronics", "travel", "crypto_exchange", "gaming", "utilities"],
        size=n_samples,
        p=[0.24, 0.16, 0.22, 0.10, 0.08, 0.04, 0.08, 0.08],
    )
    channels = rng.choice(
        ["pos_chip", "web_3ds", "mobile_app", "contactless", "moto"],
        size=n_samples,
        p=[0.35, 0.28, 0.22, 0.12, 0.03],
    )
    amount = np.round(rng.lognormal(mean=3.8, sigma=1.15, size=n_samples), 2)
    tx_velocity_1h = rng.poisson(lam=1.4, size=n_samples)
    tx_velocity_24h = tx_velocity_1h + rng.poisson(lam=4.2, size=n_samples)
    distance_from_home_km = np.round(rng.exponential(scale=18.0, size=n_samples), 2)
    account_age_days = rng.integers(1, 2500, size=n_samples)
    is_international = (distance_from_home_km > 85.0).astype(int)
    device_trust_score = np.clip(rng.beta(a=6.0, b=1.8, size=n_samples), 0.01, 0.99)
    hour_of_day = timestamps.hour.values

    logit = (
        -6.30
        + 0.0020 * np.clip(amount, 0, 2000)
        + 0.45 * tx_velocity_1h
        + 0.014 * np.clip(distance_from_home_km, 0, 300)
        - 0.0010 * account_age_days
        + 1.15 * is_international
        - 3.80 * device_trust_score
        + np.isin(merchant_cats, ["crypto_exchange", "electronics", "gaming"]).astype(float) * 1.35
        + np.isin(channels, ["moto", "web_3ds"]).astype(float) * 0.90
        + ((hour_of_day >= 1) & (hour_of_day <= 4)).astype(float) * 1.10
        + ((amount > 240) & (device_trust_score < 0.50) & (is_international == 1)).astype(float) * 5.10
        + ((tx_velocity_1h >= 3) & np.isin(merchant_cats, ["crypto_exchange", "electronics", "gaming"])).astype(float) * 4.60
        + ((account_age_days < 90) & (amount > 170) & (channels == "web_3ds")).astype(float) * 4.30
        + rng.normal(0, 0.30, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

    df = pd.DataFrame({
        "transaction_id": [f"TXN_{i:06d}" for i in range(n_samples)],
        "timestamp": timestamps,
        "amount": amount,
        "merchant_category": merchant_cats,
        "channel": channels,
        "tx_velocity_1h": tx_velocity_1h,
        "tx_velocity_24h": tx_velocity_24h,
        "distance_from_home_km": distance_from_home_km,
        "account_age_days": account_age_days,
        "is_international": is_international,
        "device_trust_score": np.round(device_trust_score, 4),
        "hour_of_day": hour_of_day,
        "is_fraud": is_fraud,
    })

    miss_dist_idx = rng.choice(n_samples, size=int(0.015 * n_samples), replace=False)
    miss_trust_idx = rng.choice(n_samples, size=int(0.010 * n_samples), replace=False)
    df.loc[miss_dist_idx, "distance_from_home_km"] = np.nan
    df.loc[miss_trust_idx, "device_trust_score"] = np.nan
    return df


def load_or_create_dataset(data_path: str = "data/transactions.csv") -> pd.DataFrame:
    """Loads dataset from disk or generates it if missing."""
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic_transactions()
        df.to_csv(data_path, index=False)
        df.tail(250).drop(columns=[TARGET_COL]).to_csv("data/sample_unseen.csv", index=False)
    return df


def temporal_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    """Enforces strict chronological ordering to prevent look-ahead leakage."""
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df_sorted.iloc[:train_end].copy()
    val_df = df_sorted.iloc[train_end:val_end].copy()
    test_df = df_sorted.iloc[val_end:].copy()
    return train_df, val_df, test_df


def build_preprocessor() -> ColumnTransformer:
    """Constructs leak-free ColumnTransformer (fitted strictly on training partition)."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, NUM_COLS),
        ("cat", categorical_pipeline, CAT_COLS),
    ])
