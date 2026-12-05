# Mini Production ML System: Real-Time Financial Fraud Detection

**Student Name:** Siddharth Sharma  
**Roll / Student ID:** 1100262  
**Course:** Machine Learning Model Engineering (BITS Pilani WILP)  

---

## 1. System Overview & Architecture
This repository implements an end-to-end production machine learning system for **Real-Time Financial Transaction Fraud Detection** (Option B). It covers all four engineering lifecycle phases:
1. **Leak-Free Data Ingestion & Temporal Splitting (`src/data_pipeline.py`):** Chronological 70% Train / 15% Validation / 15% Test partitioning (`N = 60,000` transactions, `0.80%` fraud rate) with median/constant imputation and standard/one-hot encoding fitted strictly on the training split.
2. **Cost-Sensitive Model Engineering (`src/train.py`):** Trains a baseline cost-sensitive `LogisticRegression` and a primary `RandomForestClassifier` (`class_weight="balanced_subsample"`), tunes decision thresholds on the validation partition for F1-Macro, and serializes the unified inference pipeline (`artifacts/fraud_pipeline_v1.joblib`).
3. **Evaluation & Drift Diagnostics (`src/evaluate.py`):** Computes PR-AUC, ROC-AUC, F1-Macro, Precision, Recall, Confusion Matrix, Population Stability Index (PSI), and Kolmogorov-Smirnov (KS) drift statistics.
4. **Online & Batch Serving (`serving/`):**
   - **Online REST API (`serving/app.py`):** FastAPI service exposing `/health` and `/predict` endpoints with Pydantic schema validation (`serving/schemas.py`) and rule-based heuristic fallback logic.
   - **Batch CLI (`serving/predict_batch.py`):** Vectorized batch scoring CLI reading unseen CSV files and exporting scored predictions with record IDs.
   - **Profiling (`serving/benchmark.py`):** Empirical p50/p95/p99 single-request latency and batch throughput benchmarking.

---

## 2. Project Repository Structure
```text
mini-production-ml-system/
├── README.md                 # Quickstart, architecture overview & run commands
├── requirements.txt          # Pinned Python dependencies
├── data/                     # Input/sample transaction datasets
├── artifacts/                # Serialized model & preprocessing pipeline (.joblib)
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py      # Ingestion, cleaning & leak-free temporal split
│   ├── train.py              # Model training, threshold tuning & artifact export
│   └── evaluate.py           # Test metrics, PR-AUC & PSI/KS drift checks
├── serving/
│   ├── __init__.py
│   ├── schemas.py            # Pydantic request/response schemas
│   ├── app.py                # FastAPI REST service (/health, /predict)
│   ├── predict_batch.py      # Vectorized batch scoring CLI
│   └── benchmark.py          # Latency (p50/p95/p99) & throughput profiler
└── tests/
    └── test_inference.py     # Unit tests for schema validation & inference integrity
```

---

## 3. Quickstart & Reproducible Execution

### Step 1: Install Pinned Dependencies
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Generate Data, Train & Serialize Model Artifact
```bash
python -m src.train
```
*Output:* Generates `data/transactions.csv` and serializes `artifacts/fraud_pipeline_v1.joblib`.

### Step 3: Evaluate Test Performance & Drift Metrics
```bash
python -m src.evaluate
```

### Step 4: Run Online FastAPI Service & Test Endpoints
Start the server:
```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```
Test `/health`:
```bash
curl -X GET http://localhost:8000/health
```
Test `/predict`:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "TXN_990001",
    "amount": 485.50,
    "merchant_category": "crypto_exchange",
    "channel": "web_3ds",
    "tx_velocity_1h": 4,
    "tx_velocity_24h": 7,
    "distance_from_home_km": 210.5,
    "account_age_days": 45,
    "is_international": 1,
    "device_trust_score": 0.28,
    "hour_of_day": 2
  }'
```

### Step 5: Run Batch CLI Scoring & Latency Benchmark
```bash
python -m serving.predict_batch --input data/sample_unseen.csv --output data/batch_predictions.csv
python -m serving.benchmark
pytest -v
```
