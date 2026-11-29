# FraudShield: AI-Powered Fraud Detection & Regulatory Compliance Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fraudshield-ai100.streamlit.app)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)](https://xgboost.readthedocs.io/)

**Live Application Demo:** [fraudshield-ai100.streamlit.app](https://fraudshield-ai100.streamlit.app)

**FraudShield** is an end-to-end, production-grade fraud detection platform built for Tier-1 FinTech applications. It addresses the fundamental challenges of transaction fraud: **extreme class imbalance (0.172%)**, **adversarial distribution shifts**, **strict latency constraints (<15ms)**, and **statutory explainability under federal banking regulations (FinCEN SAR, BSA/AML, Regulation E)**.

---

## System Architecture

```
                                  +------------------------------------------+
                                  |       Incoming Transaction Stream        |
                                  +--------------------+---------------------+
                                                       |
                                                       v
                                  +------------------------------------------+
                                  |      Feature Engineering & Scaling       |
                                  |      - Log RobustScaler                  |
                                  |      - Cyclical Hour Embeddings          |
                                  |      - Multi-component L2 Anomaly Norm   |
                                  +---------+----------------------+---------+
                                            |                      |
                        +-------------------+                      +-------------------+
                        v                                                              v
         +------------------------------+                               +------------------------------+
         |  Supervised XGBoost Engine   |                               | Unsupervised Isolation Forest|
         |  - scale_pos_weight tuning   |                               | - Fit on legitimate baseline |
         |  - Isotonic Prob Calibration |                               | - Out-of-distribution flags  |
         +--------------+---------------+                               +--------------+---------------+
                        |                                                              |
                        | P(Fraud)                                      Anomaly Score  |
                        +-------------------+                      +-------------------+
                                            v                      v
                                  +------------------------------------------+
                                  |           Hybrid Risk Engine             |
                                  |    Risk = alpha * P(Fraud) + beta * Anom |
                                  |    Output: Score (0-100) & Action Tier   |
                                  +--------------------+---------------------+
                                                       |
                        +------------------------------+-------------------------------+
                        v                                                              v
         +------------------------------+                               +------------------------------+
         |     TreeSHAP Attribution     |                               |   Compliance RAG Copilot     |
         |   Extracts local feature     |                               |  Synthesizes FinCEN SAR Form |
         |   attributions per txn       |                               |  111 filings & deadlines     |
         +--------------+---------------+                               +--------------+---------------+
                        |                                                              |
                        +------------------------------+-------------------------------+
                                                       v
                                  +------------------------------------------+
                                  |     FastAPI Microservice & Dashboard     |
                                  |     - Sub-15ms REST Endpoint             |
                                  |     - Microsoft Fluent Enterprise UI     |
                                  +------------------------------------------+
```

---

## Benchmark Evaluation Results (Unseen Test Set: 42,722 Transactions)

| Metric | FraudShield Performance | Industry / Interview Context |
| :--- | :--- | :--- |
| **PR-AUC (Precision-Recall AUC)** | **0.8081** | Primary metric for 0.172% extreme class imbalance |
| **ROC-AUC** | **0.9749** | Overall ranking capability across all thresholds |
| **Optimal F1-Score** | **0.8194** | Harmonic mean of Precision (84.3%) and Recall (79.7%) |
| **Recall @ 0.1% FPR** | **85.14%** | Catches 85.1% of all fraud attacks with <= 1 false alarm per 1,000 txns |
| **False Positive Rate (FPR)** | **0.025%** | Only 11 false alarms across 42,648 legitimate test transactions |

### Test Set Confusion Matrix (at optimal F1 threshold = 0.40)
* **True Negatives (Legitimate Approved):** 42,637
* **True Positives (Fraud Blocked):** 59 (out of 74 total test frauds)
* **False Positives (Legitimate Challenged):** 11
* **False Negatives (Missed Fraud):** 15

---

## Multi-Million Scale Benchmark (1,000,000 Transactions)

In addition to the natural European benchmark, FraudShield includes an enterprise-scale synthetic stream generator implementing the **PaySim / Sparkov multi-agent architecture** (modeling account takeover, card testing, and balance accounting invariants).

| Benchmark Parameter | Result | Engineering Impact |
| :--- | :--- | :--- |
| **Total Stream Size** | **1,000,000 records** (1,500 frauds, 0.15% imbalance) | 156 MB in memory |
| **Train / Test Split** | **700,000 train** / **300,000 test** | Stratified split |
| **Feature Engineering Latency** | **0.33 seconds** | Vectorized NumPy balance invariants & encodings |
| **XGBoost Training Time (700k rows)** | **6.59 seconds** | High-performance `tree_method="hist"` with parallel CPU workers |
| **Test Batch Inference Throughput** | **2,366,392 txns / second** | Scored 300,000 test transactions in **0.13 seconds** |
| **Test Recall @ 0.50 Threshold** | **100.0%** (450 / 450 frauds caught) | Only 1 false positive across 299,550 legitimate transactions |

---

## Key Engineering Innovations

### 1. Handling Extreme Class Imbalance (0.172%)
- In the European Credit Card benchmark (284,807 txns, 492 frauds), a naive classifier predicting non-fraud achieves **99.828% accuracy while missing every single fraudster**.
- **FraudShield** rejects accuracy entirely in favor of **PR-AUC (Precision-Recall AUC)** and **Recall @ 0.1% False Positive Rate (FPR)**.
- Models are trained using cost-sensitive learning (`scale_pos_weight = count(neg) / count(pos)`), forcing the gradient boosting trees to prioritize minority positive classes during split finding.

### 2. Isotonic Probability Calibration
- Models trained with extreme class weighting produce distorted predicted probabilities (skewed heavily towards 1.0).
- FraudShield applies post-hoc **Isotonic Regression** on a held-out validation fold. A calibrated output of `0.75` guarantees that historically, 75% of such transactions were fraudulent.

### 3. Hybrid Supervised + Anomaly Detection
- Supervised models catch **known historical attack patterns**.
- Isolation Forests identify **novel, zero-day attacks** (e.g. abnormal transaction vectors that do not match past training examples).

### 4. TreeSHAP Local Explainability
- For every flagged transaction, TreeSHAP computes the exact Shapley contribution of every feature in sub-millisecond C++ execution.
- Operations teams see the top positive drivers pushing a transaction into review rather than a black-box decision, satisfying federal Adverse Action Notice requirements.

### 5. Automated Regulatory Compliance RAG Copilot
- **RAG Architecture:** Embeds internal FinTech compliance policies (Bank Secrecy Act / AML, Regulation E 12 CFR Part 1005, FinCEN SAR mandatory reporting rules under 31 CFR § 1020.320, and Account Takeover incident playbooks).
- **Automated Filing Synthesis:** When high risk is detected, the semantic vector retriever pulls the exact legal statutes, checks SAR thresholds, and synthesizes an audit-ready compliance report with explicit filing deadlines (e.g. 30 calendar days for FinCEN Form 111).

---

## Quick Start

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/yashiscoding100/FraudShield-AI.git
cd FraudShield-AI

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate   # Windows
# source venv/bin/activate # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the End-to-End Training Pipeline
Downloads the OpenML benchmark, splits stratified folds, trains models, calibrates probabilities, fits TreeSHAP, and computes test metrics:
```bash
python src/train.py
```

### 3. Start the FastAPI Microservice
```bash
python -m uvicorn src.api:app --reload --port 8000
```
- Interactive Swagger API docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`
- Model metrics: `http://localhost:8000/metrics`

### 4. Launch the Operations Console (Streamlit)
```bash
streamlit run streamlit_app.py
```
Live demo available at: [fraudshield-ai100.streamlit.app](https://fraudshield-ai100.streamlit.app)

---

## Testing Suite
```bash
pytest tests/ -v
```
All 10 automated unit tests verify feature pipeline invariants, null safety, probability bounds, and API schema compliance.
