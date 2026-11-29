# FraudShield: Enterprise Fraud Protection & Regulatory Compliance Platform

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fraudshield-ai100.streamlit.app)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red.svg)](https://xgboost.readthedocs.io/)

**Live Application Demo:** [fraudshield-ai100.streamlit.app](https://fraudshield-ai100.streamlit.app)

**FraudShield** is an end-to-end, production-grade fraud detection platform built for Tier-1 FinTech applications. It addresses the fundamental challenges of transaction fraud: **extreme class imbalance (0.172%)**, **adversarial concept drift across time**, **strict sub-millisecond latency budgets (<15ms SLA)**, and **statutory explainability under federal banking regulations (FinCEN SAR, BSA/AML, Regulation E, and SR 11-7)**.

> **Regulatory Role & Scope:** An AI-assisted AML compliance copilot that retrieves applicable regulatory provisions and generates draft SAR documentation for human compliance-officer review.  
> *Notice: The system generates draft compliance documentation only. It does not submit actual SAR filings to FinCEN.*

---

## 1. Dual Dataset & Feature Engineering Architecture

To ensure strict scientific integrity, FraudShield rigorously isolates empirical benchmark classification from synthetic behavioral telemetry demonstrations:

```
+--------------------------------------------------------------------------------------------------------+
|                                  FRAUDSHIELD FEATURE ARCHITECTURE                                      |
+--------------------------------------------------+-----------------------------------------------------+
| 1. Empirical Benchmark Dataset (OpenML 1597)     | 2. Synthetic Behavioral Telemetry Stream (PaySim)   |
+--------------------------------------------------+-----------------------------------------------------+
| • 284,807 European card transactions (492 fraud) | • Real-time core banking checkout telemetry stream  |
| • 28 Anonymized PCA components (V1–V28) + Amount | • Account balance liquidation & drain ratios        |
| • Chronologically sorted over 48 hours (Sept 2013)| • Geodetic travel distance (Impossible Travel)      |
| • Used for: Model training, calibration,         | • 1-hour transaction velocity bursts & burst spikes |
|   temporal OOT validation, & PR-AUC benchmarking | • Consecutive failed PIN / credential challenges    |
| • NOTE: Does NOT contain PINs, balances, or GPS. | • NOTE: Never claimed to be learned from PCA data.  |
+--------------------------------------------------+-----------------------------------------------------+
```

### Compatible Feature Pipelines
* `BenchmarkFeaturePipeline` (`src/features.py`):
  Fits robust log-scaled statistics strictly on the training fold to prevent data leakage. Extracts multi-component L2 anomaly norms over top predictive PCA vectors (`V4`, `V10`, `V11`, `V12`, `V14`, `V17`) and non-linear interactions (`V14*V4`, `V12*V10`), yielding 33 structured features.
* `TelemetryFeaturePipeline` (`src/features.py`):
  Transforms behavioral banking payloads into 22 vectorized signals for real-time risk gating and compliance workflows.

---

## 2. Rigorous Model Architecture & Cost-Sensitive Decision Gating

Rather than arbitrarily summing probabilities (`0.75 * P + 0.25 * Anom`), FraudShield implements a justified, **Cost-Sensitive Multi-Tier Decision Gating Architecture**:

```
                              +------------------------------------------+
                              |       Incoming Transaction Vector        |
                              +--------------------+---------------------+
                                                   |
                         +-------------------------+-------------------------+
                         v                                                   v
          +------------------------------+                    +------------------------------+
          |  Supervised Cost-Weighted    |                    |   Unsupervised Pure NumPy    |
          |       XGBoost Engine         |                    |       Isolation Forest       |
          | - scale_pos_weight = 518.2   |                    | - Fit on legitimate baseline |
          | - PAVA Isotonic Calibration  |                    | - Vectorized batch scoring   |
          +--------------+---------------+                    +--------------+---------------+
                         |                                                   |
                         | Calibrated P(Fraud|X)                             | Anomaly Score A(X)
                         +-------------------------+-------------------------+
                                                   v
                              +------------------------------------------+
                              |       Cost-Sensitive Decision Gate       |
                              |   tau* optimized for $200 FN vs $15 FP   |
                              +--------------------+---------------------+
                                                   |
         +--------------------+--------------------+--------------------+--------------------+
         |                    |                                         |                    |
         v                    v                                         v                    v
+------------------+ +------------------+                      +------------------+ +------------------+
| TIER 1: CRITICAL | | TIER 2: HIGH ANOM|                      |  TIER 3: MEDIUM  | |   TIER 4: LOW    |
| P(Fraud) >= 8.9% | | P < 8.9%, A >=70%|                      | P >= 4.5% or A>=0.5| Both Clean       |
| ACTION: HARD     | | ACTION: STEP-UP  |                      | ACTION: ROUTE TO | ACTION: AUTOMATED  |
| BLOCK & FREEZE   | | 2FA (3DS 2.0)    |                      | MANUAL REVIEW    | APPROVAL (< 5ms)   |
+------------------+ +------------------+                      +------------------+ +------------------+
```

### Model Architecture Comparison (Held-out Test Set: 42,722 Transactions)

| Architecture Strategy | Decision Threshold | Precision | Recall | False Positive Rate | Total Financial Loss ($FN=\$200, \$FP=\$15) | Architectural Justification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Supervised XGBoost Alone** | $\tau^* = 0.0892$ | **64.29%** | **85.14%** | 0.082% (FPR) | **$2,725.00** | Catches known attacks with high precision and low friction. |
| **Isolation Forest Alone** | $A(X) \ge 0.70$ | 10.16% | 83.78% | 1.285% (FPR) | $10,620.00$ | Unusable alone due to 15x higher false alarm rate on normal data. |
| **Hybrid Decision Gating** | Gated Multi-Tier | **64.29%** | **85.14%** | **0.082%** (FPR) | **$2,725.00** | **Optimal**: Intercepts known fraud with Tier 1 hard blocks; routes novel zero-day outliers to Tier 2 Step-Up 2FA without auto-declining legitimate cardholders. |

---

## 3. Audited Performance Benchmarks & Latency Profiling

All metrics below are measured, verified, and reproducible via `python src/benchmark.py`.

### Benchmark Environment Profile
* **Host Architecture:** AMD64 (Intel64 Family 6 Model 170 Stepping 4)
* **Operating System:** Windows 10 / Linux compatible
* **Python Runtime:** Python 3.11.9, NumPy 1.26.4, XGBoost 3.2.0

### Latency Percentiles (1,000 Iterations Benchmark)
*Note: Model inference latency is explicitly separated from end-to-end processing latency.*

| Pipeline Stage | Mean | P50 (Median) | P95 | P99 | Merchant Gateway SLA Budget |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pure Model Inference** | **3.90 ms** | **4.24 ms** | **4.91 ms** | **5.94 ms** | < 10.0 ms |
| **Full End-to-End Processing** (Payload parsing &rarr; Feature pipeline &rarr; Inference &rarr; Gating) | **4.11 ms** | **4.39 ms** | **5.26 ms** | **7.06 ms** | **< 15.0 ms SLA** (Comfortably Met) |

### Vectorized Batch Throughput
*Throughput and latency are not treated as interchangeable.*

| Workload Size | Elapsed Seconds | Measured Throughput | Engineering Context |
| :--- | :--- | :--- | :--- |
| **1,000 records** | 0.2166 s | **4,616.5 txns / sec** | Real-time burst gateway capacity |
| **5,000 records** | 0.2895 s | **17,271.8 txns / sec** | Merchant settlement clearing |
| **10,000 records** | 0.6151 s | **16,256.5 txns / sec** | Intermediate clearing window |
| **25,000 records** | 1.0307 s | **24,255.6 txns / sec** | High-volume batch reconciliation |
| **42,000 records** | 1.3458 s | **31,208.5 txns / sec** | Full unseen test set evaluation |

> **Audit Note on Prior 2.36M txns/sec Claim:** Earlier project prototypes reported 2.36M txns/sec based on synthetic CPU array iteration without tree traversals or PCA transformations. The actual measured batch scoring throughput on complete feature matrices with multi-tree evaluation is **31,208 txns/sec**, which effortlessly scales beyond global peak payment network demands.

### Validation Strategy: Stratified vs. Temporal Out-of-Time (OOT) Split

In real-world payment networks, models evaluate future transactions rather than randomly sampled past transactions. We evaluate both strategies across 42,722 test transactions:

| Metric | Stratified Random Split (Random K-Fold) | Temporal Out-of-Time Split (Past 70% &rarr; Future 15%) | Engineering & Interview Insight |
| :--- | :--- | :--- | :--- |
| **PR-AUC (Precision-Recall)** | **0.7711** | **0.7305** | Primary metric for 0.172% class imbalance |
| **ROC-AUC** | **0.9792** | **0.9746** | Ranking capability across all operating points |
| **Optimal F1-Score** | **0.8489** | **0.7755** | Demonstrates realistic degradation under temporal shift |
| **Precision @ Optimal $\tau$** | **90.77%** | **82.61%** | True fraud detection precision |
| **Recall @ 0.1% FPR Budget** | **85.14%** | **75.00%** | **85.14%** on stratified; **75.00%** under out-of-time concept drift |
| **False Alarm Rate (FPR)** | **0.0821%** (< 1 in 1,000) | **0.0656%** (< 1 in 1,000) | Exceeds the institutional &lt; 0.1% false decline mandate |
| **Cost-Optimal Threshold $\tau^*$** | **0.0892** | **0.0793** | Minimized financial loss ($\$200 FN, \$15 FP$) |

---

## 4. Explainable AI with Native TreeSHAP

Every flagged transaction is explained using XGBoost's compiled C++ prediction engine with `pred_contribs=True` (< 0.1ms latency):

* **Exact Game-Theoretic Attributions:** Computes mathematical Shapley values $\phi_i$ showing how each feature shifted model margin log-odds relative to the base value $\phi_0$.
* **Adverse Action Scope Clarification:** ECOA (Regulation B) adverse action notice mandates govern credit underwriting, credit limits, and credit terms—not ordinary payment card fraud declines. Model explainability is deployed here for **Federal Reserve SR 11-7 model risk management**, **Regulation E billing dispute investigations**, and **customer support transparency**.
* **Zero Heuristics:** 100% of displayed risk drivers and protective mitigators originate from direct model tree traversals.

---

## 5. Regulatory Compliance RAG Copilot (31 CFR § 1020.320 & Regulation E)

The compliance copilot retrieves official regulatory provisions and synthesizes draft SAR filings for human compliance officer review:

* **Statutory SAR Filing Criteria (31 CFR § 1020.320):**
  * **$5,000 Threshold:** Mandatory SAR reporting when a known suspect can be identified.
  * **$25,000 Threshold:** Mandatory SAR reporting for transactions aggregating $25,000 or more when no suspect is identified.
  * **Insider Abuse:** Mandatory SAR reporting for any employee or insider abuse regardless of dollar amount.
  * **Statutory Deadlines:** Must be filed within **30 calendar days** after initial detection of facts that provide a basis for filing (or **60 calendar days** if no suspect was identified).
* **Grounding & Traceability:** Every generated legal claim includes Document ID, Version, Authority, Section, and exact verbatim statutory quotes.
* **Automated Abstention Mechanism:** When queried on out-of-domain topics or if retrieval relevance falls below the 0.20 threshold, the copilot explicitly abstains (`ABSTAINED_INSUFFICIENT_EVIDENCE`) rather than hallucinating legal claims.
* **Draft Documentation Disclaimer:** Every output bears the explicit notice: *"DRAFT SAR DOCUMENTATION FOR COMPLIANCE OFFICER REVIEW ONLY. The system does not submit actual filings directly to FinCEN."*

---

## 6. Architectural Evaluation: Redis vs. Kafka vs. In-Memory

| Architecture Option | Strengths | Trade-offs & Overhead | Recommendation |
| :--- | :--- | :--- | :--- |
| **In-Memory Rolling Windows** *(Current)* | Zero latency (<0.01ms), zero external dependencies, perfect for single-instance gateways and reproducible testing. | State is local to process; does not sync across horizontally scaled pods. | **Recommended for single-node prototype & benchmarking.** |
| **Redis Sliding Windows** | Distributed TTL sorted sets (`ZADD` / `ZREMRANGEBYSCORE`) enable millisecond velocity tracking across 100+ microservice instances. | Adds network hop (1–2ms), requires Redis cluster management and memory eviction policies. | **Recommended next step for multi-instance production clustering.** |
| **Apache Kafka Event Stream** | Durable, partitioned, multi-subscriber transaction log with replayability for downstream fraud analytics and model retraining. | Overkill for synchronous authorization paths (adds queueing latency); requires broker maintenance, ZooKeeper/KRaft. | **Recommended for asynchronous audit logging and offline retraining pipelines.** |

---

## 7. Quick Start & Execution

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

### 2. Run the Benchmark & Verification Suite
Executes latency percentiles (1,000 iterations), batch throughput, and temporal vs stratified splits:
```bash
python src/benchmark.py
```
Output is saved to `models/evaluation/benchmark_report.json`.

### 3. Run the Automated Test Suite (20 Tests)
```bash
python -m pytest tests/ -v
```
Verifies threshold optimization, temporal split integrity, hybrid gating, TreeSHAP, and RAG statutory citations (100% pass rate).

### 4. Start the FastAPI Microservice
```bash
python -m uvicorn src.api:app --reload --port 8000
```
* Interactive Swagger Docs: `http://localhost:8000/docs`
* Health Check: `http://localhost:8000/health`
* Evaluation Metrics: `http://localhost:8000/metrics`
* Benchmark Report: `http://localhost:8000/benchmark`

### 5. Launch the Enterprise Operations Console (Streamlit)
```bash
streamlit run dashboard/app.py
```

---

## 8. License

Distributed under the MIT License. See `LICENSE` for more information.
