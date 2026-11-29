"""
Production FastAPI Microservice for Real-Time Fraud Detection & SHAP Explanations.
Provides sub-15ms inference, calibrated probabilities, anomaly flags, and investigator briefs.
"""

import os
import sys
import uuid
import json
import logging
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(__file__))

from models import FraudRiskEngine, MODELS_DIR
from features import BenchmarkFeaturePipeline, TelemetryFeaturePipeline
from explainability import FraudExplainer
from investigator_llm import generate_llm_dossier
from rag.engine import rag_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FraudShield.API")

# Global state for loaded models
models_cache: Dict[str, Any] = {}


def ensure_models_loaded():
    """Ensures model artifacts are loaded in memory."""
    if "pipeline" not in models_cache or "engine" not in models_cache:
        try:
            pipeline_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
            if os.path.exists(pipeline_path):
                models_cache["pipeline"] = joblib.load(pipeline_path)

            models_cache["engine"] = FraudRiskEngine.load(MODELS_DIR)

            explainer_path = os.path.join(MODELS_DIR, "shap_explainer.joblib")
            if os.path.exists(explainer_path):
                models_cache["explainer"] = FraudExplainer.load(explainer_path)

            scale_model_path = os.path.join(MODELS_DIR, "xgboost_scale_1M.joblib")
            if os.path.exists(scale_model_path):
                models_cache["telemetry_model"] = joblib.load(scale_model_path)
            
            scale_feats_path = os.path.join(MODELS_DIR, "scale_features.joblib")
            if os.path.exists(scale_feats_path):
                models_cache["telemetry_features"] = joblib.load(scale_feats_path)

            logger.info("Models loaded via ensure_models_loaded().")
        except Exception as e:
            logger.error(f"Error loading model artifacts: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Loads machine learning artifacts into memory on server startup.
    """
    logger.info("Starting FraudShield API server and loading models...")
    ensure_models_loaded()
    yield
    logger.info("Shutting down FraudShield API.")


app = FastAPI(
    title="FraudShield AI Engine",
    description="Real-time hybrid fraud detection with TreeSHAP explainability, cost-sensitive decision gating, and regulatory compliance copilot.",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic Schemas
class BenchmarkTransactionPayload(BaseModel):
    transaction_id: Optional[str] = Field(default_factory=lambda: f"TXN-{uuid.uuid4().hex[:8].upper()}")
    Time: float = Field(default=0.0, description="Seconds elapsed since reference start")
    Amount: float = Field(..., gt=0, description="Transaction amount in USD")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0


class TelemetryPayload(BaseModel):
    transaction_id: Optional[str] = Field(default_factory=lambda: f"TXN-{uuid.uuid4().hex[:8].upper()}")
    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    oldbalanceOrg: float = Field(default=1000.0, description="Pre-transaction sender account balance")
    newbalanceOrig: Optional[float] = Field(default=None, description="Post-transaction sender account balance")
    dist_from_home_km: float = Field(default=10.0, description="Distance from cardholder home billing location in km")
    velocity_1h: float = Field(default=1.0, description="Number of transactions initiated in past 60 minutes")
    failed_pin_attempts: int = Field(default=0, ge=0, description="Number of failed credential / PIN attempts")
    hour: float = Field(default=14.0, ge=0.0, le=23.0, description="Hour of transaction in UTC (0-23)")
    type: str = Field(default="PAYMENT", description="Payment channel: PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN")
    device_type: str = Field(default="mobile_app", description="Initiating device: mobile_app, web_browser, pos_terminal, atm")


class RiskDriver(BaseModel):
    feature: str
    value: float
    shap_value: float
    impact: str
    description: str


class PredictionResult(BaseModel):
    transaction_id: str
    risk_score: float
    risk_tier: str
    calibrated_fraud_probability: float
    anomaly_score: float
    action_recommendation: str
    decision_threshold: float
    top_risk_drivers: List[RiskDriver]
    investigator_dossier: Dict[str, Any]


@app.get("/health")
def health_check():
    loaded = "engine" in models_cache and models_cache["engine"].supervised_model is not None
    return {
        "status": "healthy" if loaded else "degraded",
        "models_loaded": loaded,
        "feature_pipeline": "pipeline" in models_cache,
        "explainer_ready": "explainer" in models_cache,
        "telemetry_model_ready": "telemetry_model" in models_cache
    }


@app.get("/metrics")
def get_metrics():
    metrics_path = os.path.join(MODELS_DIR, "evaluation", "metrics.json")
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=404, detail="Evaluation metrics not found. Please run training first.")
    with open(metrics_path, "r") as f:
        return json.load(f)


@app.get("/benchmark")
def get_benchmark_report():
    report_path = os.path.join(MODELS_DIR, "evaluation", "benchmark_report.json")
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="Benchmark report not found. Please run benchmark suite first.")
    with open(report_path, "r") as f:
        return json.load(f)


@app.post("/predict", response_model=PredictionResult)
def predict_benchmark_transaction(tx: BenchmarkTransactionPayload, include_llm_summary: bool = Query(default=True)):
    """
    Evaluates a transaction using the European Credit Card Benchmark schema (PCA V1-V28 + Amount).
    Applies Out-of-Time trained XGBoost, PAVA isotonic probability calibration,
    unsupervised Isolation Forest anomaly gating, and exact TreeSHAP feature attributions.
    """
    ensure_models_loaded()
    if "pipeline" not in models_cache or "engine" not in models_cache:
        raise HTTPException(status_code=503, detail="Models are not initialized. Run training first.")

    input_data = tx.model_dump()
    txn_id = input_data.pop("transaction_id")
    time_val = input_data.pop("Time", 0.0)
    amt_val = input_data["Amount"]

    # Extract 29 raw columns: V1..V28, Amount
    v_vals = [input_data[f"V{i}"] for i in range(1, 29)]
    raw_row = np.array([v_vals + [amt_val]], dtype=np.float32)

    # 1. Transform features
    pipe: BenchmarkFeaturePipeline = models_cache["pipeline"]
    proc_X = pipe.transform(raw_row)

    # 2. Risk Engine Scoring
    engine: FraudRiskEngine = models_cache["engine"]
    scores = engine.predict_risk(proc_X)

    calibrated_prob = float(scores["calibrated_prob"][0])
    anomaly_score = float(scores["anomaly_score"][0])
    risk_score = float(scores["risk_score"][0])
    risk_tier = str(scores["risk_tier"][0])
    action = str(scores["action"][0])
    thresh = float(scores["decision_threshold"])

    # 3. SHAP Explainability
    top_drivers = []
    if "explainer" in models_cache:
        explainer: FraudExplainer = models_cache["explainer"]
        explanation = explainer.explain_instance(proc_X, top_k=4)
        top_drivers = [RiskDriver(**d) for d in explanation["top_risk_drivers"]]

    # 4. Investigator Dossier
    time_hour = (time_val / 3600.0) % 24.0
    dossier = {}
    if include_llm_summary:
        dossier = generate_llm_dossier(
            transaction_id=txn_id,
            amount=amt_val,
            time_hour=time_hour,
            risk_score=risk_score,
            calibrated_prob=calibrated_prob,
            anomaly_risk=anomaly_score,
            risk_tier=risk_tier,
            recommendation=action,
            top_risk_drivers=[d.model_dump() for d in top_drivers]
        )

    return PredictionResult(
        transaction_id=txn_id,
        risk_score=risk_score,
        risk_tier=risk_tier,
        calibrated_fraud_probability=calibrated_prob,
        anomaly_score=anomaly_score,
        action_recommendation=action,
        decision_threshold=thresh,
        top_risk_drivers=top_drivers,
        investigator_dossier=dossier
    )


@app.post("/predict/telemetry")
def predict_telemetry_transaction(tx: TelemetryPayload):
    """
    Evaluates live behavioral telemetry (PaySim core banking stream: balance drain,
    impossible travel distance, failed PIN attempts, velocity bursts).
    """
    ensure_models_loaded()
    if "telemetry_model" not in models_cache or "telemetry_features" not in models_cache:
        raise HTTPException(status_code=503, detail="Telemetry model is not initialized.")

    pipe = TelemetryFeaturePipeline()
    payload_dict = tx.model_dump()
    txn_id = payload_dict.pop("transaction_id")
    proc_X = pipe.transform_dict(payload_dict)

    model = models_cache["telemetry_model"]
    feature_names = models_cache["telemetry_features"]

    pred_prob = float(model.predict_proba(proc_X)[0, 1])
    risk_score = round(pred_prob * 100.0, 1)

    if risk_score >= 50.0:
        tier = "CRITICAL"
        action = "BLOCK_TRANSACTION_AND_HOLD"
    elif risk_score >= 25.0:
        tier = "HIGH"
        action = "CHALLENGE_STEP_UP_2FA"
    else:
        tier = "LOW"
        action = "INSTANT_APPROVAL"

    # Exact TreeSHAP attributions
    explainer = FraudExplainer(model=model, feature_names=feature_names)
    explanation = explainer.explain_instance(proc_X, top_k=4)

    return {
        "transaction_id": txn_id,
        "risk_score": risk_score,
        "risk_tier": tier,
        "calibrated_fraud_probability": round(pred_prob, 4),
        "action_recommendation": action,
        "top_risk_drivers": explanation["top_risk_drivers"],
        "top_risk_mitigators": explanation["top_risk_mitigators"],
        "base_value": explanation["base_value"]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
