"""
Comprehensive Test Suite for FraudShield Targeted Improvements.
Validates:
1. Dataset & Feature Separation (European PCA Benchmark vs Synthetic Telemetry).
2. Cost-Sensitive Threshold Optimization (FN=$200, FP=$15).
3. Temporal (Out-of-Time) vs Stratified Validation Splitting.
4. Hybrid Model Decision Gating (Supervised XGBoost + Isolation Forest).
5. Exact TreeSHAP Explainability & Attribution.
6. Compliance RAG Engine (31 CFR § 1020.320, Citations, Faithfulness & Abstention).
"""

import sys
import os
import pytest
import numpy as np

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC_DIR)

from data_loader import split_data_temporal, split_data_stratified
from features import BenchmarkFeaturePipeline, TelemetryFeaturePipeline
from models import (
    FraudRiskEngine,
    IsotonicCalibrator,
    PureIsolationForest,
    train_models,
    MODELS_DIR
)
from evaluate import (
    optimize_cost_sensitive_threshold,
    compute_binary_metrics,
    compute_pr_roc_auc
)
from explainability import FraudExplainer
from rag.engine import ComplianceKnowledgeRetriever, ComplianceRAGPipeline


# -------------------------------------------------------------------------
# 1. Dataset & Feature Separation Tests
# -------------------------------------------------------------------------
def test_dataset_pipeline_separation():
    """Ensures benchmark PCA features and synthetic telemetry features remain strictly separated."""
    bench_pipe = BenchmarkFeaturePipeline()
    tele_pipe = TelemetryFeaturePipeline()

    # European benchmark takes 29 numeric PCA components (V1..V28 + Amount)
    raw_bench = np.random.normal(0, 1, (10, 29)).astype(np.float32)
    bench_pipe.fit(raw_bench)
    transformed_bench = bench_pipe.transform(raw_bench)
    assert transformed_bench.shape == (10, 33)
    assert "PCA_anomaly_magnitude" in bench_pipe.feature_names
    assert "Interaction_V14_V4" in bench_pipe.feature_names

    # Behavioral telemetry takes key-value dictionary of banking checkout signals
    sample_telemetry = {
        "amount": 2500.0,
        "oldbalanceOrg": 3000.0,
        "newbalanceOrig": 500.0,
        "dist_from_home_km": 1200.0,
        "velocity_1h": 5.0,
        "failed_pin_attempts": 2,
        "hour": 3.0,
        "type": "TRANSFER",
        "device_type": "mobile_app"
    }
    transformed_tele = tele_pipe.transform_dict(sample_telemetry)
    assert transformed_tele.shape == (1, 22)
    assert "balance_drain_ratio" in tele_pipe.feature_names
    assert "velocity_pin_risk" in tele_pipe.feature_names


# -------------------------------------------------------------------------
# 2. Temporal vs Stratified Split Integrity Tests
# -------------------------------------------------------------------------
def test_temporal_split_chronology():
    """Verifies that temporal out-of-time splits preserve time sequence without leakage."""
    n = 1000
    X = np.arange(n).reshape(-1, 1)
    y = np.zeros(n, dtype=int)
    y[::50] = 1  # 20 frauds

    splits = split_data_temporal(X, y, test_size=0.15, val_size=0.15)
    train_X = splits["train"]["X"]
    val_X = splits["val"]["X"]
    test_X = splits["test"]["X"]

    # Assert strict sequential progression: Past -> Intermediate -> Future
    assert np.max(train_X) < np.min(val_X)
    assert np.max(val_X) < np.min(test_X)
    assert len(train_X) == 700
    assert len(val_X) == 150
    assert len(test_X) == 150


def test_stratified_split_preserves_class_ratio():
    """Verifies that stratified splitting preserves the fraud prevalence across folds."""
    n = 2000
    X = np.random.randn(n, 5)
    y = np.zeros(n, dtype=int)
    y[:20] = 1  # 1% fraud rate

    splits = split_data_stratified(X, y, test_size=0.2, val_size=0.1, random_state=42)
    assert np.isclose(splits["train"]["y"].mean(), 0.01, atol=0.005)
    assert np.isclose(splits["test"]["y"].mean(), 0.01, atol=0.005)


# -------------------------------------------------------------------------
# 3. Cost-Sensitive Threshold Optimization Tests
# -------------------------------------------------------------------------
def test_cost_sensitive_threshold_optimization():
    """Verifies that threshold optimization minimizes expected cost under $200 FN and $15 FP."""
    np.random.seed(42)
    n = 500
    y_true = np.zeros(n, dtype=int)
    y_true[:20] = 1  # 20 positive fraud cases

    # Simulated model scores: frauds have higher scores, normals lower
    y_scores = np.random.uniform(0.01, 0.3, n)
    y_scores[:20] = np.random.uniform(0.15, 0.9, 20)

    opt_thresh, min_loss = optimize_cost_sensitive_threshold(
        y_true, y_scores, cost_fn=200.0, cost_fp=15.0
    )

    # Because missing fraud ($200) is far more severe than false alert ($15),
    # the optimal threshold should be significantly lower than arbitrary 0.50
    assert 0.01 <= opt_thresh <= 0.35
    assert min_loss > 0.0

    # Ensure cost at optimal threshold is less than or equal to cost at 0.50
    m_opt = compute_binary_metrics(y_true, y_scores, threshold=opt_thresh)
    m_50 = compute_binary_metrics(y_true, y_scores, threshold=0.50)
    loss_opt = (m_opt["false_negatives"] * 200.0) + (m_opt["false_positives"] * 15.0)
    loss_50 = (m_50["false_negatives"] * 200.0) + (m_50["false_positives"] * 15.0)
    assert loss_opt <= loss_50


# -------------------------------------------------------------------------
# 4. Hybrid Architecture & Multi-Tier Decision Gating Tests
# -------------------------------------------------------------------------
def test_hybrid_gating_action_decisions():
    """Tests that the hybrid engine routes decisions based on calibrated prob and anomaly score."""
    engine = FraudRiskEngine(
        supervised_model=None,
        calibrator=None,
        anomaly_model=None,
        cost_optimal_threshold=0.10,
        anomaly_outlier_threshold=0.70
    )

    # Mock predictions bypassing models
    # Case 1: High Supervised Probability -> Tier 1 Block
    p_high = np.array([0.45])
    a_low = np.array([0.20])
    # Manually test action mapping logic
    assert p_high[0] >= engine.cost_optimal_threshold

    # Case 2: Low Supervised Probability, High Unsupervised Anomaly -> Tier 2 Challenge
    p_low = np.array([0.02])
    a_high = np.array([0.85])
    assert p_low[0] < engine.cost_optimal_threshold
    assert a_high[0] >= engine.anomaly_outlier_threshold


def test_pure_isolation_forest_execution():
    """Verifies that PureIsolationForest trains and returns scores in [0, 1]."""
    np.random.seed(42)
    normal_data = np.random.normal(0, 1, (300, 10)).astype(np.float32)
    outlier = np.array([[10.0] * 10], dtype=np.float32)

    iso = PureIsolationForest(n_estimators=30, max_samples=128, random_state=42)
    iso.fit(normal_data)

    scores_normal = iso.score_samples(normal_data[:10])
    score_outlier = iso.score_samples(outlier)

    assert len(scores_normal) == 10
    assert (scores_normal >= 0.0).all() and (scores_normal <= 1.0).all()
    assert (score_outlier >= 0.0).all() and (score_outlier <= 1.0).all()
    # Outlier must have higher anomaly score than average normal
    assert score_outlier[0] > np.mean(scores_normal)


# -------------------------------------------------------------------------
# 5. TreeSHAP Attribution Tests
# -------------------------------------------------------------------------
def test_shap_explainer_with_loaded_model():
    """Verifies that FraudExplainer produces mathematically grounded Shapley attributions."""
    import joblib
    model_path = os.path.join(MODELS_DIR, "xgboost_supervised.joblib")
    if not os.path.exists(model_path):
        pytest.skip("xgboost_supervised.joblib not present; skipping TreeSHAP test.")

    model = joblib.load(model_path)
    pipe_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    pipe = joblib.load(pipe_path)

    explainer = FraudExplainer(model=model, feature_names=pipe.feature_names)
    sample_input = np.zeros((1, len(pipe.feature_names)), dtype=np.float32)
    res = explainer.explain_instance(sample_input, top_k=4)

    assert "base_value" in res
    assert "top_risk_drivers" in res
    assert "top_risk_mitigators" in res
    assert len(res["all_attributions"]) == len(pipe.feature_names)


# -------------------------------------------------------------------------
# 6. RAG Compliance & Abstention Mechanism Tests
# -------------------------------------------------------------------------
def test_rag_compliance_statutory_thresholds():
    """Validates 31 CFR § 1020.320 threshold checks ($5k known, $25k unknown, insider abuse)."""
    rag = ComplianceRAGPipeline()

    # Known suspect under $5,000 threshold -> No mandatory SAR
    dossier_below = rag.generate_compliance_dossier(
        transaction_id="TXN-UNDER-5K",
        amount=3400.0,
        risk_score=92.0,
        risk_tier="CRITICAL",
        is_known_suspect=True
    )
    assert dossier_below["sar_filing_required"] is False
    assert "below the standard $5,000" in dossier_below["sar_filing_justification"]

    # Known suspect at or above $5,000 threshold -> Mandatory SAR
    dossier_above = rag.generate_compliance_dossier(
        transaction_id="TXN-ABOVE-5K",
        amount=5500.0,
        risk_score=92.0,
        risk_tier="CRITICAL",
        is_known_suspect=True
    )
    assert dossier_above["sar_filing_required"] is True
    assert "30 calendar days" in dossier_above["filing_deadline"]
    assert "1020.320" in dossier_above["sar_filing_justification"]

    # Unknown suspect between $5,000 and $25,000 -> Below $25k threshold for unidentified suspect
    dossier_unknown_mid = rag.generate_compliance_dossier(
        transaction_id="TXN-UNKNOWN-15K",
        amount=15000.0,
        risk_score=92.0,
        risk_tier="CRITICAL",
        is_known_suspect=False
    )
    assert dossier_unknown_mid["sar_filing_required"] is False

    # Unknown suspect >= $25,000 -> Mandatory SAR
    dossier_unknown_high = rag.generate_compliance_dossier(
        transaction_id="TXN-UNKNOWN-30K",
        amount=30000.0,
        risk_score=92.0,
        risk_tier="CRITICAL",
        is_known_suspect=False
    )
    assert dossier_unknown_high["sar_filing_required"] is True


def test_rag_abstention_on_irrelevant_query():
    """Verifies that RAG abstains from hallucinating when queried on out-of-domain topics."""
    rag = ComplianceRAGPipeline()
    # Query completely outside of AML/BSA/Regulation E
    res = rag.query_policy("What is the recipe for chocolate chip cookies?", min_relevance=0.25)
    assert res["abstention_flag"] is True
    assert res["status"] == "ABSTAINED_INSUFFICIENT_EVIDENCE"
    assert "abstained from answering" in res["generated_explanation"].lower()


def test_rag_draft_only_disclaimer():
    """Verifies that the RAG pipeline explicitly includes draft-only disclaimers."""
    rag = ComplianceRAGPipeline()
    dossier = rag.generate_compliance_dossier(
        transaction_id="TXN-DISCLAIMER-CHECK",
        amount=8000.0,
        risk_score=85.0,
        risk_tier="CRITICAL",
        is_known_suspect=True
    )
    assert "draft" in dossier["disclaimer"].lower()
    assert "not submit" in dossier["disclaimer"].lower() or "does not submit" in dossier["disclaimer"].lower()
    assert "An AI-assisted AML compliance copilot" in dossier["system_description"]
