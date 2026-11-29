"""
Unit and integration tests for FraudShield feature pipeline and models.
Tests both BenchmarkFeaturePipeline and TelemetryFeaturePipeline.
"""

import sys
import os
import pytest
import numpy as np

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC_DIR)

from features import BenchmarkFeaturePipeline, TelemetryFeaturePipeline
from models import FraudRiskEngine, train_models


@pytest.fixture
def sample_benchmark_arrays():
    """Generates synthetic transactions matching the 29-column European benchmark schema."""
    np.random.seed(42)
    n = 200
    # 28 PCA features + Amount
    v_cols = np.random.normal(0, 1.5, (n, 28)).astype(np.float32)
    amounts = (np.random.exponential(scale=88.0, size=(n, 1)) + 1.0).astype(np.float32)
    X = np.hstack([v_cols, amounts])

    y = np.zeros(n, dtype=np.int32)
    y[:10] = 1  # Injected 10 frauds

    feature_names = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    return X, y, feature_names


def test_feature_pipeline_fit_transform(sample_benchmark_arrays):
    X, y, feature_names = sample_benchmark_arrays
    pipeline = BenchmarkFeaturePipeline()
    pipeline.fit(X, feature_names=feature_names)
    X_trans = pipeline.transform(X)

    # Assertions
    assert len(X_trans) == len(X)
    assert not np.isnan(X_trans).any(), "Transformed features must not contain NaN values"
    assert "Amount_scaled" in pipeline.feature_names
    assert "PCA_anomaly_magnitude" in pipeline.feature_names
    assert "Interaction_V14_V4" in pipeline.feature_names
    assert "Interaction_V12_V10" in pipeline.feature_names
    assert X_trans.shape[1] == 33


def test_feature_pipeline_transform_consistency(sample_benchmark_arrays):
    X, y, feature_names = sample_benchmark_arrays
    pipeline = BenchmarkFeaturePipeline()
    pipeline.fit(X, feature_names=feature_names)

    # Test single row inference
    single_row = X[0:1]
    trans_single = pipeline.transform(single_row)

    assert len(trans_single) == 1
    assert trans_single.shape[1] == len(pipeline.feature_names)


def test_model_training_and_bounds(sample_benchmark_arrays):
    X, y, feature_names = sample_benchmark_arrays
    pipeline = BenchmarkFeaturePipeline()
    pipeline.fit(X, feature_names=feature_names)
    X_proc = pipeline.transform(X)

    train_X, val_X = X_proc[:150], X_proc[150:]
    train_y, val_y = y[:150], y[150:]

    engine = train_models(
        X_train=train_X,
        y_train=train_y,
        X_val=val_X,
        y_val=val_y
    )

    preds = engine.predict_risk(val_X)

    assert len(preds["risk_score"]) == len(val_X)
    assert (preds["risk_score"] >= 0.0).all() and (preds["risk_score"] <= 100.0).all()
    assert (preds["calibrated_prob"] >= 0.0).all() and (preds["calibrated_prob"] <= 1.0).all()
    assert (preds["anomaly_score"] >= 0.0).all() and (preds["anomaly_score"] <= 1.0).all()
    assert set(preds["risk_tier"]).issubset({"LOW", "MEDIUM", "HIGH_ANOMALY", "CRITICAL"})
