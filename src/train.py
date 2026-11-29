"""
End-to-end Training Pipeline for FraudShield.
Coordinates data loading, feature engineering, model training,
probability calibration, explainability fitting, and artifact serialization.
"""

import os
import sys
import json
import logging
import joblib
import numpy as np

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_benchmark_dataset, split_data_temporal, split_data_stratified, PROCESSED_DIR
from features import BenchmarkFeaturePipeline
from models import train_models, FraudRiskEngine, MODELS_DIR
from explainability import FraudExplainer
from evaluate import evaluate_test_set

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FraudShield.TrainPipeline")


def run_training_pipeline(validation_strategy: str = "temporal") -> dict:
    """
    Executes the training and evaluation pipeline using either temporal (out-of-time)
    or stratified random validation.
    """
    logger.info("=== STEP 1: Acquiring European Benchmark Dataset ===")
    dataset = load_benchmark_dataset()
    X_raw = dataset["X"]
    y_raw = dataset["y"]
    feature_names = dataset["feature_names"]

    logger.info(f"=== STEP 2: Performing {validation_strategy.title()} Split ===")
    if validation_strategy == "temporal":
        splits = split_data_temporal(X_raw, y_raw, test_size=0.15, val_size=0.15)
    else:
        splits = split_data_stratified(X_raw, y_raw, test_size=0.15, val_size=0.15, random_state=42)

    X_train_raw = splits["train"]["X"]
    y_train = splits["train"]["y"]
    X_val_raw = splits["val"]["X"]
    y_val = splits["val"]["y"]
    X_test_raw = splits["test"]["X"]
    y_test = splits["test"]["y"]

    logger.info("=== STEP 3: Feature Engineering & Preprocessing ===")
    feature_pipeline = BenchmarkFeaturePipeline()
    feature_pipeline.fit(X_train_raw, feature_names=feature_names)

    X_train = feature_pipeline.transform(X_train_raw)
    X_val = feature_pipeline.transform(X_val_raw)
    X_test = feature_pipeline.transform(X_test_raw)

    os.makedirs(MODELS_DIR, exist_ok=True)
    pipeline_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    joblib.dump(feature_pipeline, pipeline_path)
    logger.info(f"Saved feature pipeline ({len(feature_pipeline.feature_names)} features) to {pipeline_path}")

    logger.info("=== STEP 4: Training Models & Probability Calibration ===")
    risk_engine = train_models(X_train, y_train, X_val, y_val)
    risk_engine.save(MODELS_DIR)

    logger.info("=== STEP 5: Fitting TreeSHAP Explainer ===")
    explainer = FraudExplainer(
        model=risk_engine.supervised_model,
        feature_names=feature_pipeline.feature_names
    )
    explainer.save()

    logger.info("=== STEP 6: Rigorous Test Set Evaluation ===")
    eval_dir = os.path.join(MODELS_DIR, "evaluation")
    metrics = evaluate_test_set(
        risk_engine=risk_engine,
        X_test=X_test,
        y_test=y_test,
        output_dir=eval_dir
    )

    logger.info("=== Training & Evaluation Pipeline Completed Successfully! ===")
    return metrics


if __name__ == "__main__":
    run_training_pipeline()
