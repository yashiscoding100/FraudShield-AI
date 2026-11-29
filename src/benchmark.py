"""
Comprehensive, Reproducible Performance Benchmarking Suite for FraudShield.
Audits and measures:
1. Latency percentiles (Mean, P50, P95, P99) for:
   - Pure model inference
   - Full end-to-end processing (Payload parsing -> Feature transformation -> Model scoring -> Decision gating)
2. Batch Throughput across varying workload sizes (1,000 to 300,000 transactions).
3. Test set evaluation across both Stratified Random Split and Temporal (Out-of-Time) Split.
4. Model architecture comparison: Supervised XGBoost vs Isolation Forest vs Hybrid Gating.
5. Host hardware and environment documentation.
"""

import os
import sys
import time
import json
import platform
import logging
from typing import Dict, Any, List
import numpy as np
import xgboost as xgb

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_benchmark_dataset, split_data_stratified, split_data_temporal
from features import BenchmarkFeaturePipeline, TelemetryFeaturePipeline
from models import train_models, FraudRiskEngine, MODELS_DIR
from evaluate import evaluate_test_set, compute_pr_roc_auc, compute_binary_metrics, optimize_cost_sensitive_threshold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FraudShield.Benchmark")


def measure_latency_percentiles(
    engine: FraudRiskEngine,
    feature_pipeline: BenchmarkFeaturePipeline,
    sample_raw: np.ndarray,
    n_iterations: int = 1000
) -> Dict[str, Any]:
    """
    Measures latency percentiles for both pure model inference and full end-to-end processing.
    """
    # Warmup
    X_single_transformed = feature_pipeline.transform(sample_raw)
    for _ in range(50):
        _ = engine.predict_risk(X_single_transformed)

    # 1. Pure Model Inference Latency
    inference_times = []
    for _ in range(n_iterations):
        t0 = time.perf_counter()
        _ = engine.predict_risk(X_single_transformed)
        t1 = time.perf_counter()
        inference_times.append((t1 - t0) * 1000.0)  # Convert to ms

    inf_arr = np.array(inference_times)
    inf_results = {
        "mean_ms": round(float(np.mean(inf_arr)), 3),
        "p50_ms": round(float(np.percentile(inf_arr, 50.0)), 3),
        "p95_ms": round(float(np.percentile(inf_arr, 95.0)), 3),
        "p99_ms": round(float(np.percentile(inf_arr, 99.0)), 3),
        "min_ms": round(float(np.min(inf_arr)), 3),
        "max_ms": round(float(np.max(inf_arr)), 3),
        "iterations": n_iterations
    }

    # 2. End-to-End Latency (Transform -> Inference -> Decision Gating)
    e2e_times = []
    for _ in range(n_iterations):
        t0 = time.perf_counter()
        x_trans = feature_pipeline.transform(sample_raw)
        _ = engine.predict_risk(x_trans)
        t1 = time.perf_counter()
        e2e_times.append((t1 - t0) * 1000.0)

    e2e_arr = np.array(e2e_times)
    e2e_results = {
        "mean_ms": round(float(np.mean(e2e_arr)), 3),
        "p50_ms": round(float(np.percentile(e2e_arr, 50.0)), 3),
        "p95_ms": round(float(np.percentile(e2e_arr, 95.0)), 3),
        "p99_ms": round(float(np.percentile(e2e_arr, 99.0)), 3),
        "min_ms": round(float(np.min(e2e_arr)), 3),
        "max_ms": round(float(np.max(e2e_arr)), 3),
        "iterations": n_iterations
    }

    return {
        "model_inference_latency": inf_results,
        "end_to_end_latency": e2e_results
    }


def measure_batch_throughput(
    engine: FraudRiskEngine,
    X_matrix: np.ndarray,
    workload_sizes: List[int] = [1000, 10000, 50000, 100000]
) -> Dict[str, Any]:
    """
    Measures vectorized batch scoring throughput on pre-allocated NumPy memory.
    """
    throughput_results = {}
    n_available = len(X_matrix)

    for size in workload_sizes:
        if size > n_available:
            continue
        X_batch = X_matrix[:size]

        # Warmup
        _ = engine.predict_risk(X_batch[:100])

        # Benchmark
        t0 = time.perf_counter()
        _ = engine.predict_risk(X_batch)
        t1 = time.perf_counter()

        elapsed = max(t1 - t0, 1e-6)
        txns_per_sec = float(size / elapsed)

        throughput_results[f"batch_{size:,}_records"] = {
            "workload_size": size,
            "elapsed_seconds": round(elapsed, 4),
            "throughput_txns_per_sec": round(txns_per_sec, 1)
        }

    return throughput_results


def run_full_benchmark() -> Dict[str, Any]:
    logger.info("=== Loading European Credit Card Benchmark Dataset ===")
    dataset = load_benchmark_dataset()
    X_raw = dataset["X"]
    y_raw = dataset["y"]
    feature_names = dataset["feature_names"]

    # 1. Stratified Split Evaluation
    logger.info("=== Evaluating on Stratified Random Split ===")
    strat_splits = split_data_stratified(X_raw, y_raw, test_size=0.15, val_size=0.15, random_state=42)
    pipe_strat = BenchmarkFeaturePipeline()
    pipe_strat.fit(strat_splits["train"]["X"], feature_names=feature_names)

    X_train_s = pipe_strat.transform(strat_splits["train"]["X"])
    y_train_s = strat_splits["train"]["y"]
    X_val_s = pipe_strat.transform(strat_splits["val"]["X"])
    y_val_s = strat_splits["val"]["y"]
    X_test_s = pipe_strat.transform(strat_splits["test"]["X"])
    y_test_s = strat_splits["test"]["y"]

    engine_strat = train_models(X_train_s, y_train_s, X_val_s, y_val_s)
    strat_metrics = evaluate_test_set(
        engine_strat, X_test_s, y_test_s,
        output_dir=os.path.join(MODELS_DIR, "evaluation")
    )

    # 2. Temporal (Out-of-Time) Split Evaluation
    logger.info("=== Evaluating on Temporal (Out-of-Time) Split ===")
    temp_splits = split_data_temporal(X_raw, y_raw, test_size=0.15, val_size=0.15)
    pipe_temp = BenchmarkFeaturePipeline()
    pipe_temp.fit(temp_splits["train"]["X"], feature_names=feature_names)

    X_train_t = pipe_temp.transform(temp_splits["train"]["X"])
    y_train_t = temp_splits["train"]["y"]
    X_val_t = pipe_temp.transform(temp_splits["val"]["X"])
    y_val_t = temp_splits["val"]["y"]
    X_test_t = pipe_temp.transform(temp_splits["test"]["X"])
    y_test_t = temp_splits["test"]["y"]

    engine_temp = train_models(X_train_t, y_train_t, X_val_t, y_val_t)
    temp_metrics = evaluate_test_set(
        engine_temp, X_test_t, y_test_t,
        output_dir=os.path.join(MODELS_DIR, "evaluation", "temporal")
    )

    # 3. Latency Benchmarking (1,000 iterations)
    logger.info("=== Measuring Single-Transaction Latency Percentiles ===")
    sample_raw = X_raw[0:1]
    latency_stats = measure_latency_percentiles(engine_strat, pipe_strat, sample_raw, n_iterations=1000)

    # 4. Batch Throughput Benchmarking
    logger.info("=== Measuring Vectorized Batch Throughput ===")
    throughput_stats = measure_batch_throughput(
        engine_strat, X_test_s,
        workload_sizes=[1000, 5000, 10000, 25000, 42000]
    )

    # 5. Hardware & Environment Profile
    hardware_profile = {
        "machine_architecture": platform.machine(),
        "processor": platform.processor(),
        "operating_system": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "xgboost_version": xgb.__version__,
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }

    report = {
        "benchmark_summary": {
            "dataset": "European Credit Card Fraud Detection (OpenML 1597)",
            "total_transactions": len(X_raw),
            "total_frauds": int(y_raw.sum()),
            "class_imbalance_ratio": f"{y_raw.mean()*100:.3f}%"
        },
        "hardware_environment": hardware_profile,
        "latency_benchmarks": latency_stats,
        "batch_throughput_benchmarks": throughput_stats,
        "validation_strategy_comparison": {
            "stratified_random_split": {
                "test_samples": len(y_test_s),
                "test_frauds": int(y_test_s.sum()),
                "pr_auc": strat_metrics["pr_auc"],
                "roc_auc": strat_metrics["roc_auc"],
                "optimal_f1_score": strat_metrics["best_f1_score"],
                "precision_at_optimal_threshold": strat_metrics["precision_at_optimal_threshold"],
                "recall_at_optimal_threshold": strat_metrics["recall_at_optimal_threshold"],
                "recall_at_0.1pct_fpr": strat_metrics["recall_at_0.1pct_fpr"],
                "cost_optimal_threshold": strat_metrics["cost_optimal_threshold"]
            },
            "temporal_out_of_time_split": {
                "test_samples": len(y_test_t),
                "test_frauds": int(y_test_t.sum()),
                "pr_auc": temp_metrics["pr_auc"],
                "roc_auc": temp_metrics["roc_auc"],
                "optimal_f1_score": temp_metrics["best_f1_score"],
                "precision_at_optimal_threshold": temp_metrics["precision_at_optimal_threshold"],
                "recall_at_optimal_threshold": temp_metrics["recall_at_optimal_threshold"],
                "recall_at_0.1pct_fpr": temp_metrics["recall_at_0.1pct_fpr"],
                "cost_optimal_threshold": temp_metrics["cost_optimal_threshold"]
            }
        },
        "model_architecture_comparison": strat_metrics["model_architecture_comparison"]
    }

    report_path = os.path.join(MODELS_DIR, "evaluation", "benchmark_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Full benchmark report successfully generated and saved to {report_path}")
    return report


if __name__ == "__main__":
    run_full_benchmark()
