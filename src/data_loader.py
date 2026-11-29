"""
Data acquisition, validation, and split strategies for the Credit Card Fraud benchmark.
Supports both Stratified Random Splitting and Out-of-Time (OOT) Temporal Validation.

European Credit Card Fraud Detection Benchmark (OpenML ID: 1597):
- 284,807 transactions (492 frauds, 0.172% class imbalance)
- 28 anonymized PCA components (V1-V28) + Amount
- Chronologically sequenced over 48 hours (September 2013)
- NOTE: Does not contain customer IDs, balances, locations, or PIN telemetry.
"""

import os
import logging
from typing import Tuple, Dict, Any, List, Optional
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FraudShield.DataLoader")

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
RAW_NPZ_PATH = os.path.join(DATA_DIR, "raw", "creditcard.npz")
RAW_PKL_PATH = os.path.join(DATA_DIR, "raw", "creditcard.pkl")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")


def load_benchmark_dataset() -> Dict[str, Any]:
    """
    Loads the European Credit Card Fraud Detection benchmark.
    Checks for creditcard.npz first (fast, dependency-free), then creditcard.pkl fallback.
    
    Returns:
        Dict with keys: 'X' (numpy array), 'y' (numpy array), 'feature_names' (list of str)
    """
    if os.path.exists(RAW_NPZ_PATH):
        logger.info(f"Loading cached benchmark from {RAW_NPZ_PATH}...")
        data = np.load(RAW_NPZ_PATH, allow_pickle=True)
        X = data["X"]
        y = data["y"]
        feature_names = list(data["feature_names"])
        logger.info(f"Loaded {len(X):,} transactions ({int(y.sum())} frauds, {y.mean()*100:.3f}% fraud rate).")
        return {"X": X, "y": y, "feature_names": feature_names}

    if os.path.exists(RAW_PKL_PATH):
        logger.info(f"Loading cached pickle from {RAW_PKL_PATH}...")
        import pickle
        class Dummy:
            def __init__(self, *args, **kwargs): self.args = args
            def __setstate__(self, state): self.state = state
        class CustomUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module.startswith("pandas"): return type(name, (Dummy,), {})
                return super().find_class(module, name)

        with open(RAW_PKL_PATH, "rb") as f:
            obj = CustomUnpickler(f).load()

        blocks, axes = obj.state["_mgr"].args
        cols = list(axes[0].args[1]["data"].state[1])
        arrays = [b.args[0] for b in blocks]
        combined = np.vstack(arrays).T.astype(np.float32)

        class_idx = cols.index("Class")
        X = np.delete(combined, class_idx, axis=1)
        y = combined[:, class_idx].astype(np.int32)
        feature_names = [c for c in cols if c != "Class"]

        # Cache as npz for subsequent fast loads
        os.makedirs(os.path.dirname(RAW_NPZ_PATH), exist_ok=True)
        np.savez_compressed(RAW_NPZ_PATH, X=X, y=y, feature_names=feature_names, columns=cols)
        return {"X": X, "y": y, "feature_names": feature_names}

    raise FileNotFoundError(f"Neither {RAW_NPZ_PATH} nor {RAW_PKL_PATH} was found.")


def split_data_temporal(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Performs an Out-of-Time (OOT) Temporal Split.
    Since the European Credit Card dataset transactions are sequentially logged over 48 hours,
    temporal splitting evaluates on future transactions, preventing data leakage across time:
    - Train: First 70% of transactions (Past)
    - Val: Next 15% of transactions (Intermediate)
    - Test: Final 15% of transactions (Future / Out-of-Time)
    """
    n_samples = len(X)
    train_end = int(n_samples * (1.0 - test_size - val_size))
    val_end = int(n_samples * (1.0 - test_size))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    logger.info(
        f"Temporal Split - Train: {len(X_train):,} ({int(y_train.sum())} frauds, {y_train.mean()*100:.3f}%), "
        f"Val: {len(X_val):,} ({int(y_val.sum())} frauds, {y_val.mean()*100:.3f}%), "
        f"Test: {len(X_test):,} ({int(y_test.sum())} frauds, {y_test.mean()*100:.3f}%)"
    )

    return {
        "train": {"X": X_train, "y": y_train},
        "val": {"X": X_val, "y": y_val},
        "test": {"X": X_test, "y": y_test}
    }


def split_data_stratified(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Performs a Stratified Random Split preserving the 0.172% fraud ratio across all folds.
    """
    rng = np.random.RandomState(random_state)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    def partition(indices, t_size, v_size):
        n = len(indices)
        t_end = int(n * (1.0 - t_size - v_size))
        v_end = int(n * (1.0 - t_size))
        return indices[:t_end], indices[t_end:v_end], indices[v_end:]

    p_train, p_val, p_test = partition(pos_idx, test_size, val_size)
    n_train, n_val, n_test = partition(neg_idx, test_size, val_size)

    train_idx = np.concatenate([p_train, n_train])
    val_idx = np.concatenate([p_val, n_val])
    test_idx = np.concatenate([p_test, n_test])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return {
        "train": {"X": X[train_idx], "y": y[train_idx]},
        "val": {"X": X[val_idx], "y": y[val_idx]},
        "test": {"X": X[test_idx], "y": y[test_idx]}
    }


if __name__ == "__main__":
    dataset = load_benchmark_dataset()
    temporal_splits = split_data_temporal(dataset["X"], dataset["y"])
    stratified_splits = split_data_stratified(dataset["X"], dataset["y"])
    print("Dataset loading and split validations completed successfully.")
