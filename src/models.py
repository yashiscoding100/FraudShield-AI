"""
Model Architecture for FraudShield:
1. Supervised XGBoost Classifier with cost-sensitive class weighting (scale_pos_weight).
2. Isotonic Probability Calibration via Pool-Adjacent-Violators Algorithm (PAVA).
3. Unsupervised Isolation Forest (Liu, Ting, Zhou 2008) for out-of-distribution anomaly detection.
4. Production Hybrid Risk Engine with Cost-Sensitive Decision Gating (eliminating arbitrary score summation).
"""

import os
import joblib
import logging
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FraudShield.Models")

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))


class IsotonicCalibrator:
    """
    Pure NumPy implementation of Isotonic Regression via the 
    Pool Adjacent Violators Algorithm (PAVA). Fits a non-decreasing step function
    to map raw model margin scores to empirical true fraud probabilities.
    """

    def __init__(self):
        self.thresholds: np.ndarray = np.array([])
        self.values: np.ndarray = np.array([])

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        scores = np.asarray(scores, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        
        order = np.argsort(scores)
        x_sorted = scores[order]
        y_sorted = y[order]

        # PAVA block representation: (weight, sum_y, max_x)
        blocks = []
        for xi, yi in zip(x_sorted, y_sorted):
            curr_weight = 1.0
            curr_val = yi
            curr_max_x = xi

            while blocks and (blocks[-1][1] / blocks[-1][0]) >= (curr_val / curr_weight):
                prev_w, prev_y, _ = blocks.pop()
                curr_weight += prev_w
                curr_val += prev_y

            blocks.append((curr_weight, curr_val, curr_max_x))

        self.thresholds = np.array([b[2] for b in blocks])
        self.values = np.clip(np.array([b[1] / b[0] for b in blocks]), 0.0, 1.0)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if len(self.thresholds) == 0:
            return np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
        
        scores = np.asarray(scores, dtype=np.float64)
        indices = np.searchsorted(self.thresholds, scores)
        indices = np.clip(indices, 0, len(self.values) - 1)
        return self.values[indices]


class IsolationTreeNode:
    """Node in an Isolation Tree."""
    def __init__(self, left=None, right=None, split_feat=None, split_val=None, size=1):
        self.left = left
        self.right = right
        self.split_feat = split_feat
        self.split_val = split_val
        self.size = size
        self.is_leaf = left is None and right is None


class PureIsolationForest:
    """
    Pure NumPy implementation of Isolation Forest (Liu, Ting, Zhou 2008).
    Isolates out-of-distribution anomalies without requiring labels.
    Anomalies have shorter average path lengths from the root.
    """

    def __init__(self, n_estimators: int = 100, max_samples: int = 256, max_depth: int = 8, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees: List[IsolationTreeNode] = []
        self.pca = PCA(n_components=5)
        self.pca_mean_error: float = 1.0

    def _c(self, n: int) -> float:
        """Average path length of unsuccessful search in BST."""
        if n <= 1:
            return 1.0
        if n == 2:
            return 1.0
        euler_gamma = 0.5772156649
        return 2.0 * (np.log(n - 1) + euler_gamma) - (2.0 * (n - 1) / n)

    def _build_tree(self, X: np.ndarray, depth: int, rng: np.random.RandomState) -> IsolationTreeNode:
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples <= 1:
            return IsolationTreeNode(size=n_samples)

        feat_idx = rng.randint(0, n_features)
        feat_min = X[:, feat_idx].min()
        feat_max = X[:, feat_idx].max()

        if feat_min == feat_max:
            return IsolationTreeNode(size=n_samples)

        split_val = rng.uniform(feat_min, feat_max)
        left_mask = X[:, feat_idx] < split_val
        right_mask = ~left_mask

        if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
            return IsolationTreeNode(size=n_samples)

        left_child = self._build_tree(X[left_mask], depth + 1, rng)
        right_child = self._build_tree(X[right_mask], depth + 1, rng)
        return IsolationTreeNode(left=left_child, right=right_child, split_feat=feat_idx, split_val=split_val, size=n_samples)

    def fit(self, X: np.ndarray) -> "PureIsolationForest":
        X = np.asarray(X, dtype=np.float32)
        rng = np.random.RandomState(self.random_state)
        n_samples = len(X)
        sample_size = min(self.max_samples, n_samples)
        
        self.trees = []
        for _ in range(self.n_estimators):
            sample_idx = rng.choice(n_samples, size=sample_size, replace=False)
            tree = self._build_tree(X[sample_idx], depth=0, rng=rng)
            self.trees.append(tree)

        # Baseline PCA reconstruction error on normal transactions
        pca_sample = X[rng.choice(n_samples, size=min(5000, n_samples), replace=False)]
        self.pca.fit(pca_sample)
        reconstructed = self.pca.inverse_transform(self.pca.transform(pca_sample))
        errors = np.sqrt(np.mean((pca_sample - reconstructed) ** 2, axis=1))
        self.pca_mean_error = float(np.mean(errors)) + 1e-6
        return self

    def _path_length(self, x: np.ndarray, node: IsolationTreeNode, current_depth: int) -> float:
        if node.is_leaf or current_depth >= self.max_depth:
            return current_depth + self._c(node.size)
        if x[node.split_feat] < node.split_val:
            return self._path_length(x, node.left, current_depth + 1)
        else:
            return self._path_length(x, node.right, current_depth + 1)

    def _path_lengths_tree(self, X: np.ndarray, tree: IsolationTreeNode) -> np.ndarray:
        lengths = np.zeros(len(X), dtype=np.float32)
        stack = [(tree, np.arange(len(X)), 0)]
        while stack:
            node, idxs, depth = stack.pop()
            if len(idxs) == 0:
                continue
            if node.is_leaf or depth >= self.max_depth:
                lengths[idxs] = depth + self._c(node.size)
            else:
                vals = X[idxs, node.split_feat]
                left_mask = vals < node.split_val
                right_mask = ~left_mask
                if np.any(left_mask):
                    stack.append((node.left, idxs[left_mask], depth + 1))
                if np.any(right_mask):
                    stack.append((node.right, idxs[right_mask], depth + 1))
        return lengths

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Returns normalized anomaly score in [0, 1].
        Combines isolation tree path compression with PCA reconstruction error.
        Higher score = greater degree of out-of-distribution anomaly.
        """
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        c_factor = self._c(self.max_samples)
        n_samples = len(X)

        if n_samples == 1:
            x_single = X[0]
            avg_path = np.mean([self._path_length(x_single, tree, 0) for tree in self.trees])
            iso_scores = np.array([2.0 ** (-avg_path / c_factor)])
        else:
            path_lengths = np.zeros(n_samples, dtype=np.float32)
            for tree in self.trees:
                path_lengths += self._path_lengths_tree(X, tree)
            avg_paths = path_lengths / max(len(self.trees), 1)
            iso_scores = 2.0 ** (-avg_paths / c_factor)

        reconstructed = self.pca.inverse_transform(self.pca.transform(X))
        recon_errors = np.sqrt(np.mean((X - reconstructed) ** 2, axis=1))
        norm_recon = np.clip(recon_errors / (3.0 * self.pca_mean_error), 0.0, 1.0)

        composite = 0.6 * iso_scores + 0.4 * norm_recon
        return np.clip(composite, 0.0, 1.0)


class FraudRiskEngine:
    """
    Hybrid Fraud Decision Engine combining:
    1. Supervised XGBoost: Calibrated fraud probability P(Fraud|X) for known fraud patterns.
    2. Unsupervised Isolation Forest: Anomaly score A(X) for zero-day/out-of-distribution detection.
    
    Decision Strategy:
    - Replaces arbitrary probability addition with Cost-Sensitive Decision Gating.
    - Tier 1 (CRITICAL): P(Fraud) >= cost_optimal_threshold -> BLOCK.
    - Tier 2 (HIGH / NOVEL ANOMALY): P(Fraud) < threshold BUT A(X) >= outlier_threshold -> CHALLENGE (3DS 2.0 / 2FA).
    - Tier 3 (MEDIUM): Moderate P(Fraud) or moderate anomaly -> MANUAL REVIEW.
    - Tier 4 (LOW): Both signals clean -> AUTOMATED APPROVAL (<15ms).
    """

    def __init__(
        self,
        supervised_model: Optional[xgb.XGBClassifier] = None,
        calibrator: Optional[IsotonicCalibrator] = None,
        anomaly_model: Optional[PureIsolationForest] = None,
        cost_optimal_threshold: float = 0.20,
        anomaly_outlier_threshold: float = 0.70
    ):
        self.supervised_model = supervised_model
        self.calibrator = calibrator
        self.anomaly_model = anomaly_model
        self.cost_optimal_threshold = cost_optimal_threshold
        self.anomaly_outlier_threshold = anomaly_outlier_threshold

    def predict_risk(self, X: np.ndarray) -> Dict[str, Any]:
        """
        Calculates calibrated fraud probability, anomaly score, decision tier, and recommended action.
        X shape: (N, n_features) or (n_features,)
        """
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        # 1. Supervised Calibrated Probability P(Fraud|X)
        if self.supervised_model is not None:
            raw_probs = self.supervised_model.predict_proba(X_arr)[:, 1]
            if self.calibrator is not None:
                calibrated_probs = self.calibrator.predict(raw_probs)
            else:
                calibrated_probs = raw_probs
        else:
            raise ValueError("Supervised model is not fitted.")

        # 2. Unsupervised Anomaly Score A(X) in [0, 1]
        if self.anomaly_model is not None:
            anomaly_scores = self.anomaly_model.score_samples(X_arr)
        else:
            anomaly_scores = np.zeros(len(X_arr), dtype=np.float32)

        # 3. Cost-Sensitive Multi-Tier Decision Strategy
        risk_tiers = []
        actions = []
        risk_scores = []

        for p, a in zip(calibrated_probs, anomaly_scores):
            # Scale to 0-100 index: primary signal is supervised probability, boosted if extreme anomaly
            unified_score = float(np.clip(max(p, 0.45 * a) * 100.0, 0.0, 100.0))
            risk_scores.append(round(unified_score, 1))

            if p >= self.cost_optimal_threshold:
                # Known fraud pattern detected by supervised model
                risk_tiers.append("CRITICAL")
                actions.append("BLOCK_PAYMENT_AND_FREEZE")
            elif a >= self.anomaly_outlier_threshold:
                # Zero-Day / Unusual distribution: do not hard-block, challenge via step-up 2FA
                risk_tiers.append("HIGH_ANOMALY")
                actions.append("CHALLENGE_STEP_UP_2FA")
            elif p >= (0.5 * self.cost_optimal_threshold) or a >= 0.50:
                risk_tiers.append("MEDIUM")
                actions.append("ROUTE_TO_MANUAL_REVIEW")
            else:
                risk_tiers.append("LOW")
                actions.append("INSTANT_AUTO_APPROVE")

        return {
            "calibrated_prob": calibrated_probs,
            "anomaly_score": anomaly_scores,
            "risk_score": np.array(risk_scores, dtype=np.float32),
            "risk_tier": risk_tiers,
            "action": actions,
            "decision_threshold": self.cost_optimal_threshold
        }

    def save(self, output_dir: str = MODELS_DIR):
        os.makedirs(output_dir, exist_ok=True)
        if self.supervised_model is not None:
            joblib.dump(self.supervised_model, os.path.join(output_dir, "xgboost_supervised.joblib"))
        if self.calibrator is not None:
            joblib.dump(self.calibrator, os.path.join(output_dir, "calibrator.joblib"))
        if self.anomaly_model is not None:
            joblib.dump(self.anomaly_model, os.path.join(output_dir, "isolation_forest.joblib"))
        logger.info(f"Saved FraudRiskEngine artifacts to {output_dir}")

    @classmethod
    def load(cls, models_dir: str = MODELS_DIR) -> "FraudRiskEngine":
        sup_path = os.path.join(models_dir, "xgboost_supervised.joblib")
        cal_path = os.path.join(models_dir, "calibrator.joblib")
        iso_path = os.path.join(models_dir, "isolation_forest.joblib")

        supervised_model = joblib.load(sup_path) if os.path.exists(sup_path) else None
        calibrator = joblib.load(cal_path) if os.path.exists(cal_path) else None
        anomaly_model = joblib.load(iso_path) if os.path.exists(iso_path) else None

        return cls(
            supervised_model=supervised_model,
            calibrator=calibrator,
            anomaly_model=anomaly_model
        )


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> FraudRiskEngine:
    """
    Trains:
    1. Supervised XGBoost with cost-sensitive class balancing (scale_pos_weight).
    2. PAVA Isotonic Probability Calibrator on validation set.
    3. Pure Isolation Forest on legitimate training instances.
    """
    logger.info("Training Cost-Weighted XGBoost...")
    neg_count = int(np.sum(y_train == 0))
    pos_count = int(np.sum(y_train == 1))
    scale_pos_weight = float(neg_count / max(pos_count, 1))
    logger.info(f"Class counts - Negatives: {neg_count:,}, Positives: {pos_count:,} (scale_pos_weight: {scale_pos_weight:.2f})")

    supervised_model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        scale_pos_weight=scale_pos_weight,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1
    )

    supervised_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    # Fit Isotonic Calibrator on held-out validation predictions
    logger.info("Fitting PAVA Isotonic Calibrator on validation predictions...")
    val_raw_probs = supervised_model.predict_proba(X_val)[:, 1]
    calibrator = IsotonicCalibrator()
    calibrator.fit(val_raw_probs, y_val)

    # Fit Isolation Forest strictly on legitimate baseline transactions
    logger.info("Fitting Isolation Forest on legitimate baseline transactions...")
    normal_train = X_train[y_train == 0]
    anomaly_model = PureIsolationForest(n_estimators=100, max_samples=256, random_state=42)
    anomaly_model.fit(normal_train)

    engine = FraudRiskEngine(
        supervised_model=supervised_model,
        calibrator=calibrator,
        anomaly_model=anomaly_model,
        cost_optimal_threshold=0.20
    )
    return engine
