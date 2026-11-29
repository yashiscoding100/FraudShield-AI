"""
Feature Engineering Pipelines for FraudShield:
1. BenchmarkFeaturePipeline: For European Credit Card Fraud Detection (PCA + Amount).
2. TelemetryFeaturePipeline: For Synthetic Behavioral Stream (Balances, Distance, Velocity, PINs).

Explicitly separates empirical benchmark features from synthetic operational telemetry.
"""

import numpy as np
from typing import List, Dict, Any, Union, Optional


class BenchmarkFeaturePipeline:
    """
    Feature engineering pipeline for the European Credit Card dataset.
    Features: Anonymized PCA components (V1-V28) and Transaction Amount.
    
    Transforms:
    - Log-transformed and robust-scaled Amount (fitted on training fold only)
    - Multi-component L2 anomaly magnitude over top predictive PCA features (V4, V10, V11, V12, V14, V17)
    - Non-linear interaction terms: V14*V4, V12*V10
    """

    def __init__(self):
        self.median_log_amount: float = 0.0
        self.iqr_log_amount: float = 1.0
        self.top_pca_indices: List[int] = [3, 9, 10, 11, 13, 16]  # V4, V10, V11, V12, V14, V17
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> "BenchmarkFeaturePipeline":
        """
        Fits robust scaling statistics strictly on training data to prevent data leakage.
        X is expected to have 29 columns: V1..V28 (cols 0..27), Amount (col 28).
        """
        X = np.asarray(X, dtype=np.float32)
        amount_col = X[:, -1]
        log_amounts = np.log1p(np.maximum(amount_col, 0.0))

        # Robust statistics (Median and Interquartile Range)
        q25, q50, q75 = np.percentile(log_amounts, [25.0, 50.0, 75.0])
        self.median_log_amount = float(q50)
        self.iqr_log_amount = float(max(q75 - q25, 1e-4))

        # Feature name registration
        base_names = feature_names if feature_names else [f"V{i}" for i in range(1, 29)] + ["Amount"]
        self.feature_names = (
            base_names[:28] +
            ["Amount_raw", "Amount_scaled", "PCA_anomaly_magnitude", "Interaction_V14_V4", "Interaction_V12_V10"]
        )
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Vectorized feature transformation.
        Output shape: (N, 33)
        """
        if not self.is_fitted:
            raise RuntimeError("BenchmarkFeaturePipeline must be fitted before transform.")

        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        v_cols = X[:, :28]
        amount_raw = X[:, 28:29]

        # Log robust scaling
        log_amount = np.log1p(np.maximum(amount_raw, 0.0))
        amount_scaled = (log_amount - self.median_log_amount) / self.iqr_log_amount

        # Multi-component L2 anomaly magnitude over top PCA features
        top_pca = v_cols[:, self.top_pca_indices]
        pca_magnitude = np.sqrt(np.sum(top_pca ** 2, axis=1, keepdims=True))

        # Key non-linear interactions
        v14 = v_cols[:, 13:14]  # V14
        v4 = v_cols[:, 3:4]    # V4
        v12 = v_cols[:, 11:12] # V12
        v10 = v_cols[:, 9:10]  # V10

        interaction_v14_v4 = v14 * v4
        interaction_v12_v10 = v12 * v10

        # Stack into final feature matrix (33 features)
        out = np.hstack([
            v_cols,
            amount_raw,
            amount_scaled,
            pca_magnitude,
            interaction_v14_v4,
            interaction_v12_v10
        ]).astype(np.float32)
        return out


class TelemetryFeaturePipeline:
    """
    Feature pipeline for Synthetic Behavioral Telemetry (PaySim / Real-Time Core Banking Stream).
    Features: Account balance invariants, velocity surges, geolocation distance, and credential signals.
    """

    def __init__(self):
        self.feature_names: List[str] = [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "dist_from_home_km",
            "velocity_1h",
            "failed_pin_attempts",
            "balance_error_orig",
            "balance_drain_ratio",
            "amount_to_balance_ratio",
            "hour_sin",
            "hour_cos",
            "velocity_pin_risk",
            "geo_amount_velocity",
            "type_CASH_IN",
            "type_CASH_OUT",
            "type_DEBIT",
            "type_PAYMENT",
            "type_TRANSFER",
            "device_atm",
            "device_mobile_app",
            "device_pos_terminal",
            "device_web_browser"
        ]

    def transform_dict(self, payload: Dict[str, Any]) -> np.ndarray:
        """
        Transforms a single transaction telemetry payload dictionary into a vectorized array.
        Engineered for sub-millisecond execution (< 0.1ms).
        """
        amt = float(payload.get("amount", 100.0))
        bal = float(payload.get("oldbalanceOrg", 1000.0))
        new_bal = float(payload.get("newbalanceOrig", max(0.0, bal - amt)))
        dist = float(payload.get("dist_from_home_km", 10.0))
        vel = float(payload.get("velocity_1h", 1.0))
        pins = float(payload.get("failed_pin_attempts", 0.0))
        hour = float(payload.get("hour", 14.0))
        tx_type = str(payload.get("type", "PAYMENT")).upper()
        device = str(payload.get("device_type", "mobile_app")).lower()

        # Balance accounting invariants
        b_drain = (bal - new_bal) / (bal + 1.0)
        b_error = (bal - amt) - new_bal
        amt_bal_ratio = amt / (bal + 1.0)

        # Cyclical temporal encoding
        h_sin = np.sin(2 * np.pi * hour / 24.0)
        h_cos = np.cos(2 * np.pi * hour / 24.0)

        # Cross-feature risk multipliers
        vel_pin = vel * (pins + 1.0)
        geo_vel = dist * np.log1p(amt)

        row = [
            np.log1p(amt),
            np.log1p(bal),
            np.log1p(new_bal),
            dist,
            vel,
            pins,
            b_error,
            b_drain,
            amt_bal_ratio,
            h_sin,
            h_cos,
            vel_pin,
            geo_vel,
            1.0 if tx_type == "CASH_IN" else 0.0,
            1.0 if tx_type == "CASH_OUT" else 0.0,
            1.0 if tx_type == "DEBIT" else 0.0,
            1.0 if tx_type == "PAYMENT" else 0.0,
            1.0 if tx_type == "TRANSFER" else 0.0,
            1.0 if device == "atm" else 0.0,
            1.0 if device == "mobile_app" else 0.0,
            1.0 if device == "pos_terminal" else 0.0,
            1.0 if device == "web_browser" else 0.0,
        ]
        return np.array([row], dtype=np.float32)


# Backwards compatibility alias
FraudFeatureEngineer = BenchmarkFeaturePipeline

__all__ = [
    "BenchmarkFeaturePipeline",
    "TelemetryFeaturePipeline",
    "FraudFeatureEngineer"
]
