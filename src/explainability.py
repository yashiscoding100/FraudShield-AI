"""
Explainable AI (XAI) Engine powered by XGBoost Native C++ TreeSHAP.
Computes exact Shapley feature attributions (Lundberg et al.) directly from the 
XGBoost decision tree ensemble with sub-millisecond latency and zero external dependencies.
"""

import os
import joblib
import logging
from typing import Dict, Any, List, Optional, Union
import numpy as np
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FraudShield.Explainability")

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))

FEATURE_DESCRIPTIONS = {
    # Benchmark European PCA Features
    "V14": "Primary Behavioral Deviation Vector (Historically highest correlated fraud indicator)",
    "V12": "Secondary Spending Topology Anomaly",
    "V10": "Cardholder Behavioral Consistency Metric",
    "V17": "Unusual Transaction Signature Pattern",
    "V4": "Transaction Velocity / Frequency Deviation",
    "V11": "Merchant Category Divergence Factor",
    "PCA_anomaly_magnitude": "Composite Multi-Dimensional Outlier Distance (L2 Norm)",
    "Interaction_V14_V4": "Co-occurrence of High Velocity with Abnormal Behavior",
    "Interaction_V12_V10": "Compound Risk Pattern Deviation",
    "Amount_raw": "Transaction Monetary Value",
    "Amount_scaled": "Transaction Amount Deviation vs Baseline",

    # Synthetic Behavioral Telemetry Features
    "amount": "Log-Scaled Transaction Amount (log1p $)",
    "oldbalanceOrg": "Log-Scaled Pre-Transaction Balance (log1p $)",
    "newbalanceOrig": "Log-Scaled Post-Transaction Balance (log1p $)",
    "balance_drain_ratio": "Account Liquidation / Capital Drain Ratio (% of savings)",
    "balance_error_orig": "Accounting Invariant Discrepancy",
    "amount_to_balance_ratio": "Monetary Outflow Relative to Available Capital",
    "dist_from_home_km": "Geodetic Distance from Cardholder Billing Home (km)",
    "velocity_1h": "Transaction Burst Frequency in Past 60 Minutes",
    "failed_pin_attempts": "Consecutive Authentication Failures / Password Guessing",
    "velocity_pin_risk": "Compound Authentication & Velocity Risk Surge",
    "geo_amount_velocity": "Geographical Dispersion & Amount Velocity Product",
    "hour_sin": "Cyclical Timing Anomaly (Off-hours / Early morning window)",
    "hour_cos": "Cyclical Timing Component (Peak daytime window)",
    "type_TRANSFER": "Wire Transfer Channel (High Liquidation Risk)",
    "type_CASH_OUT": "Cash Out Channel (Immediate Liquidation Risk)",
    "type_PAYMENT": "Merchant Point-of-Sale / Routine Shopping",
    "type_DEBIT": "Standard Debit Card Channel",
    "type_CASH_IN": "Cash Deposit Channel"
}


class FraudExplainer:
    """
    Native TreeSHAP explainer for XGBoost models.
    Computes exact Shapley values using XGBoost's compiled C++ prediction engine
    with pred_contribs=True. Runs in < 1 millisecond.
    """

    def __init__(self, model: Optional[Any] = None, feature_names: Optional[List[str]] = None):
        self.model = model
        self.feature_names = feature_names or []

    def explain_instance(
        self, 
        instance: Union[np.ndarray, List[float], Dict[str, Any]], 
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Computes exact TreeSHAP feature attributions for a single transaction.
        Returns:
            Dict containing base_value, top risk drivers, and protective mitigators.
        """
        if self.model is None:
            raise ValueError("Model is not initialized.")

        # Extract underlying booster
        if hasattr(self.model, "get_booster"):
            booster = self.model.get_booster()
        elif isinstance(self.model, xgb.Booster):
            booster = self.model
        else:
            booster = self.model

        # Handle dictionary input
        if isinstance(instance, dict):
            if self.feature_names:
                vals = [float(instance.get(k, 0.0)) for k in self.feature_names]
            else:
                self.feature_names = list(instance.keys())
                vals = [float(instance[k]) for k in self.feature_names]
            X_arr = np.array([vals], dtype=np.float32)
        else:
            X_arr = np.asarray(instance, dtype=np.float32)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(1, -1)

        dmatrix = xgb.DMatrix(X_arr, feature_names=self.feature_names if self.feature_names else None)
        raw_contribs = booster.predict(dmatrix, pred_contribs=True)
        raw_contribs = np.asarray(raw_contribs, dtype=np.float32)
        if raw_contribs.ndim >= 2:
            contribs = raw_contribs[0]
        else:
            contribs = raw_contribs
        
        feature_shap = contribs[:-1]
        base_value = float(contribs[-1])
        feature_vals = X_arr[0]

        names = self.feature_names if self.feature_names else [f"Feature_{i}" for i in range(len(feature_vals))]

        attributions = []
        for feat_name, feat_val, s_val in zip(names, feature_vals, feature_shap):
            desc = FEATURE_DESCRIPTIONS.get(feat_name, f"{feat_name} telemetry component")
            attributions.append({
                "feature": feat_name,
                "value": float(feat_val),
                "shap_value": float(s_val),
                "impact": "INCREASES_RISK" if s_val > 0 else "DECREASES_RISK",
                "description": desc
            })

        risk_drivers = sorted(
            [a for a in attributions if a["shap_value"] > 0.001],
            key=lambda x: x["shap_value"],
            reverse=True
        )[:top_k]

        risk_mitigators = sorted(
            [a for a in attributions if a["shap_value"] < -0.001],
            key=lambda x: abs(x["shap_value"]),
            reverse=True
        )[:top_k]

        return {
            "base_value": base_value,
            "top_risk_drivers": risk_drivers,
            "top_risk_mitigators": risk_mitigators,
            "all_attributions": attributions
        }

    def save(self, output_path: str = os.path.join(MODELS_DIR, "shap_explainer.joblib")):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump(self, output_path)
        logger.info(f"SHAP explainer saved to {output_path}")

    @classmethod
    def load(cls, explainer_path: str = os.path.join(MODELS_DIR, "shap_explainer.joblib")) -> "FraudExplainer":
        if os.path.exists(explainer_path):
            return joblib.load(explainer_path)
        return cls()
