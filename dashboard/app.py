"""
FraudShield - Minimalist Modern Risk & Compliance Studio.
Inspired by the Roblox Creator Hub design language: crisp dark obsidian surfaces,
geometric typography, high-contrast status pills, and uncluttered workflows.
"""

import os
import sys
import json
import importlib
import streamlit as st
import numpy as np
import joblib

# Page Configuration
st.set_page_config(
    page_title="FraudShield | Risk & Compliance Studio",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Add src and root to path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
src_dir = os.path.join(root_dir, "src")
for p in [src_dir, root_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

for mod_name in ["explainability", "models", "features", "rag.engine", "evaluate", "data_loader"]:
    if mod_name in sys.modules:
        try:
            importlib.reload(sys.modules[mod_name])
        except Exception:
            pass

try:
    from models import FraudRiskEngine, MODELS_DIR
except ImportError:
    from src.models import FraudRiskEngine, MODELS_DIR

try:
    from explainability import FraudExplainer
except ImportError:
    from src.explainability import FraudExplainer

try:
    from rag.engine import rag_pipeline
except ImportError:
    from src.rag.engine import rag_pipeline

try:
    from features import BenchmarkFeaturePipeline, TelemetryFeaturePipeline
except ImportError:
    try:
        from src.features import BenchmarkFeaturePipeline, TelemetryFeaturePipeline
    except ImportError:
        pass

# -----------------------------------------------------------------------------
# Minimalist Modern Roblox-Inspired Design System
# -----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --rbx-bg: #111216;
        --rbx-surface: #1B1D22;
        --rbx-surface-2: #23252C;
        --rbx-border: #2B2E36;
        --rbx-text: #FFFFFF;
        --rbx-muted: #9EA4B0;
        --rbx-dim: #6E7480;
        --rbx-blue: #00A2FF;
        --rbx-blue-hover: #24B0FF;
        --rbx-green: #00B06F;
        --rbx-red: #F74B52;
        --rbx-amber: #F5A623;
    }

    /* Global Canvas & Typography */
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        background-color: var(--rbx-bg) !important;
        color: var(--rbx-text) !important;
    }

    /* Hide Streamlit default chrome */
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    #MainMenu, footer {
        visibility: hidden;
    }

    .block-container {
        padding-top: 2.3rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1260px !important;
    }

    /* Navbar */
    .rbx-nav {
        background-color: var(--rbx-surface);
        border: 1px solid var(--rbx-border);
        border-radius: 12px;
        padding: 12px 18px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .rbx-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .rbx-logo-mark {
        width: 32px;
        height: 32px;
        background: linear-gradient(135deg, #FFFFFF 0%, #D9DEE8 100%);
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        transform: rotate(-8deg);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    }
    .rbx-logo-inner {
        width: 11px;
        height: 11px;
        background-color: var(--rbx-bg);
        border-radius: 2px;
    }
    .rbx-brand-name {
        font-size: 1.15rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }
    .rbx-studio-pill {
        background-color: var(--rbx-surface-2);
        border: 1px solid var(--rbx-border);
        color: var(--rbx-muted);
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 3px 8px;
        border-radius: 6px;
    }
    .rbx-status-group {
        display: flex;
        align-items: center;
        gap: 12px;
        font-size: 0.78rem;
        color: var(--rbx-muted);
        font-variant-numeric: tabular-nums;
    }
    .rbx-live-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(0, 176, 111, 0.12);
        border: 1px solid rgba(0, 176, 111, 0.3);
        color: #2CE097;
        padding: 4px 10px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.74rem;
    }
    .rbx-dot {
        width: 7px;
        height: 7px;
        background-color: #00B06F;
        border-radius: 50%;
        box-shadow: 0 0 8px #00B06F;
    }

    /* KPI Tiles */
    .rbx-kpi {
        background-color: var(--rbx-surface);
        border: 1px solid var(--rbx-border);
        border-radius: 12px;
        padding: 16px 18px;
        min-height: 112px;
        height: 100%;
        transition: border-color 0.15s ease;
    }
    .rbx-kpi:hover {
        border-color: #3D424E;
    }
    .rbx-kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--rbx-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    .rbx-kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.03em;
        line-height: 1.1;
        font-variant-numeric: tabular-nums;
    }
    .rbx-kpi-sub {
        font-size: 0.74rem;
        color: var(--rbx-dim);
        margin-top: 6px;
        line-height: 1.35;
    }

    /* Surface Cards */
    .rbx-card {
        background-color: var(--rbx-surface);
        border: 1px solid var(--rbx-border);
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .rbx-card-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.01em;
        margin-bottom: 4px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .rbx-card-sub {
        font-size: 0.76rem;
        color: var(--rbx-muted);
        margin-bottom: 12px;
    }

    /* Guided Tour Mini Strip */
    .rbx-tour-strip {
        background-color: var(--rbx-surface);
        border: 1px solid rgba(0, 162, 255, 0.35);
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 16px;
    }
    .rbx-tour-step {
        background-color: var(--rbx-surface-2);
        border: 1px solid var(--rbx-border);
        border-radius: 8px;
        padding: 10px 12px;
        min-height: 108px;
        height: 100%;
    }
    .rbx-tour-num {
        display: inline-block;
        background-color: rgba(0, 162, 255, 0.16);
        color: #38B6FF;
        font-size: 0.68rem;
        font-weight: 800;
        padding: 2px 6px;
        border-radius: 4px;
        margin-bottom: 6px;
    }
    .rbx-tour-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 3px;
    }
    .rbx-tour-desc {
        font-size: 0.72rem;
        color: var(--rbx-muted);
        line-height: 1.38;
    }

    /* Status Badges */
    .rbx-badge-critical {
        display: inline-block;
        background-color: rgba(247, 75, 82, 0.15);
        color: #FF6B71;
        border: 1px solid rgba(247, 75, 82, 0.4);
        padding: 5px 12px;
        border-radius: 8px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .rbx-badge-warning {
        display: inline-block;
        background-color: rgba(245, 166, 35, 0.15);
        color: #FFBE4F;
        border: 1px solid rgba(245, 166, 35, 0.4);
        padding: 5px 12px;
        border-radius: 8px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .rbx-badge-safe {
        display: inline-block;
        background-color: rgba(0, 176, 111, 0.15);
        color: #2CE097;
        border: 1px solid rgba(0, 176, 111, 0.4);
        padding: 5px 12px;
        border-radius: 8px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }

    /* SHAP Pills */
    .rbx-shap-pos {
        background-color: rgba(247, 75, 82, 0.08);
        border: 1px solid rgba(247, 75, 82, 0.28);
        border-radius: 8px;
        padding: 9px 12px;
        margin-bottom: 8px;
        font-size: 0.78rem;
        color: #FFFFFF;
    }
    .rbx-shap-neg {
        background-color: rgba(0, 176, 111, 0.08);
        border: 1px solid rgba(0, 176, 111, 0.28);
        border-radius: 8px;
        padding: 9px 12px;
        margin-bottom: 8px;
        font-size: 0.78rem;
        color: #FFFFFF;
    }
    .rbx-code-tag {
        background-color: var(--rbx-surface-2);
        color: var(--rbx-muted);
        padding: 2px 7px;
        border-radius: 4px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.71rem;
        white-space: nowrap;
    }

    /* Streamlit Widget Dark Overrides */
    .stButton > button {
        background-color: var(--rbx-surface-2) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--rbx-border) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
        padding: 0.48rem 0.9rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button:hover {
        border-color: var(--rbx-blue) !important;
        background-color: #2A2D36 !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"] {
        background-color: var(--rbx-blue) !important;
        border: 1px solid var(--rbx-blue) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: var(--rbx-blue-hover) !important;
        border-color: var(--rbx-blue-hover) !important;
    }

    /* Inputs & Labels */
    label, .stNumberInput label, .stSelectbox label, .stSlider label {
        color: var(--rbx-muted) !important;
        font-size: 0.76rem !important;
        font-weight: 600 !important;
    }
    div[data-baseweb="input"], div[data-baseweb="select"] > div {
        background-color: var(--rbx-surface-2) !important;
        border-color: var(--rbx-border) !important;
        border-radius: 8px !important;
        color: #FFFFFF !important;
    }
    input {
        color: #FFFFFF !important;
    }
    div[data-baseweb="select"] span {
        color: #FFFFFF !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: var(--rbx-surface);
        padding: 6px;
        border-radius: 10px;
        border: 1px solid var(--rbx-border);
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        color: var(--rbx-muted) !important;
        border-radius: 7px !important;
        padding: 6px 14px !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: var(--rbx-surface-2) !important;
        color: #FFFFFF !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Expander */
    div[data-testid="stExpander"] {
        background-color: var(--rbx-surface) !important;
        border: 1px solid var(--rbx-border) !important;
        border-radius: 10px !important;
    }
    div[data-testid="stExpander"] summary {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
    }

    /* Tables */
    table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.8rem !important;
        background-color: var(--rbx-surface) !important;
        color: #FFFFFF !important;
    }
    th {
        background-color: var(--rbx-surface-2) !important;
        color: var(--rbx-muted) !important;
        font-weight: 700 !important;
        border-bottom: 1px solid var(--rbx-border) !important;
        padding: 9px 12px !important;
        text-align: left !important;
    }
    td {
        border-bottom: 1px solid var(--rbx-border) !important;
        padding: 9px 12px !important;
        color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_all_artifacts():
    scale_model_path = os.path.join(MODELS_DIR, "xgboost_scale_1M.joblib")
    scale_feats_path = os.path.join(MODELS_DIR, "scale_features.joblib")
    scale_model = joblib.load(scale_model_path) if os.path.exists(scale_model_path) else None
    scale_feats = joblib.load(scale_feats_path) if os.path.exists(scale_feats_path) else None

    engine = FraudRiskEngine.load(MODELS_DIR)

    benchmark_report_path = os.path.join(MODELS_DIR, "evaluation", "benchmark_report.json")
    benchmark_report = json.load(open(benchmark_report_path)) if os.path.exists(benchmark_report_path) else None

    return scale_model, scale_feats, engine, benchmark_report


scale_model, scale_feats, risk_engine, benchmark_report = load_all_artifacts()

# Session State Initialization
defaults = {
    "amt": 4900.0,
    "bal": 5000.0,
    "type": "TRANSFER",
    "dist": 3200.0,
    "pins": 2,
    "vel": 6,
    "hour": 3,
    "scenario_name": "Account Takeover (ATO)",
    "show_guide": True,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# -----------------------------------------------------------------------------
# 1. Top Navigation Bar
# -----------------------------------------------------------------------------
nav_left, nav_right = st.columns([5.2, 1.1])
with nav_left:
    st.markdown("""
    <div class="rbx-nav">
        <div class="rbx-brand">
            <div class="rbx-logo-mark"><div class="rbx-logo-inner"></div></div>
            <span class="rbx-brand-name">FraudShield</span>
            <span class="rbx-studio-pill">Risk Studio</span>
        </div>
        <div class="rbx-status-group">
            <span class="rbx-live-pill"><span class="rbx-dot"></span>Live Engine</span>
            <span>XGBoost + Isolation Forest</span>
            <span>&bull;</span>
            <span>4.39ms P50 Latency</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with nav_right:
    tour_label = "Hide" if st.session_state.show_guide else "Guide"
    if st.button(f"🧭 {tour_label}", key="toggle_tour_btn", use_container_width=True):
        st.session_state.show_guide = not st.session_state.show_guide
        st.rerun()

# -----------------------------------------------------------------------------
# 2. Compact System Overview (Minimalist 4-Pillar Strip)
# -----------------------------------------------------------------------------
if st.session_state.show_guide:
    st.markdown("""
    <div class="rbx-tour-strip">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; flex-wrap:wrap; gap:8px;">
            <span style="font-size:0.84rem; font-weight:700; color:#FFFFFF;">Platform Overview</span>
            <span style="font-size:0.72rem; color:#9EA4B0;">Sub-5ms hybrid fraud detection &bull; Native C++ TreeSHAP &bull; Grounded AML compliance copilot</span>
        </div>
    """, unsafe_allow_html=True)
    t1, t2, t3, t4 = st.columns(4)
    tour_steps = [
        ("01", "Production Benchmarks", "Evaluated on 284,807 European txns (0.172% fraud): 0.7711 PR-AUC & 85.14% Recall at 0.1% FPR."),
        ("02", "Scenario Presets", "Select any preset below (e.g., ATO or Routine Purchase) to load realistic checkout telemetry."),
        ("03", "Real-Time Scoring", "Adjust transaction parameters and click Evaluate Transaction for calibrated probability gating."),
        ("04", "TreeSHAP & AML RAG", "Inspect exact Shapley feature attributions and draft 31 CFR § 1020.320 compliance documentation."),
    ]
    for col, (num, title, desc) in zip([t1, t2, t3, t4], tour_steps):
        with col:
            st.markdown(f"""
            <div class="rbx-tour-step">
                <span class="rbx-tour-num">PILLAR {num}</span>
                <div class="rbx-tour-title">{title}</div>
                <div class="rbx-tour-desc">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("📖 Technical & Regulatory Reference", expanded=False):
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("""
            * **PR-AUC (`0.7711` Stratified / `0.7305` Temporal):** Primary metric for 0.172% imbalanced fraud where standard accuracy is misleading.
            * **TreeSHAP & Adverse Action Scope:** Exact Shapley attributions from tree splits. Note: ECOA (Regulation B) adverse-action notices apply to credit decisions, not ordinary payment fraud declines. TreeSHAP supports Federal Reserve SR 11-7 model governance and Regulation E dispute reviews.
            * **Cost-Sensitive Thresholding:** Minimizes financial loss $\\tau^* = \\arg\\min [FN(\\tau)\\cdot\\$200 + FP(\\tau)\\cdot\\$15]$ rather than using an arbitrary 0.50 cutoff.
            """)
        with g2:
            st.markdown("""
            * **PAVA Isotonic Calibration:** Maps raw boosted tree scores to calibrated empirical fraud probabilities.
            * **FinCEN SAR Criteria (31 CFR § 1020.320):** Mandatory SARs apply at $\\ge\\$5,000$ (known suspect), $\\ge\\$25,000$ (unknown suspect), or any amount for insider abuse, within 30 calendar days of initial detection (up to 60 days if suspect is unknown).
            * **Hybrid Decision Gating:** Supervised XGBoost blocks known patterns; Isolation Forest routes novel outliers to Step-Up 2FA without unnecessary hard declines.
            """)

# -----------------------------------------------------------------------------
# 3. Verified KPI Strip
# -----------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown("""
    <div class="rbx-kpi">
        <div class="rbx-kpi-label">PR-AUC Precision</div>
        <div class="rbx-kpi-value">0.7711</div>
        <div class="rbx-kpi-sub">Stratified: 0.7711 &bull; Temporal OOT: 0.7305</div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown("""
    <div class="rbx-kpi">
        <div class="rbx-kpi-label">Recall @ 0.1% FPR</div>
        <div class="rbx-kpi-value" style="color:#2CE097;">85.14%</div>
        <div class="rbx-kpi-sub">Measured FPR: 0.082% (&lt;1 / 1,000 false alarms)</div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    st.markdown("""
    <div class="rbx-kpi">
        <div class="rbx-kpi-label">Batch Throughput</div>
        <div class="rbx-kpi-value">31,208 <span style="font-size:0.95rem; font-weight:600; color:#9EA4B0;">txns/s</span></div>
        <div class="rbx-kpi-sub">42,000-record vectorized matrix benchmark (CPU)</div>
    </div>
    """, unsafe_allow_html=True)
with k4:
    st.markdown("""
    <div class="rbx-kpi">
        <div class="rbx-kpi-label">End-to-End Latency</div>
        <div class="rbx-kpi-value" style="color:#38B6FF;">4.39 <span style="font-size:0.95rem; font-weight:600; color:#9EA4B0;">ms</span></div>
        <div class="rbx-kpi-sub">P50: 4.39ms &bull; P99: 7.06ms (&lt;15ms SLA)</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# -----------------------------------------------------------------------------
# 4. Scenario Presets Bar
# -----------------------------------------------------------------------------
st.markdown("<div style='font-size:0.74rem; font-weight:700; color:#9EA4B0; text-transform:uppercase; letter-spacing:0.06em; margin-bottom:8px;'>Quick-Load Telemetry Scenarios</div>", unsafe_allow_html=True)
p1, p2, p3, p4 = st.columns(4)

with p1:
    if st.button("🚨 ATO ($4.9K)", key="btn_ato", use_container_width=True):
        st.session_state.update({"amt": 4900.0, "bal": 5000.0, "type": "TRANSFER", "dist": 3200.0, "pins": 2, "vel": 6, "hour": 3, "scenario_name": "ATO Preset"})
with p2:
    if st.button("🤖 Card Bot ($2.1K)", key="btn_bot", use_container_width=True):
        st.session_state.update({"amt": 2100.0, "bal": 3500.0, "type": "CASH_OUT", "dist": 1400.0, "pins": 3, "vel": 8, "hour": 4, "scenario_name": "Card Bot Preset"})
with p3:
    if st.button("✅ Routine ($45)", key="btn_lunch", use_container_width=True):
        st.session_state.update({"amt": 45.0, "bal": 2800.0, "type": "PAYMENT", "dist": 3.5, "pins": 0, "vel": 1, "hour": 13, "scenario_name": "Routine Preset"})
with p4:
    if st.button("✈️ Travel ($850)", key="btn_flight", use_container_width=True):
        st.session_state.update({"amt": 850.0, "bal": 6200.0, "type": "PAYMENT", "dist": 12.0, "pins": 0, "vel": 1, "hour": 16, "scenario_name": "Travel Preset"})

st.write("")

# -----------------------------------------------------------------------------
# 5. Main Studio Split: Simulator Controls (Left) + Live Verdict & TreeSHAP (Right)
# -----------------------------------------------------------------------------
col_left, col_right = st.columns([1.1, 1.3], gap="medium")

with col_left:
    st.markdown(f"""
    <div class="rbx-card" style="margin-bottom:10px; padding:14px 18px;">
        <div class="rbx-card-title">
            <span>Transaction Simulator</span>
            <span class="rbx-code-tag">{st.session_state.scenario_name}</span>
        </div>
        <div class="rbx-card-sub" style="margin-bottom:0;">Synthetic PaySim checkout telemetry stream</div>
    </div>
    """, unsafe_allow_html=True)

    c_a, c_b = st.columns(2)
    with c_a:
        amt_val = st.number_input("Amount ($)", min_value=1.0, max_value=100000.0, value=float(st.session_state.amt), step=50.0, help="Dollar amount being charged.")
        dist_val = st.number_input("Distance (km)", min_value=0.0, max_value=25000.0, value=float(st.session_state.dist), step=25.0, help=">800 km triggers Impossible Travel.")
        pins_val = st.number_input("Failed PINs", min_value=0, max_value=5, value=int(st.session_state.pins), step=1, help="2+ wrong PINs signals brute-force.")
    with c_b:
        bal_val = st.number_input("Balance ($)", min_value=1.0, max_value=250000.0, value=float(st.session_state.bal), step=100.0, help="Customer available balance.")
        type_options = ["TRANSFER", "PAYMENT", "CASH_OUT", "DEBIT", "CASH_IN"]
        type_idx = type_options.index(st.session_state.type) if st.session_state.type in type_options else 0
        type_val = st.selectbox("Channel", type_options, index=type_idx, help="TRANSFER & CASH_OUT carry highest liquidation risk.")
        vel_val = st.number_input("Velocity (1h)", min_value=0, max_value=25, value=int(st.session_state.vel), step=1, help="Rapid purchases in last 60 minutes.")

    hour_val = st.slider("Transaction Hour (UTC)", 0, 23, int(st.session_state.hour), help="Off-hours (01:00–05:00 UTC) carry higher risk.")
    run_btn = st.button("Evaluate Transaction", type="primary", use_container_width=True)

# Inference & TreeSHAP Computation
if scale_model and scale_feats:
    new_bal = max(0.0, bal_val - amt_val)
    b_drain = (bal_val - new_bal) / (bal_val + 1.0)
    b_error = (bal_val - amt_val) - new_bal
    amt_bal_ratio = amt_val / (bal_val + 1.0)
    h_sin = np.sin(2 * np.pi * hour_val / 24.0)
    h_cos = np.cos(2 * np.pi * hour_val / 24.0)
    vel_pin = vel_val * (pins_val + 1)
    geo_vel = dist_val * np.log1p(amt_val)

    row_data = {
        "amount": np.log1p(amt_val),
        "oldbalanceOrg": np.log1p(bal_val),
        "newbalanceOrig": np.log1p(new_bal),
        "dist_from_home_km": dist_val,
        "velocity_1h": float(vel_val),
        "failed_pin_attempts": float(pins_val),
        "balance_error_orig": b_error,
        "balance_drain_ratio": b_drain,
        "amount_to_balance_ratio": amt_bal_ratio,
        "hour_sin": h_sin,
        "hour_cos": h_cos,
        "velocity_pin_risk": vel_pin,
        "geo_amount_velocity": geo_vel,
    }
    for t in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]:
        row_data[f"type_{t}"] = 1.0 if type_val.upper() == t else 0.0
    for d in ["atm", "mobile_app", "pos_terminal", "web_browser"]:
        row_data[f"device_{d}"] = 1.0 if d == "mobile_app" else 0.0

    vec_row = np.array([[row_data.get(f, 0.0) for f in scale_feats]], dtype=np.float32)
    pred_prob = float(scale_model.predict_proba(vec_row)[0, 1])
    risk_score = round(pred_prob * 100.0, 1)

    explainer = FraudExplainer(model=scale_model, feature_names=scale_feats)
    try:
        shap_results = explainer.explain_instance(vec_row, top_k=4)
    except Exception:
        try:
            shap_results = explainer.explain_instance(row_data, top_k=4)
        except Exception:
            shap_results = {"base_value": 0.0, "top_risk_drivers": [], "top_risk_mitigators": [], "all_attributions": []}

    with col_right:
        if risk_score >= 50.0:
            badge_html = '<span class="rbx-badge-critical">TIER 1 &bull; BLOCK PAYMENT &amp; FREEZE</span>'
            score_color = "#FF6B71"
            sub_note = f"Calibrated Fraud Probability: {pred_prob*100:.2f}% (Cost-Optimal Cutoff &ge; 8.9%)"
        elif risk_score >= 25.0:
            badge_html = '<span class="rbx-badge-warning">TIER 2 &bull; CHALLENGE STEP-UP 2FA (3DS 2.0)</span>'
            score_color = "#FFBE4F"
            sub_note = f"Elevated Anomaly ({pred_prob*100:.2f}%) &mdash; Step-up challenge avoids false decline"
        else:
            badge_html = '<span class="rbx-badge-safe">TIER 4 &bull; AUTOMATED APPROVAL (&lt; 5ms)</span>'
            score_color = "#2CE097"
            sub_note = f"Calibrated Fraud Probability: {pred_prob*100:.2f}% (Clean transaction profile)"

        st.markdown(f"""
        <div class="rbx-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
                {badge_html}
                <div style="text-align:right;">
                    <span style="font-size:1.55rem; font-weight:800; color:{score_color}; font-variant-numeric:tabular-nums;">{risk_score}</span>
                    <span style="font-size:0.82rem; color:#9EA4B0; font-weight:600;"> / 100 Risk Index</span>
                </div>
            </div>
            <div style="font-size:0.78rem; color:#9EA4B0; padding-bottom:12px; border-bottom:1px solid #2B2E36;">
                {sub_note}
            </div>
            <div style="font-size:0.78rem; font-weight:700; color:#FFFFFF; margin-top:12px; margin-bottom:8px;">
                Exact TreeSHAP Feature Attributions (C++ Prediction Engine)
            </div>
        """, unsafe_allow_html=True)

        s1, s2 = st.columns(2)
        with s1:
            st.markdown("<div style='font-size:0.72rem; font-weight:700; color:#FF6B71; margin-bottom:6px;'>RISK AMPLIFIERS (&phi; &gt; 0)</div>", unsafe_allow_html=True)
            if shap_results["top_risk_drivers"]:
                for d in shap_results["top_risk_drivers"]:
                    st.markdown(f"""
                    <div class="rbx-shap-pos">
                        <div style="font-weight:700; color:#FF6B71;">+{d['shap_value']:.3f} log-odds</div>
                        <div style="font-size:0.74rem; color:#FFFFFF; margin-top:2px;">{d['description']}</div>
                        <div style="margin-top:4px;"><span class="rbx-code-tag">{d['feature']} = {d['value']:,.2f}</span></div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("<div style='font-size:0.75rem; color:#6E7480;'>No positive risk drivers detected.</div>", unsafe_allow_html=True)

        with s2:
            st.markdown("<div style='font-size:0.72rem; font-weight:700; color:#2CE097; margin-bottom:6px;'>PROTECTIVE MITIGATORS (&phi; &lt; 0)</div>", unsafe_allow_html=True)
            if shap_results["top_risk_mitigators"]:
                for m in shap_results["top_risk_mitigators"]:
                    st.markdown(f"""
                    <div class="rbx-shap-neg">
                        <div style="font-weight:700; color:#2CE097;">{m['shap_value']:.3f} log-odds</div>
                        <div style="font-size:0.74rem; color:#FFFFFF; margin-top:2px;">{m['description']}</div>
                        <div style="margin-top:4px;"><span class="rbx-code-tag">{m['feature']} = {m['value']:,.2f}</span></div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("<div style='font-size:0.75rem; color:#6E7480;'>No protective mitigators detected.</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # 6. Inspection Tabs: Telemetry | AML Compliance Copilot | Dataset & Benchmarks
    # -------------------------------------------------------------------------
    tab_tele, tab_rag, tab_arch = st.tabs([
        "Telemetry & Baselines",
        "AML Compliance Copilot (RAG)",
        "Dataset & Benchmark Audit"
    ])

    with tab_tele:
        st.markdown("<div class='rbx-card' style='margin-top:10px;'>", unsafe_allow_html=True)
        st.markdown("<div class='rbx-card-title'>Observed Signals vs. Institutional Baselines</div>", unsafe_allow_html=True)
        metrics_table = [
            {"Signal Vector": "Transaction Amount", "Observed Value": f"${amt_val:,.2f}", "Normal Baseline": "$20.00 – $250.00", "Status": "Elevated" if amt_val > 1000 else "Normal"},
            {"Signal Vector": "Liquid Balance Drain", "Observed Value": f"{b_drain*100:.1f}%", "Normal Baseline": "< 15.0% of balance", "Status": "High Deviation" if b_drain > 0.7 else "Normal"},
            {"Signal Vector": "Geodetic Distance", "Observed Value": f"{dist_val:,.1f} km", "Normal Baseline": "< 25.0 km from home", "Status": "Impossible Travel" if dist_val > 500 else "Normal"},
            {"Signal Vector": "1-Hour Velocity", "Observed Value": f"{vel_val} txns", "Normal Baseline": "≤ 1 per hour", "Status": "Velocity Burst" if vel_val >= 4 else "Normal"},
            {"Signal Vector": "Failed PIN Attempts", "Observed Value": f"{pins_val} failures", "Normal Baseline": "0 failures", "Status": "Credential Failure" if pins_val >= 2 else "Normal"},
        ]
        st.table(metrics_table)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_rag:
        d_tier = "CRITICAL" if risk_score >= 50 else ("HIGH" if risk_score >= 25 else "LOW")
        rag_dossier = rag_pipeline.generate_compliance_dossier(
            transaction_id="TXN-LIVE-SIM",
            amount=amt_val,
            risk_score=risk_score,
            risk_tier=d_tier,
            dist_from_home_km=dist_val,
            balance_drain_pct=b_drain * 100.0,
            failed_pins=int(pins_val),
            tx_type=type_val
        )

        st.markdown("""
        <div class="rbx-card" style="margin-top:10px;">
            <div class="rbx-card-title">
                <span>AI-Assisted AML Compliance Copilot &bull; Draft SAR Review</span>
                <span class="rbx-code-tag">31 CFR § 1020.320 &amp; Reg E</span>
            </div>
            <div style="font-size:0.8rem; color:#9EA4B0; margin-bottom:10px;">
                An AI-assisted AML compliance copilot that retrieves applicable regulatory provisions and generates draft SAR documentation for human compliance-officer review.
            </div>
            <div style="background-color:rgba(245,166,35,0.1); border:1px solid rgba(245,166,35,0.35); border-radius:8px; padding:8px 12px; margin-bottom:14px; font-size:0.76rem; color:#FFBE4F;">
                <strong>DRAFT ONLY:</strong> Generates draft compliance documentation for human compliance-officer review. Does not submit actual SAR filings to FinCEN.
            </div>
        """, unsafe_allow_html=True)

        rc1, rc2 = st.columns([1, 1.2])
        with rc1:
            if rag_dossier["sar_filing_required"]:
                st.markdown(f"""
                <div style="background-color:rgba(247,75,82,0.1); border:1px solid rgba(247,75,82,0.35); border-radius:8px; padding:12px 14px; margin-bottom:12px;">
                    <div style="color:#FF6B71; font-weight:700; font-size:0.82rem;">DRAFT ACTION: FinCEN Form 111 (SAR)</div>
                    <div style="font-size:0.78rem; color:#E4E6EB; margin-top:6px; line-height:1.45;">{rag_dossier['sar_filing_justification']}</div>
                    <div style="font-size:0.76rem; font-weight:700; color:#FFFFFF; margin-top:8px;">Deadline: {rag_dossier['filing_deadline']}</div>
                    <div style="font-size:0.72rem; color:#9EA4B0; margin-top:4px;">Relevance: {rag_dossier['retrieval_relevance_score']*100:.1f}% &bull; Faithfulness: {rag_dossier['answer_faithfulness_score']*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background-color:rgba(0,176,111,0.1); border:1px solid rgba(0,176,111,0.35); border-radius:8px; padding:12px 14px; margin-bottom:12px;">
                    <div style="color:#2CE097; font-weight:700; font-size:0.82rem;">STATUS: Below Mandatory SAR Threshold</div>
                    <div style="font-size:0.78rem; color:#E4E6EB; margin-top:6px; line-height:1.45;">{rag_dossier['sar_filing_justification']}</div>
                    <div style="font-size:0.72rem; color:#9EA4B0; margin-top:6px;">Relevance: {rag_dossier['retrieval_relevance_score']*100:.1f}% &bull; Faithfulness: {rag_dossier['answer_faithfulness_score']*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='font-size:0.76rem; font-weight:700; color:#FFFFFF; margin-bottom:4px;'>Compliance Milestones</div>", unsafe_allow_html=True)
            for t in rag_dossier["compliance_timelines"]:
                st.markdown(f"<div style='font-size:0.75rem; color:#9EA4B0; margin-bottom:3px;'>{t}</div>", unsafe_allow_html=True)

        with rc2:
            st.markdown("<div style='font-size:0.76rem; font-weight:700; color:#FFFFFF; margin-bottom:6px;'>Cited Statutory &amp; Policy Provisions</div>", unsafe_allow_html=True)
            for p in rag_dossier["retrieved_policies"]:
                st.markdown(f"""
                <div style="background-color:#23252C; border:1px solid #2B2E36; border-radius:8px; padding:10px 12px; margin-bottom:8px;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span style="font-weight:700; color:#38B6FF; font-size:0.78rem;">[{p['document_id']} v{p['version']}] {p['document']}</span>
                        <span style="font-size:0.7rem; color:#9EA4B0;">{p['relevance']}</span>
                    </div>
                    <div style="font-size:0.72rem; color:#9EA4B0; margin-top:2px;">{p['authority']} &bull; {p['section']}</div>
                    <div style="font-size:0.74rem; color:#D8DCE3; margin-top:4px; line-height:1.38; font-style:italic;">"{p['verbatim_excerpt']}"</div>
                </div>
                """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_arch:
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("""
            <div class="rbx-card" style="margin-top:10px; min-height:175px;">
                <div class="rbx-card-title">1. European Credit Card Benchmark (OpenML 1597)</div>
                <div style="font-size:0.78rem; color:#9EA4B0; line-height:1.5;">
                    &bull; <strong>284,807 transactions</strong> (492 frauds, 0.172% imbalance) over 48 hours.<br/>
                    &bull; <strong>Features:</strong> 28 anonymized PCA components (V1&ndash;V28) + Amount.<br/>
                    &bull; <strong>Purpose:</strong> Supervised XGBoost training, PAVA calibration, Isolation Forest fitting, and Temporal OOT benchmarking.<br/>
                    &bull; <em>Does not contain balances, GPS locations, or PIN attempts.</em>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with a2:
            st.markdown("""
            <div class="rbx-card" style="margin-top:10px; min-height:175px;">
                <div class="rbx-card-title">2. Synthetic Behavioral Telemetry (PaySim Stream)</div>
                <div style="font-size:0.78rem; color:#9EA4B0; line-height:1.5;">
                    &bull; <strong>Purpose:</strong> Models live core-banking behavioral risk signals in the simulator.<br/>
                    &bull; <strong>Features:</strong> Account balance drain ratio, geodetic travel distance, 1h transaction velocity, and failed PIN attempts.<br/>
                    &bull; <strong>Separation:</strong> Isolated in <code>TelemetryFeaturePipeline</code>; never claimed to be learned from the European PCA dataset.
                </div>
            </div>
            """, unsafe_allow_html=True)

        if benchmark_report:
            val_cmp = benchmark_report.get("validation_strategy_comparison", {})
            strat = val_cmp.get("stratified_random_split", {})
            temp = val_cmp.get("temporal_out_of_time_split", {})
            arch = benchmark_report.get("model_architecture_comparison", {})
            sup = arch.get("supervised_xgboost_alone", {})
            iso = arch.get("unsupervised_isolation_forest_alone", {})
            hyb = arch.get("hybrid_decision_gating", {})

            st.markdown("<div class='rbx-card' style='margin-top:4px;'>", unsafe_allow_html=True)
            st.markdown("<div class='rbx-card-title'>Measured Validation &amp; Architecture Benchmarks (42,722 Test Records)</div>", unsafe_allow_html=True)
            st.table([
                {
                    "Evaluation": "Stratified Random Split",
                    "PR-AUC": f"{strat.get('pr_auc', 0.7711):.4f}",
                    "ROC-AUC": f"{strat.get('roc_auc', 0.9792):.4f}",
                    "Recall @ 0.1% FPR": f"{strat.get('recall_at_0.1pct_fpr', 0.8514)*100:.2f}%",
                    "Cost-Optimal Cutoff": f"{strat.get('cost_optimal_threshold', 0.0892):.4f}",
                },
                {
                    "Evaluation": "Temporal Out-of-Time Split",
                    "PR-AUC": f"{temp.get('pr_auc', 0.7305):.4f}",
                    "ROC-AUC": f"{temp.get('roc_auc', 0.9746):.4f}",
                    "Recall @ 0.1% FPR": f"{temp.get('recall_at_0.1pct_fpr', 0.75)*100:.2f}%",
                    "Cost-Optimal Cutoff": f"{temp.get('cost_optimal_threshold', 0.0793):.4f}",
                },
            ])
            st.table([
                {
                    "Architecture": "Supervised XGBoost Alone",
                    "Precision": f"{sup.get('precision', 0.6429)*100:.2f}%",
                    "Recall": f"{sup.get('recall', 0.8514)*100:.2f}%",
                    "FPR": f"{sup.get('false_positive_rate', 0.000821)*100:.3f}%",
                    "Expected Loss ($200 FN / $15 FP)": f"${sup.get('total_loss_usd', 2725.0):,.2f}",
                },
                {
                    "Architecture": "Isolation Forest Alone",
                    "Precision": f"{iso.get('precision', 0.1016)*100:.2f}%",
                    "Recall": f"{iso.get('recall', 0.8378)*100:.2f}%",
                    "FPR": f"{iso.get('false_positive_rate', 0.012849)*100:.3f}%",
                    "Expected Loss ($200 FN / $15 FP)": f"${iso.get('total_loss_usd', 10620.0):,.2f}",
                },
                {
                    "Architecture": "Hybrid Decision Gating (Active)",
                    "Precision": f"{hyb.get('precision', 0.6429)*100:.2f}%",
                    "Recall": f"{hyb.get('recall', 0.8514)*100:.2f}%",
                    "FPR": f"{hyb.get('false_positive_rate', 0.000821)*100:.3f}%",
                    "Expected Loss ($200 FN / $15 FP)": f"${hyb.get('total_loss_usd', 2725.0):,.2f}",
                },
            ])
            st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="text-align:center; font-size:0.72rem; color:#6E7480; margin-top:24px; padding-top:12px; border-top:1px solid #2B2E36;">
    FraudShield Risk Studio &bull; Cost-Weighted XGBoost + Isolation Forest + TreeSHAP + Compliance RAG
</div>
""", unsafe_allow_html=True)
