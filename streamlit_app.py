"""
Trust-Aware Machine Learning for Credit Card Fraud Detection
Interactive Streamlit Dashboard & System-2 LLM Auditor
AI 630: Responsible AI | SBASSE, LUMS
Authors: Muhammad Ammar, Hammad Ahmad, Muhammad Rizwan, Muhammad Daud, Sarmad Ali
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import f1_score

REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, REPO_ROOT)

from src.calibration.metrics import binary_expected_calibration_error
from src.system2.serializer import serialize_transaction_case, DEFAULT_STREAM_BASE_RATE
from src.system2.auditor import System2Auditor

# Set page configuration
st.set_page_config(
    page_title="Trust-Aware Fraud Detection | LUMS AI 630",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished academic UI
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
    }
    .metric-lbl {
        font-size: 0.85rem;
        color: #64748B;
        font-weight: 500;
    }
    .status-badge-pass {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .status-badge-esc {
        background-color: #FEF08A;
        color: #713F12;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# CACHED DATA & ARTIFACT LOADERS
# ==========================================================
@st.cache_data
def load_benchmark_summary():
    path = os.path.join(REPO_ROOT, "experiments", "results_2026", "audit_benchmark_summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_gemini_summary():
    path = os.path.join(REPO_ROOT, "experiments", "results_2026", "live_gemini_audit_summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


@st.cache_data
def load_sample_audit_results():
    path = os.path.join(REPO_ROOT, "experiments", "results_2026", "live_gemini_audit_sample_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_eval_records():
    csv_path = os.path.join(REPO_ROOT, "data", "credit_card_fraud_detection_2026.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df["transaction_datetime"] = pd.to_datetime(df["transaction_datetime"])
        df = df.sort_values("transaction_datetime").reset_index(drop=True)
        df["browser"] = df["browser"].fillna("None/In-Store")
        test_df = df[df["transaction_datetime"].dt.month >= 11].copy().reset_index(drop=True)
        return test_df
    return pd.DataFrame()


@st.cache_data
def load_test_stream_predictions():
    npz_path = os.path.join(REPO_ROOT, "experiments", "results_2026", "test_stream_predictions.npz")
    if os.path.exists(npz_path):
        npz = np.load(npz_path, allow_pickle=True)
        return {k: npz[k] for k in npz.files}
    return {}


bench = load_benchmark_summary()
gemini_sum = load_gemini_summary()
eval_df = load_eval_records()
sample_audits = load_sample_audit_results()
stream_preds = load_test_stream_predictions()

stream_base_rate = float(bench.get("fraud_rate_total", DEFAULT_STREAM_BASE_RATE))
single_tx_ms = float(bench.get("sys1_single_tx_ms", 1.15))
cov_saved = float(bench.get("coverage", 0.9014)) * 100.0
esc_saved = float(bench.get("escalation_rate", 0.0986)) * 100.0
n_auto_saved = int(bench.get("n_auto", 15060))
n_esc_saved = int(bench.get("n_esc", 1647))
live_clear_pct = float(gemini_sum.get("legit_clearance_rate_non_timeout", 0.8571)) * 100.0
overall_clear_pct = float(gemini_sum.get("legit_clearance_rate_overall", 0.7200)) * 100.0


# ==========================================================
# SIDEBAR CONTROLS
# ==========================================================
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/en/thumb/6/69/Lahore_University_of_Management_Sciences_logo.svg/300px-Lahore_University_of_Management_Sciences_logo.svg.png",
    width=120,
)
st.sidebar.title("Navigation & Gate")

app_mode = st.sidebar.radio(
    "Select Interface View:",
    [
        "🔍 Live Case Auditor (Gemini 3.5)",
        "📊 Dual Gate Cascade Simulator",
        "📈 Responsible AI Benchmark",
        "📑 Research Summary & Case Studies",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Dual-Gating Thresholds")

theta_star = st.sidebar.slider(
    "Decision Threshold (θ*)",
    min_value=0.01,
    max_value=0.30,
    value=float(bench.get("opt_thresh", 0.08)),
    step=0.01,
    help="Validation F1-optimal decision threshold under 2.06% fraud prevalence.",
)

ambiguity_band = st.sidebar.slider(
    "Aleatoric Ambiguity Band (±Δ)",
    min_value=0.01,
    max_value=0.08,
    value=float(bench.get("ambiguity_band", 0.03)),
    step=0.005,
    help="Transactions within [θ* - Δ, θ* + Δ) are deemed aleatorically ambiguous and escalated.",
)

tau_sigma = st.sidebar.slider(
    "Epistemic Uncertainty Gate (τσ)",
    min_value=0.04,
    max_value=0.15,
    value=round(float(bench.get("tau_sigma", 0.0880)), 4),
    step=0.002,
    help="MC Dropout std threshold (calibrated at 94th percentile of validation transactions).",
)

st.sidebar.markdown("---")
auditor_probe = System2Auditor(model_name="gemini-3.5-flash-lite")
api_status = "Active (Live API Key)" if auditor_probe.api_key else "Offline Heuristic Mode (No .env Key)"
st.sidebar.caption(f"System-2 Mode: **{api_status}**")
st.sidebar.caption("System-1 Stack: **LightGBM + CreditNet MC Dropout**")


def build_verified_presets() -> dict:
    """Construct verified presets directly from test_df and saved model predictions."""
    preset_specs = [
        ("Case 1: Severe Cross-Border Takeover (True Fraud Caught)", "TXN-00094695"),
        ("Case 2: International Streaming Subscription (False Alarm Cleared)", "TXN-00084969"),
        ("Case 3: High-Epistemic Foreign Fraud (Escalated via MC Dropout)", "TXN-00085171"),
        ("Case 4: In-Store Pharmacy Purchase w/ Prior Chargebacks (Cleared)", "TXN-00090920"),
        ("Case 5: High-Velocity Legitimate Burst (Card-Testing Lookalike, y=0)", "TXN-00094718"),
    ]
    out = {}
    if not eval_df.empty and "sys1_probs" in stream_preds:
        probs = stream_preds["sys1_probs"]
        stds = stream_preds["epistemic_std"]
        for label, tid in preset_specs:
            matches = eval_df[eval_df["transaction_id"] == tid]
            if not matches.empty:
                idx = int(matches.index[0])
                row_dict = matches.iloc[0].to_dict()
                row_dict["sys1_prob"] = float(probs[idx])
                row_dict["sys1_uncertainty"] = float(stds[idx])
                row_dict["ground_truth"] = int(row_dict["is_fraud"])
                out[label] = row_dict
    if out:
        return out

    # Fallback verified dictionary if dataset CSV is absent
    return {
        "Case 1: Severe Cross-Border Takeover (True Fraud Caught)": {
            "transaction_id": "TXN-00094695", "customer_id": "CUS-003189",
            "transaction_amount": 273.33, "merchant_category": "Grocery & Supermarket",
            "merchant_country": "Russia", "high_risk_country": 1, "transaction_channel": "Mobile App",
            "device_type": "Mobile", "browser": "App", "card_present": 0, "international_transaction": 1,
            "distance_from_home_km": 10354.2, "distance_from_last_tx_km": 13.7,
            "transactions_last_1h": 3, "amount_last_1h": 441.69, "amount_vs_avg_ratio": 1.822,
            "avg_transaction_amount_30d": 150.04, "num_declined_last_30d": 0, "num_chargebacks_ever": 0,
            "transaction_datetime": "2026-12-12 11:25:22", "sys1_prob": 0.1052, "sys1_uncertainty": 0.0711,
            "ground_truth": 1,
        }
    }


# ==========================================================
# VIEW 1: LIVE CASE AUDITOR (GEMINI 3.5)
# ==========================================================
if app_mode == "🔍 Live Case Auditor (Gemini 3.5)":
    st.markdown('<div class="main-title">🛡️ System-2 LLM Fraud Case Auditor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Human-in-the-loop audit interface powered by <b>Google Gemini 3.5 Flash Lite</b>. '
        'Translates tabular telemetry into base-rate-calibrated narrative briefs to mitigate silent failures and false alarms.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">SYSTEM-1 SINGLE-TX LATENCY</div>
            <div class="metric-val">{single_tx_ms:.2f} ms</div>
            <span class="status-badge-pass">&lt;50 ms Bank SLA</span>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">AUTOMATION COVERAGE</div>
            <div class="metric-val">{cov_saved:.2f}%</div>
            <span class="status-badge-pass">{n_auto_saved:,} Auto-Resolved</span>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">ESCALATION RATE</div>
            <div class="metric-val">{esc_saved:.2f}%</div>
            <span class="status-badge-esc">{n_esc_saved:,} Cases Escalated</span>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        blind_ens_f1 = float(gemini_sum.get("score_blind_deanchored_40", {}).get("ensemble_with_sys1", {}).get("f1", 0.5600))
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">AMBIGUOUS-SLICE F1 (GEMINI)</div>
            <div class="metric-val">{blind_ens_f1:.2f}</div>
            <span class="status-badge-pass">vs 0.36 LightGBM / 0.09 Uncal</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("1. Select Escalated Case for Investigation")

    presets = build_verified_presets()
    choice = st.selectbox("Choose a verified test-set transaction:", list(presets.keys()))
    case_data = presets[choice]

    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.markdown("#### System-1 Fast Triage Signals")
        p_val = float(case_data["sys1_prob"])
        u_val = float(case_data["sys1_uncertainty"])

        in_band = abs(p_val - theta_star) < ambiguity_band
        high_epistemic = u_val > tau_sigma
        is_escalated = in_band or high_epistemic

        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=p_val * 100,
            title={"text": f"Calibrated Fraud Risk % (Threshold θ* = {theta_star*100:.1f}%)"},
            gauge={
                "axis": {"range": [0, 30]},
                "bar": {"color": "#DC2626" if p_val >= theta_star else "#2563EB"},
                "steps": [
                    {"range": [0, max(0.0, (theta_star - ambiguity_band) * 100)], "color": "#E2FBE8"},
                    {"range": [max(0.0, (theta_star - ambiguity_band) * 100), (theta_star + ambiguity_band) * 100], "color": "#FEF08A"},
                    {"range": [(theta_star + ambiguity_band) * 100, 30], "color": "#FDE8E8"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.75,
                    "value": theta_star * 100,
                },
            },
        ))
        gauge_fig.update_layout(height=240, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(gauge_fig, width="stretch")

        st.markdown(f"**Epistemic Uncertainty (MC Dropout σ):** `{u_val:.4f}` (Gate: `>{tau_sigma:.4f}`)")
        triggers = []
        if in_band:
            triggers.append(f"Ambiguous Aleatoric Margin [|{p_val:.4f} - {theta_star:.2f}| < {ambiguity_band:.3f}]")
        if high_epistemic:
            triggers.append(f"High Epistemic Variance [{u_val:.4f} > {tau_sigma:.4f}]")

        if is_escalated:
            st.error(f"🚨 **ESCALATION TRIGGERED**: {'; '.join(triggers)}")
        else:
            st.success("✅ **AUTOMATED FAST-PATH**: Decision handled safely at System-1.")

        blind_mode = st.checkbox(
            "Score-Blind De-Anchoring Mode (withhold numeric System-1 score so Gemini reasons independently)",
            value=True,
        )

        brief_text = serialize_transaction_case(
            row=pd.Series(case_data),
            sys1_prob=p_val,
            sys1_uncertainty=u_val,
            gate_reason="; ".join(triggers) if is_escalated else "Routine Inspection",
            include_base_rate_context=True,
            blind_sys1_score=blind_mode,
            base_rate=stream_base_rate,
            decision_threshold=theta_star,
        )

        with st.expander("📄 View Serialized Tabular-to-Text Case Brief (w/ Base-Rate Context)", expanded=True):
            st.code(brief_text, language="yaml")

    with col_r:
        st.markdown("#### System-2 Contextual Audit")
        st.write("Dispatch structured brief to **System-2 Auditor** (`gemini-3.5-flash-lite` when `.env` key is active, or calibrated multi-factor fallback):")

        if st.button("🚀 Run System-2 Contextual Audit", type="primary"):
            with st.spinner("Evaluating serialized audit brief..."):
                auditor = System2Auditor(model_name="gemini-3.5-flash-lite")
                t_start = time.time()
                res = auditor.audit_case(
                    brief_text,
                    raw_row=case_data,
                    sys1_prob=p_val,
                    decision_threshold=theta_star,
                )
                elapsed = time.time() - t_start

                verdict = res.get("verdict", "LEGITIMATE_CLEARED")
                prob = float(res.get("fraud_probability", 0.5))
                risk_tier = res.get("risk_tier", "MEDIUM")
                rationale = res.get("rationale", "")
                source = res.get("source", "unknown")

                st.markdown("---")
                st.markdown(f"### 📋 Audit Decision (`{elapsed:.3f} s` via `{source}`)")

                if verdict == "FRAUD_CONFIRMED":
                    st.error(f"### 🚨 VERDICT: FRAUD CONFIRMED (Risk Tier: {risk_tier})")
                else:
                    st.success(f"### 🛡️ VERDICT: LEGITIMATE CLEARED (Risk Tier: {risk_tier})")

                c_a, c_b, c_c = st.columns(3)
                c_a.metric("Auditor Fraud Probability", f"{prob*100:.1f}%")
                c_b.metric("Verified Ground Truth", "FRAUD (1)" if int(case_data["ground_truth"]) == 1 else "LEGITIMATE (0)")
                c_c.metric("Audit Latency", f"{elapsed:.3f} s")

                st.markdown("#### 🧠 Natural Language Explanation (Rationale):")
                st.info(f"💡 *\"{rationale}\"*")


# ==========================================================
# VIEW 2: DUAL GATE CASCADE SIMULATOR
# ==========================================================
elif app_mode == "📊 Dual Gate Cascade Simulator":
    st.markdown('<div class="main-title">📊 Dual Gate Cascade Stream Simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Interactively adjust Dual Gate thresholds across the <b>real 16,707 Nov–Dec 2026 test transactions</b> '
        'to explore Automation Coverage, Calibration (ECE), F1, and Latency trade-offs.</div>',
        unsafe_allow_html=True,
    )

    if "sys1_probs" in stream_preds:
        probs_all = stream_preds["sys1_probs"]
        uncs_all = stream_preds["epistemic_std"]
        y_all = stream_preds["y_test"]
    else:
        np.random.seed(42)
        probs_all = np.random.beta(0.3, 4.0, 2000)
        uncs_all = np.random.gamma(2.0, 0.04, 2000)
        y_all = (np.random.rand(2000) < 0.021).astype(int)

    N_stream = len(probs_all)
    auto_mask = (np.abs(probs_all - theta_star) >= ambiguity_band) & (uncs_all <= tau_sigma)
    coverage_pct = float(np.mean(auto_mask)) * 100.0
    esc_pct = 100.0 - coverage_pct

    if np.sum(auto_mask) > 0:
        auto_preds = (probs_all[auto_mask] >= theta_star).astype(int)
        auto_f1 = float(f1_score(y_all[auto_mask], auto_preds, zero_division=0))
        auto_ece = float(binary_expected_calibration_error(y_all[auto_mask], probs_all[auto_mask]))
        auto_conf = np.maximum(probs_all[auto_mask], 1.0 - probs_all[auto_mask])
        auto_silent_fn = int(np.sum((y_all[auto_mask] == 1) & (auto_preds == 0) & (auto_conf >= 0.80)))
    else:
        auto_f1, auto_ece, auto_silent_fn = 0.0, 0.0, 0

    proj_latency_ms = (coverage_pct / 100.0) * single_tx_ms + (esc_pct / 100.0) * 1430.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Automation Coverage", f"{coverage_pct:.2f}%", f"{int(np.sum(auto_mask)):,} / {N_stream:,} tx")
    c2.metric("Escalated to System-2", f"{esc_pct:.2f}%", f"-{coverage_pct:.1f}% LLM API Calls")
    c3.metric("Auto-Subset F1 / ECE", f"{auto_f1:.4f} / {auto_ece:.4f}", f"Silent FNs: {auto_silent_fn}")
    c4.metric("Projected Sync Latency", f"{proj_latency_ms:.1f} ms/tx", "vs 1,430 ms pure LLM")

    # Plot representative 3,000-point stratified sample for crisp browser rendering
    rng = np.random.default_rng(42)
    plot_idx = rng.choice(N_stream, size=min(3000, N_stream), replace=False)
    plot_df = pd.DataFrame({
        "Calibrated_Prob": probs_all[plot_idx],
        "Epistemic_Uncertainty": uncs_all[plot_idx],
        "Triage_Decision": np.where(
            auto_mask[plot_idx], "Automated Fast Path (Sys-1)", "Escalated to System-2 Auditor"
        ),
    })

    fig = px.scatter(
        plot_df,
        x="Calibrated_Prob",
        y="Epistemic_Uncertainty",
        color="Triage_Decision",
        color_discrete_map={
            "Automated Fast Path (Sys-1)": "#10B981",
            "Escalated to System-2 Auditor": "#F59E0B",
        },
        opacity=0.6,
        labels={"Calibrated_Prob": "LightGBM Calibrated Probability p(x)", "Epistemic_Uncertainty": "MC Dropout Epistemic Std σ_MC(x)"},
        title=f"Real Test-Stream Triage Landscape (Sampled 3,000 of {N_stream:,} Transactions)",
    )
    fig.add_vrect(
        x0=max(0.0, theta_star - ambiguity_band),
        x1=theta_star + ambiguity_band,
        fillcolor="yellow", opacity=0.18, line_width=1,
        annotation_text="Aleatoric Ambiguity Band", annotation_position="top left",
    )
    fig.add_hline(
        y=tau_sigma,
        line_dash="dash", line_color="red",
        annotation_text=f"Epistemic Gate (τσ = {tau_sigma:.4f})", annotation_position="bottom right",
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, width="stretch")


# ==========================================================
# VIEW 3: RESPONSIBLE AI BENCHMARK
# ==========================================================
elif app_mode == "📈 Responsible AI Benchmark":
    st.markdown('<div class="main-title">📈 Responsible AI Empirical Benchmark</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Reproducible comparison across all five system architectures evaluated on the held-out Nov–Dec 2026 test partition (N = 16,707).</div>',
        unsafe_allow_html=True,
    )

    models_data = bench.get("models", [])
    m_df = pd.DataFrame(models_data)
    if not m_df.empty:
        m_df = m_df[["name", "roc_auc", "pr_auc", "f1", "ece", "silent_fn", "coverage"]]
        m_df.columns = ["Architecture", "ROC-AUC", "PR-AUC", "F1 Score", "Calibration (ECE)", "Silent Misses (FN)", "Coverage"]

        st.dataframe(
            m_df.style.format({
                "ROC-AUC": "{:.4f}",
                "PR-AUC": "{:.4f}",
                "F1 Score": "{:.4f}",
                "Calibration (ECE)": "{:.4f}",
                "Silent Misses (FN)": "{:.0f}",
                "Coverage": "{:.2%}",
            }).highlight_max(subset=["ROC-AUC", "PR-AUC", "F1 Score"], color="#DEF7EC")
              .highlight_min(subset=["Calibration (ECE)", "Silent Misses (FN)"], color="#DEF7EC"),
            width="stretch",
        )

        col1, col2 = st.columns(2)
        with col1:
            fig_bar = px.bar(
                m_df, x="Architecture", y="Calibration (ECE)",
                title="Expected Calibration Error (Lower is Better)",
                color="Calibration (ECE)", color_continuous_scale="Viridis_r",
            )
            fig_bar.update_layout(xaxis_tickangle=-25)
            st.plotly_chart(fig_bar, width="stretch")

        with col2:
            fig_fn = px.bar(
                m_df, x="Architecture", y="Silent Misses (FN)",
                title="Silent High-Confidence Misses (Lower is Better)",
                color="Silent Misses (FN)", color_continuous_scale="Reds",
            )
            fig_fn.update_layout(xaxis_tickangle=-25)
            st.plotly_chart(fig_fn, width="stretch")


# ==========================================================
# VIEW 4: RESEARCH SUMMARY & CASE STUDIES
# ==========================================================
else:
    st.markdown('<div class="main-title">📑 Research Summary & Live LLM Benchmark</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Detailed breakdown of the 40 ambiguous test transactions audited by <b>Gemini 3.5 Flash Lite</b>.</div>',
        unsafe_allow_html=True,
    )

    if not sample_audits.empty:
        st.subheader("Audited Sample Breakdown")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Evaluated Transactions", len(sample_audits))
        c2.metric("True Frauds / Legit", f"{int(sample_audits['y_true'].sum())} / {int((sample_audits['y_true'] == 0).sum())}")
        c3.metric("Legit Cleared (Live / All)", f"{live_clear_pct:.1f}% / {overall_clear_pct:.1f}%")
        c4.metric("Live LLM Avg Latency", f"{float(gemini_sum.get('avg_latency_non_timeout_s', 1.43)):.2f} s")

        st.dataframe(
            sample_audits[["txn_id", "amount", "category", "sys1_prob", "y_true", "y_pred", "verdict", "risk_tier", "latency_s", "rationale"]],
            width="stretch",
        )

        st.markdown("### Key Research Contributions:")
        st.markdown(rf"""
        1. **Dual Uncertainty Disentanglement**:
           - Aleatoric ambiguity is localized to $[0.05, 0.11)$ around the validation F1-optimal threshold $\theta^* = 0.08$.
           - Epistemic uncertainty ($\sigma_{{\text{{MC}}}} > {float(bench.get('tau_sigma', 0.0880)):.4f}$) isolates unfamiliar patterns via 20-pass MC Dropout.
        2. **LLM Base-Rate Probability Anchoring Discovery**:
           - Off-the-shelf LLMs default to a 50% decision boundary, misinterpreting $p = 7.4\%$ as benign when stream fraud prevalence is **$2.06\%$** ($3.6\times$ elevated risk).
           - Injecting explicit class-prior calibration context (`include_base_rate_context=True`) anchors LLM reasoning to the true operating regime.
        3. **Production Feasibility (Latency & Cost Economics)**:
           - Evaluating all 16,707 test transactions synchronously with an LLM ($\approx 1.43\text{{ s/call}}$) would take **~6.6 hours**.
           - Our Dual Gate automates **{cov_saved:.2f}%** of traffic at **{single_tx_ms:.2f} ms** single-transaction latency while escalating only **{esc_saved:.2f}%**.
        """)
    else:
        st.info("No sample audit file found at `experiments/results_2026/live_gemini_audit_sample_results.csv`.")
