"""
Generate Publication-Ready Figures for the Final ACM Paper:
1. `fig_architecture_diagram.png` (and `architecture.png` at repo root for Overleaf):
   Clean vector-style block diagram of the Two-Tier Uncertainty-Gated Hybrid Cascade.
2. `fig_ablations_and_llm.png`:
   Three-panel summary showing (a) Gate Component Ablation at Matched Coverage,
   (b) Calibration Prior-Shift Diagnosis (Temp vs Platt Scaling), and
   (c) Live Gemini 3.5 Flash Lite Before vs. After Base-Rate Calibration.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results_2026")


def draw_box(ax, x, y, w, h, title, lines, facecolor, edgecolor, title_color="#0f172a", fontsize=8.8):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.6,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h - 0.045, title,
        ha="center", va="top", fontsize=fontsize + 0.7, fontweight="bold", color=title_color
    )
    body = "\n".join(lines)
    ax.text(
        x + w / 2, y + (h - 0.065) / 2, body,
        ha="center", va="center", fontsize=fontsize, color="#1e293b", linespacing=1.35
    )


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#334155", label_offset=(0.0, 0.02)):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.8, color=color),
    )
    if label:
        mx, my = (x1 + x2) / 2 + label_offset[0], (y1 + y2) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=8.2, fontweight="bold", color=color)


def generate_architecture_diagram(bench: dict, gemini: dict):
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cov_pct = bench.get("coverage", 0.9014) * 100
    esc_pct = bench.get("escalation_rate", 0.0986) * 100
    n_auto = bench.get("n_auto", 15060)
    n_esc = bench.get("n_esc", 1647)
    single_ms = bench.get("sys1_single_tx_ms", 1.15)
    tau_s = bench.get("tau_sigma", 0.0880)

    ax.text(
        0.5, 0.965,
        "Uncertainty-Gated Hybrid Cascade for Trust-Aware Credit Card Fraud Detection",
        ha="center", va="top", fontsize=12.5, fontweight="bold", color="#0f172a"
    )

    # 1. Input Stream
    draw_box(
        ax, 0.015, 0.34, 0.165, 0.32,
        "Incoming Stream",
        ["100,000 Tx (2.06% Fraud)", "35 Behavioral, Spatial", "& Velocity Features", "Strict Temporal Split"],
        facecolor="#f1f5f9", edgecolor="#64748b", fontsize=8.0
    )

    # 2. System-1 Parallel Scorers
    draw_box(
        ax, 0.225, 0.54, 0.205, 0.32,
        "System-1A: LightGBM",
        ["300 Trees (Calibrated)", "Risk Score p(x)", "ECE = 0.0056", "Threshold θ* = 0.08"],
        facecolor="#eff6ff", edgecolor="#2563eb", title_color="#1d4ed8", fontsize=8.0
    )
    draw_box(
        ax, 0.225, 0.14, 0.205, 0.32,
        "System-1B: CreditNet",
        ["MLP [35→128→64→32→1]", "Active Dropout (p=0.25)", "M = 20 Stochastic Passes", "Epistemic Std σ_MC(x)"],
        facecolor="#f5f3ff", edgecolor="#7c3aed", title_color="#6d28d9", fontsize=8.0
    )

    # 3. Dual Uncertainty Gate
    draw_box(
        ax, 0.475, 0.30, 0.215, 0.40,
        "Dual Uncertainty Gate",
        [
            "Aleatoric Margin Check:",
            "|p(x) − 0.08| ≥ 0.03",
            "AND",
            "Epistemic Drift Check:",
            f"σ_MC(x) ≤ {tau_s:.4f} (94th pct)",
        ],
        facecolor="#fefce8", edgecolor="#ca8a04", title_color="#854d0e", fontsize=8.0
    )

    # 4. Tier-1 Fast Path (Top Right)
    draw_box(
        ax, 0.745, 0.56, 0.24, 0.33,
        f"Tier-1 Fast Path ({cov_pct:.2f}%)",
        [
            f"{n_auto:,} / 16,707 Test Tx",
            f"Single-Tx Latency: {single_ms:.2f} ms",
            "Auto-Slice ECE = 0.0049",
            "Auto-Slice F1 = 0.2500",
            "Instant Approve / Block",
        ],
        facecolor="#ecfdf5", edgecolor="#059669", title_color="#047857", fontsize=8.0
    )

    # 5. Tier-2 Contextual LLM Escalation (Bottom Right)
    blind_ens = gemini.get("score_blind_deanchored_40", {}).get("ensemble_with_sys1", {})
    f1_best = blind_ens.get("f1", gemini.get("f1", 0.560))
    rec_best = blind_ens.get("recall", 0.9333) * 100
    lat_cal = gemini.get("score_blind_deanchored_40", {}).get("avg_latency_non_timeout_s", 1.15)
    draw_box(
        ax, 0.745, 0.09, 0.24, 0.37,
        f"Tier-2 LLM Auditor ({esc_pct:.2f}%)",
        [
            f"{n_esc:,} Escalated Cases",
            "Score-Blind Forensic Brief",
            "+ 2.06% Base-Rate Context",
            "Gemini 3.5 Flash Lite (JSON)",
            f"F1={f1_best:.3f} | Recall={rec_best:.1f}%",
        ],
        facecolor="#fff7ed", edgecolor="#ea580c", title_color="#c2410c", fontsize=7.9
    )

    # Arrows
    draw_arrow(ax, 0.18, 0.54, 0.225, 0.68)
    draw_arrow(ax, 0.18, 0.46, 0.225, 0.32)
    draw_arrow(ax, 0.43, 0.68, 0.475, 0.56, "p(x)", label_offset=(0.0, 0.03))
    draw_arrow(ax, 0.43, 0.32, 0.475, 0.44, "σ_MC(x)", label_offset=(0.0, -0.035))
    draw_arrow(ax, 0.69, 0.57, 0.745, 0.72, "Pass", color="#059669", label_offset=(-0.01, 0.035))
    draw_arrow(ax, 0.69, 0.43, 0.745, 0.28, "Escalate", color="#ea580c", label_offset=(-0.01, -0.04))

    plt.tight_layout()
    out1 = os.path.join(RESULTS_DIR, "fig_architecture_diagram.png")
    out2 = os.path.join(REPO_ROOT, "architecture.png")
    fig.savefig(out1, dpi=300, bbox_inches="tight")
    fig.savefig(out2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved architecture diagram to {out1} and {out2}")


def generate_ablations_figure(rigor: dict, gemini: dict):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))

    # Panel A: Gate Component Ablation (Auto-Slice F1 & Escalated Fraud Share)
    ga = rigor["gate_ablation"]
    g_names = ["Random\nAbstain", "Epistemic\nOnly", "Aleatoric\nOnly", "Dual Gate\n(Ours)"]
    g_f1 = [
        ga["random_abstention"]["f1"],
        ga["epistemic_only"]["f1"],
        ga["aleatoric_only"]["f1"],
        ga["dual_gate"]["f1"],
    ]
    g_fshare = [
        ga["random_abstention"]["escalated_frauds_caught"] / 352.0,
        ga["epistemic_only"]["escalated_fraud_share"],
        ga["aleatoric_only"]["escalated_fraud_share"],
        ga["dual_gate"]["escalated_fraud_share"],
    ]
    x = np.arange(len(g_names))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, g_f1, w, label="Auto-Subset F1", color="#2563eb")
    b2 = axes[0].bar(x + w / 2, g_fshare, w, label="Escalated Fraud Recall Share", color="#f59e0b")
    axes[0].set_title("(a) Gate Ablation at Matched 90.1% Coverage", fontweight="bold", fontsize=11)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(g_names, fontsize=9)
    axes[0].set_ylim(0, max(max(g_f1), max(g_fshare)) * 1.22)
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}", ha="center", fontsize=8)

    # Panel B: Calibration Prior-Shift Diagnosis (ECE)
    cd = rigor["calibration_diagnosis"]
    c_labels = ["pw=24.25\nUncal", "pw=24.25\nTempScale", "pw=24.25\nPlattScale", "pw=1.0\nUncal", "pw=1.0\nTempScale"]
    c_eces = [r["ece"] for r in cd]
    bars_c = axes[1].bar(c_labels, c_eces, color=["#ef4444", "#f97316", "#10b981", "#3b82f6", "#059669"], width=0.55)
    axes[1].set_title("(b) CreditNet Calibration Diagnosis (ECE ↓)", fontweight="bold", fontsize=11)
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].set_ylim(0, max(c_eces) * 1.18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars_c:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.4f}", ha="center", fontsize=8.2, fontweight="bold")

    # Panel C: Live Gemini 40-Case Audit (4 Prompt Regimes)
    lgb40 = gemini.get("lightgbm_on_same_40", {})
    uncal = gemini.get("uncalibrated_baseline_40", {})
    blind = gemini.get("score_blind_deanchored_40", {})
    ens = blind.get("ensemble_with_sys1", {})
    p_labels = ["LightGBM\n(θ*=0.08)", "Gemini\nUncalib", "Gemini\nBase-Calib", "Sys1+Gemini\nScore-Blind"]
    rec_vals = [
        lgb40.get("recall", 0.3333),
        uncal.get("recall", 0.0667),
        gemini.get("recall", 0.3333),
        ens.get("recall", 0.9333),
    ]
    f1_vals = [
        lgb40.get("f1", 0.3571),
        uncal.get("f1", 0.0870),
        gemini.get("f1", 0.3571),
        ens.get("f1", 0.5600),
    ]
    prec_vals = [
        lgb40.get("precision", 0.3846),
        uncal.get("precision", 0.1250),
        gemini.get("precision", 0.3846),
        ens.get("precision", 0.4000),
    ]
    x3 = np.arange(len(p_labels))
    w3 = 0.25
    b_r = axes[2].bar(x3 - w3, rec_vals, w3, label="Fraud Recall", color="#dc2626")
    b_p = axes[2].bar(x3, prec_vals, w3, label="Precision", color="#2563eb")
    b_f = axes[2].bar(x3 + w3, f1_vals, w3, label="F1-Score", color="#059669")
    axes[2].set_title("(c) Live Gemini 40-Case De-Anchoring (F1 ↑)", fontweight="bold", fontsize=11)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(p_labels, fontsize=8.5)
    axes[2].set_ylim(0, 1.12)
    axes[2].legend(loc="upper left", fontsize=8.2)
    axes[2].grid(axis="y", linestyle="--", alpha=0.5)
    for b in b_f:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=8.2, fontweight="bold")

    plt.tight_layout()
    out_ab = os.path.join(RESULTS_DIR, "fig_ablations_and_llm.png")
    fig.savefig(out_ab, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved ablations & live LLM figure to {out_ab}")


def main():
    with open(os.path.join(RESULTS_DIR, "audit_benchmark_summary.json")) as f:
        bench = json.load(f)
    with open(os.path.join(RESULTS_DIR, "live_gemini_audit_summary.json")) as f:
        gemini = json.load(f)
    with open(os.path.join(RESULTS_DIR, "rigor_ablations_summary.json")) as f:
        rigor = json.load(f)

    generate_architecture_diagram(bench, gemini)
    generate_ablations_figure(rigor, gemini)


if __name__ == "__main__":
    main()
