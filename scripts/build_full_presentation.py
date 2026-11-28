"""
Build a plain, hand-made style 2009/2010 Office Theme Full Project Presentation (4:3, 10x7.5 in).
Outputs:
  - `Trust_Aware_ML_Full_Presentation.pptx` (editable PowerPoint with simplified slides + rich plain-English bulleted Speaker Notes hidden during Slide Show)
  - `Trust_Aware_ML_Full_Presentation.pdf`  (matching clean Slide Show PDF without speaker notes)

Enforces strict plain English with ZERO special punctuation across all slides, charts, and speaker notes.
"""

import os
import sys
import shutil
import tempfile
import textwrap
import numpy as np
import matplotlib.pyplot as plt

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement

from reportlab.lib import colors as rl_colors
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.lib.utils import ImageReader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CHART_DIR = tempfile.mkdtemp(prefix="pres_2009_plain_")

# Strict character allowlist: Plain English letters, digits, spaces, periods, commas, colons ONLY
ALLOWED_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .,:")


def check_plain(text: str) -> str:
    """Guarantee zero special punctuation in every slide, chart, and speaker note string."""
    bad = [ch for ch in text if ch not in ALLOWED_CHARS]
    if bad:
        raise ValueError(f"Disallowed punctuation {set(bad)} found in string: {text!r}")
    return text


# ==============================================================================
# PLAIN 2009/2010 DEFAULT OFFICE COLORS
# ==============================================================================
HEX_TITLE = "1F497D"      # Classic Office 2007/2010 Dark Blue Title
HEX_LINE = "4F81BD"       # Classic Office Accent 1 Blue
HEX_RED = "C0504D"        # Classic Office Accent 2 Red
HEX_GREEN = "9BBB59"      # Classic Office Accent 3 Green
HEX_TEXT = "000000"       # Plain Black Body Text
HEX_GRAY = "666666"       # Simple Footer Gray
HEX_TBL_HDR = "4F81BD"    # Classic Default PowerPoint 2010 Table Header Blue
HEX_TBL_ROW1 = "D0D8E8"   # Classic Default PowerPoint 2010 Banded Row 1
HEX_TBL_ROW2 = "E9EDF4"   # Classic Default PowerPoint 2010 Banded Row 2
HEX_BOX_BLUE = "DCE6F1"   # Plain Shape Fill Blue
HEX_BOX_GRN = "EBF1DE"    # Plain Shape Fill Green
HEX_BOX_ORG = "FDEADA"    # Plain Shape Fill Orange


def rgb(hex_code: str) -> RGBColor:
    return RGBColor(int(hex_code[0:2], 16), int(hex_code[2:4], 16), int(hex_code[4:6], 16))


def rlc(hex_code: str):
    return rl_colors.HexColor("#" + hex_code)


# ==============================================================================
# STEP 1: SIMPLE CLASSIC 2009/2010 EXCEL-STYLE CHARTS
# ==============================================================================
def build_plain_2009_charts():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Calibri", "Arial", "Helvetica", "DejaVu Sans"],
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # 1. Slide 8: Simple 2-panel Benchmark Bar Chart (F1 Score & Calibration Error)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.55), facecolor="#FFFFFF")
    models = ["CreditNet\nUncal", "CreditNet\nPlatt", "LightGBM\nForced", "Dual Gate\nAuto", "Cascade\nCalibrated"]
    f1s = [0.1642, 0.2093, 0.2344, 0.2500, 0.2338]
    eces = [0.2335, 0.0010, 0.0056, 0.0049, 0.0055]
    for m in models:
        check_plain(m.replace("\n", " "))

    b1 = axes[0].bar(models, f1s, color=["#8EB4E3", "#4F81BD", "#4F81BD", "#9BBB59", "#4F81BD"], edgecolor="#333333", linewidth=0.7, width=0.52)
    axes[0].set_title(check_plain("F1 Score Higher Is Better"), fontsize=10.5, fontweight="bold", color="#1F497D")
    axes[0].set_ylim(0, 0.295)
    axes[0].tick_params(axis="x", labelsize=8.5)
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].grid(axis="y", color="#D9D9D9", linewidth=0.7)
    axes[0].set_axisbelow(True)
    for b in b1:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.4f}", ha="center", fontsize=8.0)

    b2 = axes[1].bar(models, eces, color=["#C0504D", "#9BBB59", "#4F81BD", "#9BBB59", "#4F81BD"], edgecolor="#333333", linewidth=0.7, width=0.52)
    axes[1].set_title(check_plain("Calibration Error ECE Lower Is Better"), fontsize=10.5, fontweight="bold", color="#1F497D")
    axes[1].set_ylim(0, 0.275)
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].tick_params(axis="y", labelsize=8.5)
    axes[1].grid(axis="y", color="#D9D9D9", linewidth=0.7)
    axes[1].set_axisbelow(True)
    for b in b2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.4f}", ha="center", fontsize=8.0)

    plt.tight_layout(pad=0.6)
    fig.savefig(os.path.join(CHART_DIR, "bench_plain.png"), dpi=220)
    plt.close(fig)

    # 2. Slide 9: Gate Risk AURC & CreditNet Calibration Error
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.75), facecolor="#FFFFFF")
    g_lbls = ["Random\nGate", "Dropout\nOnly", "Margin\nOnly", "Dual Gate\nCombined"]
    g_aurc = [0.0250, 0.0186, 0.2154, 0.0153]
    for m in g_lbls:
        check_plain(m.replace("\n", " "))
    bg1 = axes[0].bar(g_lbls, g_aurc, color=["#A6A6A6", "#4F81BD", "#C0504D", "#9BBB59"], edgecolor="#333333", linewidth=0.7, width=0.50)
    axes[0].set_title(check_plain("Risk Area AURC Lower Is Better"), fontsize=10.5, fontweight="bold", color="#1F497D")
    axes[0].set_ylim(0, 0.255)
    axes[0].tick_params(axis="x", labelsize=8.5)
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].grid(axis="y", color="#D9D9D9", linewidth=0.7)
    axes[0].set_axisbelow(True)
    for b in bg1:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.4f}", ha="center", fontsize=8.0)

    c_lbls = ["Weighted\nUncal", "Weighted\nTemp 0.76", "Weighted\nPlatt", "Unweighted\nTemp 1.03"]
    c_ece = [0.2335, 0.2020, 0.0010, 0.0033]
    for m in c_lbls:
        check_plain(m.replace("\n", " "))
    bg2 = axes[1].bar(c_lbls, c_ece, color=["#C0504D", "#F79646", "#9BBB59", "#4F81BD"], edgecolor="#333333", linewidth=0.7, width=0.50)
    axes[1].set_title(check_plain("CreditNet Calibration Error ECE"), fontsize=10.5, fontweight="bold", color="#1F497D")
    axes[1].set_ylim(0, 0.275)
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].tick_params(axis="y", labelsize=8.5)
    axes[1].grid(axis="y", color="#D9D9D9", linewidth=0.7)
    axes[1].set_axisbelow(True)
    for b in bg2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.4f}", ha="center", fontsize=8.0)

    plt.tight_layout(pad=0.6)
    fig.savefig(os.path.join(CHART_DIR, "ablation_plain.png"), dpi=220)
    plt.close(fig)

    # 3. Slide 10: Live Gemini 3.5 Audit Chart
    fig, ax = plt.subplots(figsize=(4.4, 2.75), facecolor="#FFFFFF")
    p_lbls = ["LightGBM\nAlone", "Gemini\nUncal", "Gemini\nBase Rate", "Sys 1 Plus\nScore Blind"]
    for m in p_lbls:
        check_plain(m.replace("\n", " "))
    rec = [33.3, 6.7, 33.3, 93.3]
    f1p = [35.7, 8.7, 35.7, 56.0]
    xp = np.arange(len(p_lbls))
    wp = 0.34
    br = ax.bar(xp - wp / 2, rec, wp, label=check_plain("Recall pct"), color="#4F81BD", edgecolor="#333333", linewidth=0.7)
    bf = ax.bar(xp + wp / 2, f1p, wp, label=check_plain("F1 Times 100"), color="#9BBB59", edgecolor="#333333", linewidth=0.7)
    ax.set_title(check_plain("40 Borderline Cases Live Audit"), fontsize=10.2, fontweight="bold", color="#1F497D")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=8.0)
    ax.set_ylim(0, 110)
    ax.legend(loc="upper left", fontsize=8.0, frameon=False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.7)
    ax.set_axisbelow(True)
    for b in list(br) + list(bf):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f}", ha="center", fontsize=7.5)
    plt.tight_layout(pad=0.5)
    fig.savefig(os.path.join(CHART_DIR, "llm_plain.png"), dpi=220)
    plt.close(fig)

    # 4. Slide 11: Exact Cost Optimization Curve (Plain Excel-style plot)
    sys.path.insert(0, REPO_ROOT)
    import torch
    from sklearn.metrics import f1_score
    from src.data_2026 import load_and_preprocess_2026_data, prepare_temporal_datasets, create_dataloaders
    from src.models.credit_net import CreditNet
    from src.models.trainer import train_model
    from src.calibration.temperature import fit_temperature_scaling
    from src.uncertainty.mc_dropout import mc_dropout_predict
    from src.selective.risk_coverage import FinancialCostMatrix, compute_cost_coverage_curve

    df_2026 = load_and_preprocess_2026_data(os.path.join(REPO_ROOT, "data", "credit_card_fraud_detection_2026.csv"))
    d_2026 = prepare_temporal_datasets(df_2026)
    np.random.seed(42)
    torch.manual_seed(42)
    loaders_2026 = create_dataloaders(d_2026, batch_size=512)
    pw_2026 = float(np.sum(d_2026["y_train"] == 0) / np.sum(d_2026["y_train"] == 1)) * 0.5
    torch.manual_seed(42)
    mlp_2026 = CreditNet(d_2026["X_train"].shape[1], (128, 64, 32), 0.25)
    train_model(mlp_2026, loaders_2026["train"], loaders_2026["val"], pos_weight=pw_2026, epochs=10, lr=2e-3, device=torch.device("cpu"), verbose=False)
    mlp_2026.eval()
    with torch.no_grad():
        vz_2026 = mlp_2026(torch.tensor(d_2026["X_val"], dtype=torch.float32)).numpy().ravel()
        tz_2026 = mlp_2026(torch.tensor(d_2026["X_test"], dtype=torch.float32)).numpy().ravel()
    ts_2026, _ = fit_temperature_scaling(vz_2026, d_2026["y_val"])
    with torch.no_grad():
        vpc_2026 = torch.sigmoid(ts_2026(torch.tensor(vz_2026))).numpy().ravel()
        tpc_2026 = torch.sigmoid(ts_2026(torch.tensor(tz_2026))).numpy().ravel()
    opt_th_2026 = float(max(np.linspace(0.10, 0.90, 81), key=lambda t: f1_score(d_2026["y_val"], (vpc_2026 >= t).astype(int), zero_division=0)))
    _ = mc_dropout_predict(mlp_2026, torch.tensor(d_2026["X_val"], dtype=torch.float32), n_samples=20, device=torch.device("cpu"))
    tmc_2026 = mc_dropout_predict(mlp_2026, torch.tensor(d_2026["X_test"], dtype=torch.float32), n_samples=20, device=torch.device("cpu"))
    cc_2026 = compute_cost_coverage_curve(
        d_2026["y_test"], tpc_2026, tmc_2026["std_epistemic"],
        FinancialCostMatrix(250.0, 15.0, 5.0), decision_threshold=opt_th_2026
    )
    covs = np.asarray(cc_2026["coverage"]) * 100.0
    losses = np.asarray(cc_2026["total_costs"]) / 1000.0
    min_i = int(np.argmin(losses))

    fig, ax = plt.subplots(figsize=(4.5, 3.2), facecolor="#FFFFFF")
    ax.plot(covs, losses, color="#4F81BD", lw=2.2, label=check_plain("Selective Policy"))
    ax.axhline(71.010, color="#C0504D", ls="--", lw=1.4, label=check_plain("No Review 71,010 USD"))
    ax.scatter([covs[min_i]], [losses[min_i]], color="#9BBB59", edgecolor="#333333", s=75, zorder=5, label=check_plain("Best 57,095 USD"))
    ax.set_title(check_plain("Test Set Loss in Thousands USD"), fontsize=10.2, fontweight="bold", color="#1F497D")
    ax.set_xlabel(check_plain("Automated Share Percent"), fontsize=8.8)
    ax.set_ylabel(check_plain("Loss Thousands USD"), fontsize=8.8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=False)
    ax.grid(True, color="#D9D9D9", linewidth=0.7)
    plt.tight_layout(pad=0.5)
    fig.savefig(os.path.join(CHART_DIR, "cost_plain.png"), dpi=220)
    plt.close(fig)


# ==============================================================================
# SLIDES + SPEAKER NOTES SPECIFICATION (SIMPLIFIED SLIDES, DETAILED NOTES)
# ==============================================================================
SLIDES = [
    # Slide 1: Title
    {
        "layout": "title",
        "title": "Trust Aware Machine Learning for Credit Card Fraud Detection",
        "subtitle_lines": [
            "AI 630 Responsible Artificial Intelligence",
            "Muhammad Ammar, Hammad Ahmad, Muhammad Rizwan, Muhammad Daud, Sarmad Ali",
            "Syed Babar Ali School of Science and Engineering, LUMS",
            "Final Project Presentation",
        ],
        "notes": [
            "Welcome everyone. Today our five member team is presenting our final AI 630 Responsible AI project on Trust Aware Machine Learning for Credit Card Fraud Detection.",
            "Unlike our initial October idea pitch, this presentation focuses strictly on what we actually implemented, debugged, and measured in code.",
            "Our core goal is making real time payment fraud screening safer so the model knows when its prediction is uncertain and asks a second stage auditor for help.",
            "We will walk through the problem, our implemented two stage system, changes from our proposal, dataset, experimental setup, live Gemini results, limitations, and future work.",
        ],
    },
    # Slide 2: Problem & Research Gap
    {
        "layout": "bullets",
        "title": "Problem and Research Gap",
        "bullets": [
            "Card payments must be approved or blocked in under 50 milliseconds",
            "True fraud is very rare at only 2.06 percent of transactions",
            "Error costs are unequal: 250 USD for missed fraud versus 15 USD for a false alarm",
            "Fast tree models like LightGBM still make 232 confident silent misses",
            "Language models read context well, yet take 1.43 seconds per transaction",
            "Gap: Need fast calibrated screening paired with selective language model review",
        ],
        "notes": [
            "When a customer taps or enters a credit card, the bank gateway has less than 50 milliseconds to approve or block the payment.",
            "Fraud makes up only 2.06 percent of our 100,000 transaction stream, so a model can look accurate overall while missing subtle attacks.",
            "Missing a real fraud costs banks around 250 USD in chargebacks, whereas blocking a good customer costs around 15 USD in frustration and lost fees.",
            "On our held out test set, LightGBM runs in under 1 millisecond, yet it misses 232 real frauds while reporting over 80 percent confidence that they are safe.",
            "Large language models can read travel and device clues, yet at 1.43 seconds per call, checking all 16,707 test cases would take 6.6 hours.",
            "Our research gap is combining sub 2 millisecond calibrated screening on easy cases with de anchored language model review only on the hard 10 percent.",
        ],
    },
    # Slide 3: Proposed Solution & Contributions
    {
        "layout": "solution_diagram",
        "title": "Implemented Solution and Contributions",
        "bullets": [
            "Fast Stage automates 90.14 percent of payments in 1.15 milliseconds on CPU",
            "Dual Safety Gate checks both borderline risk scores and neural dropout spread",
            "Platt Scaling fixes class weight distortion, cutting neural calibration error to 0.0010",
            "Score blind Gemini 3.5 auditing raises hard case fraud recall from 33.3 to 93.3 percent",
        ],
        "notes": [
            "The diagram at the top shows our exact implemented pipeline.",
            "Every incoming card transaction is scored in parallel by LightGBM for calibrated fraud probability and by our 4 layer CreditNet neural network using 20 active dropout passes.",
            "Next, our Dual Safety Gate checks two things: whether the LightGBM probability is safely away from the 0.08 cutoff, and whether CreditNet sub networks agree with each other.",
            "Roughly 90.14 percent of traffic passes both checks and finishes on the Fast Path in 1.15 milliseconds.",
            "The remaining 9.86 percent of uncertain transactions are turned into plain English case briefs without numeric scores and sent to Gemini 3.5 Flash Lite.",
            "Across our experiments, this design delivered four verified contributions covering speed, complementary routing, probability calibration, and score blind language model reasoning.",
        ],
    },
    # Slide 4: Changes From Proposal
    {
        "layout": "full_table",
        "title": "What Changed From Our Original Proposal",
        "headers": ["Part", "Original Proposal", "What We Built", "Why We Changed It"],
        "rows": [
            ["Dataset", "PCA features V1 to V28", "2026 dataset with 35 named features", "LLMs cannot read anonymous PCA numbers"],
            ["Fast Scorer", "2 layer neural net only", "LightGBM plus 4 layer CreditNet", "LightGBM had much better calibration"],
            ["Dropout Runs", "50 passes at 0.30 dropout", "20 passes at 0.25 dropout", "Cut single case CPU time to 0.81 ms"],
            ["Safety Gate", "Fixed 0.85 confidence rule", "Tuned 0.03 margin plus dropout gate", "Old rule escalated 43.8 pct of traffic"],
            ["Stage 2 Audit", "Manual human queue only", "Score blind brief and live Gemini 3.5", "Automates review with clear text reasons"],
        ],
        "col_w": [0.15, 0.25, 0.30, 0.30],
        "notes": [
            "Course guidelines ask us to clearly separate what we proposed in October from what we actually built and tested.",
            "First, we switched from the old European PCA dataset to the 2026 Credit Card Fraud dataset because anonymous numbers like V14 cannot be interpreted by an analyst or language model.",
            "Second, our original standalone CreditNet with heavy class weights had severe probability distortion at 0.2335 ECE, whereas LightGBM achieved 0.0056 ECE out of the box, so we paired LightGBM for probabilities with CreditNet for dropout uncertainty.",
            "Third, lowering Monte Carlo Dropout from 50 passes to 20 passes cut CPU time per transaction down to 0.81 milliseconds with no loss in ranking stability.",
            "Fourth, our originally proposed 0.85 confidence rule sent 43.8 percent of all customers to manual review, so we replaced it with validation tuned cutoffs targeting roughly 90 percent automation.",
            "Fifth, instead of stopping at a manual human queue, we built an automated English serializer, a validation meta combiner, and a live Gemini 3.5 Flash Lite auditor.",
        ],
    },
    # Slide 5: Dataset & Preprocessing
    {
        "layout": "two_col_table",
        "title": "Dataset and Preprocessing",
        "left_hdr": "2026 Fraud Dataset",
        "left_bullets": [
            "100,000 timestamped transactions from 2026",
            "2,055 frauds overall, or 2.06 percent",
            "35 readable features: spend, bursts, distance, device, and PIN flags",
            "41,709 store and ATM rows had blank browsers and became None In Store",
            "Scalers fitted strictly on January to August training rows",
        ],
        "right_hdr": "Chronological Split",
        "headers": ["Split", "Months", "Rows", "Fraud"],
        "rows": [
            ["Train", "Jan to Aug", "66,388", "2.02 pct"],
            ["Validation", "Sep to Oct", "16,905", "2.14 pct"],
            ["Test", "Nov to Dec", "16,707", "2.11 pct"],
            ["Total", "Full Year", "100,000", "2.06 pct"],
        ],
        "col_w": [0.26, 0.28, 0.24, 0.22],
        "notes": [
            "Our dataset spans January through December 2026 with 100,000 card transactions and 2,055 labeled frauds across four attack types: card not present, account takeover, synthetic identity, and card skimming.",
            "Each row has 20 numeric columns like amount ratio and 24 hour velocity, 9 categorical columns like merchant type and device, and 6 binary flags like chip, PIN, and international status.",
            "During data cleaning, we found 41,709 missing browser values. Instead of dropping those rows, we checked the channel column and saw they were all physical store POS and ATM swipes, so we labeled them None In Store.",
            "We split the data strictly by date: January to August for training, September to October for validation tuning, and November to December for final testing.",
            "Chronological splitting prevents future spending bursts from leaking backward into training features, and every threshold was tuned only on the September to October validation split.",
        ],
    },
    # Slide 6: Methodology
    {
        "layout": "two_col",
        "title": "System Architecture and Methodology",
        "left_hdr": "Stage 1 and Dual Gate",
        "left_bullets": [
            "LightGBM uses 300 trees with a validation tuned 0.08 fraud cutoff",
            "CreditNet runs 20 dropout passes to measure model disagreement",
            "Margin check escalates scores between 0.05 and 0.11",
            "Spread check escalates dropout deviation above 0.0880",
        ],
        "right_hdr": "Stage 2 Contextual Auditor",
        "right_bullets": [
            "Serializer turns 35 columns into a short English report",
            "Prompt states the 2.06 percent base rate and 8.0 percent cutoff",
            "Score blind mode hides Stage 1 numeric scores from Gemini",
            "Validation logistic combiner aligns offline rule scores",
        ],
        "notes": [
            "Stage 1 uses two models side by side. LightGBM has 300 boosted trees trained with standard log loss, and validation F1 tuning sets our fraud blocking threshold at 0.08.",
            "CreditNet is a 4 layer PyTorch neural network with sizes 35, 128, 64, 32, and 1, using 0.25 dropout kept active across 20 test passes to measure how much different sub networks disagree.",
            "The Dual Safety Gate only auto processes a payment if the LightGBM score is at least 0.03 away from 0.08 and the CreditNet dropout standard deviation is at or below 0.0880, which is the 94th validation percentile.",
            "When a case fails either check, Stage 2 converts the 35 numbers into a plain English forensic brief highlighting spending spikes, travel distance, account age, recent declines, and chip or PIN usage.",
            "Crucially, in score blind mode we hide the Stage 1 probability number from Gemini 3.5 Flash Lite so the language model evaluates the actual behavioral clues on its own.",
        ],
    },
    # Slide 7: Experimental Setup
    {
        "layout": "two_col",
        "title": "Experimental Setup and Evaluation",
        "left_hdr": "Baselines and Rigor",
        "left_bullets": [
            "Compared 7 full stream setups on 16,707 test transactions",
            "Ran 4 paired live Gemini 3.5 modes on 40 borderline cases",
            "Repeated neural and gate runs across 5 seeds from 42 to 46",
            "Computed 500 resample bootstrap confidence intervals",
        ],
        "right_hdr": "Metrics Tracked",
        "right_bullets": [
            "Accuracy: ROC AUC, PR AUC, and positive F1 score",
            "Calibration: 10 bin ECE and Brier score loss",
            "Safety: Auto share, AURC, and confident silent misses",
            "Operations: Dollar loss and single case CPU latency",
        ],
        "notes": [
            "We compared seven full stream configurations: Uncalibrated CreditNet, Temperature Scaled CreditNet, Platt Scaled CreditNet, Forced LightGBM, our Dual Gate Automated Subset, an Untuned Rule Cascade, and our Validation Calibrated Cascade.",
            "For live language model testing, we selected 40 fixed borderline test cases containing 15 real frauds and 25 legitimate transactions and ran every prompt mode on those exact same 40 cases.",
            "To make sure results were not a lucky seed, we trained CreditNet and tuned the Dual Gate across five random seeds from 42 to 46, where automation coverage stayed steady at 90.08 plus or minus 0.20 percent.",
            "Expected Calibration Error, or ECE, checks whether transactions given a 10 percent fraud score actually turn out to be fraud 10 percent of the time.",
            "We define a silent miss as a real fraud that the model approves while claiming at least 80 percent confidence that the transaction is safe.",
        ],
    },
    # Slide 8: Main Results
    {
        "layout": "table_and_chart",
        "title": "Main Benchmark Results on Test Set",
        "headers": ["Model Setup", "Auto Share", "ROC AUC", "F1", "ECE", "Silent Misses"],
        "rows": [
            ["CreditNet Uncalibrated", "100.0 pct", "0.8389", "0.1642", "0.2335", "21"],
            ["CreditNet Temp Scaled", "100.0 pct", "0.8389", "0.1642", "0.2020", "35"],
            ["CreditNet Platt Scaled", "100.0 pct", "0.8389", "0.2093", "0.0010", "255"],
            ["LightGBM Forced", "100.0 pct", "0.8426", "0.2344", "0.0056", "232"],
            ["Dual Gate Auto Subset", "90.1 pct", "0.8396", "0.2500", "0.0049", "170"],
            ["Cascade Untuned Rules", "100.0 pct", "0.8381", "0.1683", "0.0098", "175"],
            ["Cascade Calibrated Sys 2", "100.0 pct", "0.8430", "0.2338", "0.0055", "231"],
        ],
        "col_w": [0.32, 0.14, 0.13, 0.13, 0.13, 0.15],
        "chart": "bench_plain.png",
        "notes": [
            "This table summarizes all 16,707 held out November and December test transactions.",
            "First, compare rows 1 and 4: weighted CreditNet has poor calibration at 0.2335 ECE, whereas LightGBM reaches 0.8426 ROC AUC and 0.0056 ECE natively, yet commits 232 silent misses.",
            "Note why row 1 has only 21 silent misses: uncalibrated CreditNet pushes almost all scores above 0.12, so very few predictions exceed 80 percent confidence of safety, causing thousands of false alarms instead.",
            "Row 5 shows our Dual Gate on the 90.14 percent automated slice: F1 rises from 0.2344 to 0.2500, ECE improves to 0.0049, and 62 silent misses are caught and routed to review.",
            "Row 6 shows an honest negative result we encountered: plugging in untuned hand rules hurt full stream F1 down to 0.1683 because high rule scores clashed with the low 0.08 cutoff.",
            "Row 7 shows how fitting a leak free validation combiner fixed that scale mismatch and achieved the best overall ROC AUC of 0.8430.",
        ],
    },
    # Slide 9: Ablations
    {
        "layout": "chart_and_bullets",
        "title": "Gate Overlap and Calibration Findings",
        "chart": "ablation_plain.png",
        "bullets": [
            "Only 9.7 percent of the 1,647 escalated cases trigger both safety gates",
            "Dual Gate reaches 0.0153 AURC, beating either single gate alone",
            "Class weight 24.25 shifted neural logits up, causing Temp Scaling to pick T equal to 0.76",
            "Platt Scaling adds an intercept and cuts neural ECE by 99.6 percent to 0.0010",
        ],
        "notes": [
            "We ran two diagnostic ablations to verify every piece of Stage 1.",
            "First, we checked whether the margin gate and dropout gate were just flagging the same rows. Out of 1,647 escalated test cases, 630 failed only margin, 858 failed only dropout variance, and just 159, or 9.7 percent, failed both.",
            "Margin alone caught 51 unique frauds and dropout variance alone caught 39 unique frauds, giving the combined Dual Gate the lowest Area Under the Risk Coverage curve at 0.0153.",
            "Second, we solved a puzzling calibration result: standard Temperature Scaling learned T equal to 0.76 below 1 on CreditNet instead of softening probabilities.",
            "We proved this happened because training with positive class weight 24.25 shifts all logits upward by a constant. Without an intercept term, Temperature Scaling divided by 0.76 to push negative logits further down.",
            "Training unweighted CreditNet restored T equal to 1.03 above 1, and applying two parameter Platt Scaling absorbed the shift and cut ECE from 0.2335 down to 0.0010.",
        ],
    },
    # Slide 10: Live Gemini Results
    {
        "layout": "llm_plain",
        "title": "Live Gemini 3.5 Audit on 40 Hard Cases",
        "headers": ["Audit Mode", "Recall", "Prec", "F1", "Copy r"],
        "rows": [
            ["LightGBM Alone", "33.3 pct", "38.5 pct", "0.357", "1.00"],
            ["Gemini Uncalibrated", "6.7 pct", "12.5 pct", "0.087", "0.99"],
            ["Gemini Base Rate", "33.3 pct", "38.5 pct", "0.357", "1.00"],
            ["Gemini Score Blind", "93.3 pct", "38.9 pct", "0.549", "0.34"],
            ["Sys 1 Plus Blind", "93.3 pct", "40.0 pct", "0.560", "NA"],
        ],
        "col_w": [0.36, 0.17, 0.17, 0.14, 0.16],
        "chart": "llm_plain.png",
        "bullets": [
            "Uncalibrated Gemini missed 14 of 15 frauds by assuming a 50 percent cutoff",
            "When shown Stage 1 numeric scores, Gemini copied them verbatim",
            "Hiding the score broke copying and caught 14 of 15 borderline frauds",
        ],
        "notes": [
            "On 40 live API calls to Gemini 3.5 Flash Lite with 15 real frauds and 25 legitimate purchases, we uncovered two major Responsible AI lessons about language model auditors.",
            "First, in row 2, uncalibrated Gemini saw Stage 1 probabilities around 7 percent and called almost everything safe because language models default to a 50 percent decision boundary, catching only 1 of 15 frauds.",
            "Second, in row 3, telling Gemini the 2.06 percent base rate and 8.0 percent cutoff quadrupled F1 to 0.357, yet Pearson correlation with Stage 1 was 1.00 because Gemini lazily copied the numeric float from the prompt.",
            "Third, in row 4, hiding the Stage 1 numeric score forced Gemini to read the actual case clues across 40 zero timeout calls. Score correlation dropped to 0.34 and fraud recall jumped from 33.3 percent to 93.3 percent.",
            "Blending 80 percent Stage 1 score with 20 percent score blind Gemini reached 0.560 F1 and lifted ROC AUC on these hard cases from 0.5893 to 0.6080.",
            "For example, on fraud case TXN 00086866, LightGBM scored 0.0796 just below the 0.08 cutoff and missed it, whereas score blind Gemini caught the disabled chip and PIN on an 8 day old account with 4 prior declines.",
        ],
    },
    # Slide 11: Cost, Speed & Dashboard
    {
        "layout": "chart_left_bullets_right",
        "title": "Cost Savings, Speed, and Analyst App",
        "chart": "cost_plain.png",
        "bullets": [
            "Selective review saves 13,915 USD on the test set, a 19.6 percent loss drop",
            "Single transaction Stage 1 CPU time is 1.15 milliseconds",
            "Cuts slow Gemini API calls and token spend by 90.1 percent",
            "Misclassified rows show 28 percent higher dropout spread than correct ones",
            "4 tab Streamlit app supports live case briefs and gate simulation",
        ],
        "notes": [
            "Using realistic banking error costs of 250 USD per missed fraud, 15 USD per false alarm, and 5 USD per secondary review, full automation loses 71,010 USD on the test set.",
            "Deferring uncertain predictions lowers total test loss to 57,095 USD around 68 percent coverage, saving 13,915 USD, or 19.6 percent.",
            "We also separated batch speed from true single payment speed: scoring one transaction at batch size 1 takes 0.35 ms for LightGBM plus 0.81 ms for 20 pass CreditNet, totaling 1.15 ms on CPU.",
            "Because only 9.86 percent of cases call Gemini, average API volume drops by over 90 percent.",
            "Finally, we built an interactive four tab Streamlit application where fraud analysts can inspect serialized English case briefs, trigger live score blind Gemini audits, and adjust gate sliders.",
        ],
    },
    # Slide 12: Limitations & Discussion
    {
        "layout": "bullets",
        "title": "Limitations and Critical Discussion",
        "bullets": [
            "Dataset monthly fraud rates stay flat between 1.87 and 2.29 percent",
            "Untuned hand rules failed initially, adding 1,023 extra false alarms",
            "Live Gemini benchmark used 40 paired cases due to API rate limits",
            "Score blind Gemini flagged 21 of 25 borderline foreign legitimate trips",
            "Banks should trigger mobile passcode checks rather than hard card blocks",
            "1.43 second LLM calls require asynchronous review or local open models",
        ],
        "notes": [
            "We want to be completely transparent about our limitations and unexpected outcomes.",
            "First, the 2026 benchmark has steady monthly fraud rates without sudden holiday spikes or concept drift, so our November to December split tests clean future holdout rather than severe distribution shift.",
            "Second, our initial heuristic rule proxy degraded full stream F1 because 0 to 1 rule scores were blended straight against a low 0.08 cutoff, creating 1,023 extra false positives until we added validation meta calibration.",
            "Third, free tier Gemini API limits of roughly 20 requests per minute restricted our live paired ablation to 40 cases per prompt mode.",
            "Fourth, while score blind Gemini caught 14 of 15 frauds, it also flagged 21 of 25 unusual legitimate foreign purchases. In practice, banks should send a quick mobile one time passcode rather than declining the card outright.",
            "Fifth, sending customer history to external cloud APIs adds 1.43 seconds of delay and raises privacy concerns, motivating local open weight models in production.",
        ],
    },
    # Slide 13: Conclusion & Future Work
    {
        "layout": "two_col",
        "title": "Conclusion and Future Work",
        "left_hdr": "Summary of Findings",
        "left_bullets": [
            "Automated 90.14 percent of traffic in 1.15 ms with 0.0049 ECE",
            "Intercepted 62 silent misses via two low overlap uncertainty gates",
            "Cut weighted neural ECE by 99.6 percent using Platt Scaling",
            "Raised borderline fraud F1 from 0.0870 to 0.5600 via score blind Gemini",
        ],
        "right_hdr": "Next Steps",
        "right_bullets": [
            "Test on non stationary bank datasets with seasonal attacker drift",
            "Run quantized Llama or Qwen auditors on local bank GPUs",
            "Add conformal prediction guarantees on missed fraud rates",
            "Measure false alarm fairness across age and geographic groups",
        ],
        "notes": [
            "To wrap up, we built and verified an end to end uncertainty gated fraud detection cascade.",
            "LightGBM and 20 pass CreditNet clear over 90 percent of routine transactions in 1.15 milliseconds while catching 62 confident silent misses across two nearly disjoint uncertainty checks.",
            "We diagnosed why class weights break single parameter Temperature Scaling and fixed neural calibration down to 0.0010 ECE with Platt Scaling.",
            "On live Gemini 3.5 audits, removing Stage 1 numeric scores stopped score copying and lifted borderline F1 more than sixfold from 0.0870 to 0.5600.",
            "Future work will test real concept drift on the NeurIPS Bank Account Fraud suite, run local open weight models for privacy and low latency, and audit demographic fairness. Thank you and we welcome your questions.",
        ],
    },
]


def validate_everything():
    for idx, s in enumerate(SLIDES, start=1):
        for k, v in s.items():
            if k in ("layout", "chart", "col_w"):
                continue
            if isinstance(v, str):
                check_plain(v)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        check_plain(item)
                    elif isinstance(item, list):
                        for cell in item:
                            check_plain(str(cell))
    print(f"✅ Validated all {len(SLIDES)} slides AND speaker notes: 100% plain English, ZERO special punctuation.")


# ==============================================================================
# STEP 2: PLAIN HAND-MADE 2009/2010 PPTX BUILDER (4:3, 10x7.5 IN) + SPEAKER NOTES
# ==============================================================================
def _set_bullet_char(p, bullet_char="•"):
    """Insert a:buChar in strict ECMA-376 CT_TextParagraphProperties child sequence order."""
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "228600")
    pPr.set("indent", "-228600")
    for child in list(pPr):
        if child.tag in (qn("a:buNone"), qn("a:buAutoNum"), qn("a:buChar"), qn("a:buBlip")):
            pPr.remove(child)
    bu = OxmlElement("a:buChar")
    bu.set("char", bullet_char)
    succ_tags = {qn("a:buBlip"), qn("a:tabLst"), qn("a:defRPr"), qn("a:extLst")}
    ins_at = len(pPr)
    for idx_c, child in enumerate(list(pPr)):
        if child.tag in succ_tags:
            ins_at = idx_c
            break
    pPr.insert(ins_at, bu)


def add_speaker_notes(slide, notes_list):
    """Populate PowerPoint Speaker Notes with native bulleted paragraphs (not shown in Slide Show)."""
    notes_slide = slide.notes_slide
    ntf = notes_slide.notes_text_frame
    ntf.clear()
    ntf.word_wrap = True

    for i, note_text in enumerate(notes_list):
        p = ntf.paragraphs[0] if i == 0 else ntf.add_paragraph()
        p.space_after = Pt(6)
        _set_bullet_char(p, "•")

        r = p.add_run()
        r.text = check_plain(note_text)
        r.font.name = "Calibri"
        r.font.size = Pt(12)


def style_plain_title_and_footer(slide, title_text: str, slide_num: int):
    """Plain white hand-made 2009/2010 slide: simple Calibri title, thin line, tiny corner number."""
    t_ph = slide.shapes.title
    t_ph.left = Inches(0.50)
    t_ph.top = Inches(0.28)
    t_ph.width = Inches(9.00)
    t_ph.height = Inches(0.82)
    tf = t_ph.text_frame
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title_text
    r.font.name = "Calibri"
    r.font.size = Pt(28)
    r.font.bold = True
    r.font.color.rgb = rgb(HEX_TITLE)

    # Single thin horizontal line below title (classic 2009/2010 simple divider)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.50), Inches(1.12), Inches(9.00), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = rgb(HEX_LINE)
    line.line.fill.background()

    # Tiny plain footer + slide number at bottom
    ftb = slide.shapes.add_textbox(Inches(0.50), Inches(7.08), Inches(6.00), Inches(0.28))
    fp = ftb.text_frame.paragraphs[0]
    fr = fp.add_run()
    fr.text = check_plain("AI 630 Responsible AI, LUMS")
    fr.font.name = "Calibri"
    fr.font.size = Pt(10)
    fr.font.color.rgb = rgb(HEX_GRAY)

    ntb = slide.shapes.add_textbox(Inches(8.50), Inches(7.08), Inches(1.00), Inches(0.28))
    np_p = ntb.text_frame.paragraphs[0]
    np_p.alignment = PP_ALIGN.RIGHT
    nr = np_p.add_run()
    nr.text = check_plain(str(slide_num))
    nr.font.name = "Calibri"
    nr.font.size = Pt(10)
    nr.font.color.rgb = rgb(HEX_GRAY)


def fill_bullet_placeholder(ph, bullets, font_pt=20, space_pt=10):
    tf = ph.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = 0
        p.space_after = Pt(space_pt)
        r = p.add_run()
        r.text = b
        r.font.name = "Calibri"
        r.font.size = Pt(font_pt)
        r.font.color.rgb = rgb(HEX_TEXT)


def add_bulleted_textbox(slide, x, y, w, h, bullets, font_pt=17.5, space_pt=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_pt)
        _set_bullet_char(p, "•")
        r = p.add_run()
        r.text = b
        r.font.name = "Calibri"
        r.font.size = Pt(font_pt)
        r.font.color.rgb = rgb(HEX_TEXT)


def add_plain_table(slide, x, y, w, h, headers, rows, col_w, font_pt=12.5):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = shape.table
    for j, frac in enumerate(col_w):
        tbl.columns[j].width = Inches(w * frac)

    for j, h_text in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(HEX_TBL_HDR)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = "Calibri"
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)

    for i, row in enumerate(rows):
        bg = HEX_TBL_ROW1 if i % 2 == 0 else HEX_TBL_ROW2
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(bg)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Calibri"
            r.font.size = Pt(font_pt - 0.5)
            r.font.bold = j == 0
            r.font.color.rgb = rgb(HEX_TEXT)


def add_handmade_diagram_pptx(slide):
    """Simple hand-made looking PowerPoint rectangles and block arrows on Slide 3."""
    def sbox(x, y, w, h, lines, fill_hex):
        sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill_hex)
        sh.line.color.rgb = rgb(HEX_TITLE)
        sh.line.width = Pt(1.25)
        tf = sh.text_frame
        tf.word_wrap = True
        for k, ln in enumerate(lines):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = check_plain(ln)
            r.font.name = "Calibri"
            r.font.size = Pt(12.5 if k == 0 else 11.5)
            r.font.bold = k == 0
            r.font.color.rgb = rgb(HEX_TEXT)

    def rarrow(x, y, w=0.38, h=0.26):
        ar = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        ar.fill.solid()
        ar.fill.fore_color.rgb = rgb(HEX_LINE)
        ar.line.color.rgb = rgb(HEX_TITLE)
        ar.line.width = Pt(0.75)

    sbox(0.50, 1.85, 1.75, 1.25, ["Card Stream", "100,000 rows", "2.06 pct fraud"], HEX_TBL_ROW2)
    rarrow(2.32, 2.34)
    sbox(2.77, 1.45, 2.15, 0.95, ["LightGBM Scorer", "Calibrated risk score"], HEX_BOX_BLUE)
    sbox(2.77, 2.55, 2.15, 0.95, ["CreditNet Sensor", "20 dropout passes"], HEX_BOX_BLUE)
    rarrow(4.99, 2.34)
    sbox(5.44, 1.80, 1.80, 1.35, ["Dual Safety Gate", "Margin check", "Spread check"], HEX_TBL_ROW1)
    rarrow(7.31, 1.82)
    rarrow(7.31, 2.86)
    sbox(7.76, 1.42, 1.74, 0.98, ["Fast Path 90.1 pct", "1.15 ms on CPU"], HEX_BOX_GRN)
    sbox(7.76, 2.55, 1.74, 0.98, ["Gemini Audit 9.9 pct", "Score blind brief"], HEX_BOX_ORG)


def build_pptx(output_path: str):
    prs = Presentation()  # Native 10.0 x 7.5 in (4:3) PowerPoint 2007/2010 Office Theme

    for idx, s in enumerate(SLIDES, start=1):
        lay = s["layout"]

        if lay == "title":
            slide = prs.slides.add_slide(prs.slide_layouts[0])
            t_ph = slide.shapes.title
            t_ph.left, t_ph.top, t_ph.width, t_ph.height = Inches(0.75), Inches(1.55), Inches(8.50), Inches(1.85)
            tf = t_ph.text_frame
            tf.clear()
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = s["title"]
            r.font.name = "Calibri"
            r.font.size = Pt(34)
            r.font.bold = True
            r.font.color.rgb = rgb(HEX_TITLE)

            line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.50), Inches(3.55), Inches(7.00), Inches(0.03))
            line.fill.solid()
            line.fill.fore_color.rgb = rgb(HEX_LINE)
            line.line.fill.background()

            sub = slide.placeholders[1]
            sub.left, sub.top, sub.width, sub.height = Inches(1.00), Inches(3.85), Inches(8.00), Inches(2.50)
            stf = sub.text_frame
            stf.clear()
            stf.word_wrap = True
            for k, sln in enumerate(s["subtitle_lines"]):
                sp = stf.paragraphs[0] if k == 0 else stf.add_paragraph()
                sp.alignment = PP_ALIGN.CENTER
                sp.space_after = Pt(10)
                sr = sp.add_run()
                sr.text = sln
                sr.font.name = "Calibri"
                sr.font.size = Pt(18 if k == 1 else 16)
                sr.font.bold = k == 1
                sr.font.color.rgb = rgb(HEX_TEXT if k == 1 else HEX_GRAY)

            add_speaker_notes(slide, s["notes"])
            continue

        elif lay == "bullets":
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            style_plain_title_and_footer(slide, s["title"], idx)
            body = slide.placeholders[1]
            body.left, body.top, body.width, body.height = Inches(0.55), Inches(1.45), Inches(8.90), Inches(5.30)
            fill_bullet_placeholder(body, s["bullets"], font_pt=20, space_pt=14)

        elif lay == "solution_diagram":
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            style_plain_title_and_footer(slide, s["title"], idx)
            add_handmade_diagram_pptx(slide)
            add_bulleted_textbox(slide, 0.55, 3.85, 8.90, 3.00, s["bullets"], font_pt=18.5, space_pt=10)

        elif lay == "full_table":
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            style_plain_title_and_footer(slide, s["title"], idx)
            add_plain_table(slide, 0.50, 1.50, 9.00, 5.10, s["headers"], s["rows"], s["col_w"], font_pt=13.5)

        elif lay == "two_col_table":
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            style_plain_title_and_footer(slide, s["title"], idx)

            lh = slide.shapes.add_textbox(Inches(0.50), Inches(1.38), Inches(4.40), Inches(0.40))
            lr = lh.text_frame.paragraphs[0].add_run()
            lr.text = s["left_hdr"]
            lr.font.name, lr.font.size, lr.font.bold, lr.font.color.rgb = "Calibri", Pt(19), True, rgb(HEX_TITLE)
            add_bulleted_textbox(slide, 0.50, 1.82, 4.40, 4.90, s["left_bullets"], font_pt=16.5, space_pt=10)

            rh = slide.shapes.add_textbox(Inches(5.15), Inches(1.38), Inches(4.35), Inches(0.40))
            rr = rh.text_frame.paragraphs[0].add_run()
            rr.text = s["right_hdr"]
            rr.font.name, rr.font.size, rr.font.bold, rr.font.color.rgb = "Calibri", Pt(19), True, rgb(HEX_TITLE)
            add_plain_table(slide, 5.15, 1.88, 4.35, 2.75, s["headers"], s["rows"], s["col_w"], font_pt=12.5)

        elif lay == "two_col":
            slide = prs.slides.add_slide(prs.slide_layouts[4])
            style_plain_title_and_footer(slide, s["title"], idx)

            h1, c1, h2, c2 = slide.placeholders[1], slide.placeholders[2], slide.placeholders[3], slide.placeholders[4]
            h1.left, h1.top, h1.width, h1.height = Inches(0.50), Inches(1.35), Inches(4.35), Inches(0.45)
            h2.left, h2.top, h2.width, h2.height = Inches(5.15), Inches(1.35), Inches(4.35), Inches(0.45)
            c1.left, c1.top, c1.width, c1.height = Inches(0.50), Inches(1.85), Inches(4.35), Inches(4.95)
            c2.left, c2.top, c2.width, c2.height = Inches(5.15), Inches(1.85), Inches(4.35), Inches(4.95)

            for h_ph, h_txt in [(h1, s["left_hdr"]), (h2, s["right_hdr"])]:
                h_ph.text_frame.clear()
                r = h_ph.text_frame.paragraphs[0].add_run()
                r.text = h_txt
                r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Calibri", Pt(19), True, rgb(HEX_TITLE)

            fill_bullet_placeholder(c1, s["left_bullets"], font_pt=17.5, space_pt=11)
            fill_bullet_placeholder(c2, s["right_bullets"], font_pt=17.5, space_pt=11)

        elif lay == "table_and_chart":
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            style_plain_title_and_footer(slide, s["title"], idx)
            add_plain_table(slide, 0.50, 1.32, 9.00, 2.85, s["headers"], s["rows"], s["col_w"], font_pt=11.5)
            slide.shapes.add_picture(os.path.join(CHART_DIR, s["chart"]), Inches(0.65), Inches(4.30), width=Inches(8.70))

        elif lay == "chart_and_bullets":
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            style_plain_title_and_footer(slide, s["title"], idx)
            slide.shapes.add_picture(os.path.join(CHART_DIR, s["chart"]), Inches(0.65), Inches(1.32), width=Inches(8.70))
            add_bulleted_textbox(slide, 0.55, 4.22, 8.90, 2.65, s["bullets"], font_pt=17.5, space_pt=8)

        elif lay == "llm_plain":
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            style_plain_title_and_footer(slide, s["title"], idx)
            add_plain_table(slide, 0.50, 1.40, 4.65, 2.85, s["headers"], s["rows"], s["col_w"], font_pt=11.2)
            slide.shapes.add_picture(os.path.join(CHART_DIR, s["chart"]), Inches(5.25), Inches(1.35), width=Inches(4.25))
            add_bulleted_textbox(slide, 0.55, 4.55, 8.90, 2.25, s["bullets"], font_pt=18.0, space_pt=9)

        elif lay == "chart_left_bullets_right":
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            style_plain_title_and_footer(slide, s["title"], idx)
            slide.shapes.add_picture(os.path.join(CHART_DIR, s["chart"]), Inches(0.45), Inches(1.65), width=Inches(4.45))
            add_bulleted_textbox(slide, 5.05, 1.60, 4.45, 5.00, s["bullets"], font_pt=17.5, space_pt=12)

        add_speaker_notes(slide, s["notes"])

    # Fix python-pptx bug: add required <p:notesMasterIdLst> to presentation.xml so Apple Keynote imports cleanly
    notes_master_rel = next(
        (rel for rel in prs.part.rels.values() if rel.reltype == RT.NOTES_MASTER),
        None,
    )
    if notes_master_rel is not None and prs._element.find(qn("p:notesMasterIdLst")) is None:
        nm_lst = OxmlElement("p:notesMasterIdLst")
        nm_id = OxmlElement("p:notesMasterId")
        nm_id.set(qn("r:id"), notes_master_rel.rId)
        nm_lst.append(nm_id)
        sld_master_lst = prs._element.sldMasterIdLst
        ins_idx = list(prs._element).index(sld_master_lst) + 1 if sld_master_lst is not None else 0
        prs._element.insert(ins_idx, nm_lst)

    prs.save(output_path)
    print(f"✅ Saved plain hand-made 2009/2010 PowerPoint (with Speaker Notes) to: {output_path}")


# ==============================================================================
# STEP 3: MATCHING CLEAN SLIDE-SHOW PDF (4:3, 720x540 PT — NO SPEAKER NOTES SHOWN)
# ==============================================================================
W_PT, H_PT = 720.0, 540.0


def px(in_val: float) -> float:
    return in_val * 72.0


def py(in_top: float, h_in: float = 0.0) -> float:
    return H_PT - (in_top + h_in) * 72.0


def pdf_header_footer(c, title_text: str, slide_num: int):
    c.setFillColor(rl_colors.white)
    c.rect(0, 0, W_PT, H_PT, fill=1, stroke=0)

    c.setFont("Helvetica-Bold", 22)
    c.setFillColor(rlc(HEX_TITLE))
    c.drawString(px(0.50), py(0.52, 0.30), title_text)

    c.setFillColor(rlc(HEX_LINE))
    c.rect(px(0.50), py(1.12, 0.02), px(9.00), px(0.02), fill=1, stroke=0)

    c.setFont("Helvetica", 9.5)
    c.setFillColor(rlc(HEX_GRAY))
    c.drawString(px(0.50), py(7.08, 0.16), "AI 630 Responsible AI, LUMS")
    c.drawRightString(px(9.50), py(7.08, 0.16), str(slide_num))


def pdf_bullets(c, x_in, y_in, w_in, bullets, font_pt=15.5, gap_pt=10.0):
    x = px(x_in)
    cur_y = H_PT - px(y_in) - font_pt
    max_ch = max(24, int((w_in * 72.0 - 18) / (font_pt * 0.50)))
    for b in bullets:
        lines = textwrap.wrap(b, width=max_ch)
        for li, ln in enumerate(lines):
            if li == 0:
                c.setFont("Helvetica-Bold", font_pt)
                c.setFillColor(rlc(HEX_TITLE))
                c.drawString(x, cur_y, "•")
            c.setFont("Helvetica", font_pt)
            c.setFillColor(rl_colors.black)
            c.drawString(x + 15, cur_y, ln)
            cur_y -= font_pt * 1.32
        cur_y -= gap_pt


def pdf_table(c, x_in, y_in, w_in, h_in, headers, rows, col_w, font_pt=10.5):
    n_rows = len(rows) + 1
    rh = (h_in * 72.0) / n_rows
    x0 = px(x_in)
    y_top = H_PT - px(y_in)
    cws = [f * w_in * 72.0 for f in col_w]

    cx = x0
    for j, h_text in enumerate(headers):
        c.setFillColor(rlc(HEX_TBL_HDR))
        c.setStrokeColor(rl_colors.white)
        c.setLineWidth(1.0)
        c.rect(cx, y_top - rh, cws[j], rh, fill=1, stroke=1)
        c.setFillColor(rl_colors.white)
        c.setFont("Helvetica-Bold", font_pt)
        if j == 0:
            c.drawString(cx + 6, y_top - rh / 2 - font_pt * 0.35, h_text)
        else:
            c.drawCentredString(cx + cws[j] / 2, y_top - rh / 2 - font_pt * 0.35, h_text)
        cx += cws[j]

    for i, row in enumerate(rows):
        ry = y_top - (i + 2) * rh
        bg = rlc(HEX_TBL_ROW1 if i % 2 == 0 else HEX_TBL_ROW2)
        cx = x0
        for j, val in enumerate(row):
            c.setFillColor(bg)
            c.setStrokeColor(rl_colors.white)
            c.setLineWidth(1.0)
            c.rect(cx, ry, cws[j], rh, fill=1, stroke=1)
            c.setFillColor(rl_colors.black)
            fn = "Helvetica-Bold" if j == 0 else "Helvetica"
            fsz = font_pt - 0.5
            c.setFont(fn, fsz)
            sval = str(val)
            max_ch = max(10, int((cws[j] - 10) / (fsz * 0.51)))
            wrapped = textwrap.wrap(sval, width=max_ch)[:2]
            if len(wrapped) <= 1:
                if j == 0:
                    c.drawString(cx + 6, ry + rh / 2 - fsz * 0.35, sval)
                else:
                    c.drawCentredString(cx + cws[j] / 2, ry + rh / 2 - fsz * 0.35, sval)
            else:
                c.drawString(cx + 6, ry + rh / 2 + 1.5, wrapped[0])
                c.drawString(cx + 6, ry + rh / 2 - fsz + 0.5, wrapped[1])
            cx += cws[j]


def pdf_diagram(c):
    def dbox(x, y, w, h, lines, fill_hex):
        c.setFillColor(rlc(fill_hex))
        c.setStrokeColor(rlc(HEX_TITLE))
        c.setLineWidth(1.1)
        c.rect(px(x), py(y, h), px(w), px(h), fill=1, stroke=1)
        total_h = len(lines) * 13.0
        start_y = py(y, h / 2) + total_h / 2 - 10.0
        for k, ln in enumerate(lines):
            c.setFont("Helvetica-Bold" if k == 0 else "Helvetica", 10.2 if k == 0 else 9.4)
            c.setFillColor(rl_colors.black)
            c.drawCentredString(px(x + w / 2), start_y - k * 13.0, ln)

    def darrow(x1, y1, x2, y2):
        c.setStrokeColor(rlc(HEX_LINE))
        c.setLineWidth(2.0)
        c.line(px(x1), py(y1), px(x2), py(y2))
        c.setFillColor(rlc(HEX_LINE))
        p = c.beginPath()
        p.moveTo(px(x2), py(y2))
        p.lineTo(px(x2) - 6, py(y2) + 4)
        p.lineTo(px(x2) - 6, py(y2) - 4)
        p.close()
        c.drawPath(p, fill=1, stroke=0)

    dbox(0.50, 1.85, 1.75, 1.25, ["Card Stream", "100,000 rows", "2.06 pct fraud"], HEX_TBL_ROW2)
    darrow(2.28, 2.47, 2.74, 2.47)
    dbox(2.77, 1.45, 2.15, 0.95, ["LightGBM Scorer", "Calibrated risk score"], HEX_BOX_BLUE)
    dbox(2.77, 2.55, 2.15, 0.95, ["CreditNet Sensor", "20 dropout passes"], HEX_BOX_BLUE)
    darrow(4.95, 2.47, 5.41, 2.47)
    dbox(5.44, 1.80, 1.80, 1.35, ["Dual Safety Gate", "Margin check", "Spread check"], HEX_TBL_ROW1)
    darrow(7.27, 2.00, 7.73, 2.00)
    darrow(7.27, 2.98, 7.73, 2.98)
    dbox(7.76, 1.42, 1.74, 0.98, ["Fast Path 90.1 pct", "1.15 ms on CPU"], HEX_BOX_GRN)
    dbox(7.76, 2.55, 1.74, 0.98, ["Gemini Audit 9.9 pct", "Score blind brief"], HEX_BOX_ORG)


def build_pdf(output_path: str):
    c = rl_canvas.Canvas(output_path, pagesize=(W_PT, H_PT))

    for idx, s in enumerate(SLIDES, start=1):
        lay = s["layout"]

        if lay == "title":
            c.setFillColor(rl_colors.white)
            c.rect(0, 0, W_PT, H_PT, fill=1, stroke=0)
            c.setFont("Helvetica-Bold", 25)
            c.setFillColor(rlc(HEX_TITLE))
            t_lines = textwrap.wrap(s["title"], width=38)
            for ti, tln in enumerate(t_lines):
                c.drawCentredString(W_PT / 2, py(1.95 + ti * 0.50), tln)

            c.setFillColor(rlc(HEX_LINE))
            c.rect(px(1.50), py(3.45, 0.03), px(7.00), px(0.03), fill=1, stroke=0)

            for k, sln in enumerate(s["subtitle_lines"]):
                c.setFont("Helvetica-Bold" if k == 1 else "Helvetica", 13.5 if k == 1 else 12.5)
                c.setFillColor(rl_colors.black if k == 1 else rlc(HEX_GRAY))
                c.drawCentredString(W_PT / 2, py(4.05 + k * 0.46), sln)
            c.showPage()
            continue

        pdf_header_footer(c, s["title"], idx)

        if lay == "bullets":
            pdf_bullets(c, 0.55, 1.55, 8.90, s["bullets"], font_pt=16.0, gap_pt=12.0)

        elif lay == "solution_diagram":
            pdf_diagram(c)
            pdf_bullets(c, 0.55, 3.92, 8.90, s["bullets"], font_pt=14.8, gap_pt=9.0)

        elif lay == "full_table":
            pdf_table(c, 0.50, 1.50, 9.00, 5.05, s["headers"], s["rows"], s["col_w"], font_pt=10.8)

        elif lay == "two_col_table":
            c.setFont("Helvetica-Bold", 15.0)
            c.setFillColor(rlc(HEX_TITLE))
            c.drawString(px(0.50), py(1.58), s["left_hdr"])
            c.drawString(px(5.15), py(1.58), s["right_hdr"])
            pdf_bullets(c, 0.50, 1.88, 4.40, s["left_bullets"], font_pt=13.5, gap_pt=9.0)
            pdf_table(c, 5.15, 1.88, 4.35, 2.75, s["headers"], s["rows"], s["col_w"], font_pt=10.5)

        elif lay == "two_col":
            c.setFont("Helvetica-Bold", 15.5)
            c.setFillColor(rlc(HEX_TITLE))
            c.drawString(px(0.50), py(1.60), s["left_hdr"])
            c.drawString(px(5.15), py(1.60), s["right_hdr"])
            pdf_bullets(c, 0.50, 1.92, 4.35, s["left_bullets"], font_pt=14.0, gap_pt=10.0)
            pdf_bullets(c, 5.15, 1.92, 4.35, s["right_bullets"], font_pt=14.0, gap_pt=10.0)

        elif lay == "table_and_chart":
            pdf_table(c, 0.50, 1.32, 9.00, 2.80, s["headers"], s["rows"], s["col_w"], font_pt=10.0)
            c.drawImage(ImageReader(os.path.join(CHART_DIR, s["chart"])), px(0.65), py(4.25, 2.55), width=px(8.70), height=px(2.55), preserveAspectRatio=True)

        elif lay == "chart_and_bullets":
            c.drawImage(ImageReader(os.path.join(CHART_DIR, s["chart"])), px(0.65), py(1.30, 2.72), width=px(8.70), height=px(2.72), preserveAspectRatio=True)
            pdf_bullets(c, 0.55, 4.22, 8.90, s["bullets"], font_pt=14.2, gap_pt=8.0)

        elif lay == "llm_plain":
            pdf_table(c, 0.50, 1.42, 4.65, 2.75, s["headers"], s["rows"], s["col_w"], font_pt=9.8)
            c.drawImage(ImageReader(os.path.join(CHART_DIR, s["chart"])), px(5.25), py(1.36, 2.85), width=px(4.25), height=px(2.85), preserveAspectRatio=True)
            pdf_bullets(c, 0.55, 4.55, 8.90, s["bullets"], font_pt=14.5, gap_pt=9.0)

        elif lay == "chart_left_bullets_right":
            c.drawImage(ImageReader(os.path.join(CHART_DIR, s["chart"])), px(0.45), py(1.65, 3.20), width=px(4.45), height=px(3.20), preserveAspectRatio=True)
            pdf_bullets(c, 5.05, 1.65, 4.45, s["bullets"], font_pt=14.2, gap_pt=11.0)

        c.showPage()

    c.save()
    print(f"✅ Saved matching clean Slide Show PDF (without speaker notes) to: {output_path}")


def main():
    try:
        validate_everything()
        build_plain_2009_charts()
        pptx_out = os.path.join(REPO_ROOT, "Trust_Aware_ML_Full_Presentation.pptx")
        pdf_out = os.path.join(REPO_ROOT, "Trust_Aware_ML_Full_Presentation.pdf")
        build_pptx(pptx_out)
        build_pdf(pdf_out)
    finally:
        shutil.rmtree(CHART_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
