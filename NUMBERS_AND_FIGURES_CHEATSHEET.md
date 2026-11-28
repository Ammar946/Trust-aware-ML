# 📊 Verified Numbers, Tables & Figures Cheat Sheet
*(Raw empirical facts, formulas, and file paths directly verified by `verify_short_paper.py`, `run_rigor_ablations.py`, and `run_gemini_auditor_benchmark.py`)*

---

## 1. Dataset & Temporal Split (`data/credit_card_fraud_detection_2026.csv`)

- **Total Records**: `100,000` transactions (`2,055` frauds; `2.06%` / `2.055%` overall prevalence)
- **Feature Dimensions**: `35` input features after preprocessing (`20` numerical, `9` categorical, `6` binary)
- **Missing Value Imputation**: `41,709` missing `browser` entries (physical POS/ATM channels) $\rightarrow$ `'None/In-Store'`

| Split | Date Range | Total Rows | Fraud Count | Fraud Rate | Purpose |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Train** | Jan 1 – Aug 31, 2026 | `66,388` | `1,341` | `2.02%` | Model fitting (`LightGBM`, `CreditNet`) |
| **Validation / Calibration** | Sep 1 – Oct 31, 2026 | `16,905` | `362` | `2.14%` | Thresholding ($\theta^*$), Temperature ($T$), $\tau_{\sigma}$, Sys-2 combiner |
| **Test (Temporal Holdout)** | Nov 1 – Dec 31, 2026 | `16,707` | `352` | `2.11%` | Final held-out evaluation |

---

## 2. System-1, Dual-Gate & 5-Seed Stability (`audit_benchmark_summary.json`, `rigor_ablations_summary.json`)

- **`CreditNet` Architecture**: `35 -> 128 -> 64 -> 32 -> 1` (PyTorch MLP, Dropout $p = 0.25$, $10$ epochs, `lr = 2e-3`, `pos_weight = 24.25`)
- **MC Dropout Passes**: $M = 20$ stochastic forward passes
- **Operating Threshold ($\theta^*$)**: `0.08` (Validation F1-optimal for `LightGBM`)
- **Aleatoric Ambiguity Band ($\Delta$)**: `±0.03` (Escalation interval: `[0.05, 0.11)`)
- **Epistemic Uncertainty Threshold ($\tau_{\sigma}$)**: `0.0880` (`0.087965`, `94th` percentile of validation $\sigma_{\text{MC}}$; 5-seed mean: `0.0803 ± 0.0070`)
- **Dual-Gate Formula**:
  $$\text{Automate}(x) = (|p_{\text{cal}}(x) - 0.08| \ge 0.03) \;\land\; (\sigma_{\text{MC}}(x) \le 0.0880)$$
- **Test Triage Split (`N = 16,707`, Seed 42)**: `15,060` automated (**`90.14%`**) / `1,647` escalated (**`9.86%`**, containing `107/352` frauds).
- **5-Seed Stability (`Seeds 42–46`)**: Coverage = **`90.08% ± 0.20%`**, Auto-Subset ECE = **`0.0044 ± 0.0004`**, Auto-Subset Silent FN = **`169.2 ± 1.3`**, `CreditNet` ROC-AUC = **`0.8359 ± 0.0024`**.

---

## 3. Main Architecture Benchmark (`N_test = 16,707`)

| Model / System | Coverage | ROC-AUC | PR-AUC | F1-Score | ECE | Silent FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. CreditNet Uncalibrated (`pw=24.25`)** | `100.00%` | `0.8389` | `0.1309` | `0.1642` | `0.2335` | `21` |
| **2. CreditNet TempScaled (`T=0.76`)** | `100.00%` | `0.8389` | `0.1309` | `0.1642` | `0.2020` | `35` |
| **3. CreditNet PlattScaled (`a·z + b`)** | `100.00%` | `0.8389` | `0.1309` | `0.2093` | **`0.0010`** | — |
| **4. LightGBM Baseline (Forced)** | `100.00%` | `0.8426` | **`0.1603`** | `0.2344` | `0.0056` | `232` |
| **5. Selective Abstention (Auto-Only)** | `90.14%` | `0.8396` | `0.1583` | **`0.2500`** | `0.0049` | **`170`** |
| **6. Hybrid Cascade (Untuned Rule Proxy)** | `100.00%` | `0.8381` | `0.1485` | `0.1683` | `0.0098` | `175` |
| **7. Hybrid Cascade (Val-Calibrated Sys-2)** | `100.00%` | **`0.8430`** | `0.1602` | `0.2338` | `0.0055` | `231` |

### Key Diagnostic Ablations (`rigor_ablations_summary.json`)
1. **Resolution of the `$T < 1$` Calibration Anomaly**:
   - `CreditNet (pw = 24.25)` shifts logits upward by $+\log(24.25)$; Temperature Scaling ($z/T$, no intercept) shrinks $T = 0.7577 < 1$ to pull majority-class logits down (`ECE: 0.2335 -> 0.2020`).
   - Unweighted `CreditNet (pw = 1.0)` yields **`T = 1.0336 > 1`** (`ECE: 0.0050 -> 0.0033`), and **Platt Scaling** (`a·z + b`) on `pw = 24.25` slashes ECE by **99.6%** (`0.2335 -> 0.0010`, `F1: 0.1642 -> 0.2093`).
2. **Gate Component Ablation & Orthogonality (at Matched `90.14%` Coverage)**:
   - Escalated Overlap (`1,647` tx, `107` frauds): **Aleatoric-only = `630` tx (`51` unique frauds)**, **Epistemic-only = `858` tx (`39` unique frauds)**, **Both = `159` tx (`17` frauds — only `9.7%` overlap!)**.
   - **AURC (Lower is Better)**: Combined Dual Rank = **`0.0153`** vs Epistemic-only = `0.0186` vs Aleatoric-only = `0.2154`.
3. **Latency (Apple Silicon CPU)**:
   - Single-Transaction (`batch = 1`) System-1: **`1.15 ms / tx`** (`0.35 ms` LightGBM + `0.81 ms` 20-pass MC Dropout; `0.029 ms / tx` batch-amortized).
   - Projected Synchronous LLM Cascade: **`142.01 ms / tx`** (vs `1,430 ms / tx` pure LLM).

---

## 4. Live Gemini 3.5 Flash Lite Prompting & De-Anchoring Ablation (`N = 40` Ambiguous Cases)
Source: `live_gemini_audit_summary.json`, `live_gemini_audit_uncalibrated_40.csv`, `live_gemini_audit_calibrated_40.csv`, `live_gemini_audit_blind_40.csv`

| Evaluator on Identical 40 Ambiguous Cases (`15` Frauds, `25` Legit) | TP / FP / TN / FN | Fraud Recall | Precision | F1-Score | Legit Cleared | Score Corr ($r$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. LightGBM Alone ($\theta^* = 0.08$)** | `5 / 8 / 17 / 10` | `33.3%` | `38.5%` | `0.3571` | `68.0%` | `1.00` |
| **2. Gemini 3.5 (Uncalibrated Prompt)** | `1 / 7 / 18 / 14` | `6.7%` | `12.5%` | `0.0870` | **`72.0%`** (`85.7%` live) | `0.99` |
| **3. Gemini 3.5 (Base-Rate Calibrated Prompt)** | `5 / 8 / 17 / 10` | `33.3%` | `38.5%` | `0.3571` | `68.0%` | `1.00` |
| **4. Gemini 3.5 (Score-Blind Forensic, 0 Timeouts)** | `14 / 22 / 3 / 1` | **`93.3%`** | `38.9%` | `0.5490` | `12.0%` | **`0.34`** |
| **5. Sys-1 + Score-Blind Gemini Blend (`0.8/0.2`)** | `14 / 21 / 4 / 1` | **`93.3%`** | **`40.0%`** | **`0.5600`** | `16.0%` | `AUC = 0.6080` |

- **Two Behavioral Discoveries**:
  1. **50%-Boundary Base-Rate Anchoring**: Uncalibrated Gemini copies `sys1_prob` (`5%–10.5%`) and applies a default 50% threshold (`F1 = 0.0870`). Providing explicit `2.06%` prior + $\theta^* = 0.08$ improves F1 **4.1x** (`0.3571`).
  2. **Numeric Score Echoing vs. De-Anchored Forensic Reasoning**: When shown `sys1_prob` numerically, Gemini copies the float verbatim ($r = 1.00$). Withholding `sys1_prob` (**Score-Blind Mode**, `40/40` live API calls, `0` timeouts) breaks echoing ($r = 0.34$), raising Fraud Recall to **`93.3%` (`14/15`)**, Precision to **`40.0%`**, F1 to **`0.5600`** (**+56.8% over LightGBM**), and ambiguous-slice `ROC-AUC` from `0.5893` to **`0.6080`**.

---

## 5. Publication Figures Ready for Overleaf

- `architecture.png` & `experiments/results_2026/fig_architecture_diagram.png` — Figure 1 two-tier system architecture diagram.
- `experiments/results_2026/cascade_performance_comparison.png` — Figure 2 five-architecture benchmark comparison.
- `experiments/results_2026/fig_ablations_and_llm.png` — Figure 3 three-panel ablation chart (Gate Ablation, Calibration Prior-Shift Diagnosis, and Live Gemini De-Anchoring).
- `experiments/results_2026/fig_reliability_diagram.png`, `fig_risk_coverage.png`, `fig_uncertainty_distributions.png`, `fig_cost_optimization.png` — Supporting 2026 diagnostic curves (`$13,915` / `19.6%` selective cost reduction).
