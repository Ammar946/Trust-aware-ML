# 🛡️ Trust-Aware Machine Learning for Credit Card Fraud Detection

> **LUMS MS AI (Responsible AI — AI 630) | SBASSE**  
> **Authors**: Muhammad Ammar, Hammad Ahmad, Muhammad Rizwan, Muhammad Daud, Sarmad Ali  
> 📄 **Final Research Paper**: [**`Trust_Aware_Fraud_Detection_Final_Paper.pdf`**](Trust_Aware_Fraud_Detection_Final_Paper.pdf) ([**`acm_paper_template.tex`**](acm_paper_template.tex))  
> 📊 **Full Project Presentation**: [**`Trust_Aware_ML_Full_Presentation.pptx`**](Trust_Aware_ML_Full_Presentation.pptx) · [**`Trust_Aware_ML_Full_Presentation.pdf`**](Trust_Aware_ML_Full_Presentation.pdf)  
> 📖 **Technical Guide & Cheat Sheet**: [**`PROJECT_COMPREHENSIVE_GUIDE.md`**](PROJECT_COMPREHENSIVE_GUIDE.md) · [**`NUMBERS_AND_FIGURES_CHEATSHEET.md`**](NUMBERS_AND_FIGURES_CHEATSHEET.md)

---

## 🎯 Overview & Headline Findings

Machine learning models deployed in payment authorization gateways face a critical Responsible AI trade-off: deterministic tabular classifiers satisfy `<50 ms` SLAs but fail silently on unfamiliar fraud patterns under severe class imbalance (**2.06% fraud prevalence**), while Large Language Models (`~1.43 s/call`) are too slow to score 100% of traffic.

We design, implement, and benchmark an **Uncertainty-Gated Hybrid Cascade**:
- **System-1 Fast Path (`90.14%` traffic, `90.08% ± 0.20%` across 5 seeds)**: Pairs calibrated `LightGBM` risk scoring with $20$-pass Monte Carlo Dropout (`CreditNet`) in **`1.15 ms`** single-transaction CPU latency (`0.029 ms` batch-amortized), reducing automated-slice ECE to **`0.0049`**, raising F1 from `0.2344` to **`0.2500`**, and intercepting `62` silent false negatives.
- **Orthogonal Dual Uncertainty Gate (`AURC = 0.0153`)**: Combines aleatoric margin ($|p(x) - 0.08| \ge 0.03$) and epistemic variance ($\sigma_{\text{MC}}(x) \le 0.0880$), capturing nearly disjoint failure modes (`9.7%` trigger overlap across `1,647` escalated cases).
- **Prior-Shift Calibration Resolution**: Proves that `pos_weight` induces an upward logit shift causing Temperature Scaling to learn $T = 0.76 < 1$ (whereas unweighted BCE yields $T = 1.03 > 1$), and shows Platt Scaling slashes `CreditNet` ECE by **99.6%** (`0.2335 → 0.0010`).
- **System-2 De-Anchored LLM Auditing (`gemini-3.5-flash-lite`)**: Paired live audits ($N = 40$) uncover **50%-boundary base-rate anchoring** (`F1 = 0.0870`) and **numeric score echoing** ($r = 1.00$). Withholding System-1's numeric score via **score-blind base-rate-calibrated** briefs breaks echoing ($r = 0.34$), raising ambiguous-slice fraud recall from `33.3%` to **`93.3%`** and lifting hybrid F1 to **`0.5600`** (`ROC-AUC = 0.6080`).

---

## 🏗️ Repository Structure

```text
Trust-aware-ML/
├── acm_paper_template.tex                     # Full 8-page ACM sigconf LaTeX source
├── Trust_Aware_Fraud_Detection_Final_Paper.pdf# Compiled 8-page final research paper
├── Trust_Aware_ML_Full_Presentation.pptx      # Editable 13-slide full project presentation
├── Trust_Aware_ML_Full_Presentation.pdf       # Matching vector PDF full project presentation
├── architecture.png                           # Figure 1 two-tier cascade diagram
├── streamlit_app.py                           # 4-view interactive dashboard & live Gemini auditor
├── PROJECT_COMPREHENSIVE_GUIDE.md             # Deep-dive technical handbook & defense FAQs
├── NUMBERS_AND_FIGURES_CHEATSHEET.md          # Verified empirical metrics & tables reference
├── requirements.txt                           # Python dependencies
├── data/
│   ├── credit_card_fraud_detection_2026.csv   # Primary 100,000-tx chronological dataset (2.06% fraud)
│   └── Credit risk assesment.csv              # Auxiliary credit risk dataset
├── src/
│   ├── data_2026.py                           # Chronological split (Jan-Aug / Sep-Oct / Nov-Dec) & preprocessing
│   ├── data.py                                # Generic 3-way stratified & temporal loader
│   ├── models/                                # CreditNet MLP with Dropout & weighted BCE trainer
│   ├── calibration/                           # Binary ECE, Class-Conditional ECE, Brier & Temperature Scaling
│   ├── uncertainty/                           # MC Dropout sampling, Shannon entropy & Mutual Information
│   ├── selective/                             # UncertaintyGatedCascade, DualGatedTrustPolicy & Cost Matrix
│   ├── system2/                               # Tabular-to-Text serializer (score-blind) & Gemini/OpenAI auditor
│   └── visualization/                         # Publication-ready Reliability, Risk-Coverage & Cost curves
├── experiments/
│   ├── run_audit_fixed_benchmark.py           # Main reproducible hybrid cascade benchmark
│   ├── run_rigor_ablations.py                 # 5-seed stability, gate overlap, Platt & Sys-2 combiner ablations
│   ├── run_gemini_auditor_benchmark.py        # Live 40-case Gemini 3.5 Flash Lite runner & de-anchoring analyzer
│   ├── verify_short_paper.py                  # Independent verification, paired bootstrap CIs & latency audit
│   ├── generate_paper_figures.py              # Publication figure generator (Fig. 1 & Fig. 3)
│   └── results_2026/                          # Verified JSON summaries, paired LLM CSV logs & figures
├── scripts/
│   ├── run_experiments.py                     # CLI runner for calibration, uncertainty & cost-optimization plots
│   └── build_full_presentation.py             # Reproducible 13-slide PPTX & PDF presentation generator
├── notebooks/
│   └── 01_trust_aware_pipeline.ipynb          # Interactive walkthrough notebook
├── tests/                                     # Unit tests for calibration, cascade routing & auditor fallbacks
└── docs/
    └── milestones/                            # Archived earlier course deliverables (Short Paper, Brief, Slides)
```

---

## 🚀 Quickstart

1. **Create Virtual Environment & Install Dependencies**:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   # macOS note: LightGBM requires OpenMP (`brew install libomp`, or prefix commands with
   # DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.13/site-packages/torch/lib)
   ```

2. **Run Unit Tests**:
   ```bash
   .venv/bin/python -m unittest discover -s tests -v
   ```

3. **Reproduce Main Benchmark, Rigor Ablations & Verification Suite**:
   ```bash
   .venv/bin/python experiments/run_audit_fixed_benchmark.py
   .venv/bin/python experiments/run_rigor_ablations.py
   .venv/bin/python experiments/verify_short_paper.py
   ```

4. **Analyze (or Run Live with `.env` `GEMINI_API_KEY`) System-2 Gemini De-Anchoring**:
   ```bash
   .venv/bin/python experiments/run_gemini_auditor_benchmark.py --analyze-cached
   ```

5. **Launch Interactive Streamlit Dashboard**:
   ```bash
   .venv/bin/streamlit run streamlit_app.py
   ```
