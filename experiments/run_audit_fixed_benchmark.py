"""
Audit-Ready Benchmark for the Uncertainty-Gated Fraud Detection Cascade.
Evaluates five system configurations on the strict chronological 2026 split:
1. CreditNet Uncalibrated (pos_weight)
2. CreditNet Temperature-Scaled (Guo et al., 2017)
3. LightGBM Baseline (Forced 100% Automation)
4. Selective Abstention (Dual-Gate Automated Subset Only)
5. Proposed Hybrid Cascade (System-1 + System-2 Contextual Auditor)
"""

import os
import sys
import time
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.data_2026 import load_and_preprocess_2026_data, prepare_temporal_datasets, create_dataloaders
from src.models.credit_net import CreditNet
from src.models.trainer import train_model
from src.calibration.temperature import fit_temperature_scaling
from src.calibration.metrics import binary_expected_calibration_error
from src.uncertainty.mc_dropout import mc_dropout_predict
from src.selective.cascade import UncertaintyGatedCascade, tune_dual_gate_thresholds
from src.system2.auditor import System2Auditor


def find_optimal_f1_threshold(y_true: np.ndarray, probs: np.ndarray):
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.05, 0.70, 66):
        f1 = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
    return best_t, best_f1


def compute_metrics(name: str, y_true: np.ndarray, probs: np.ndarray, thresh: float, cov: float = 1.0):
    preds = (probs >= thresh).astype(int)
    auc = roc_auc_score(y_true, probs)
    pr = average_precision_score(y_true, probs)
    f1 = f1_score(y_true, preds, zero_division=0)
    ece = binary_expected_calibration_error(y_true, probs)
    conf = np.maximum(probs, 1.0 - probs)
    silent_fn = int(np.sum((y_true == 1) & (preds == 0) & (conf >= 0.80)))
    return {
        "name": name,
        "roc_auc": float(auc),
        "pr_auc": float(pr),
        "f1": float(f1),
        "ece": float(ece),
        "silent_fn": silent_fn,
        "coverage": float(cov),
    }


def run_audit_benchmark():
    data_path = os.path.join(REPO_ROOT, "data", "credit_card_fraud_detection_2026.csv")
    output_dir = os.path.join(REPO_ROOT, "experiments", "results_2026")
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")

    print("=" * 85)
    print("🚀 AUDIT-READY UNCERTAINTY-GATED CASCADE BENCHMARK")
    print("=" * 85)

    # 1. Load & Split Data
    df = load_and_preprocess_2026_data(data_path)
    data = prepare_temporal_datasets(df)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    test_df = data["test_df"]

    torch.manual_seed(42)
    np.random.seed(42)
    loaders = create_dataloaders(data, batch_size=512)

    # 2. Train CreditNet (with pos_weight for ablation & MC Dropout epistemic uncertainty)
    torch.manual_seed(42)
    pos_weight = float(np.sum(y_train == 0) / max(1, np.sum(y_train == 1))) * 0.5
    mlp = CreditNet(input_dim=X_train.shape[1], hidden_dims=(128, 64, 32), dropout_rate=0.25)
    train_model(
        mlp, loaders["train"], loaders["val"],
        pos_weight=pos_weight, epochs=10, lr=2e-3, device=device, verbose=False
    )

    mlp.eval()
    with torch.no_grad():
        val_logits = mlp(torch.tensor(X_val, dtype=torch.float32)).numpy().ravel()
        test_logits = mlp(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()

    mlp_raw_probs = torch.sigmoid(torch.tensor(test_logits)).numpy()
    _, opt_T = fit_temperature_scaling(val_logits, y_val, device=device)
    mlp_temp_probs = torch.sigmoid(torch.tensor(test_logits) / opt_T).numpy()

    # 3. Train LightGBM (Primary System-1 Tabular Predictor)
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    lgb_clf.fit(X_train, y_train)
    lgb_val_probs = lgb_clf.predict_proba(X_val)[:, 1]

    t_inf0 = time.perf_counter()
    lgb_test_probs = lgb_clf.predict_proba(X_test)[:, 1]
    lgb_inf_time = time.perf_counter() - t_inf0

    opt_thresh, val_f1 = find_optimal_f1_threshold(y_val, lgb_val_probs)
    print(f"Optimal Val Threshold for LightGBM: {opt_thresh:.2f} (Val F1: {val_f1:.4f})")

    # 4. Compute MC Dropout Epistemic Uncertainty (strictly in Val -> Test order for seed parity)
    val_mc = mc_dropout_predict(mlp, torch.from_numpy(X_val).float(), n_samples=20, device=device)
    t_mc0 = time.perf_counter()
    test_mc = mc_dropout_predict(mlp, torch.from_numpy(X_test).float(), n_samples=20, device=device)
    mc_inf_time = time.perf_counter() - t_mc0

    sys1_total_time = lgb_inf_time + mc_inf_time
    sys1_ms_per_tx = (sys1_total_time / len(X_test)) * 1000.0

    # 5. Tune Dual Gate on Validation Set (~90% Automation Coverage)
    tau_sigma, best_band = tune_dual_gate_thresholds(
        val_probs=lgb_val_probs,
        val_epistemic_std=val_mc["std_epistemic"],
        decision_threshold=opt_thresh,
        epistemic_percentile=94.0,
        target_max_coverage=0.905,
    )

    # 6. Run Unified Hybrid Cascade on Test Set
    auditor = System2Auditor(model_name="heuristic-auditor")
    cascade = UncertaintyGatedCascade(
        sys1_model=lgb_clf,
        mc_model=mlp,
        decision_threshold=opt_thresh,
        ambiguity_band=best_band,
        tau_sigma=tau_sigma,
        sys2_blend_weight=0.35,
        sys2_auditor=auditor,
    )

    cascade_out = cascade.process_stream(
        X=X_test,
        df_records=test_df,
        mc_samples=20,
        device=device,
        precomputed_sys1_probs=lgb_test_probs,
        precomputed_epistemic_std=test_mc["std_epistemic"],
        precomputed_sys1_time=sys1_total_time,
    )

    automated_mask = cascade_out["automated_mask"]
    cascade_probs = cascade_out["final_probs"]
    coverage = cascade_out["coverage"]
    n_auto = cascade_out["n_automated"]
    n_esc = cascade_out["n_escalated"]
    sys2_sim_time = cascade_out["sys2_time"]

    # Measure true single-transaction (batch=1) latency
    single_lat = cascade.measure_single_tx_latency_ms(X_test, mc_samples=20, device=device)
    sys1_single_tx_ms = single_lat["sys1_single_tx_ms"]

    m1 = compute_metrics("1. CreditNet Uncalibrated (pw)", y_test, mlp_raw_probs, 0.50, 1.0)
    m2 = compute_metrics(f"2. CreditNet TempScaled (T={opt_T:.2f})", y_test, mlp_temp_probs, 0.50, 1.0)
    m3 = compute_metrics("3. LightGBM Baseline (Forced)", y_test, lgb_test_probs, opt_thresh, 1.0)
    m4 = compute_metrics(
        "4. Selective Abstention (Auto-Only)",
        y_test[automated_mask],
        lgb_test_probs[automated_mask],
        opt_thresh,
        coverage,
    )
    m5 = compute_metrics("5. Proposed Hybrid Cascade (Sys1+Sys2)", y_test, cascade_probs, opt_thresh, 1.0)

    print("\n" + "=" * 98)
    print(f"{'Model / Paradigm':<38} | {'ROC-AUC':<7} | {'PR-AUC':<7} | {'F1':<6} | {'ECE':<7} | {'SilentFN':<8} | {'Coverage'}")
    print("-" * 98)
    for m in [m1, m2, m3, m4, m5]:
        print(
            f"{m['name']:<38} | {m['roc_auc']:.4f}  | {m['pr_auc']:.4f}  | "
            f"{m['f1']:.4f} | {m['ece']:.4f}  | {m['silent_fn']:<8} | {m['coverage']*100:.2f}%"
        )
    print("=" * 98)

    esc_rate = 1.0 - coverage
    projected_sync_llm_ms = coverage * sys1_ms_per_tx + esc_rate * 1500.0
    projected_sync_llm_single_tx_ms = coverage * sys1_single_tx_ms + esc_rate * 1430.0
    measured_sim_ms = ((sys1_total_time + sys2_sim_time) / len(X_test)) * 1000.0

    print("\n⏱️  LATENCY & ESCALATION BREAKDOWN:")
    print(f"   - Automated by System-1 (LightGBM + MC Dropout): {n_auto:,} ({coverage*100:.2f}%)")
    print(f"   - Escalated to System-2:                         {n_esc:,} ({esc_rate*100:.2f}%)")
    print(f"   - System-1 Batch-Amortized Latency:              {sys1_ms_per_tx:.3f} ms/tx")
    print(f"   - System-1 Single-Transaction (batch=1) Latency: {sys1_single_tx_ms:.2f} ms/tx")
    print(f"   - End-to-End Measured Latency (Offline Proxy):   {measured_sim_ms:.3f} ms/tx")
    print(f"   - Projected Sync LLM Latency (Batch / 1.5s):     {projected_sync_llm_ms:.2f} ms/tx")
    print(f"   - Projected Sync LLM Latency (Single-Tx / 1.43s):{projected_sync_llm_single_tx_ms:.2f} ms/tx")

    # Save master JSON summary
    summary = {
        "dataset": "credit_card_fraud_detection_2026",
        "n_total": int(len(df)),
        "n_frauds_total": int(df["is_fraud"].sum()),
        "fraud_rate_total": float(df["is_fraud"].mean()),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "opt_T": float(opt_T),
        "opt_thresh": float(opt_thresh),
        "tau_sigma": float(tau_sigma),
        "ambiguity_band": float(best_band),
        "coverage": coverage,
        "escalation_rate": esc_rate,
        "n_auto": n_auto,
        "n_esc": n_esc,
        "sys1_ms_per_tx": float(sys1_ms_per_tx),
        "sys1_single_tx_ms": float(sys1_single_tx_ms),
        "scorer_single_tx_ms": float(single_lat["scorer_single_tx_ms"]),
        "mc_single_tx_ms": float(single_lat["mc_single_tx_ms"]),
        "measured_sim_ms_per_tx": float(measured_sim_ms),
        "projected_sync_llm_ms_per_tx": float(projected_sync_llm_ms),
        "projected_sync_llm_single_tx_ms_per_tx": float(projected_sync_llm_single_tx_ms),
        "models": [m1, m2, m3, m4, m5],
    }
    with open(os.path.join(output_dir, "audit_benchmark_summary.json"), "w") as f:
        json.dump(summary, f, indent=4)

    # Save test-stream arrays so Streamlit simulator uses real predictions instead of synthetic noise
    np.savez_compressed(
        os.path.join(output_dir, "test_stream_predictions.npz"),
        transaction_id=test_df["transaction_id"].values.astype(str),
        y_test=y_test,
        sys1_probs=lgb_test_probs,
        epistemic_std=test_mc["std_epistemic"],
        cascade_probs=cascade_probs,
        automated_mask=automated_mask,
    )

    # Generate Publication Comparison Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    labels = ["CreditNet\nUncal", "CreditNet\nTempScaled", "LightGBM\nBaseline", "Selective\n(Auto-Only)", "Proposed\nCascade"]
    roc_vals = [m["roc_auc"] for m in [m1, m2, m3, m4, m5]]
    pr_vals = [m["pr_auc"] for m in [m1, m2, m3, m4, m5]]
    ece_vals = [m["ece"] for m in [m1, m2, m3, m4, m5]]
    f1_vals = [m["f1"] for m in [m1, m2, m3, m4, m5]]

    x = np.arange(len(labels))
    w = 0.35
    axes[0].bar(x - w / 2, roc_vals, w, label="ROC-AUC", color="#3b82f6")
    axes[0].bar(x + w / 2, pr_vals, w, label="PR-AUC", color="#10b981")
    axes[0].set_title("Discrimination (Q4 Holiday Drift)", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim([0, 1.05])
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    bars1 = axes[1].bar(labels, ece_vals, color=["#ef4444", "#f59e0b", "#0ea5e9", "#8b5cf6", "#059669"], width=0.55)
    axes[1].set_title("Calibration Error (ECE, Lower is Better)", fontweight="bold")
    axes[1].tick_params(axis="x", labelsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars1:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    bars2 = axes[2].bar(labels, f1_vals, color=["#64748b", "#94a3b8", "#0284c7", "#7c3aed", "#16a34a"], width=0.55)
    axes[2].set_title("F1-Score (Higher is Better)", fontweight="bold")
    axes[2].tick_params(axis="x", labelsize=9)
    axes[2].grid(axis="y", linestyle="--", alpha=0.5)
    for b in bars2:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cascade_performance_comparison.png"), dpi=300)
    plt.close()
    print("✅ Saved updated chart, test_stream_predictions.npz, and audit_benchmark_summary.json")


if __name__ == "__main__":
    run_audit_benchmark()
