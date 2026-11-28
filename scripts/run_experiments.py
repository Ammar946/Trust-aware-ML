"""
End-to-end CLI experiment runner for Trust-Aware Credit Card Fraud Detection.
Supports both the primary 2026 Credit Card Fraud Dataset (`is_fraud` target with strict
temporal split) and legacy `Class`-column datasets (`src/data.py`).
Executes training, calibration, MC Dropout uncertainty quantification, and selective triage.
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
from sklearn.metrics import f1_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.data import load_fraud_data, prepare_datasets, create_dataloaders as create_legacy_loaders
from src.data_2026 import (
    load_and_preprocess_2026_data,
    prepare_temporal_datasets,
    create_dataloaders as create_2026_loaders,
)
from src.models.credit_net import CreditNet
from src.models.trainer import train_model, evaluate_predictions
from src.calibration.metrics import (
    binary_expected_calibration_error,
    class_conditional_ece,
    brier_score_loss,
    reliability_diagram_data,
)
from src.calibration.temperature import fit_temperature_scaling
from src.uncertainty.mc_dropout import (
    mc_dropout_predict,
    compute_uncertainty_metrics,
    identify_failure_modes,
)
from src.selective.risk_coverage import (
    FinancialCostMatrix,
    compute_risk_coverage_curve,
    compute_cost_coverage_curve,
)
from src.visualization.plots import (
    plot_reliability_diagram,
    plot_risk_coverage_curves,
    plot_uncertainty_distributions,
    plot_cost_coverage_curve,
)


def _resolve_path(path: str) -> str:
    if os.path.isabs(path) or os.path.exists(path):
        return path
    return os.path.join(REPO_ROOT, path)


def run_experiment(args):
    print("=" * 70)
    print("🚀 TRUST-AWARE ML SYSTEM FOR CREDIT CARD FRAUD DETECTION")
    print("=" * 70)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = _resolve_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    data_path = _resolve_path(args.data)

    # 1. Load & Split Data (auto-detect 2026 schema vs legacy Class schema)
    print(f"\n[1/6] Loading dataset from: {data_path}")
    is_2026_schema = "2026" in os.path.basename(data_path)

    if is_2026_schema:
        df = load_and_preprocess_2026_data(data_path)
        if args.subset and len(df) > args.subset:
            print(f"      Subsetting dataset to first {args.subset:,} chronological rows")
            df = df.iloc[:args.subset].copy()
        total_samples = len(df)
        fraud_count = int(df["is_fraud"].sum())
        fraud_rate = (fraud_count / total_samples) * 100.0
        print(f"      Total records: {total_samples:,} | Fraud cases: {fraud_count:,} ({fraud_rate:.3f}%)")

        print("\n[2/6] Preparing strict chronological splits (Train Jan-Aug / Val Sep-Oct / Test Nov-Dec)...")
        data = prepare_temporal_datasets(df)
        loaders = create_2026_loaders(data, batch_size=args.batch_size)
        hidden_dims = (128, 64, 32)
        dropout_rate = 0.25
        pos_weight_scale = 0.5
    else:
        df = load_fraud_data(data_path)
        if args.subset and len(df) > args.subset:
            print(f"      Subsetting dataset to first {args.subset:,} samples")
            df = df.iloc[:args.subset].copy()
        total_samples = len(df)
        fraud_count = int(df["Class"].sum())
        fraud_rate = (fraud_count / total_samples) * 100.0
        print(f"      Total records: {total_samples:,} | Fraud cases: {fraud_count:,} ({fraud_rate:.3f}%)")

        print(f"\n[2/6] Preparing splits using strategy='{args.split}'...")
        data = prepare_datasets(
            df,
            split_strategy=args.split,
            val_size=args.val_size,
            test_size=args.test_size,
            random_state=args.seed,
        )
        loaders = create_legacy_loaders(data, batch_size=args.batch_size)
        hidden_dims = (64, 32)
        dropout_rate = 0.30
        pos_weight_scale = 1.0

    print(f"      Train: {len(data['y_train']):,} | Val: {len(data['y_val']):,} | Test: {len(data['y_test']):,}")

    train_neg = np.sum(data["y_train"] == 0)
    train_pos = max(1, np.sum(data["y_train"] == 1))
    pos_weight = float(train_neg / train_pos) * pos_weight_scale
    print(f"      Computed positive class weight: {pos_weight:.2f}")

    # 3. Train Model
    print(f"\n[3/6] Training CreditNet (hidden={hidden_dims}, dropout={dropout_rate}, lr={args.lr})...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = CreditNet(input_dim=data["X_train"].shape[1], hidden_dims=hidden_dims, dropout_rate=dropout_rate)

    train_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        pos_weight=pos_weight,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        verbose=True,
    )

    model.eval()
    X_val_t = torch.tensor(data["X_val"], dtype=torch.float32, device=device)
    X_test_t = torch.tensor(data["X_test"], dtype=torch.float32, device=device)

    with torch.no_grad():
        val_logits = model(X_val_t).cpu().numpy().ravel()
        test_logits = model(X_test_t).cpu().numpy().ravel()

    test_probs_det = torch.sigmoid(torch.tensor(test_logits)).numpy()
    y_val = data["y_val"]
    y_test = data["y_test"]

    # 4. Post-Hoc Calibration via Validation Set
    print("\n[4/6] Optimizing Temperature Scaling on Validation Split (Guo et al. 2017)...")
    temp_scaler, optimal_T = fit_temperature_scaling(val_logits=val_logits, val_labels=y_val)
    print(f"      Learned Optimal Temperature T: {optimal_T:.4f}")

    with torch.no_grad():
        val_probs_cal = torch.sigmoid(temp_scaler(torch.tensor(val_logits))).numpy().ravel()
        test_probs_calibrated = torch.sigmoid(temp_scaler(torch.tensor(test_logits))).numpy().ravel()

    # Tune decision threshold on validation set for F1
    opt_thresh = 0.50
    best_val_f1 = -1.0
    for th_cand in np.linspace(0.10, 0.90, 81):
        f1_cand = f1_score(y_val, (val_probs_cal >= th_cand).astype(int), zero_division=0)
        if f1_cand > best_val_f1:
            best_val_f1 = float(f1_cand)
            opt_thresh = float(th_cand)
    print(f"      Validation-Optimal Decision Threshold: {opt_thresh:.2f} (Val F1={best_val_f1:.4f})")

    ece_det_uncal = binary_expected_calibration_error(y_test, test_probs_det, n_bins=10)
    ece_det_cal = binary_expected_calibration_error(y_test, test_probs_calibrated, n_bins=10)
    cc_ece_uncal = class_conditional_ece(y_test, test_probs_det, n_bins=10)
    cc_ece_cal = class_conditional_ece(y_test, test_probs_calibrated, n_bins=10)
    brier_uncal = brier_score_loss(y_test, test_probs_det)
    brier_cal = brier_score_loss(y_test, test_probs_calibrated)

    eval_det = evaluate_predictions(y_test, test_probs_det, threshold=opt_thresh)
    eval_cal = evaluate_predictions(y_test, test_probs_calibrated, threshold=opt_thresh)

    print("\n" + "-" * 60)
    print(" 📊 CALIBRATION BENCHMARK RESULTS")
    print("-" * 60)
    print(f" Metric                     | Before Calibration | After Temp Scaling")
    print(f" ROC-AUC                    | {eval_det['roc_auc']:.4f}             | {eval_cal['roc_auc']:.4f}")
    print(f" PR-AUC (Avg Precision)     | {eval_det['pr_auc']:.4f}             | {eval_cal['pr_auc']:.4f}")
    print(f" Binary ECE (Overall)       | {ece_det_uncal:.4f}             | {ece_det_cal:.4f}")
    print(f" ECE (Fraud Class)          | {cc_ece_uncal['ece_fraud']:.4f}             | {cc_ece_cal['ece_fraud']:.4f}")
    print(f" ECE (Non-Fraud Class)      | {cc_ece_uncal['ece_non_fraud']:.4f}             | {cc_ece_cal['ece_non_fraud']:.4f}")
    print(f" Brier Score (Loss)         | {brier_uncal:.4f}             | {brier_cal:.4f}")
    print("-" * 60)

    # 5. Bayesian Uncertainty via MC Dropout (calibrate tau_sigma on validation split)
    print(f"\n[5/6] Performing Monte Carlo Dropout ({args.mc_samples} stochastic forward passes)...")
    val_mc = mc_dropout_predict(model=model, X_tensor=X_val_t, n_samples=args.mc_samples, device=device)
    tau_sigma = float(np.percentile(val_mc["std_epistemic"], 90))

    mc_results = mc_dropout_predict(model=model, X_tensor=X_test_t, n_samples=args.mc_samples, device=device)
    unc_metrics = compute_uncertainty_metrics(mc_results, y_test, threshold=opt_thresh)
    failure_profile = identify_failure_modes(
        y_true=y_test,
        probs=mc_results["mean_probs"],
        uncertainty=mc_results["std_epistemic"],
        conf_threshold=0.90,
        uncertainty_threshold=tau_sigma,
    )

    print("\n" + "-" * 60)
    print(" 🔬 UNCERTAINTY & FAILURE MODE ANALYSIS")
    print("-" * 60)
    print(f" Validation Epistemic Gate (90th pct): {tau_sigma:.4f}")
    print(f" Mean Epistemic Std (Overall):         {unc_metrics['mean_std_overall']:.4f}")
    print(f" Mean Epistemic Std (Correct):         {unc_metrics['mean_std_correct']:.4f}")
    print(f" Mean Epistemic Std (Misclassified):   {unc_metrics['mean_std_incorrect']:.4f}")
    print(f" High-Confidence (>90%) Wrong:         {failure_profile['high_conf_wrong_count']}")
    print(f" Recoverable Errors (High Unc):        {failure_profile['recoverable_error_count']}")
    print(f" Silent Killers (High Conf, Low Unc):  {failure_profile['silent_killer_count']}")
    print("-" * 60)

    # 6. Cost-Sensitive Selective Classification
    print("\n[6/6] Computing Selective Classification & Financial Loss Utility...")
    cost_matrix = FinancialCostMatrix(cost_fn=250.0, cost_fp=15.0, cost_audit=5.0)

    det_preds = (test_probs_calibrated >= opt_thresh).astype(int)
    zero_abstain = np.zeros(len(y_test), dtype=bool)
    baseline_fin = cost_matrix.compute_total_cost(y_test, det_preds, zero_abstain)

    risk_cov = compute_risk_coverage_curve(
        y_true=y_test,
        probs=test_probs_calibrated,
        uncertainty=mc_results["std_epistemic"],
        decision_threshold=opt_thresh,
    )
    cost_cov = compute_cost_coverage_curve(
        y_true=y_test,
        probs=test_probs_calibrated,
        uncertainty=mc_results["std_epistemic"],
        cost_matrix=cost_matrix,
        decision_threshold=opt_thresh,
    )

    min_cost_idx = int(np.argmin(cost_cov["total_costs"]))
    opt_cov = float(cost_cov["coverage"][min_cost_idx])
    opt_cost = float(cost_cov["total_costs"][min_cost_idx])
    cost_savings = float(baseline_fin["total_cost"] - opt_cost)

    print("\n" + "-" * 60)
    print(" 💼 FINANCIAL HUMAN-IN-THE-LOOP AUDIT IMPACT")
    print("-" * 60)
    print(f" 100% Automated Baseline Total Loss: ${baseline_fin['total_cost']:,.2f}")
    print(f" Optimal Trust-Aware Operating Loss: ${opt_cost:,.2f} (at {opt_cov*100:.1f}% Coverage)")
    print(f" Net Financial Savings:              ${cost_savings:,.2f} ({(cost_savings/max(1.0, baseline_fin['total_cost']))*100:.1f}% reduction)")
    print("-" * 60)

    # 7. Save Diagnostic Figures & Summary JSON
    rel_uncal = reliability_diagram_data(y_test, test_probs_det, n_bins=10)
    rel_cal = reliability_diagram_data(y_test, test_probs_calibrated, n_bins=10)

    plot_reliability_diagram(
        rel_uncal=rel_uncal,
        rel_cal=rel_cal,
        ece_uncal=ece_det_uncal,
        ece_cal=ece_det_cal,
        save_path=os.path.join(output_dir, "fig_reliability_diagram.png"),
    )
    plot_risk_coverage_curves(
        risk_cov_data=risk_cov,
        save_path=os.path.join(output_dir, "fig_risk_coverage.png"),
    )
    preds_mc_class = (mc_results["mean_probs"] >= opt_thresh).astype(int)
    correct_m = preds_mc_class == y_test
    plot_uncertainty_distributions(
        std_correct=mc_results["std_epistemic"][correct_m],
        std_incorrect=mc_results["std_epistemic"][~correct_m],
        save_path=os.path.join(output_dir, "fig_uncertainty_distributions.png"),
    )
    plot_cost_coverage_curve(
        cost_data=cost_cov,
        baseline_cost=baseline_fin["total_cost"],
        save_path=os.path.join(output_dir, "fig_cost_optimization.png"),
    )

    summary_results = {
        "dataset": {
            "path": os.path.basename(data_path),
            "total_samples": total_samples,
            "fraud_count": fraud_count,
            "test_samples": int(len(y_test)),
        },
        "optimal_temperature": float(optimal_T),
        "decision_threshold": float(opt_thresh),
        "tau_sigma_90pct": float(tau_sigma),
        "calibration": {
            "ece_uncalibrated": float(ece_det_uncal),
            "ece_calibrated": float(ece_det_cal),
            "brier_uncalibrated": float(brier_uncal),
            "brier_calibrated": float(brier_cal),
            "roc_auc": float(eval_cal["roc_auc"]),
            "pr_auc": float(eval_cal["pr_auc"]),
        },
        "uncertainty": {
            "mean_epistemic_std": float(unc_metrics["mean_std_overall"]),
            "std_correct": float(unc_metrics["mean_std_correct"]),
            "std_incorrect": float(unc_metrics["mean_std_incorrect"]),
            "high_conf_wrong": int(failure_profile["high_conf_wrong_count"]),
            "recoverable_errors": int(failure_profile["recoverable_error_count"]),
            "silent_killers": int(failure_profile["silent_killer_count"]),
        },
        "financial_optimization": {
            "baseline_loss_usd": float(baseline_fin["total_cost"]),
            "optimal_loss_usd": float(opt_cost),
            "dollar_savings_usd": float(cost_savings),
            "optimal_coverage": float(opt_cov),
        },
    }

    json_name = "trust_pipeline_metrics.json" if is_2026_schema else "metrics_summary.json"
    results_json_path = os.path.join(output_dir, json_name)
    with open(results_json_path, "w") as f:
        json.dump(summary_results, f, indent=4)

    print(f"\n✅ All results and figures saved successfully to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trust-Aware ML Experiment Runner")
    parser.add_argument("--data", type=str, default="data/credit_card_fraud_detection_2026.csv", help="Path to dataset CSV")
    parser.add_argument("--subset", type=int, default=0, help="Number of rows to use (0 for full dataset)")
    parser.add_argument("--split", type=str, default="temporal", choices=["stratified", "temporal"], help="Split strategy")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--mc-samples", type=int, default=20, help="Number of Monte Carlo forward passes")
    parser.add_argument("--val-size", type=float, default=0.2, help="Validation fraction (legacy datasets)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction (legacy datasets)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="experiments/results_2026", help="Directory to save plots & metrics")

    args = parser.parse_args()
    if args.subset == 0:
        args.subset = None
    run_experiment(args)
