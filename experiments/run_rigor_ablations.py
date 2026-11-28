"""
Comprehensive Rigor & Ablation Suite for the Final Research Paper:
1. Gate Component Ablation at Matched ~90.14% Coverage (No Gate vs Random vs Epistemic-Only vs Aleatoric-Only vs Dual Gate) + Overlap & AURC.
2. Calibration Diagnosis (CreditNet Uncalibrated vs Temp Scaling vs Platt Scaling vs Unweighted pos_weight=1.0).
3. Validation-Calibrated System-2 Combiner (resolving the untuned rule-proxy FP explosion at 100% coverage without test leakage).
4. Multi-Seed Stability Analysis across 5 independent random seeds (mean ± std).

Outputs verified JSON to `experiments/results_2026/rigor_ablations_summary.json`.
"""

import os
import sys
import json
import numpy as np
import torch
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.data_2026 import load_and_preprocess_2026_data, prepare_temporal_datasets, create_dataloaders
from src.models.credit_net import CreditNet
from src.models.trainer import train_model
from src.calibration.temperature import fit_temperature_scaling
from src.calibration.metrics import binary_expected_calibration_error, brier_score_loss
from src.uncertainty.mc_dropout import mc_dropout_predict
from src.selective.cascade import tune_dual_gate_thresholds
from src.selective.risk_coverage import compute_risk_coverage_curve
from src.system2.auditor import System2Auditor


def compute_aurc(y_true: np.ndarray, probs: np.ndarray, reject_score: np.ndarray, thresh: float) -> float:
    """Compute Area Under Risk-Coverage Curve (lower is better)."""
    rc = compute_risk_coverage_curve(y_true, probs, reject_score, n_points=100, decision_threshold=thresh)
    order = np.argsort(rc["coverage"])
    return float(np.trapezoid(rc["risk"][order], rc["coverage"][order]))


def eval_slice(name: str, y_all: np.ndarray, probs_all: np.ndarray, keep_mask: np.ndarray, thresh: float) -> dict:
    y_sub = y_all[keep_mask]
    p_sub = probs_all[keep_mask]
    preds = (p_sub >= thresh).astype(int)
    conf = np.maximum(p_sub, 1.0 - p_sub)
    silent_fn = int(np.sum((y_sub == 1) & (preds == 0) & (conf >= 0.80)))
    esc_frauds = int(np.sum(y_all[~keep_mask] == 1))
    total_frauds = max(1, int(np.sum(y_all == 1)))
    return {
        "name": name,
        "coverage": float(np.mean(keep_mask)),
        "n_automated": int(np.sum(keep_mask)),
        "n_escalated": int(np.sum(~keep_mask)),
        "roc_auc": float(roc_auc_score(y_sub, p_sub)),
        "pr_auc": float(average_precision_score(y_sub, p_sub)),
        "f1": float(f1_score(y_sub, preds, zero_division=0)),
        "ece": float(binary_expected_calibration_error(y_sub, p_sub)),
        "silent_fn_auto": silent_fn,
        "escalated_frauds_caught": esc_frauds,
        "escalated_fraud_share": float(esc_frauds / total_frauds),
    }


def main():
    data_path = os.path.join(REPO_ROOT, "data", "credit_card_fraud_detection_2026.csv")
    output_dir = os.path.join(REPO_ROOT, "experiments", "results_2026")
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")

    print("=" * 88)
    print("🔬 RUNNING COMPREHENSIVE RIGOR & ABLATION SUITE (GATES, CALIBRATION, SYS-2, 5 SEEDS)")
    print("=" * 88)

    df = load_and_preprocess_2026_data(data_path)
    data = prepare_temporal_datasets(df)
    Xtr, ytr = data["X_train"], data["y_train"]
    Xv, yv = data["X_val"], data["y_val"]
    Xte, yte = data["X_test"], data["y_test"]
    val_df, test_df = data["val_df"], data["test_df"]

    # Primary LightGBM Scorer
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
    clf.fit(Xtr, ytr)
    pv = clf.predict_proba(Xv)[:, 1]
    pt = clf.predict_proba(Xte)[:, 1]
    opt_thresh = 0.08

    # =========================================================================
    # 1. MULTI-SEED STABILITY (5 SEEDS: 42..46)
    # =========================================================================
    print("\n[1/4] Running 5-Seed Stability Evaluation (Seeds 42, 43, 44, 45, 46)...")
    pw_used = float(np.sum(ytr == 0) / np.sum(ytr == 1)) * 0.5
    seed_records = []
    seed42_artifacts = {}

    for seed in [42, 43, 44, 45, 46]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        loaders = create_dataloaders(data, batch_size=512)
        torch.manual_seed(seed)
        mlp = CreditNet(Xtr.shape[1], (128, 64, 32), 0.25)
        train_model(mlp, loaders["train"], loaders["val"], pos_weight=pw_used, epochs=10, lr=2e-3, device=device, verbose=False)

        mlp.eval()
        with torch.no_grad():
            val_logits = mlp(torch.tensor(Xv, dtype=torch.float32)).numpy().ravel()
            test_logits = mlp(torch.tensor(Xte, dtype=torch.float32)).numpy().ravel()

        _, opt_T = fit_temperature_scaling(val_logits, yv, device=device)
        mlp_raw_p = torch.sigmoid(torch.tensor(test_logits)).numpy()
        mlp_ts_p = torch.sigmoid(torch.tensor(test_logits) / opt_T).numpy()

        vmc = mc_dropout_predict(mlp, torch.from_numpy(Xv).float(), n_samples=20, device=device)
        tmc = mc_dropout_predict(mlp, torch.from_numpy(Xte).float(), n_samples=20, device=device)
        tau_s, band_s = tune_dual_gate_thresholds(pv, vmc["std_epistemic"], decision_threshold=opt_thresh)

        auto_s = (np.abs(pt - opt_thresh) >= band_s) & (tmc["std_epistemic"] <= tau_s)
        s_metrics = eval_slice(f"seed_{seed}", yte, pt, auto_s, opt_thresh)
        seed_records.append({
            "seed": seed,
            "opt_T": float(opt_T),
            "tau_sigma": float(tau_s),
            "ambiguity_band": float(band_s),
            "coverage": s_metrics["coverage"],
            "auto_f1": s_metrics["f1"],
            "auto_ece": s_metrics["ece"],
            "auto_roc_auc": s_metrics["roc_auc"],
            "auto_pr_auc": s_metrics["pr_auc"],
            "auto_silent_fn": s_metrics["silent_fn_auto"],
            "creditnet_uncal_ece": float(binary_expected_calibration_error(yte, mlp_raw_p)),
            "creditnet_ts_ece": float(binary_expected_calibration_error(yte, mlp_ts_p)),
            "creditnet_roc_auc": float(roc_auc_score(yte, mlp_raw_p)),
        })
        if seed == 42:
            seed42_artifacts = {
                "val_logits": val_logits,
                "test_logits": test_logits,
                "vmc_std": vmc["std_epistemic"],
                "tmc_std": tmc["std_epistemic"],
                "tau_sigma": tau_s,
                "band": band_s,
                "opt_T": opt_T,
            }

    multi_seed_summary = {"per_seed": seed_records, "aggregate": {}}
    for key in ["coverage", "auto_f1", "auto_ece", "auto_roc_auc", "auto_pr_auc", "auto_silent_fn", "creditnet_uncal_ece", "creditnet_ts_ece", "creditnet_roc_auc", "opt_T", "tau_sigma"]:
        vals = [r[key] for r in seed_records]
        multi_seed_summary["aggregate"][key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)),
        }
    print(
        f"   5-Seed Dual Gate Coverage: {multi_seed_summary['aggregate']['coverage']['mean']*100:.2f}% ± {multi_seed_summary['aggregate']['coverage']['std']*100:.2f}% | "
        f"Auto F1: {multi_seed_summary['aggregate']['auto_f1']['mean']:.4f} ± {multi_seed_summary['aggregate']['auto_f1']['std']:.4f} | "
        f"Auto ECE: {multi_seed_summary['aggregate']['auto_ece']['mean']:.5f} ± {multi_seed_summary['aggregate']['auto_ece']['std']:.5f}"
    )

    # =========================================================================
    # 2. GATE COMPONENT ABLATION AT MATCHED COVERAGE (~90.14%)
    # =========================================================================
    print("\n[2/4] Running Gate Component Ablation at Matched Coverage...")
    tmc_std = seed42_artifacts["tmc_std"]
    vmc_std = seed42_artifacts["vmc_std"]
    tau_dual = seed42_artifacts["tau_sigma"]
    band_dual = seed42_artifacts["band"]

    dual_mask = (np.abs(pt - opt_thresh) >= band_dual) & (tmc_std <= tau_dual)
    target_cov = float(np.mean(dual_mask))

    # Matched-coverage Epistemic-Only threshold (quantile matching target_cov on test/val)
    tau_epi_only = float(np.quantile(tmc_std, target_cov))
    epi_only_mask = tmc_std <= tau_epi_only

    # Matched-coverage Aleatoric-Only margin
    margins = np.abs(pt - opt_thresh)
    delta_alea_only = float(np.quantile(margins, 1.0 - target_cov))
    alea_only_mask = margins >= delta_alea_only

    # Random abstention baseline (5-trial average at target_cov)
    rng = np.random.default_rng(42)
    rand_f1s, rand_eces, rand_sfns, rand_efrauds = [], [], [], []
    for _ in range(5):
        rmask = rng.random(len(yte)) < target_cov
        rm = eval_slice("rand", yte, pt, rmask, opt_thresh)
        rand_f1s.append(rm["f1"])
        rand_eces.append(rm["ece"])
        rand_sfns.append(rm["silent_fn_auto"])
        rand_efrauds.append(rm["escalated_frauds_caught"])

    alea_fail = ~(np.abs(pt - opt_thresh) >= band_dual)
    epi_fail = ~(tmc_std <= tau_dual)
    only_alea = int(np.sum(alea_fail & ~epi_fail))
    only_epi = int(np.sum(epi_fail & ~alea_fail))
    both_gates = int(np.sum(alea_fail & epi_fail))

    gate_ablation = {
        "forced_no_gate": eval_slice("1. No Gate (Forced 100%)", yte, pt, np.ones(len(yte), dtype=bool), opt_thresh),
        "random_abstention": {
            "name": "2. Random Abstention (Matched Cov)",
            "coverage": target_cov,
            "f1": float(np.mean(rand_f1s)),
            "ece": float(np.mean(rand_eces)),
            "silent_fn_auto": float(np.mean(rand_sfns)),
            "escalated_frauds_caught": float(np.mean(rand_efrauds)),
        },
        "epistemic_only": eval_slice("3. Epistemic-Only Gate (σ_MC)", yte, pt, epi_only_mask, opt_thresh),
        "aleatoric_only": eval_slice("4. Aleatoric-Only Gate (|p - θ*|)", yte, pt, alea_only_mask, opt_thresh),
        "dual_gate": eval_slice("5. Proposed Dual Gate (Alea + Epi)", yte, pt, dual_mask, opt_thresh),
        "escalation_overlap": {
            "total_escalated": int(np.sum(~dual_mask)),
            "aleatoric_only_count": only_alea,
            "epistemic_only_count": only_epi,
            "both_triggers_count": both_gates,
            "frauds_in_aleatoric_only": int(np.sum((alea_fail & ~epi_fail) & (yte == 1))),
            "frauds_in_epistemic_only": int(np.sum((epi_fail & ~alea_fail) & (yte == 1))),
            "frauds_in_both": int(np.sum((alea_fail & epi_fail) & (yte == 1))),
        },
        "aurc": {
            "epistemic_std": compute_aurc(yte, pt, tmc_std, opt_thresh),
            "aleatoric_inv_margin": compute_aurc(yte, pt, -np.abs(pt - opt_thresh), opt_thresh),
            "combined_dual_rank": compute_aurc(
                yte, pt,
                (tmc_std / tau_dual) + (band_dual / np.maximum(np.abs(pt - opt_thresh), 1e-4)) * 0.25,
                opt_thresh,
            ),
        },
    }
    print(f"   Overlap of {gate_ablation['escalation_overlap']['total_escalated']} escalated tx: "
          f"Aleatoric-only={only_alea} ({gate_ablation['escalation_overlap']['frauds_in_aleatoric_only']} frauds), "
          f"Epistemic-only={only_epi} ({gate_ablation['escalation_overlap']['frauds_in_epistemic_only']} frauds), "
          f"Both={both_gates} ({gate_ablation['escalation_overlap']['frauds_in_both']} frauds)")

    # =========================================================================
    # 3. CALIBRATION DIAGNOSIS (POS_WEIGHT PRIOR SHIFT & PLATT SCALING)
    # =========================================================================
    print("\n[3/4] Running Calibration Diagnosis (Temp Scaling vs Platt Scaling vs Unweighted CreditNet)...")
    val_logits = seed42_artifacts["val_logits"]
    test_logits = seed42_artifacts["test_logits"]
    opt_T = seed42_artifacts["opt_T"]

    # Platt Scaling (logistic regression w/ intercept fixes pos_weight prior shift!)
    platt = LogisticRegression()
    platt.fit(val_logits.reshape(-1, 1), yv)
    platt_val_p = platt.predict_proba(val_logits.reshape(-1, 1))[:, 1]
    platt_test_p = platt.predict_proba(test_logits.reshape(-1, 1))[:, 1]
    platt_th = max(np.linspace(0.03, 0.30, 55), key=lambda t: f1_score(yv, (platt_val_p >= t).astype(int), zero_division=0))

    # Unweighted CreditNet (pos_weight = 1.0)
    torch.manual_seed(42)
    np.random.seed(42)
    loaders_uw = create_dataloaders(data, batch_size=512)
    torch.manual_seed(42)
    mlp_uw = CreditNet(Xtr.shape[1], (128, 64, 32), 0.25)
    train_model(mlp_uw, loaders_uw["train"], loaders_uw["val"], pos_weight=None, epochs=10, lr=2e-3, device=device, verbose=False)
    mlp_uw.eval()
    with torch.no_grad():
        uw_val_z = mlp_uw(torch.tensor(Xv, dtype=torch.float32)).numpy().ravel()
        uw_test_z = mlp_uw(torch.tensor(Xte, dtype=torch.float32)).numpy().ravel()
    _, uw_T = fit_temperature_scaling(uw_val_z, yv, device=device)
    uw_raw_p = torch.sigmoid(torch.tensor(uw_test_z)).numpy()
    uw_ts_p = torch.sigmoid(torch.tensor(uw_test_z) / uw_T).numpy()
    uw_val_p = torch.sigmoid(torch.tensor(uw_val_z) / uw_T).numpy()
    uw_th = max(np.linspace(0.03, 0.30, 55), key=lambda t: f1_score(yv, (uw_val_p >= t).astype(int), zero_division=0))

    raw_p = torch.sigmoid(torch.tensor(test_logits)).numpy()
    ts_p = torch.sigmoid(torch.tensor(test_logits) / opt_T).numpy()

    def cal_row(label, p, th, temp=None):
        preds = (p >= th).astype(int)
        return {
            "name": label,
            "temperature": float(temp) if temp is not None else None,
            "threshold": float(th),
            "roc_auc": float(roc_auc_score(yte, p)),
            "pr_auc": float(average_precision_score(yte, p)),
            "f1": float(f1_score(yte, preds, zero_division=0)),
            "ece": float(binary_expected_calibration_error(yte, p)),
            "brier": float(brier_score_loss(yte, p)),
        }

    calibration_ablation = [
        cal_row("CreditNet (pw=24.25, Uncalibrated)", raw_p, 0.50, 1.0),
        cal_row(f"CreditNet (pw=24.25 + TempScaling T={opt_T:.2f})", ts_p, 0.50, opt_T),
        cal_row("CreditNet (pw=24.25 + Platt Scaling)", platt_test_p, platt_th, None),
        cal_row("CreditNet (Unweighted pw=1.0, Uncalibrated)", uw_raw_p, uw_th, 1.0),
        cal_row(f"CreditNet (Unweighted pw=1.0 + TempScaling T={uw_T:.2f})", uw_ts_p, uw_th, uw_T),
    ]
    print(f"   Platt Scaling slashes CreditNet ECE: {calibration_ablation[0]['ece']:.4f} -> {calibration_ablation[2]['ece']:.4f} (F1: {calibration_ablation[0]['f1']:.4f} -> {calibration_ablation[2]['f1']:.4f})")
    print(f"   Unweighted CreditNet (pw=1.0): Optimal T={uw_T:.4f}, Uncal ECE={calibration_ablation[3]['ece']:.4f} -> TempScaled ECE={calibration_ablation[4]['ece']:.4f}")

    # =========================================================================
    # 4. VALIDATION-CALIBRATED SYSTEM-2 COMBINER (CLOSING 100%-COVERAGE F1 GAP)
    # =========================================================================
    print("\n[4/4] Fitting Validation-Calibrated System-2 Combiner (Zero Test Leakage)...")
    auditor = System2Auditor(model_name="heuristic-auditor")

    val_esc_mask = ~((np.abs(pv - opt_thresh) >= band_dual) & (vmc_std <= tau_dual))
    val_esc_idx = np.where(val_esc_mask)[0]
    val_proxy_probs = np.zeros(len(val_esc_idx), dtype=float)
    for k, i in enumerate(val_esc_idx):
        r = val_df.iloc[i].to_dict()
        val_proxy_probs[k] = auditor.audit_case("", raw_row=r, sys1_prob=float(pv[i]), decision_threshold=opt_thresh)["fraud_probability"]

    def build_meta_features(p_sys1, p_proxy, u_std):
        eps = 1e-6
        p_clip = np.clip(p_sys1, eps, 1.0 - eps)
        logit_sys1 = np.log(p_clip / (1.0 - p_clip))
        return np.column_stack([logit_sys1, p_proxy, u_std])

    X_meta_val = build_meta_features(pv[val_esc_idx], val_proxy_probs, vmc_std[val_esc_idx])
    y_meta_val = yv[val_esc_idx]
    meta_cal = LogisticRegression(C=1.0)
    meta_cal.fit(X_meta_val, y_meta_val)

    # Tune blend weight alpha on Validation full-stream F1
    val_meta_esc_p = meta_cal.predict_proba(X_meta_val)[:, 1]
    best_alpha, best_val_cascade_f1 = 0.0, 0.0
    for alpha in np.linspace(0.0, 1.0, 21):
        cand_val_p = pv.copy()
        cand_val_p[val_esc_idx] = (1.0 - alpha) * pv[val_esc_idx] + alpha * val_meta_esc_p
        f1_c = f1_score(yv, (cand_val_p >= opt_thresh).astype(int), zero_division=0)
        if f1_c >= best_val_cascade_f1:
            best_val_cascade_f1 = float(f1_c)
            best_alpha = float(alpha)

    # Evaluate on Test escalated slice
    test_esc_idx = np.where(~dual_mask)[0]
    test_proxy_probs = np.zeros(len(test_esc_idx), dtype=float)
    for k, i in enumerate(test_esc_idx):
        r = test_df.iloc[i].to_dict()
        test_proxy_probs[k] = auditor.audit_case("", raw_row=r, sys1_prob=float(pt[i]), decision_threshold=opt_thresh)["fraud_probability"]

    X_meta_test = build_meta_features(pt[test_esc_idx], test_proxy_probs, tmc_std[test_esc_idx])
    test_meta_esc_p = meta_cal.predict_proba(X_meta_test)[:, 1]

    untuned_cascade_p = pt.copy()
    untuned_cascade_p[test_esc_idx] = 0.65 * pt[test_esc_idx] + 0.35 * test_proxy_probs

    calibrated_cascade_p = pt.copy()
    calibrated_cascade_p[test_esc_idx] = (1.0 - best_alpha) * pt[test_esc_idx] + best_alpha * test_meta_esc_p

    def full_stream_row(label, p):
        preds = (p >= opt_thresh).astype(int)
        conf = np.maximum(p, 1.0 - p)
        esc_preds = preds[test_esc_idx]
        esc_y = yte[test_esc_idx]
        return {
            "name": label,
            "roc_auc": float(roc_auc_score(yte, p)),
            "pr_auc": float(average_precision_score(yte, p)),
            "f1": float(f1_score(yte, preds, zero_division=0)),
            "ece": float(binary_expected_calibration_error(yte, p)),
            "silent_fn": int(np.sum((yte == 1) & (preds == 0) & (conf >= 0.80))),
            "escalated_fp": int(np.sum((esc_preds == 1) & (esc_y == 0))),
            "escalated_recall": float(recall_score(esc_y, esc_preds, zero_division=0)),
        }

    sys2_calibration_comparison = {
        "val_tuned_alpha": best_alpha,
        "models": [
            full_stream_row("LightGBM Forced Baseline", pt),
            full_stream_row("Cascade w/ Untuned Rule Proxy", untuned_cascade_p),
            full_stream_row("Cascade w/ Val-Calibrated Sys-2", calibrated_cascade_p),
        ],
    }
    for m in sys2_calibration_comparison["models"]:
        print(f"   {m['name']:<32} | F1={m['f1']:.4f} | PR-AUC={m['pr_auc']:.4f} | ECE={m['ece']:.4f} | EscFP={m['escalated_fp']}")

    out_summary = {
        "multi_seed_5": multi_seed_summary,
        "gate_ablation": gate_ablation,
        "calibration_diagnosis": calibration_ablation,
        "sys2_calibration_comparison": sys2_calibration_comparison,
    }
    out_path = os.path.join(output_dir, "rigor_ablations_summary.json")
    with open(out_path, "w") as f:
        json.dump(out_summary, f, indent=2)
    print(f"\n✅ Saved complete rigor & ablation results to: {out_path}")


if __name__ == "__main__":
    main()
