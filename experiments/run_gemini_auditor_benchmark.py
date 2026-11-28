"""
Run or Analyze Live Gemini 3.5 Flash Lite Auditor Evaluation on Escalated Transactions.
Supports:
- Live calibrated audit (`live_gemini_audit_calibrated_40.csv` + `live_gemini_audit_sample_results.csv`)
- Direct Before-vs-After Base-Rate Calibration ablation comparison against the archived
  uncalibrated 40-case baseline (`live_gemini_audit_uncalibrated_40.csv`) and LightGBM alone.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score, average_precision_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.data_2026 import load_and_preprocess_2026_data, prepare_temporal_datasets
from src.system2.serializer import serialize_transaction_case
from src.system2.auditor import System2Auditor


def compute_audit_breakdown(res_df: pd.DataFrame) -> dict:
    y_true = res_df["y_true"].values.astype(int)
    y_pred = res_df["y_pred"].values.astype(int)
    probs = res_df["llm_prob"].values.astype(float)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    if "source" in res_df.columns:
        timeout_mask = res_df["source"].values != "gemini_api"
    else:
        timeout_mask = res_df["latency_s"].values > 10.0

    non_to = res_df[~timeout_mask]
    n_timeouts = int(np.sum(timeout_mask))
    legit_total = int(np.sum(y_true == 0))
    legit_non_to_total = int(np.sum(non_to["y_true"].values == 0))
    legit_cleared_non_to = int(np.sum((non_to["y_true"].values == 0) & (non_to["y_pred"].values == 0)))

    return {
        "n_evaluated": int(len(res_df)),
        "n_fraud": int(np.sum(y_true == 1)),
        "n_legit": legit_total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n_timeouts": n_timeouts,
        "n_non_timeout": int(len(non_to)),
        "legit_clearance_rate_overall": float(tn / max(1, legit_total)),
        "legit_clearance_rate_non_timeout": float(legit_cleared_non_to / max(1, legit_non_to_total)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5,
        "pr_auc": float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "avg_latency_s": float(res_df["latency_s"].mean()),
        "avg_latency_non_timeout_s": float(non_to["latency_s"].mean()) if len(non_to) > 0 else float(res_df["latency_s"].mean()),
    }


def analyze_all_results(results_dir: str, th: float = 0.08):
    cal_csv = os.path.join(results_dir, "live_gemini_audit_sample_results.csv")
    uncal_csv = os.path.join(results_dir, "live_gemini_audit_uncalibrated_40.csv")
    blind_csv = os.path.join(results_dir, "live_gemini_audit_blind_40.csv")
    summary_out_path = os.path.join(results_dir, "live_gemini_audit_summary.json")

    cal_df = pd.read_csv(cal_csv)
    cal_stats = compute_audit_breakdown(cal_df)
    # Compute correlation between sys1_prob and llm_prob on live calls to quantify score-copying
    cal_live = cal_df[cal_df["source"] == "gemini_api"] if "source" in cal_df.columns else cal_df[cal_df["latency_s"] <= 10.0]
    cal_stats["sys1_llm_prob_corr"] = float(np.corrcoef(cal_live["sys1_prob"], cal_live["llm_prob"])[0, 1]) if len(cal_live) > 2 else 0.0

    y_true = cal_df["y_true"].values.astype(int)
    sys1_probs = cal_df["sys1_prob"].values.astype(float)
    lgb_preds = (sys1_probs >= th).astype(int)
    lgb_40_stats = {
        "tp": int(np.sum((y_true == 1) & (lgb_preds == 1))),
        "fp": int(np.sum((y_true == 0) & (lgb_preds == 1))),
        "tn": int(np.sum((y_true == 0) & (lgb_preds == 0))),
        "fn": int(np.sum((y_true == 1) & (lgb_preds == 0))),
        "accuracy": float(accuracy_score(y_true, lgb_preds)),
        "precision": float(precision_score(y_true, lgb_preds, zero_division=0)),
        "recall": float(recall_score(y_true, lgb_preds, zero_division=0)),
        "f1": float(f1_score(y_true, lgb_preds, zero_division=0)),
        "legit_clearance_rate": float(np.sum((y_true == 0) & (lgb_preds == 0)) / max(1, np.sum(y_true == 0))),
        "roc_auc": float(roc_auc_score(y_true, sys1_probs)),
    }

    out = dict(cal_stats)
    out["lightgbm_on_same_40"] = lgb_40_stats
    if os.path.exists(uncal_csv):
        uncal_df = pd.read_csv(uncal_csv)
        out["uncalibrated_baseline_40"] = compute_audit_breakdown(uncal_df)
    if os.path.exists(blind_csv):
        blind_df = pd.read_csv(blind_csv)
        b_stats = compute_audit_breakdown(blind_df)
        b_live = blind_df[blind_df["source"] == "gemini_api"] if "source" in blind_df.columns else blind_df
        b_stats["sys1_llm_prob_corr"] = float(np.corrcoef(b_live["sys1_prob"], b_live["llm_prob"])[0, 1]) if len(b_live) > 2 else 0.0
        # Also evaluate hybrid blend of Sys-1 + Score-Blind Gemini
        ens_probs = 0.80 * sys1_probs + 0.20 * blind_df["llm_prob"].values.astype(float)
        ens_preds = (ens_probs >= th).astype(int)
        b_stats["ensemble_with_sys1"] = {
            "tp": int(np.sum((y_true == 1) & (ens_preds == 1))),
            "fp": int(np.sum((y_true == 0) & (ens_preds == 1))),
            "tn": int(np.sum((y_true == 0) & (ens_preds == 0))),
            "fn": int(np.sum((y_true == 1) & (ens_preds == 0))),
            "precision": float(precision_score(y_true, ens_preds, zero_division=0)),
            "recall": float(recall_score(y_true, ens_preds, zero_division=0)),
            "f1": float(f1_score(y_true, ens_preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, ens_probs)),
            "legit_clearance_rate": float(np.sum((y_true == 0) & (ens_preds == 0)) / max(1, np.sum(y_true == 0))),
        }
        out["score_blind_deanchored_40"] = b_stats

    with open(summary_out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 92)
    print("📊 40-CASE AMBIGUOUS AUDIT ABLATION: PROMPT CALIBRATION & DE-ANCHORING")
    print("=" * 92)
    print(f"{'Evaluator on 40 Ambiguous Cases':<38} | {'TP/FP/TN/FN':<13} | {'Recall':<7} | {'Prec':<7} | {'F1':<7} | {'Legit Clear'}")
    print("-" * 92)
    print(
        f"{'1. LightGBM Alone (θ*=0.08)':<38} | "
        f"{lgb_40_stats['tp']:2d}/{lgb_40_stats['fp']:2d}/{lgb_40_stats['tn']:2d}/{lgb_40_stats['fn']:2d}   | "
        f"{lgb_40_stats['recall']*100:5.1f}%  | {lgb_40_stats['precision']*100:5.1f}%  | "
        f"{lgb_40_stats['f1']:.4f}  | {lgb_40_stats['legit_clearance_rate']*100:5.1f}%"
    )
    if "uncalibrated_baseline_40" in out:
        u = out["uncalibrated_baseline_40"]
        print(
            f"{'2. Gemini 3.5 (Uncalibrated Prompt)':<38} | "
            f"{u['tp']:2d}/{u['fp']:2d}/{u['tn']:2d}/{u['fn']:2d}   | "
            f"{u['recall']*100:5.1f}%  | {u['precision']*100:5.1f}%  | "
            f"{u['f1']:.4f}  | {u['legit_clearance_rate_overall']*100:5.1f}% ({u['legit_clearance_rate_non_timeout']*100:.1f}% live)"
        )
    print(
        f"{'3. Gemini 3.5 (Base-Rate Calibrated)':<38} | "
        f"{cal_stats['tp']:2d}/{cal_stats['fp']:2d}/{cal_stats['tn']:2d}/{cal_stats['fn']:2d}   | "
        f"{cal_stats['recall']*100:5.1f}%  | {cal_stats['precision']*100:5.1f}%  | "
        f"{cal_stats['f1']:.4f}  | {cal_stats['legit_clearance_rate_overall']*100:5.1f}% (r={cal_stats['sys1_llm_prob_corr']:.2f})"
    )
    if "score_blind_deanchored_40" in out:
        b = out["score_blind_deanchored_40"]
        print(
            f"{'4. Gemini 3.5 (Score-Blind Forensic)':<38} | "
            f"{b['tp']:2d}/{b['fp']:2d}/{b['tn']:2d}/{b['fn']:2d}   | "
            f"{b['recall']*100:5.1f}%  | {b['precision']*100:5.1f}%  | "
            f"{b['f1']:.4f}  | {b['legit_clearance_rate_overall']*100:5.1f}% (r={b['sys1_llm_prob_corr']:.2f})"
        )
        e = b["ensemble_with_sys1"]
        print(
            f"{'5. Sys-1 + Score-Blind Gemini Blend':<38} | "
            f"{e['tp']:2d}/{e['fp']:2d}/{e['tn']:2d}/{e['fn']:2d}   | "
            f"{e['recall']*100:5.1f}%  | {e['precision']*100:5.1f}%  | "
            f"{e['f1']:.4f}  | {e['legit_clearance_rate']*100:5.1f}% (AUC={e['roc_auc']:.4f})"
        )
    print("=" * 92)
    return out


def main():
    parser = argparse.ArgumentParser(description="Live Gemini 3.5 Flash Lite Benchmark & Analyzer")
    parser.add_argument("--analyze-cached", action="store_true", help="Analyze saved CSVs without calling API")
    parser.add_argument("--no-base-rate-context", action="store_true", help="Omit base-rate calibration context")
    parser.add_argument("--blind-score", action="store_true", help="Withhold numeric Sys-1 score to test independent LLM reasoning")
    args = parser.parse_args()

    results_dir = os.path.join(REPO_ROOT, "experiments", "results_2026")
    saved_path = os.path.join(results_dir, "audit_benchmark_summary.json")
    th, band = 0.08, 0.03
    if os.path.exists(saved_path):
        with open(saved_path) as f:
            saved = json.load(f)
        th = saved.get("opt_thresh", 0.08)
        band = saved.get("ambiguity_band", 0.03)

    if args.analyze_cached:
        analyze_all_results(results_dir, th=th)
        return

    auditor = System2Auditor(model_name="gemini-3.5-flash-lite")
    if not auditor.api_key:
        print("⚠️  GEMINI_API_KEY not configured. Analyzing cached results instead...")
        analyze_all_results(results_dir, th=th)
        return

    print("=" * 68)
    print("🚀 LIVE GEMINI 3.5 FLASH LITE BASE-RATE CALIBRATED BENCHMARK (N=40)")
    print("=" * 68)

    data_path = os.path.join(REPO_ROOT, "data", "credit_card_fraud_detection_2026.csv")
    df = load_and_preprocess_2026_data(data_path)
    d = prepare_temporal_datasets(df)
    Xtr, ytr = d["X_train"], d["y_train"]
    Xte, yte = d["X_test"], d["y_test"]
    test_df = d["test_df"].copy().reset_index(drop=True)

    npz_path = os.path.join(results_dir, "test_stream_predictions.npz")
    if os.path.exists(npz_path):
        npz = np.load(npz_path, allow_pickle=True)
        pt = npz["sys1_probs"]
        epistemic_arr = npz["epistemic_std"]
    else:
        import lightgbm as lgb
        clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1).fit(Xtr, ytr)
        pt = clf.predict_proba(Xte)[:, 1]
        epistemic_arr = np.full(len(Xte), 0.069, dtype=float)

    # Use exact same 40 indices as uncalibrated baseline for strict paired comparison
    uncal_csv = os.path.join(results_dir, "live_gemini_audit_uncalibrated_40.csv")
    if os.path.exists(uncal_csv):
        eval_indices = pd.read_csv(uncal_csv)["idx"].astype(int).tolist()
    else:
        ambiguous = np.abs(pt - th) < band
        esc_indices = np.where(ambiguous)[0]
        frauds_in_esc = [i for i in esc_indices if yte[i] == 1]
        legits_in_esc = [i for i in esc_indices if yte[i] == 0]
        np.random.seed(42)
        sample_f = list(np.random.choice(frauds_in_esc, size=min(15, len(frauds_in_esc)), replace=False))
        sample_l = list(np.random.choice(legits_in_esc, size=min(25, len(legits_in_esc)), replace=False))
        eval_indices = sample_f + sample_l
        np.random.shuffle(eval_indices)

    base_rate = float(df["is_fraud"].mean())
    results = []

    for step, idx in enumerate(eval_indices):
        row = test_df.iloc[idx]
        sys1_prob = float(pt[idx])
        sys1_unc = float(epistemic_arr[idx])
        y_true_val = int(yte[idx])

        brief = serialize_transaction_case(
            row=row,
            sys1_prob=sys1_prob,
            sys1_uncertainty=sys1_unc,
            gate_reason=f"Ambiguous Aleatoric Margin (|p - {th:.2f}| < {band:.2f})",
            include_base_rate_context=(not args.no_base_rate_context),
            blind_sys1_score=args.blind_score,
            base_rate=base_rate,
            decision_threshold=th,
        )

        t0 = time.time()
        audit = auditor.audit_case(
            case_text=brief,
            raw_row=row.to_dict(),
            sys1_prob=sys1_prob,
            decision_threshold=th,
        )
        dt = time.time() - t0

        llm_prob = float(audit["fraud_probability"])
        y_pred_val = 1 if audit["verdict"] == "FRAUD_CONFIRMED" else 0
        match = "✓" if y_true_val == y_pred_val else "✗"
        print(
            f"[{step+1:02d}/{len(eval_indices)}] {match} True:{y_true_val} | Pred:{y_pred_val} "
            f"({audit['verdict']:<18}) | Sys1:{sys1_prob:.3f} -> LLM:{llm_prob:.3f} | "
            f"{audit.get('source', 'api')} | {dt:.2f}s"
        )

        results.append({
            "idx": int(idx),
            "txn_id": str(row.get("transaction_id", f"TXN_{idx}")),
            "amount": float(row.get("transaction_amount", 0.0)),
            "category": str(row.get("merchant_category", "Unknown")),
            "sys1_prob": sys1_prob,
            "y_true": y_true_val,
            "y_pred": y_pred_val,
            "llm_prob": llm_prob,
            "risk_tier": audit["risk_tier"],
            "verdict": audit["verdict"],
            "source": audit.get("source", "gemini_api"),
            "rationale": audit["rationale"],
            "latency_s": dt,
        })
        time.sleep(0.25)

    os.makedirs(results_dir, exist_ok=True)
    res_df = pd.DataFrame(results)
    if args.blind_score:
        res_df.to_csv(os.path.join(results_dir, "live_gemini_audit_blind_40.csv"), index=False)
    else:
        res_df.to_csv(os.path.join(results_dir, "live_gemini_audit_calibrated_40.csv"), index=False)
        res_df.to_csv(os.path.join(results_dir, "live_gemini_audit_sample_results.csv"), index=False)
    analyze_all_results(results_dir, th=th)


if __name__ == "__main__":
    main()
