"""
Independent verification of every number reported in the benchmark and papers.
Re-runs the unified audit pipeline (same seeds/config as run_audit_fixed_benchmark.py) and checks:
 - exact reproducibility against saved audit_benchmark_summary.json
 - true single-transaction latency (batch=1) vs batch-amortized latency
 - paired bootstrap 95% CIs for ROC-AUC / PR-AUC / F1 differences
 - decomposition of the cascade's silent-FN reduction and escalated-slice precision/recall
 - pos_weight actually used
"""

import os
import sys
import time
import json
import numpy as np
import torch
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.data_2026 import load_and_preprocess_2026_data, prepare_temporal_datasets, create_dataloaders
from src.models.credit_net import CreditNet
from src.models.trainer import train_model
from src.uncertainty.mc_dropout import mc_dropout_predict
from src.selective.cascade import UncertaintyGatedCascade, tune_dual_gate_thresholds
from src.system2.auditor import System2Auditor


def main():
    summary_path = os.path.join(REPO_ROOT, "experiments", "results_2026", "audit_benchmark_summary.json")
    data_path = os.path.join(REPO_ROOT, "data", "credit_card_fraud_detection_2026.csv")

    with open(summary_path) as f:
        saved = json.load(f)

    df = load_and_preprocess_2026_data(data_path)
    d = prepare_temporal_datasets(df)
    Xtr, ytr, Xv, yv, Xte, yte = (
        d["X_train"], d["y_train"], d["X_val"], d["y_val"], d["X_test"], d["y_test"]
    )

    torch.manual_seed(42)
    np.random.seed(42)
    L = create_dataloaders(d, batch_size=512)

    pw_full = float(np.sum(ytr == 0) / np.sum(ytr == 1))
    pw_used = pw_full * 0.5
    print(f"pos_weight full ratio={pw_full:.2f} | actually used for CreditNet={pw_used:.2f} | LightGBM: none")

    torch.manual_seed(42)
    mlp = CreditNet(Xtr.shape[1], (128, 64, 32), 0.25)
    train_model(
        mlp, L["train"], L["val"],
        pos_weight=pw_used, epochs=10, lr=2e-3, device=torch.device("cpu"), verbose=False
    )
    clf = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1
    ).fit(Xtr, ytr)
    pv, pt = clf.predict_proba(Xv)[:, 1], clf.predict_proba(Xte)[:, 1]
    vmc = mc_dropout_predict(mlp, torch.from_numpy(Xv).float(), n_samples=20, device=torch.device("cpu"))
    tmc = mc_dropout_predict(mlp, torch.from_numpy(Xte).float(), n_samples=20, device=torch.device("cpu"))

    th = saved["opt_thresh"]
    tau, band = tune_dual_gate_thresholds(pv, vmc["std_epistemic"], decision_threshold=th)

    cascade = UncertaintyGatedCascade(
        sys1_model=clf,
        mc_model=mlp,
        decision_threshold=th,
        ambiguity_band=band,
        tau_sigma=tau,
        sys2_blend_weight=0.35,
        sys2_auditor=System2Auditor(model_name="heuristic-auditor"),
    )
    out = cascade.process_stream(
        X=Xte,
        df_records=d["test_df"],
        mc_samples=20,
        device=torch.device("cpu"),
        precomputed_sys1_probs=pt,
        precomputed_epistemic_std=tmc["std_epistemic"],
    )
    auto = out["automated_mask"]
    cp = out["final_probs"]

    print(f"[repro] tau_sigma rerun={tau:.6f} saved={saved['tau_sigma']:.6f} | coverage rerun={auto.mean():.6f} saved={saved['coverage']:.6f}")
    print(f"[repro] LightGBM AUC rerun={roc_auc_score(yte, pt):.6f} saved={saved['models'][2]['roc_auc']:.6f}")
    print(f"[repro] Cascade AUC rerun={roc_auc_score(yte, cp):.6f} saved={saved['models'][4]['roc_auc']:.6f}")

    assert np.isclose(tau, saved["tau_sigma"], atol=1e-6), "tau_sigma mismatch!"
    assert np.isclose(auto.mean(), saved["coverage"], atol=1e-6), "coverage mismatch!"
    assert np.isclose(roc_auc_score(yte, pt), saved["models"][2]["roc_auc"], atol=1e-6), "LightGBM AUC mismatch!"
    assert np.isclose(roc_auc_score(yte, cp), saved["models"][4]["roc_auc"], atol=1e-6), "Cascade AUC mismatch!"

    # Silent FN decomposition
    def silent(p):
        pred = p >= th
        return (yte == 1) & (~pred) & (np.maximum(p, 1.0 - p) >= 0.80)

    s_l, s_c = silent(pt), silent(cp)
    print(f"[silentFN] LightGBM={s_l.sum()} Cascade={s_c.sum()} | LightGBM silent FNs inside escalated set={s_l[~auto].sum()}")
    fixed = s_l & ~s_c
    print(
        f"[silentFN] removed={fixed.sum()} -> of these, now correctly flagged (p>=th)={np.sum(fixed & (cp >= th))}, "
        f"merely moved to low-confidence but still missed={np.sum(fixed & (cp < th))}"
    )
    print(
        f"[esc] frauds in escalated set={int(yte[~auto].sum())}/{int(yte.sum())} | "
        f"LightGBM recall on esc={np.mean(pt[~auto][yte[~auto] == 1] >= th):.3f} "
        f"cascade recall on esc={np.mean(cp[~auto][yte[~auto] == 1] >= th):.3f}"
    )
    lgb_esc_fp = int(np.sum((pt[~auto] >= th) & (yte[~auto] == 0)))
    cas_esc_fp = int(np.sum((cp[~auto] >= th) & (yte[~auto] == 0)))
    print(f"[esc] FPs on escalated set: LightGBM={lgb_esc_fp} cascade={cas_esc_fp} (extra FPs={cas_esc_fp - lgb_esc_fp})")

    # Paired bootstrap CIs
    rng = np.random.default_rng(0)
    B = 500
    dA, dP, dF = [], [], []
    for _ in range(B):
        ix = rng.integers(0, len(yte), len(yte))
        y = yte[ix]
        dA.append(roc_auc_score(y, cp[ix]) - roc_auc_score(y, pt[ix]))
        dP.append(average_precision_score(y, cp[ix]) - average_precision_score(y, pt[ix]))
        dF.append(f1_score(y, cp[ix] >= th) - f1_score(y, pt[ix] >= th))
    for n, v in [("dROC (cascade-LGB)", dA), ("dPR", dP), ("dF1", dF)]:
        print(f"[CI] {n}: mean={np.mean(v):+.4f} 95%CI=[{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]")
    aucs = [roc_auc_score(yte[ix], pt[ix]) for ix in (rng.integers(0, len(yte), len(yte)) for _ in range(300))]
    print(f"[CI] LightGBM ROC-AUC 95%CI=[{np.percentile(aucs, 2.5):.4f}, {np.percentile(aucs, 97.5):.4f}]")

    # Latency: batch-1 single transaction vs batch-amortized
    lat = cascade.measure_single_tx_latency_ms(Xte, mc_samples=20, device=torch.device("cpu"))
    t = time.perf_counter()
    clf.predict_proba(Xte)
    lgbB = (time.perf_counter() - t) / len(Xte) * 1000.0
    print(f"[latency] LightGBM batch-amortized={lgbB:.4f} ms/tx | single-tx={lat['scorer_single_tx_ms']:.3f} ms")
    print(f"[latency] MC Dropout 20 passes single-tx={lat['mc_single_tx_ms']:.3f} ms | System-1 single-tx total ~{lat['sys1_single_tx_ms']:.3f} ms")
    print("✅ ALL VERIFICATION CHECKS PASSED EXACTLY.")


if __name__ == "__main__":
    main()
