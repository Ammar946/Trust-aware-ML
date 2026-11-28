"""
Uncertainty-Gated Cascade Orchestrator (System-1 to System-2).
Routes high-confidence in-distribution transactions through fast tabular inference,
while escalating ambiguous or high-epistemic-uncertainty transactions to System-2.

Supports the full Hybrid System-1 architecture:
- Primary calibrated tabular scorer (e.g., LightGBM classifier)
- Epistemic uncertainty estimator via MC Dropout (CreditNet PyTorch MLP)
- Margin-based Dual Gate: |p(x) - theta*| >= Delta AND sigma_MC(x) <= tau_sigma
- Contextual System-2 Auditor (live Gemini/OpenAI LLM or offline rule proxy)
"""

from typing import Dict, Any, Optional, Tuple
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.uncertainty.mc_dropout import mc_dropout_predict
from src.system2.serializer import serialize_transaction_case
from src.system2.auditor import System2Auditor


def tune_dual_gate_thresholds(
    val_probs: np.ndarray,
    val_epistemic_std: np.ndarray,
    decision_threshold: float = 0.08,
    epistemic_percentile: float = 94.0,
    target_max_coverage: float = 0.905,
) -> Tuple[float, float]:
    """
    Calibrate Dual Gate thresholds strictly on the Validation set:
    1. tau_sigma: set to `epistemic_percentile` (default 94th) of validation MC Dropout std.
    2. ambiguity_band (Delta): smallest margin around `decision_threshold` achieving
       validation automation coverage <= `target_max_coverage` (~90%).

    Returns:
        (tau_sigma, ambiguity_band)
    """
    val_probs = np.asarray(val_probs).ravel()
    val_epistemic_std = np.asarray(val_epistemic_std).ravel()

    tau_sigma = float(np.percentile(val_epistemic_std, epistemic_percentile))
    best_band = 0.05
    for band in np.linspace(0.02, 0.25, 47):
        val_aleatoric_pass = np.abs(val_probs - decision_threshold) >= band
        val_epistemic_pass = val_epistemic_std <= tau_sigma
        cov = float(np.mean(val_aleatoric_pass & val_epistemic_pass))
        if cov <= target_max_coverage:
            best_band = float(band)
            break

    return tau_sigma, best_band


class UncertaintyGatedCascade:
    """
    Two-Tier Hybrid Cascade:
    - Tier-1: Fast Tabular Scorer (LightGBM or temperature-scaled neural net)
              paired with CreditNet MC Dropout for epistemic uncertainty.
    - Dual Gate: Aleatoric Margin (|p - theta*| >= ambiguity_band) + Epistemic Gate (sigma_MC <= tau_sigma).
    - Tier-2: Contextual LLM / Rule-Proxy Auditor with calibrated probability blending.
    """
    def __init__(
        self,
        sys1_model: Any,
        mc_model: Optional[nn.Module] = None,
        decision_threshold: float = 0.08,
        ambiguity_band: Optional[float] = 0.03,
        tau_sigma: float = 0.0873,
        tau_conf: Optional[float] = None,
        temperature: float = 1.0,
        sys2_blend_weight: Optional[float] = 0.35,
        include_base_rate_context: bool = False,
        base_rate: float = 0.02055,
        sys2_auditor: Optional[System2Auditor] = None,
    ):
        self.sys1_model = sys1_model
        self.mc_model = mc_model if mc_model is not None else (
            sys1_model if isinstance(sys1_model, nn.Module) else None
        )
        if self.mc_model is None:
            raise ValueError(
                "UncertaintyGatedCascade requires an nn.Module `mc_model` "
                "(or an nn.Module `sys1_model`) to compute MC Dropout epistemic uncertainty."
            )

        self.decision_threshold = float(decision_threshold)
        self.ambiguity_band = float(ambiguity_band) if ambiguity_band is not None else None
        self.tau_sigma = float(tau_sigma)
        self.tau_conf = float(tau_conf) if tau_conf is not None else None
        self.temperature = max(1e-4, float(temperature))
        self.sys2_blend_weight = sys2_blend_weight
        self.include_base_rate_context = include_base_rate_context
        self.base_rate = float(base_rate)
        self.sys2_auditor = sys2_auditor or System2Auditor()

    def _predict_sys1_probs(
        self,
        X: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        """Compute primary System-1 calibrated probabilities."""
        if hasattr(self.sys1_model, "predict_proba") and not isinstance(self.sys1_model, nn.Module):
            probs = self.sys1_model.predict_proba(X)
            return np.asarray(probs[:, 1] if probs.ndim == 2 else probs).ravel()

        # PyTorch nn.Module scorer
        self.sys1_model.to(device)
        self.sys1_model.eval()
        with torch.no_grad():
            logits = self.sys1_model(torch.from_numpy(X).float().to(device)).cpu().numpy().ravel()
        scaled_logits = logits / self.temperature
        return 1.0 / (1.0 + np.exp(-np.clip(scaled_logits, -50.0, 50.0)))

    def evaluate_gate(
        self,
        sys1_probs: np.ndarray,
        epistemic_std: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Evaluate Dual Uncertainty Gate conditions on System-1 outputs."""
        sys1_probs = np.asarray(sys1_probs).ravel()
        epistemic_std = np.asarray(epistemic_std).ravel()
        confidence = np.maximum(sys1_probs, 1.0 - sys1_probs)

        if self.ambiguity_band is not None:
            aleatoric_pass = np.abs(sys1_probs - self.decision_threshold) >= self.ambiguity_band
        elif self.tau_conf is not None:
            aleatoric_pass = confidence >= self.tau_conf
        else:
            aleatoric_pass = np.ones_like(sys1_probs, dtype=bool)

        epistemic_pass = epistemic_std <= self.tau_sigma
        automated_mask = aleatoric_pass & epistemic_pass

        return {
            "aleatoric_pass": aleatoric_pass,
            "epistemic_pass": epistemic_pass,
            "automated_mask": automated_mask,
            "escalated_mask": ~automated_mask,
            "confidence": confidence,
        }

    def measure_single_tx_latency_ms(
        self,
        x_single: np.ndarray,
        mc_samples: int = 20,
        n_scorer_runs: int = 200,
        n_mc_runs: int = 50,
        device: Optional[torch.device] = None,
    ) -> Dict[str, float]:
        """Benchmark true single-transaction (batch_size=1) inference latency in ms."""
        if device is None:
            device = torch.device("cpu")

        x1 = np.asarray(x_single[:1], dtype=np.float32)
        xt1 = torch.from_numpy(x1).float().to(device)

        t0 = time.perf_counter()
        for _ in range(n_scorer_runs):
            self._predict_sys1_probs(x1, device)
        scorer_ms = ((time.perf_counter() - t0) / n_scorer_runs) * 1000.0

        self.mc_model.to(device)
        self.mc_model.train()
        t1 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_mc_runs):
                for _ in range(mc_samples):
                    self.mc_model(xt1)
        mc_ms = ((time.perf_counter() - t1) / n_mc_runs) * 1000.0

        return {
            "scorer_single_tx_ms": float(scorer_ms),
            "mc_single_tx_ms": float(mc_ms),
            "sys1_single_tx_ms": float(scorer_ms + mc_ms),
        }

    def process_stream(
        self,
        X: np.ndarray,
        df_records: pd.DataFrame,
        mc_samples: int = 20,
        device: Optional[torch.device] = None,
        max_sys2_samples: Optional[int] = None,
        precomputed_sys1_probs: Optional[np.ndarray] = None,
        precomputed_epistemic_std: Optional[np.ndarray] = None,
        precomputed_sys1_time: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run the full two-tier cascade across an incoming batch of transactions.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        N = len(X)

        # ==========================================
        # STEP 1: System-1 Fast Inference & Uncertainty
        # ==========================================
        if precomputed_sys1_probs is not None:
            sys1_calibrated_probs = np.asarray(precomputed_sys1_probs, dtype=float).ravel()
            t_prob = 0.0
        else:
            tp0 = time.time()
            sys1_calibrated_probs = self._predict_sys1_probs(X, device)
            t_prob = time.time() - tp0

        if precomputed_epistemic_std is not None:
            sys1_epistemic_std = np.asarray(precomputed_epistemic_std, dtype=float).ravel()
            t_mc = 0.0
        else:
            tm0 = time.time()
            mc_res = mc_dropout_predict(
                self.mc_model,
                torch.from_numpy(X).float(),
                n_samples=mc_samples,
                device=device,
            )
            sys1_epistemic_std = mc_res["std_epistemic"]
            t_mc = time.time() - tm0

        sys1_time = precomputed_sys1_time if precomputed_sys1_time is not None else (t_prob + t_mc)

        # ==========================================
        # STEP 2: Dual Gate Evaluation
        # ==========================================
        gate = self.evaluate_gate(sys1_calibrated_probs, sys1_epistemic_std)
        aleatoric_pass = gate["aleatoric_pass"]
        epistemic_pass = gate["epistemic_pass"]
        automated_mask = gate["automated_mask"]
        escalated_mask = gate["escalated_mask"]
        confidence = gate["confidence"]

        n_automated = int(np.sum(automated_mask))
        n_escalated = int(np.sum(escalated_mask))
        coverage = float(n_automated / max(1, N))

        # ==========================================
        # STEP 3: System-1 Automated Decisions
        # ==========================================
        final_probs = np.copy(sys1_calibrated_probs)
        final_preds = (sys1_calibrated_probs >= self.decision_threshold).astype(int)
        decision_tiers = np.array(["SYSTEM_1_AUTOMATED"] * N, dtype=object)
        rationales = np.array(["Cleared automatically by System-1 Dual Gate."] * N, dtype=object)

        # ==========================================
        # STEP 4: System-2 Escalation
        # ==========================================
        escalated_indices = np.where(escalated_mask)[0]
        if max_sys2_samples is not None and len(escalated_indices) > max_sys2_samples:
            eval_escalated_indices = escalated_indices[:max_sys2_samples]
        else:
            eval_escalated_indices = escalated_indices

        t2_start = time.time()
        for idx in eval_escalated_indices:
            row = df_records.iloc[idx]

            triggers = []
            if not aleatoric_pass[idx]:
                if self.ambiguity_band is not None:
                    triggers.append(
                        f"Ambiguous Aleatoric Margin (|{sys1_calibrated_probs[idx]:.3f} - "
                        f"{self.decision_threshold:.2f}| < {self.ambiguity_band:.2f})"
                    )
                else:
                    triggers.append(f"Low Aleatoric Confidence ({confidence[idx]:.2f} < {self.tau_conf:.2f})")
            if not epistemic_pass[idx]:
                triggers.append(
                    f"High Epistemic Variance ({sys1_epistemic_std[idx]:.4f} > {self.tau_sigma:.4f})"
                )
            trigger_str = " & ".join(triggers) if triggers else "Dual Gate Escalation"

            brief = serialize_transaction_case(
                row=row,
                sys1_prob=float(sys1_calibrated_probs[idx]),
                sys1_uncertainty=float(sys1_epistemic_std[idx]),
                gate_reason=trigger_str,
                include_base_rate_context=self.include_base_rate_context,
                base_rate=self.base_rate,
                decision_threshold=self.decision_threshold,
            )

            audit_result = self.sys2_auditor.audit_case(
                case_text=brief,
                raw_row=row.to_dict(),
                sys1_prob=float(sys1_calibrated_probs[idx]),
                decision_threshold=self.decision_threshold,
            )

            if self.sys2_blend_weight is not None:
                w = float(self.sys2_blend_weight)
                final_probs[idx] = (1.0 - w) * float(sys1_calibrated_probs[idx]) + w * float(
                    audit_result["fraud_probability"]
                )
                final_preds[idx] = int(final_probs[idx] >= self.decision_threshold)
            else:
                final_probs[idx] = float(audit_result["fraud_probability"])
                final_preds[idx] = 1 if audit_result["verdict"] == "FRAUD_CONFIRMED" else 0

            decision_tiers[idx] = "SYSTEM_2_AUDITED"
            rationales[idx] = audit_result["rationale"]

        sys2_time = time.time() - t2_start
        total_time = max(1e-9, sys1_time + sys2_time)

        return {
            "final_probs": final_probs,
            "final_preds": final_preds,
            "sys1_probs": sys1_calibrated_probs,
            "sys1_epistemic_std": sys1_epistemic_std,
            "confidence": confidence,
            "aleatoric_pass": aleatoric_pass,
            "epistemic_pass": epistemic_pass,
            "automated_mask": automated_mask,
            "escalated_mask": escalated_mask,
            "decision_tiers": decision_tiers,
            "rationales": rationales,
            "n_automated": n_automated,
            "n_escalated": n_escalated,
            "coverage": coverage,
            "sys1_time": sys1_time,
            "sys2_time": sys2_time,
            "total_time": total_time,
            "throughput_tps": N / total_time,
        }
