"""
Unit tests for the unified UncertaintyGatedCascade, serializer base-rate anchoring,
and System2Auditor API timeout fallback handling.
"""

import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

from src.models.credit_net import CreditNet
from src.selective.cascade import UncertaintyGatedCascade, tune_dual_gate_thresholds
from src.system2.serializer import serialize_transaction_case
from src.system2.auditor import System2Auditor


class DummyScorer:
    """Deterministic scorer returning pre-specified probabilities for testing."""
    def __init__(self, probs: np.ndarray):
        self._probs = np.asarray(probs, dtype=float)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self._probs[: len(X)]
        return np.column_stack([1.0 - p, p])


class TestCascadeAndAuditor(unittest.TestCase):

    def setUp(self):
        self.benign_row = {
            "transaction_id": "TXN-TEST-01",
            "customer_id": "CUS-01",
            "transaction_datetime": "2026-11-10 10:00:00",
            "transaction_amount": 35.0,
            "merchant_category": "Entertainment & Streaming",
            "merchant_country": "Canada",
            "transaction_channel": "Web",
            "device_type": "Desktop",
            "browser": "Firefox",
            "card_present": 0,
            "international_transaction": 0,
            "high_risk_country": 0,
            "used_chip": 1,
            "used_pin": 0,
            "distance_from_home_km": 15.0,
            "distance_from_last_tx_km": 5.0,
            "transactions_last_1h": 1,
            "amount_last_1h": 35.0,
            "amount_vs_avg_ratio": 1.0,
            "avg_transaction_amount_30d": 35.0,
            "num_declined_last_30d": 0,
            "num_chargebacks_ever": 0,
        }

    def test_serializer_base_rate_context(self):
        brief_plain = serialize_transaction_case(
            pd.Series(self.benign_row), sys1_prob=0.082, sys1_uncertainty=0.05
        )
        self.assertNotIn("[BASELINE CALIBRATION CONTEXT]", brief_plain)

        brief_calibrated = serialize_transaction_case(
            pd.Series(self.benign_row),
            sys1_prob=0.0822,
            sys1_uncertainty=0.05,
            include_base_rate_context=True,
            base_rate=0.02055,
            decision_threshold=0.08,
        )
        self.assertIn("[BASELINE CALIBRATION CONTEXT]", brief_calibrated)
        self.assertIn("2.06%", brief_calibrated)
        self.assertIn("4.0x", brief_calibrated)

    def test_gemini_timeout_fallback_clears_benign_transaction(self):
        """Regression test: API timeout must use raw_row + sys1_prob, NOT hardcode 0.5 -> FRAUD."""
        auditor = System2Auditor(model_name="gemini-3.5-flash-lite", api_key="dummy-test-key")
        with patch("requests.post", side_effect=TimeoutError("Simulated API timeout")), patch("time.sleep"):
            res = auditor.audit_case(
                case_text="dummy brief",
                raw_row=self.benign_row,
                sys1_prob=0.055,
                decision_threshold=0.08,
            )
        self.assertEqual(res["verdict"], "LEGITIMATE_CLEARED")
        self.assertEqual(res["source"], "heuristic_fallback")
        self.assertLess(res["fraud_probability"], 0.50)

    def test_row_none_fallback_respects_decision_threshold(self):
        auditor = System2Auditor(model_name="heuristic-auditor")
        res_low = auditor.audit_case("brief", raw_row=None, sys1_prob=0.05, decision_threshold=0.08)
        self.assertEqual(res_low["verdict"], "LEGITIMATE_CLEARED")

        res_high = auditor.audit_case("brief", raw_row=None, sys1_prob=0.15, decision_threshold=0.08)
        self.assertEqual(res_high["verdict"], "FRAUD_CONFIRMED")

    def test_hybrid_cascade_routing_and_blending(self):
        torch.manual_seed(0)
        mlp = CreditNet(input_dim=4, hidden_dims=(8, 4), dropout_rate=0.2)
        probs = np.array([0.01, 0.082, 0.45, 0.01], dtype=float)
        uncertainties = np.array([0.02, 0.03, 0.02, 0.12], dtype=float)
        scorer = DummyScorer(probs)

        cascade = UncertaintyGatedCascade(
            sys1_model=scorer,
            mc_model=mlp,
            decision_threshold=0.08,
            ambiguity_band=0.03,
            tau_sigma=0.0873,
            sys2_blend_weight=0.35,
            sys2_auditor=System2Auditor(model_name="heuristic-auditor"),
        )

        X = np.zeros((4, 4), dtype=np.float32)
        df_records = pd.DataFrame([self.benign_row] * 4)
        out = cascade.process_stream(
            X=X,
            df_records=df_records,
            precomputed_sys1_probs=probs,
            precomputed_epistemic_std=uncertainties,
        )

        # idx 0 (p=0.01, u=0.02) & idx 2 (p=0.45, u=0.02) automated;
        # idx 1 (|0.082-0.08|<0.03) & idx 3 (u=0.12>0.0873) escalated
        np.testing.assert_array_equal(out["automated_mask"], np.array([True, False, True, False]))
        self.assertEqual(out["n_automated"], 2)
        self.assertEqual(out["n_escalated"], 2)

    def test_tune_dual_gate_thresholds(self):
        rng = np.random.default_rng(42)
        val_probs = rng.beta(0.3, 5.0, size=500)
        val_std = rng.uniform(0.01, 0.10, size=500)
        tau_sigma, band = tune_dual_gate_thresholds(val_probs, val_std, decision_threshold=0.08)
        self.assertAlmostEqual(tau_sigma, float(np.percentile(val_std, 94.0)), places=6)
        self.assertGreaterEqual(band, 0.02)


if __name__ == "__main__":
    unittest.main()
