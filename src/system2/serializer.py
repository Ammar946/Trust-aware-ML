"""
System-2 Tabular-to-Text Serializer.
Converts structured transaction records into rich natural-language case briefs
for LLM reasoning and human audit (following TabLLM and FinFRE-RAG formulations).
"""

from typing import Optional
import pandas as pd


DEFAULT_STREAM_BASE_RATE = 0.02055  # 2,055 / 100,000 (2.06%) in 2026 dataset
DEFAULT_DECISION_THRESHOLD = 0.08


def serialize_transaction_case(
    row: pd.Series,
    sys1_prob: Optional[float] = None,
    sys1_uncertainty: Optional[float] = None,
    gate_reason: Optional[str] = None,
    include_base_rate_context: bool = False,
    blind_sys1_score: bool = False,
    base_rate: float = DEFAULT_STREAM_BASE_RATE,
    decision_threshold: float = DEFAULT_DECISION_THRESHOLD,
) -> str:
    """
    Serialize a single transaction row into a structured natural-language case summary.

    Args:
        row: Pandas Series representing a single transaction record.
        sys1_prob: Calibrated System-1 predicted fraud probability in [0, 1].
        sys1_uncertainty: MC Dropout epistemic standard deviation.
        gate_reason: Human-readable explanation of which Dual Gate check triggered escalation.
        include_base_rate_context: Whether to append explicit class-prior anchoring context
            and additional forensic fields to prevent LLM 50%-threshold probability anchoring.
        base_rate: Underlying fraud prevalence in the transaction stream (default 2.055%).
        decision_threshold: Cost-optimal operating decision threshold theta* (default 0.08).
    """
    txn_id = row.get("transaction_id", "N/A")
    cust_id = row.get("customer_id", "N/A")
    dt = str(row.get("transaction_datetime", "N/A"))
    amount = float(row.get("transaction_amount", 0.0))
    category = row.get("merchant_category", "Unknown")
    country = row.get("merchant_country", "Unknown")
    channel = row.get("transaction_channel", "Unknown")
    device = row.get("device_type", "Unknown")
    browser = row.get("browser", "N/A")
    card_present = "Yes" if int(row.get("card_present", 0)) == 1 else "No (Online/CNP)"

    # Behavioral context
    dist_home = float(row.get("distance_from_home_km", 0.0))
    dist_last_tx = float(row.get("distance_from_last_tx_km", 0.0))
    tx_1h = int(row.get("transactions_last_1h", 0))
    amt_1h = float(row.get("amount_last_1h", 0.0))
    ratio_avg = float(row.get("amount_vs_avg_ratio", 1.0))
    avg_30d = float(row.get("avg_transaction_amount_30d", 0.0))

    # Risk indicators
    declined_30d = int(row.get("num_declined_last_30d", 0))
    chargebacks = int(row.get("num_chargebacks_ever", 0))
    high_risk_country = "Yes" if int(row.get("high_risk_country", 0)) == 1 else "No"
    intl = "Yes" if int(row.get("international_transaction", 0)) == 1 else "No"

    # Extended forensic signals when base-rate context is enabled
    extra_forensics = ""
    if include_base_rate_context:
        used_chip = "Yes" if int(row.get("used_chip", 0)) == 1 else "No"
        used_pin = "Yes" if int(row.get("used_pin", 0)) == 1 else "No"
        tx_24h = int(row.get("transactions_last_24h", tx_1h))
        amt_24h = float(row.get("amount_last_24h", amt_1h))
        acct_days = int(row.get("account_age_days", 365))
        cred_score = int(row.get("credit_score", 700))
        cred_limit = float(row.get("credit_limit", 5000.0))
        email_dom = str(row.get("email_domain", "N/A"))
        tx_hour = int(row.get("transaction_hour", 12))
        extra_forensics = (
            f"- Hardware Auth: Chip={used_chip} | PIN={used_pin} | Local Hour={tx_hour:02d}:00\n"
            f"- 24h Activity: {tx_24h} transactions (${amt_24h:.2f}) | Account Age: {acct_days} days\n"
            f"- Credit Profile: Score={cred_score}, Limit=${cred_limit:.0f} | Email Domain: {email_dom}\n"
        )

    # System-1 Gate context
    gate_context = ""
    if sys1_prob is not None:
        unc_val = 0.0 if sys1_uncertainty is None else float(sys1_uncertainty)
        if blind_sys1_score:
            pct_prior = round(max(float(base_rate), 1e-6) * 100.0 + 1e-12, 2)
            gate_context = (
                f"\n[SYSTEM-1 TRIAGE & CALIBRATION CONTEXT]\n"
                f"- Triage Routing: Escalated from the Dual Gate ambiguous zone (exact numeric System-1 score withheld to prevent anchoring).\n"
                f"- Epistemic Uncertainty (MC Dropout Std): {unc_val:.4f}\n"
                f"- Prior Context: Overall stream fraud rate is {pct_prior:.2f}%, but within this escalated ambiguous slice empirical fraud prevalence is ~8.6%–37.5%. Cost-optimal block threshold is θ* = {decision_threshold * 100:.1f}%.\n"
                f"- Calibration Rule: Independently assess forensic evidence on the calibrated probability scale (0.02 = benign baseline, {decision_threshold:.2f} = fraud block threshold θ*, 0.15–0.85 = strong compounding fraud indicators). Set verdict='FRAUD_CONFIRMED' when compounding risk factors (e.g., high-risk country, unauthenticated CNP without chip/PIN, prior chargebacks/declines, unusual velocity/amount/distance) justify `fraud_probability` >= {decision_threshold:.2f}; set verdict='LEGITIMATE_CLEARED' when benign travel/subscription/in-store context explains the transaction.\n"
            )
        else:
            gate_context = (
                f"\n[SYSTEM-1 TRIAGE SIGNAL]\n"
                f"- Model Predicted Fraud Probability: {sys1_prob * 100:.2f}%\n"
                f"- Epistemic Uncertainty (MC Dropout Std): {unc_val:.4f}\n"
                f"- Escalation Trigger: {gate_reason if gate_reason else 'Exceeded Uncertainty Threshold'}\n"
            )
            if include_base_rate_context:
                safe_prior = max(float(base_rate), 1e-6)
                risk_mult = float(sys1_prob) / safe_prior
                pct_prior = round(safe_prior * 100.0 + 1e-12, 2)
                gate_context += (
                    f"\n[BASELINE CALIBRATION CONTEXT]\n"
                    f"- Stream Fraud Base Rate: {pct_prior:.2f}%\n"
                    f"- Cost-Optimal Decision Threshold (θ*): {decision_threshold * 100:.1f}%\n"
                    f"- Relative Risk Elevation: {sys1_prob * 100:.2f}% represents a {risk_mult:.1f}x "
                    f"elevation above baseline risk (do NOT assume a 50% decision boundary).\n"
                    f"- Calibration Rule: Output `fraud_probability` on this calibrated scale "
                    f"(0.02 = normal baseline, {decision_threshold:.2f} = block threshold θ*, >=0.15 = strong fraud). "
                    f"Set verdict='FRAUD_CONFIRMED' if and only if your calibrated `fraud_probability` >= {decision_threshold:.2f} "
                    f"(e.g., when high-risk country, unauthenticated CNP without chip/PIN, prior chargebacks/declines, "
                    f"overnight hour, or multi-factor anomalies outweigh benign travel/subscription context); "
                    f"otherwise set verdict='LEGITIMATE_CLEARED'.\n"
                )

    case_text = f"""=== FRAUD INVESTIGATION BRIEF: {txn_id} ===
Customer ID: {cust_id} | Timestamp: {dt}

[TRANSACTION DETAILS]
- Amount: ${amount:.2f} (Merchant Category: {category})
- Merchant Location: {country} (High-Risk Country: {high_risk_country})
- Channel: {channel} | Card Present: {card_present}
- Device / Browser: {device} / {browser}
- International Transaction: {intl}

[CUSTOMER BEHAVIORAL PROFILE & VELOCITY]
- Velocity Spike: {tx_1h} transactions in the last 1 hour (Total ${amt_1h:.2f})
- Amount Deviation: {ratio_avg:.2f}x compared to 30-day average (${avg_30d:.2f})
- Distance Anomaly: {dist_home:.1f} km from registered home | {dist_last_tx:.1f} km from previous transaction
- Prior Account Flags: {declined_30d} declined transactions in last 30 days | {chargebacks} previous chargebacks
{extra_forensics}{gate_context}
TASK: Analyze whether this transaction represents genuine fraud (e.g., account takeover, stolen card, synthetic identity) or an unusual legitimate purchase. Provide a verdict, risk level, and a concise 2-sentence rationale.
"""
    return case_text.strip()
