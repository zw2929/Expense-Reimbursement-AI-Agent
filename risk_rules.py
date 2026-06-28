"""
Risk / fraud rule layer.

After extraction, this module scans the structured records for fraud and
policy-compliance signals and attaches `risk_flags` to each record. It is a
deterministic, auditable rules engine that sits on top of the LLM output —
the kind of decision layer you want to keep explainable in a governance setting.

Signals:
  - duplicate          : same amount + date + location seen more than once
  - amount_anomaly     : amount is a statistical outlier within its category
  - over_policy_cap    : amount exceeds the configured per-item cap for its type
  - weekend_meal       : a business-meal expense dated on a weekend
  - missing_date       : no reliable date (carried over from extraction review)

Everything is configurable through a POLICY dict, so the taxonomy of what
counts as "risky" can evolve without code changes.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List

from parsing import ExpenseRecord


# Default policy. In a real deployment this would live in config / a DB and be
# owned by the policy team, not hard-coded.
DEFAULT_POLICY: Dict = {
    # Per-item hard caps by type_of_reimbursement (USD). None = no cap.
    "per_item_caps": {
        "Hotel": 400.0,
        "Business entertainment and business meals": 150.0,
        "Gas,uber,subway": 120.0,
        "Car Rental": 300.0,
    },
    # Types treated as "meals" for the weekend-meal check.
    "meal_types": ["Business entertainment and business meals"],
    "flag_weekend_meals": True,
    # Amount-anomaly detection (per category) settings.
    "anomaly_min_samples": 4,   # need at least this many to compute a baseline
    "anomaly_z_threshold": 2.5,  # |z-score| above this is flagged
}


@dataclass
class RiskSummary:
    total_records: int = 0
    flagged_records: int = 0
    flag_counts: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return {
            "total_records": self.total_records,
            "flagged_records": self.flagged_records,
            "flag_counts": dict(sorted(self.flag_counts.items())),
        }


def _dup_key(r: ExpenseRecord) -> tuple:
    amount = (r.amount.quantize(Decimal("0.01")) if r.amount is not None else Decimal("0"))
    date = r.date.strftime("%Y-%m-%d") if r.date_known else "unknown"
    loc = (r.location or "").strip().lower()
    return (str(amount), date, loc)


def _detect_duplicates(records: List[ExpenseRecord]) -> None:
    groups: Dict[tuple, List[ExpenseRecord]] = defaultdict(list)
    for r in records:
        groups[_dup_key(r)].append(r)
    for key, group in groups.items():
        if len(group) > 1 and key[0] != "0":  # ignore the $0 placeholder bucket
            for r in group:
                _add_flag(r, "duplicate")


def _detect_amount_anomalies(records: List[ExpenseRecord], policy: Dict) -> None:
    min_samples = int(policy.get("anomaly_min_samples", 4))
    z_threshold = float(policy.get("anomaly_z_threshold", 2.5))

    by_type: Dict[str, List[ExpenseRecord]] = defaultdict(list)
    for r in records:
        if r.amount and r.amount > 0:
            by_type[r.type_of_reimbursement].append(r)

    for _type, group in by_type.items():
        if len(group) < min_samples:
            continue
        amounts = [float(r.amount) for r in group]
        mean = statistics.fmean(amounts)
        stdev = statistics.pstdev(amounts)
        if stdev == 0:
            continue
        for r in group:
            z = (float(r.amount) - mean) / stdev
            if abs(z) >= z_threshold:
                _add_flag(r, "amount_anomaly")


def _apply_policy_rules(records: List[ExpenseRecord], policy: Dict) -> None:
    caps = policy.get("per_item_caps", {}) or {}
    meal_types = set(policy.get("meal_types", []) or [])
    flag_weekend = bool(policy.get("flag_weekend_meals", False))

    for r in records:
        cap = caps.get(r.type_of_reimbursement)
        if cap is not None and r.amount and float(r.amount) > float(cap):
            _add_flag(r, "over_policy_cap")
        if flag_weekend and r.type_of_reimbursement in meal_types and r.date_known:
            if r.date.weekday() >= 5:  # Sat=5, Sun=6
                _add_flag(r, "weekend_meal")
        if not r.date_known:
            _add_flag(r, "missing_date")


def _add_flag(record: ExpenseRecord, flag: str) -> None:
    if flag not in record.risk_flags:
        record.risk_flags.append(flag)


def run_risk_checks(records: List[ExpenseRecord], policy: Dict | None = None) -> RiskSummary:
    """Attach risk_flags to records in-place and return a summary.

    Records flagged for risk are also routed to human review.
    """
    policy = policy or DEFAULT_POLICY

    _detect_duplicates(records)
    _detect_amount_anomalies(records, policy)
    _apply_policy_rules(records, policy)

    summary = RiskSummary(total_records=len(records))
    for r in records:
        if r.risk_flags:
            summary.flagged_records += 1
            # A risk signal is also a reason to look at it by hand.
            r.needs_review = True
            for f in r.risk_flags:
                summary.flag_counts[f] = summary.flag_counts.get(f, 0) + 1
    return summary
