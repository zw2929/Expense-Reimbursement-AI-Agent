from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any, Dict, List

import pandas as pd

from parsing import ExpenseRecord


def _detail_row(r: ExpenseRecord) -> Dict[str, Any]:
    return {
        "No.": r.no,
        "Date": r.date.strftime("%m/%d/%y") if r.date_known else "",
        "Broad Categories of Reimbursement": r.broad_category,
        "Type of Reimbursement": r.type_of_reimbursement,
        "Amount": float(r.amount),
        "Location": r.location,
        "Item/purpose": r.item_purpose,
        "Confidence": r.confidence,
        "Needs Review": "YES" if r.needs_review else "",
        "Review Reasons": "; ".join(r.review_reasons),
        "Risk Flags": "; ".join(r.risk_flags),
        "Page": r.page_index,
    }


def records_to_detail_df(records: List[ExpenseRecord]) -> pd.DataFrame:
    return pd.DataFrame([_detail_row(r) for r in records])


def records_to_summary_df(records: List[ExpenseRecord]) -> pd.DataFrame:
    summary_map: Dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    for r in records:
        summary_map[r.type_of_reimbursement] += r.amount

    summary_rows: List[Dict[str, Any]] = []
    grand_total = Decimal("0")
    for t, amt in summary_map.items():
        summary_rows.append({"Type of Reimbursement": t, "Sum of Amount": float(amt)})
        grand_total += amt
    summary_rows.append({"Type of Reimbursement": "Grand Total", "Sum of Amount": float(grand_total)})
    return pd.DataFrame(summary_rows)


def export_to_excel(records: List[ExpenseRecord], output_path: str) -> None:
    df_summary = records_to_summary_df(records)
    df_details = records_to_detail_df(records)

    review = [r for r in records if r.needs_review]
    risky = [r for r in records if r.risk_flags]
    df_review = records_to_detail_df(review)
    df_risk = records_to_detail_df(risky)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, index=False, sheet_name="summary")
        df_details.to_excel(writer, index=False, sheet_name="details")
        # Sheets are always written (even if empty) so reviewers know they exist.
        df_review.to_excel(writer, index=False, sheet_name="review_queue")
        df_risk.to_excel(writer, index=False, sheet_name="risk_flags")
