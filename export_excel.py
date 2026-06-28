from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import List

import pandas as pd

from parsing import ExpenseRecord


def export_to_excel(records: List[ExpenseRecord], output_path: str) -> None:
    details_rows = []
    for r in records:
        details_rows.append(
            {
                "No.": r.no,
                "Date": r.date.strftime("%m/%d/%y"),
                "Broad Categories of Reimbursement": r.broad_category,
                "Type of Reimbursement": r.type_of_reimbursement,
                "Amount": float(r.amount),
                "Location": r.location,
                "Item/purpose": r.item_purpose,
            }
        )

    df_details = pd.DataFrame(details_rows)

    summary_map: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    for r in records:
        summary_map[r.type_of_reimbursement] += r.amount

    summary_rows = []
    grand_total = Decimal("0")
    for t, amt in summary_map.items():
        summary_rows.append(
            {
                "Type of Reimbursement": t,
                "Sum of Amount": float(amt),
            }
        )
        grand_total += amt

    summary_rows.append(
        {
            "Type of Reimbursement": "Grand Total",
            "Sum of Amount": float(grand_total),
        }
    )
    df_summary = pd.DataFrame(summary_rows)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, index=False, sheet_name="summary")
        df_details.to_excel(writer, index=False, sheet_name="details")

