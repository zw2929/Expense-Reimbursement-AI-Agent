from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Tuple

from llm_client import LLMClient


@dataclass
class ExpenseRecord:
    no: int
    date: datetime
    broad_category: str
    type_of_reimbursement: str
    amount: Decimal
    location: str
    item_purpose: str
    page_index: int


BROAD_CATEGORIES = [
    "Train,flight,boat",
    "Traffice expenses on business trips",
    "Rental car expenses",
    "Accommodation",
    "Business entertainment and business meals",
    "Advertising/sponsorship/Events tickets",
]

TYPES_OF_REIMBURSEMENT = [
    "Train,flight,boat",
    "Gas,uber,subway",
    "Car Rental",
    "Hotel",
    "Business entertainment and business meals",
    "Advertising/sponsorship/Events tickets",
]


def build_prompt_for_image() -> str:
    """Prompt for vision LLM: look at the attached receipt/expense image(s)."""
    categories_block = "\n".join(f"- {c}" for c in BROAD_CATEGORIES)
    types_block = "\n".join(f"- {t}" for t in TYPES_OF_REIMBURSEMENT)
    return f"""
Look at the attached receipt/expense image(s). Extract every distinct expense item visible.

Task:
- Identify each distinct expense item in the image(s).
- For each item, output an object with:
  - "date": in MM/DD/YY format (e.g. "10/09/25"). If not visible, guess from context or use null.
  - "location": city and state if possible (e.g. "Dallas, TX").
  - "amount": number without currency symbol, e.g. 343.97
  - "item_purpose": short English description of the purpose (translate if needed).
  - "broad_category": one of the following EXACT strings:
{categories_block}
  - "type_of_reimbursement": one of the following EXACT strings:
{types_block}

Rules:
- Use USD-style decimal with '.'.
- If unsure between categories, choose the most likely one.
- Output ONLY a JSON array, no other text. Example:
[
  {{"date": "10/08/25", "location": "San Diego, CA", "amount": 343.97, "item_purpose": "Business trip for NABS, round flights SAN - DFW", "broad_category": "Train,flight,boat", "type_of_reimbursement": "Train,flight,boat"}}
]
"""


def build_prompt_for_page(page_text: str) -> str:
    categories_block = "\n".join(f"- {c}" for c in BROAD_CATEGORIES)
    types_block = "\n".join(f"- {t}" for t in TYPES_OF_REIMBURSEMENT)
    return f"""
You are extracting business expense items from OCR text of one PDF page.

OCR TEXT (one page):
\"\"\"{page_text}\"\"\"

Task:
- Identify each distinct expense item on this page.
- For each item, output an object with:
  - "date": in MM/DD/YY format (e.g. "10/09/25"). If there is no clear date, guess based on context or leave null.
  - "location": city and state if possible (e.g. "Dallas, TX").
  - "amount": number without currency symbol, e.g. 343.97
  - "item_purpose": short English description of the purpose (you can translate from other languages).
  - "broad_category": one of the following EXACT strings:
{categories_block}
  - "type_of_reimbursement": one of the following EXACT strings:
{types_block}

Rules:
- Use USD-style decimal with '.'.
- If you are unsure between multiple categories, choose the most likely one.
- Output ONLY a JSON array, for example:
[
  {{
    "date": "10/08/25",
    "location": "San Diego, CA",
    "amount": 343.97,
    "item_purpose": "Business trip for NABS, round flights SAN - DFW",
    "broad_category": "Train,flight,boat",
    "type_of_reimbursement": "Train,flight,boat"
  }}
]
"""


def _raw_items_to_records(
    raw: List[dict], page_index: int, start_no: int
) -> List[ExpenseRecord]:
    """Convert LLM JSON array of items into ExpenseRecord list."""
    records: List[ExpenseRecord] = []
    current_no = start_no
    for item in raw:
        date_str = item.get("date") or ""
        try:
            dt = datetime.strptime(date_str, "%m/%d/%y")
        except Exception:
            dt = datetime.now()

        amount_value = item.get("amount")
        try:
            amount = Decimal(str(amount_value))
        except Exception:
            continue

        broad = item.get("broad_category", "")
        type_reim = item.get("type_of_reimbursement", "")

        if broad not in BROAD_CATEGORIES:
            broad = BROAD_CATEGORIES[0]
        if type_reim not in TYPES_OF_REIMBURSEMENT:
            type_reim = TYPES_OF_REIMBURSEMENT[0]

        rec = ExpenseRecord(
            no=current_no,
            date=dt,
            broad_category=broad,
            type_of_reimbursement=type_reim,
            amount=amount,
            location=item.get("location", "") or "",
            item_purpose=item.get("item_purpose", "") or "",
            page_index=page_index,
        )
        records.append(rec)
        current_no += 1
    return records


def parse_page_with_llm(client: LLMClient, page_text: str, page_index: int, start_no: int) -> List[ExpenseRecord]:
    records, _raw = parse_page_with_llm_with_raw(client, page_text, page_index, start_no)
    return records


def parse_page_with_llm_with_raw(
    client: LLMClient, page_text: str, page_index: int, start_no: int
) -> Tuple[List[ExpenseRecord], Any]:
    if not page_text.strip():
        return [], []

    prompt = build_prompt_for_page(page_text)
    raw = client.chat_json(prompt)
    if not isinstance(raw, list):
        raw = [raw] if isinstance(raw, dict) else []
    return _raw_items_to_records(raw, page_index, start_no), raw


def parse_image_with_llm(
    client: LLMClient, image_paths: List[str], page_index: int, start_no: int
) -> List[ExpenseRecord]:
    records, _raw = parse_image_with_llm_with_raw(client, image_paths, page_index, start_no)
    return records


def parse_image_with_llm_with_raw(
    client: LLMClient, image_paths: List[str], page_index: int, start_no: int
) -> Tuple[List[ExpenseRecord], Any]:
    """Use vision LLM to extract expense items from one or more receipt images."""
    if not image_paths:
        return [], []
    prompt = build_prompt_for_image()
    raw = client.chat_json_vision(prompt, image_paths)
    if not isinstance(raw, list):
        raw = [raw] if isinstance(raw, dict) else []
    return _raw_items_to_records(raw, page_index, start_no), raw

