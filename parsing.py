from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

from llm_client import LLMClient


# Confidence below this routes a record into the human-review queue.
DEFAULT_CONFIDENCE_THRESHOLD = 0.6

# Surfaced (instead of silently coerced) when the model returns a category
# that is not in our taxonomy. Seeing this in the output is itself a signal.
UNCATEGORIZED = "Uncategorized"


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
    # --- review / risk metadata (added for governance) ---
    confidence: float = 1.0
    needs_review: bool = False
    review_reasons: List[str] = field(default_factory=list)
    risk_flags: List[str] = field(default_factory=list)
    date_known: bool = True  # False when the date had to be guessed/defaulted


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


def _common_rules_block() -> str:
    categories_block = "\n".join(f"- {c}" for c in BROAD_CATEGORIES)
    types_block = "\n".join(f"- {t}" for t in TYPES_OF_REIMBURSEMENT)
    return f"""For each item, output an object with:
  - "date": in MM/DD/YY format (e.g. "10/09/25"). If there is no clear date, use null (do NOT invent one).
  - "location": city and state if possible (e.g. "Dallas, TX").
  - "amount": number without currency symbol, e.g. 343.97
  - "item_purpose": short English description of the purpose (translate if needed).
  - "broad_category": one of the following EXACT strings:
{categories_block}
  - "type_of_reimbursement": one of the following EXACT strings:
{types_block}
  - "confidence": your confidence in THIS item, a number from 0 to 1.

Rules:
- Use USD-style decimal with '.'.
- If a field is genuinely not present, use null rather than guessing.
- If the category does not fit any option, still pick the closest one but set confidence low."""


def build_prompt_for_image(retry_hint: str = "") -> str:
    """Prompt for vision LLM: look at the attached receipt/expense image(s)."""
    hint = f"\n\n{retry_hint}\n" if retry_hint else ""
    return f"""
Look at the attached receipt/expense image(s). Extract every distinct expense item visible.{hint}

Task:
- Identify each distinct expense item in the image(s).
- {_common_rules_block()}
- Output ONLY a JSON array, no other text. Example:
[
  {{"date": "10/08/25", "location": "San Diego, CA", "amount": 343.97, "item_purpose": "Business trip for NABS, round flights SAN - DFW", "broad_category": "Train,flight,boat", "type_of_reimbursement": "Train,flight,boat", "confidence": 0.95}}
]
"""


def build_prompt_for_page(page_text: str, retry_hint: str = "") -> str:
    hint = f"\n\n{retry_hint}\n" if retry_hint else ""
    return f"""
You are extracting business expense items from OCR text of one PDF page.{hint}

OCR TEXT (one page):
\"\"\"{page_text}\"\"\"

Task:
- Identify each distinct expense item on this page.
- {_common_rules_block()}
- Output ONLY a JSON array, for example:
[
  {{"date": "10/08/25", "location": "San Diego, CA", "amount": 343.97, "item_purpose": "Business trip for NABS, round flights SAN - DFW", "broad_category": "Train,flight,boat", "type_of_reimbursement": "Train,flight,boat", "confidence": 0.95}}
]
"""


def _parse_confidence(value: Any) -> Optional[float]:
    try:
        c = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, min(1.0, c))


def _raw_items_to_records(
    raw: List[dict],
    page_index: int,
    start_no: int,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> List[ExpenseRecord]:
    """Convert LLM JSON array of items into ExpenseRecord list.

    Instead of silently dropping/defaulting bad data, every problem is recorded
    as a review reason and lowers the record's confidence, so questionable
    extractions are routed to a human reviewer rather than hidden.
    """
    records: List[ExpenseRecord] = []
    current_no = start_no
    for item in raw:
        if not isinstance(item, dict):
            continue
        reasons: List[str] = []

        # --- date ---
        date_str = item.get("date") or ""
        date_known = True
        try:
            dt = datetime.strptime(str(date_str), "%m/%d/%y")
        except Exception:
            dt = datetime.now()
            date_known = False
            reasons.append("date_missing_or_unparseable")

        # --- amount: keep the record (flagged) instead of dropping it ---
        amount_value = item.get("amount")
        try:
            amount = Decimal(str(amount_value))
            if amount <= 0:
                reasons.append("amount_non_positive")
        except Exception:
            amount = Decimal("0")
            reasons.append("amount_unparseable")

        # --- categories: surface invalid values as Uncategorized, don't hide them ---
        broad = (item.get("broad_category") or "").strip()
        type_reim = (item.get("type_of_reimbursement") or "").strip()
        if broad not in BROAD_CATEGORIES:
            reasons.append(f"broad_category_invalid({broad or 'empty'})")
            broad = UNCATEGORIZED
        if type_reim not in TYPES_OF_REIMBURSEMENT:
            reasons.append(f"type_invalid({type_reim or 'empty'})")
            type_reim = UNCATEGORIZED

        # --- confidence: combine model self-report with our validation ---
        model_conf = _parse_confidence(item.get("confidence"))
        if model_conf is None:
            model_conf = 1.0
        # Each validation problem caps confidence further.
        validation_conf = max(0.0, 1.0 - 0.3 * len(reasons))
        confidence = round(min(model_conf, validation_conf), 3)
        if confidence < confidence_threshold and "low_confidence" not in reasons:
            reasons.append("low_confidence")

        needs_review = bool(reasons)

        records.append(
            ExpenseRecord(
                no=current_no,
                date=dt,
                broad_category=broad,
                type_of_reimbursement=type_reim,
                amount=amount,
                location=(item.get("location") or "").strip(),
                item_purpose=(item.get("item_purpose") or "").strip(),
                page_index=page_index,
                confidence=confidence,
                needs_review=needs_review,
                review_reasons=reasons,
                date_known=date_known,
            )
        )
        current_no += 1
    return records


# --- agentic validation loop ---------------------------------------------------
#
# After the first extraction the agent REFLECTS on the result and decides whether
# to ACT again (retry once with a corrective hint). This turns the single-shot
# call into a small perceive -> decide -> act -> reflect loop.

# If a page/image has this much input but yields nothing, something went wrong.
_MIN_INPUT_FOR_RETRY = 40
_RETRY_HINT = (
    "IMPORTANT: A previous attempt failed to return clean structured data. "
    "Re-read carefully. Return EVERY distinct expense item as a JSON array. "
    "Never invent a date or amount that is not present — use null instead, "
    "and only use the exact category strings provided."
)


def _result_needs_retry(records: List[ExpenseRecord], input_size: int) -> bool:
    if input_size >= _MIN_INPUT_FOR_RETRY and not records:
        return True  # had real content but extracted nothing
    if records and all(r.needs_review for r in records):
        return True  # everything looks broken -> worth a second pass
    return False


def _coerce_to_list(raw: Any) -> List[dict]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        # tolerate {"items": [...]} or a single object
        for key in ("items", "expenses", "data"):
            if isinstance(raw.get(key), list):
                return raw[key]
        return [raw]
    return []


def parse_page_with_llm(client: LLMClient, page_text: str, page_index: int, start_no: int) -> List[ExpenseRecord]:
    records, _raw = parse_page_with_llm_with_raw(client, page_text, page_index, start_no)
    return records


def parse_page_with_llm_with_raw(
    client: LLMClient,
    page_text: str,
    page_index: int,
    start_no: int,
    retry: bool = True,
) -> Tuple[List[ExpenseRecord], Any]:
    if not page_text.strip():
        return [], []

    raw = _coerce_to_list(client.chat_json(build_prompt_for_page(page_text)))
    records = _raw_items_to_records(raw, page_index, start_no)

    if retry and _result_needs_retry(records, len(page_text.strip())):
        raw2 = _coerce_to_list(client.chat_json(build_prompt_for_page(page_text, _RETRY_HINT)))
        records2 = _raw_items_to_records(raw2, page_index, start_no)
        if _is_better(records2, records):
            return records2, raw2
    return records, raw


def parse_image_with_llm(
    client: LLMClient, image_paths: List[str], page_index: int, start_no: int
) -> List[ExpenseRecord]:
    records, _raw = parse_image_with_llm_with_raw(client, image_paths, page_index, start_no)
    return records


def parse_image_with_llm_with_raw(
    client: LLMClient,
    image_paths: List[str],
    page_index: int,
    start_no: int,
    retry: bool = True,
) -> Tuple[List[ExpenseRecord], Any]:
    """Use vision LLM to extract expense items from one or more receipt images."""
    if not image_paths:
        return [], []

    raw = _coerce_to_list(client.chat_json_vision(build_prompt_for_image(), image_paths))
    records = _raw_items_to_records(raw, page_index, start_no)

    # For images we can't measure "input size", so retry only when we got
    # records but they all look broken, or got nothing at all.
    if retry and (not records or all(r.needs_review for r in records)):
        raw2 = _coerce_to_list(
            client.chat_json_vision(build_prompt_for_image(_RETRY_HINT), image_paths)
        )
        records2 = _raw_items_to_records(raw2, page_index, start_no)
        if _is_better(records2, records):
            return records2, raw2
    return records, raw


def _is_better(candidate: List[ExpenseRecord], current: List[ExpenseRecord]) -> bool:
    """A retry result wins if it has more clean (non-review) records, or more
    records when neither has clean ones."""
    clean_c = sum(1 for r in candidate if not r.needs_review)
    clean_n = sum(1 for r in current if not r.needs_review)
    if clean_c != clean_n:
        return clean_c > clean_n
    return len(candidate) > len(current)
