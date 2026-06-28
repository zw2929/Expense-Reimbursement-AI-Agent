from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from config import LLMProvider, load_llm_config
from export_excel import export_to_excel
from ingestion import list_receipt_files
from llm_client import LLMClient
from parsing import (
    ExpenseRecord,
    parse_image_with_llm,
    parse_image_with_llm_with_raw,
    parse_page_with_llm,
    parse_page_with_llm_with_raw,
)
from pdf_text import ocr_pdf_to_text
from risk_rules import run_risk_checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI agent to parse reimbursement receipts (PDF + images in folder) into Excel."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pdf", help="Path to a single receipts PDF file.")
    group.add_argument(
        "--folder",
        help="Path to folder containing PDFs and/or images (PNG, JPG, etc.). All files are read via vision LLM.",
    )
    parser.add_argument(
        "--provider",
        choices=[p.value for p in LLMProvider],
        default=LLMProvider.GPT.value,
        help="Text LLM provider for PDFs: gpt / gemini / deepseek / qwen.",
    )
    parser.add_argument(
        "--vision-provider",
        choices=[p.value for p in LLMProvider],
        help="(Optional) LLM provider for image receipts. If omitted, reuse --provider when it supports vision; otherwise GPT.",
    )
    parser.add_argument(
        "--output",
        help="Output Excel path. Default: expense_summary_<timestamp>.xlsx",
    )
    parser.add_argument(
        "--debug-dir",
        help="If set, write per-page LLM raw JSON and normalized records JSON into this folder.",
    )
    parser.add_argument(
        "--no-risk",
        action="store_true",
        help="Skip the fraud/policy risk checks (duplicates, anomalies, policy caps).",
    )
    return parser.parse_args()


def record_to_dict(r: ExpenseRecord) -> Dict[str, Any]:
    return {
        "no": r.no,
        "date": r.date.strftime("%m/%d/%y") if r.date_known else None,
        "broad_category": r.broad_category,
        "type_of_reimbursement": r.type_of_reimbursement,
        "amount": float(r.amount),
        "location": r.location,
        "item_purpose": r.item_purpose,
        "page_index": r.page_index,
        "confidence": r.confidence,
        "needs_review": r.needs_review,
        "review_reasons": r.review_reasons,
        "risk_flags": r.risk_flags,
    }


def print_review_report(records: List[ExpenseRecord], risk_summary: Dict[str, Any] | None) -> None:
    needs_review = [r for r in records if r.needs_review]
    print("\n=== Review report ===")
    print(f"Total records:      {len(records)}")
    print(f"Needs human review: {len(needs_review)}")
    if risk_summary:
        print(f"Risk-flagged:       {risk_summary['flagged_records']}")
        if risk_summary["flag_counts"]:
            flags = ", ".join(f"{k}={v}" for k, v in risk_summary["flag_counts"].items())
            print(f"Risk flag breakdown: {flags}")
    for r in needs_review[:20]:
        reasons = ", ".join(r.review_reasons + r.risk_flags) or "low_confidence"
        print(f"  #{r.no} ${float(r.amount):.2f} [{r.type_of_reimbursement}] conf={r.confidence} -> {reasons}")
    if len(needs_review) > 20:
        print(f"  ... and {len(needs_review) - 20} more (see review_queue sheet)")


def write_debug(debug_dir: Path, page_idx: int, raw: Any, records: List[ExpenseRecord]) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    raw_path = debug_dir / f"page_{page_idx:04d}_raw.json"
    rec_path = debug_dir / f"page_{page_idx:04d}_records.json"
    with raw_path.open("w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
    with rec_path.open("w", encoding="utf-8") as f:
        json.dump([record_to_dict(r) for r in records], f, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    # Text LLM (for OCR'd PDFs)
    cfg_text = load_llm_config(args.provider)
    client_text = LLMClient(cfg_text)
    # Vision LLM for images:
    # - if --vision-provider is set: always use that
    # - else if text provider supports vision (gpt / gemini / qwen): reuse text provider
    # - else default to GPT for vision only
    vision_client: LLMClient | None = None
    if args.folder:
        if args.vision_provider:
            vision_cfg = load_llm_config(args.vision_provider)
            vision_client = LLMClient(vision_cfg)
        elif cfg_text.provider in (LLMProvider.GPT, LLMProvider.GEMINI, LLMProvider.QWEN):
            vision_client = LLMClient(cfg_text)
        else:
            vision_cfg = load_llm_config(LLMProvider.GPT.value)
            vision_client = LLMClient(vision_cfg)
    all_records: List[ExpenseRecord] = []
    current_no = 1
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    debug_dir = Path(args.debug_dir) if args.debug_dir else None

    if args.folder:
        folder = Path(args.folder)
        if not folder.is_dir():
            raise SystemExit(f"Folder not found: {folder}")
        pdfs, images = list_receipt_files(folder)
        print(f"Found {len(pdfs)} PDF(s) and {len(images)} image(s) in {folder}")
        page_idx = 0
        for pdf_path in pdfs:
            # For PDFs: OCR -> plain text -> text LLM (deepseek/gpt)
            page_idx += 1
            print(f"[PDF {page_idx}/{len(pdfs)}] OCR + LLM: {pdf_path}")
            try:
                text = ocr_pdf_to_text(str(pdf_path))
            except Exception as e:
                print(f"Warning: OCR failed for PDF {pdf_path}: {e}")
                continue
            if debug_dir:
                recs, raw = parse_page_with_llm_with_raw(client_text, text, page_index=page_idx, start_no=current_no)
                write_debug(debug_dir, page_idx, raw, recs)
            else:
                recs = parse_page_with_llm(client_text, text, page_index=page_idx, start_no=current_no)
            all_records.extend(recs)
            current_no += len(recs)
        for img_path in images:
            page_idx += 1
            if not vision_client:
                raise RuntimeError("Vision client not initialized.")
            print(f"[IMG {page_idx - len(pdfs)}/{len(images)}] Vision LLM: {img_path}")
            if debug_dir:
                recs, raw = parse_image_with_llm_with_raw(vision_client, [str(img_path)], page_idx, current_no)
                write_debug(debug_dir, page_idx, raw, recs)
            else:
                recs = parse_image_with_llm(vision_client, [str(img_path)], page_idx, current_no)
            all_records.extend(recs)
            current_no += len(recs)
        out_path = Path(args.output) if args.output else folder / f"expense_summary_{ts}.xlsx"
    else:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            raise SystemExit(f"PDF file not found: {pdf_path}")
        # Single PDF: OCR whole PDF, then feed to text LLM.
        print(f"OCR + LLM for single PDF: {pdf_path}")
        try:
            text = ocr_pdf_to_text(str(pdf_path))
        except Exception as e:
            raise SystemExit(f"OCR failed for PDF {pdf_path}: {e}")
        page_index = 1
        if debug_dir:
            page_records, raw = parse_page_with_llm_with_raw(
                client_text, text, page_index=page_index, start_no=current_no
            )
            write_debug(debug_dir, page_index, raw, page_records)
        else:
            page_records = parse_page_with_llm(client_text, text, page_index=page_index, start_no=current_no)
        all_records.extend(page_records)
        current_no += len(page_records)
        out_path = Path(args.output) if args.output else pdf_path.with_name(f"expense_summary_{ts}.xlsx")

    risk_summary = None
    if not args.no_risk:
        risk_summary = run_risk_checks(all_records).as_dict()

    export_to_excel(all_records, str(out_path))
    print(f"Exported {len(all_records)} records to {out_path}")
    print_review_report(all_records, risk_summary)


if __name__ == "__main__":
    main()

