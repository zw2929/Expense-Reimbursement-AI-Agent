from __future__ import annotations

import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Tuple
import zipfile

import pandas as pd
import streamlit as st

from config import LLMProvider, load_llm_config
from export_excel import records_to_detail_df, records_to_summary_df
from ingestion import list_receipt_files
from llm_client import LLMClient
from parsing import (
    ExpenseRecord,
    parse_image_with_llm_with_raw,
    parse_page_with_llm_with_raw,
)
from pdf_text import ocr_pdf_to_text
from risk_rules import run_risk_checks


def records_to_dataframes(records: List[ExpenseRecord]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary_df, details_df) like the Excel sheets."""
    return records_to_summary_df(records), records_to_detail_df(records)


def build_excel_bytes(records: List[ExpenseRecord]) -> bytes:
    """Create an in-memory Excel file from records (summary + details + review + risk)."""
    df_summary = records_to_summary_df(records)
    df_details = records_to_detail_df(records)
    df_review = records_to_detail_df([r for r in records if r.needs_review])
    df_risk = records_to_detail_df([r for r in records if r.risk_flags])
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_summary.to_excel(writer, index=False, sheet_name="summary")
        df_details.to_excel(writer, index=False, sheet_name="details")
        df_review.to_excel(writer, index=False, sheet_name="review_queue")
        df_risk.to_excel(writer, index=False, sheet_name="risk_flags")
    buf.seek(0)
    return buf.read()


def process_folder(
    folder: Path,
    provider: str,
    progress_cb=None,
    text_api_key_override: str | None = None,
    vision_api_key_override: str | None = None,
) -> Tuple[List[ExpenseRecord], pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run full pipeline on a folder; PDFs via OCR+text LLM, images via chosen vision LLM."""
    cfg_text = load_llm_config(provider, api_key_override=text_api_key_override)
    client_text = LLMClient(cfg_text)

    vision_provider = st.session_state.get("vision_provider", provider)
    vision_cfg = load_llm_config(vision_provider, api_key_override=vision_api_key_override)
    vision_client = LLMClient(vision_cfg)

    pdfs, images = list_receipt_files(folder)
    total_items = len(pdfs) + len(images)
    done = 0

    all_records: List[ExpenseRecord] = []
    current_no = 1
    page_idx = 0

    for pdf_path in pdfs:
        page_idx += 1
        text = ocr_pdf_to_text(str(pdf_path))
        recs, _raw = parse_page_with_llm_with_raw(client_text, text, page_index=page_idx, start_no=current_no)
        all_records.extend(recs)
        current_no += len(recs)
        done += 1
        if progress_cb and total_items:
            progress_cb(done, total_items, f"Processed PDF: {pdf_path.name}")

    for img_path in images:
        page_idx += 1
        recs, _raw = parse_image_with_llm_with_raw(vision_client, [str(img_path)], page_index=page_idx, start_no=current_no)
        all_records.extend(recs)
        current_no += len(recs)
        done += 1
        if progress_cb and total_items:
            progress_cb(done, total_items, f"Processed image: {img_path.name}")

    risk_summary = run_risk_checks(all_records).as_dict()
    df_summary, df_details = records_to_dataframes(all_records)
    return all_records, df_summary, df_details, risk_summary


def extract_zip_to_temp(uploaded_zip) -> Path:
    """Save uploaded zip to a temp dir and extract it, return folder path."""
    tmp_dir = tempfile.TemporaryDirectory()
    base = Path(tmp_dir.name)
    zip_path = base / "receipts.zip"
    with open(zip_path, "wb") as f:
        f.write(uploaded_zip.read())
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(base / "receipts")
    return base / "receipts"


def main() -> None:
    st.set_page_config(page_title="AI Expense Reimbursement", layout="wide")
    st.title("AI Expense Reimbursement Web App")
    st.markdown(
        "Upload a **ZIP** of receipts (or, on the host machine, a local folder path). "
        "Use your own **API keys** in the sidebar if the server does not provide them. "
        "Results include `summary` and `details` and a downloadable Excel."
    )

    with st.sidebar:
        st.header("Settings")
        provider = st.selectbox(
            "Text LLM for PDFs",
            options=[p.value for p in LLMProvider],
            index=0,
            format_func=lambda x: x.upper(),
            key="text_provider",
        )
        vision_provider = st.selectbox(
            "Vision LLM for images",
            options=[p.value for p in LLMProvider],
            index=0,
            format_func=lambda x: x.upper(),
            key="vision_provider",
        )
        st.divider()
        st.caption("Your API keys (optional – leave blank to use server .env)")
        api_key_gpt = st.text_input("OpenAI API Key", type="password", key="api_key_gpt", placeholder="sk-...")
        api_key_deepseek = st.text_input("DeepSeek API Key", type="password", key="api_key_deepseek", placeholder="sk-...")
        api_key_gemini = st.text_input("Gemini API Key", type="password", key="api_key_gemini", placeholder="...")
        api_key_qwen = st.text_input("Qwen / DashScope API Key", type="password", key="api_key_qwen", placeholder="sk-...")
        st.divider()
        input_mode = st.radio("Input mode", ["Upload ZIP", "Local folder path"], index=0)

    uploaded_zip = None
    folder_path_str = ""
    if input_mode == "Upload ZIP":
        uploaded_zip = st.file_uploader("Upload a ZIP containing your receipts (PDFs + images)", type=["zip"])
    else:
        folder_path_str = st.text_input("Local folder path on this machine", value="")

    if st.button("Run pipeline", type="primary"):
        if input_mode == "Upload ZIP" and not uploaded_zip:
            st.error("Please upload a ZIP file first.")
            return
        if input_mode == "Local folder path" and not folder_path_str.strip():
            st.error("Please enter a folder path.")
            return

        if input_mode == "Upload ZIP":
            folder = extract_zip_to_temp(uploaded_zip)
        else:
            folder = Path(folder_path_str).expanduser()
            if not folder.is_dir():
                st.error(f"Folder not found: {folder}")
                return

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def progress_cb(done: int, total: int, msg: str) -> None:
            ratio = done / float(total) if total else 1.0
            progress_bar.progress(ratio)
            status_text.write(f"{done}/{total} - {msg}")

        def _key_for(p: str) -> str | None:
            k = (api_key_gpt if p == "gpt" else api_key_deepseek if p == "deepseek" else api_key_gemini if p == "gemini" else api_key_qwen if p == "qwen" else "").strip()
            return k or None

        try:
            records, df_summary, df_details, risk_summary = process_folder(
                folder,
                provider,
                progress_cb=progress_cb,
                text_api_key_override=_key_for(provider),
                vision_api_key_override=_key_for(vision_provider),
            )
        except Exception as e:
            st.error(f"Error while processing: {e}")
            return

        if not records:
            st.warning("No expense records were extracted.")
            return

        status_text.write("Processing finished.")
        progress_bar.progress(1.0)

        excel_bytes = build_excel_bytes(records)

        review_records = [r for r in records if r.needs_review]
        risk_records = [r for r in records if r.risk_flags]

        c1, c2, c3 = st.columns(3)
        c1.metric("Records", len(records))
        c2.metric("Needs review", len(review_records))
        c3.metric("Risk-flagged", len(risk_records))

        st.subheader("Summary")
        st.dataframe(df_summary, use_container_width=True)

        if review_records:
            st.subheader(f"⚠️ Human review queue ({len(review_records)})")
            st.caption(
                "Low-confidence or invalid extractions are routed here instead of "
                "being silently accepted."
            )
            st.dataframe(records_to_detail_df(review_records), use_container_width=True)

        if risk_records:
            st.subheader(f"🚩 Risk flags ({len(risk_records)})")
            if risk_summary.get("flag_counts"):
                st.write({k: v for k, v in risk_summary["flag_counts"].items()})
            st.dataframe(records_to_detail_df(risk_records), use_container_width=True)

        st.subheader("Details")
        st.dataframe(df_details, use_container_width=True)

        st.download_button(
            "Download Excel file",
            data=excel_bytes,
            file_name="expense_summary.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


if __name__ == "__main__":
    main()

