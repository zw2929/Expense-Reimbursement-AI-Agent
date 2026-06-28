from __future__ import annotations

from typing import List

from PyPDF2 import PdfReader


def extract_text_by_page(pdf_path: str) -> List[str]:
    """
    Extract plain text from each page of a PDF using embedded text layer only.
    This is fast when the PDF is not scanned.
    """
    reader = PdfReader(pdf_path)
    pages: List[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return pages


# --- OCR helpers: PDF/image -> text -------------------------------------------------

from pathlib import Path
from typing import Union
import os

from pdf2image import convert_from_path
from PIL import Image
import pytesseract


def ocr_image_to_text(image_path: Union[str, Path]) -> str:
    """
    OCR a single image into text using Tesseract.
    Requires: `brew install tesseract` on macOS, and `pytesseract` Python package.
    """
    img = Image.open(str(image_path))
    return pytesseract.image_to_string(img)


def ocr_pdf_to_text(pdf_path: Union[str, Path]) -> str:
    """
    OCR an entire PDF into one big text string.
    Implementation: convert each page to an image (pdf2image) and run Tesseract.
    """
    pdf_path = Path(pdf_path)
    pages = convert_from_path(str(pdf_path), dpi=150)
    texts: List[str] = []
    for img in pages:
        # Use a temporary file to go through pytesseract, or pass the image directly.
        text = pytesseract.image_to_string(img)
        texts.append(text)
    return "\n\n".join(texts)

