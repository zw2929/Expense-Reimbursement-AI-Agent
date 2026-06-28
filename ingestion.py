"""
Collect all receipt files from a folder: PDFs and images (PNG, JPG, JPEG, WEBP).
PDFs are converted to one (stitched) image by default; image files are used as-is.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Tuple, Union

# Image extensions we support (lowercase)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
PDF_EXTENSION = ".pdf"


def list_receipt_files(folder: Union[str, Path]) -> Tuple[List[Path], List[Path]]:
    """
    List all PDF and image files in the given folder (non-recursive).
    Returns (list of PDF paths, list of image paths), each sorted by name.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return [], []

    pdfs: List[Path] = []
    images: List[Path] = []

    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext == PDF_EXTENSION:
            pdfs.append(p)
        elif ext in IMAGE_EXTENSIONS:
            images.append(p)

    return pdfs, images


def pdf_to_image_paths(pdf_path: Union[str, Path]) -> List[str]:
    """
    Convert the PDF into one stitched image (PNG) and return list of temp file paths.
    If the stitched image would be too large, it will be split into a small number of
    stitched chunks (still not per-page).

    Requires: pip install pdf2image, and system poppler (e.g. brew install poppler).
    """
    try:
        from pdf2image import convert_from_path
    except ImportError:
        raise ImportError(
            "pdf2image is required for PDF→image. Install with: pip install pdf2image. "
            "On macOS also run: brew install poppler"
        ) from None

    try:
        from PIL import Image
    except ImportError:
        raise ImportError("Pillow is required. Install with: pip install Pillow") from None

    # Heuristics to keep stitched images within reasonable size for vision APIs.
    MAX_HEIGHT_PX = 20000
    MAX_TOTAL_PIXELS = 35_000_000

    pdf_path = Path(pdf_path)
    pages = convert_from_path(str(pdf_path), dpi=150)
    if not pages:
        return []

    def stitch(images: List["Image.Image"]) -> "Image.Image":
        widths = [im.width for im in images]
        heights = [im.height for im in images]
        out_w = max(widths)
        out_h = sum(heights)
        canvas = Image.new("RGB", (out_w, out_h), color=(255, 255, 255))
        y = 0
        for im in images:
            canvas.paste(im.convert("RGB"), (0, y))
            y += im.height
        return canvas

    paths: List[str] = []
    chunk: List["Image.Image"] = []
    chunk_height = 0
    chunk_pixels = 0

    for im in pages:
        im_pixels = im.width * im.height
        # If adding this page would exceed size limits, flush current chunk.
        if chunk and (chunk_height + im.height > MAX_HEIGHT_PX or chunk_pixels + im_pixels > MAX_TOTAL_PIXELS):
            stitched = stitch(chunk)
            f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            stitched.save(f.name, "PNG", optimize=True)
            paths.append(f.name)
            f.close()
            chunk = []
            chunk_height = 0
            chunk_pixels = 0

        chunk.append(im)
        chunk_height += im.height
        chunk_pixels += im_pixels

    if chunk:
        stitched = stitch(chunk)
        f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        stitched.save(f.name, "PNG", optimize=True)
        paths.append(f.name)
        f.close()

    return paths
