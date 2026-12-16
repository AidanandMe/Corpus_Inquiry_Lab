"""Local offline OCR fallback for scanned and Print-to-PDF documents.

Uses PyMuPDF (pymupdf) for page rasterization and RapidOCR (ONNX Runtime) for
100% local, offline text recognition without requiring external system binaries
(e.g., Tesseract) or cloud API keys.

Methodological Safeguard:
All text produced by this module is tagged as 'ocr_local' in chunk provenance
metadata so researchers can always distinguish OCR-derived passages from
native digital text layers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

_OCR_ENGINE = None


def is_ocr_available() -> bool:
    """Return True if local OCR dependencies (pymupdf + rapidocr_onnxruntime) are installed."""
    try:
        import pymupdf  # noqa: F401
        from rapidocr_onnxruntime import RapidOCR  # noqa: F401
        return True
    except ImportError:
        return False


def _get_ocr_engine():
    """Lazily initialize and cache the local RapidOCR ONNX engine."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def ocr_pdf_pages(
    file_path: Path,
    page_numbers: list[int],
    dpi: int = 120,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict[int, str]:
    """Run local OCR on specific 1-indexed pages of a PDF file.

    Args:
        file_path: Path to the PDF document.
        page_numbers: List of 1-indexed physical page numbers to OCR.
        dpi: Rasterization resolution (120 DPI balances accuracy and CPU speed).
        progress_callback: Optional callback receiving (status_message, fraction_complete).

    Returns:
        Mapping of {page_number: extracted_text} for pages that yielded non-empty text.
    """
    if not page_numbers or not is_ocr_available():
        return {}

    import pymupdf

    engine = _get_ocr_engine()
    extracted_by_page: dict[int, str] = {}
    total = len(page_numbers)

    with pymupdf.open(str(file_path)) as doc:
        for idx, page_num in enumerate(page_numbers):
            if page_num < 1 or page_num > len(doc):
                continue

            if progress_callback is not None:
                progress_callback(
                    f"Running local OCR on '{file_path.name}' — page {page_num} ({idx + 1}/{total})...",
                    idx / total,
                )

            page = doc[page_num - 1]
            pix = page.get_pixmap(dpi=dpi)
            img_bytes = pix.tobytes("png")
            result, _ = engine(img_bytes, use_cls=False)

            if result:
                lines = [entry[1].strip() for entry in result if len(entry) >= 2 and entry[1].strip()]
                page_text = "\n".join(lines).strip()
                if page_text:
                    extracted_by_page[page_num] = page_text

            if progress_callback is not None:
                progress_callback(
                    f"Running local OCR on '{file_path.name}' — page {page_num} ({idx + 1}/{total})...",
                    (idx + 1) / total,
                )

    return extracted_by_page
