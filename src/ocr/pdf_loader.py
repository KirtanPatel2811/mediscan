"""
src/ocr/pdf_loader.py
---------------------
Converts PDF lab reports into images for the OCR pipeline.
Handles both single-page and multi-page PDFs.

Most lab reports from local labs come as scanned PDFs.
This module converts each page to a high-resolution image,
then passes it to preprocess.py + extractor.py.

Usage:
    from src.ocr.pdf_loader import pdf_to_images, extract_text_from_pdf
"""

import os
import sys
from pathlib import Path
import numpy as np
import cv2

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ── PDF → Images ──────────────────────────────────────────────────────────────


def pdf_to_images(
    pdf_path: str | Path,
    dpi: int = 300,
    fmt: str = "PNG",
    save_dir: str | Path | None = None,
) -> list[np.ndarray]:
    """
    Convert each page of a PDF to a numpy image array.

    Args:
        pdf_path : path to the PDF file
        dpi      : resolution for conversion (300 = good OCR quality)
        fmt      : image format for intermediate save ("PNG" recommended)
        save_dir : if set, saves each page image to this directory

    Returns:
        list of numpy arrays, one per page (BGR format)
    """
    try:
        from pdf2image import convert_from_path
    except ImportError:
        raise ImportError(
            "pdf2image not installed. Run: pip install pdf2image\n"
            "Also install poppler: conda install -c conda-forge poppler"
        )

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print(f"Converting PDF: {pdf_path.name}")

    # Convert PDF pages to PIL images at target DPI
    pil_images = convert_from_path(str(pdf_path), dpi=dpi, fmt=fmt, thread_count=2)

    print(f"  Pages found: {len(pil_images)}")

    images = []
    for i, pil_img in enumerate(pil_images):
        # Convert PIL → numpy (RGB → BGR for OpenCV)
        np_img = np.array(pil_img)
        if len(np_img.shape) == 3 and np_img.shape[2] == 3:
            np_img = cv2.cvtColor(np_img, cv2.COLOR_RGB2BGR)
        elif len(np_img.shape) == 3 and np_img.shape[2] == 4:
            # RGBA → BGR (drop alpha channel)
            np_img = cv2.cvtColor(np_img, cv2.COLOR_RGBA2BGR)

        # Optionally save page images
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            page_path = save_dir / f"{pdf_path.stem}_page_{i+1}.png"
            cv2.imwrite(str(page_path), np_img)
            print(f"  Saved page {i+1} → {page_path}")

        images.append(np_img)

    return images


# ── Full pipeline: PDF → OCR text ─────────────────────────────────────────────


def extract_text_from_pdf(
    pdf_path: str | Path, gpu: bool = True, dpi: int = 300, save_processed: bool = True
) -> list:
    """
    Full pipeline: PDF → images → preprocess → OCR → list of OCRResult.

    Args:
        pdf_path       : path to PDF lab report
        gpu            : use GPU for OCR
        dpi            : PDF rendering resolution (300 recommended)
        save_processed : save preprocessed page images to data/processed/

    Returns:
        list of OCRResult objects, one per page
    """
    from src.ocr.preprocess import preprocess
    from src.ocr.extractor import extract_text, print_result

    pdf_path = Path(pdf_path)

    # Step 1: PDF → raw page images
    page_images = pdf_to_images(pdf_path, dpi=dpi)

    results = []
    for i, page_img in enumerate(page_images):
        print(f"\n── Page {i+1}/{len(page_images)} ──")

        # Step 2: Save page as temp PNG then preprocess
        temp_dir = Path("data/processed")
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"{pdf_path.stem}_page_{i+1}_raw.png"
        cv2.imwrite(str(temp_path), page_img)

        save_path = None
        if save_processed:
            save_path = temp_dir / f"{pdf_path.stem}_page_{i+1}_processed.png"

        # Step 3: Preprocess
        cleaned = preprocess(temp_path, save_path=save_path, verbose=True)

        # Step 4: OCR
        print("  Running OCR...")
        result = extract_text(cleaned, gpu=gpu)
        print_result(result)
        results.append(result)

        # Clean up temp raw file
        temp_path.unlink(missing_ok=True)

    return results


def merge_page_results(results: list) -> str:
    """
    Merge OCR results from multiple pages into one text string.
    Useful for multi-page lab reports.

    Args:
        results : list of OCRResult from extract_text_from_pdf

    Returns:
        combined full text with page separators
    """
    merged = []
    for i, r in enumerate(results):
        merged.append(f"=== PAGE {i+1} ===")
        merged.append(r.full_text)
    return "\n\n".join(merged)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.ocr.pdf_loader <path_to_pdf>")
        print("Example: python -m src.ocr.pdf_loader data/samples/report.pdf")
        sys.exit(1)

    pdf = Path(sys.argv[1])
    results = extract_text_from_pdf(pdf, gpu=True, dpi=300, save_processed=True)

    print(f"\n\nDone. Processed {len(results)} page(s).")
    print("\n── COMBINED TEXT ──")
    print(merge_page_results(results))
