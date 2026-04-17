"""
src/ocr/extractor.py
--------------------
EasyOCR-based text extraction for MediScan.
Takes a preprocessed image (from preprocess.py) and returns
structured text with confidence scores.

Typical usage:
    from src.ocr.extractor import extract_text
    text = extract_text("data/processed/processed_report.jpg")
"""

import easyocr
import numpy as np
import cv2
from pathlib import Path
from dataclasses import dataclass, field


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class OCRResult:
    """
    Holds the full OCR output for a single image.

    Attributes:
        raw_blocks   : list of (bbox, text, confidence) from EasyOCR
        full_text    : all extracted text joined as a single string
        lines        : text split into individual lines
        confidence   : average confidence score across all blocks (0.0 – 1.0)
        low_conf_blocks : blocks below confidence threshold (may need review)
    """
    raw_blocks      : list  = field(default_factory=list)
    full_text       : str   = ""
    lines           : list  = field(default_factory=list)
    confidence      : float = 0.0
    low_conf_blocks : list  = field(default_factory=list)


# ── Reader singleton — load model only once ───────────────────────────────────

_reader = None

def get_reader(gpu: bool = True) -> easyocr.Reader:
    """
    Returns a cached EasyOCR reader instance.
    Loading the model takes ~10s — we do it once and reuse.

    Args:
        gpu : use GPU (True by default — uses your RTX 3060)
    """
    global _reader
    if _reader is None:
        print("Loading EasyOCR model... (first time only, ~10s)")
        _reader = easyocr.Reader(
            lang_list=['en'],
            gpu=gpu,
            model_storage_directory='models/',   # cache models locally
            verbose=False
        )
        print("EasyOCR model loaded.")
    return _reader


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_text(
    image_input : str | Path | np.ndarray,
    gpu         : bool  = True,
    conf_thresh : float = 0.3,
    paragraph   : bool  = False
) -> OCRResult:
    """
    Extract text from a preprocessed image using EasyOCR.

    Args:
        image_input : path to image OR numpy array (from preprocess.py)
        gpu         : use GPU acceleration (recommended — RTX 3060)
        conf_thresh : blocks below this confidence are flagged (not removed)
        paragraph   : merge nearby text into paragraphs (False = line-by-line)

    Returns:
        OCRResult with full_text, lines, confidence, and raw blocks
    """
    reader = get_reader(gpu=gpu)

    # Accept both file paths and numpy arrays
    if isinstance(image_input, (str, Path)):
        image = cv2.imread(str(image_input))
        if image is None:
            raise FileNotFoundError(f"Cannot load image: {image_input}")
    else:
        image = image_input

    # Run EasyOCR
    # detail=1 returns (bbox, text, confidence)
    # detail=0 returns just text strings
    raw = reader.readtext(image, detail=1, paragraph=paragraph)

    if not raw:
        return OCRResult(full_text="", lines=[], confidence=0.0)

    # Parse raw results
    texts       = []
    confidences = []
    low_conf    = []

    for (bbox, text, conf) in raw:
        text = text.strip()
        if not text:
            continue
        texts.append(text)
        confidences.append(conf)
        if conf < conf_thresh:
            low_conf.append((text, round(conf, 3)))

    full_text  = "\n".join(texts)
    avg_conf   = round(float(np.mean(confidences)), 3) if confidences else 0.0

    result = OCRResult(
        raw_blocks      = raw,
        full_text       = full_text,
        lines           = texts,
        confidence      = avg_conf,
        low_conf_blocks = low_conf
    )

    return result


# ── Pipeline convenience function ─────────────────────────────────────────────

def preprocess_and_extract(
    image_path  : str | Path,
    save_processed : bool = True,
    gpu         : bool = True
) -> OCRResult:
    """
    Full pipeline: raw image → preprocess → OCR → OCRResult.
    Convenience wrapper so you don't need to call both files manually.

    Args:
        image_path      : path to raw scanned image
        save_processed  : save the preprocessed image to data/processed/
        gpu             : use GPU

    Returns:
        OCRResult
    """
    from src.ocr.preprocess import preprocess

    image_path = Path(image_path)

    save_path = None
    if save_processed:
        save_path = Path("data/processed") / f"processed_{image_path.name}"

    print(f"Preprocessing: {image_path.name}")
    cleaned = preprocess(image_path, save_path=save_path)

    print(f"Running OCR...")
    result = extract_text(cleaned, gpu=gpu)

    return result


# ── Pretty printer ────────────────────────────────────────────────────────────

def print_result(result: OCRResult) -> None:
    """Print OCR result in a readable format."""
    print("\n" + "="*60)
    print("OCR EXTRACTION RESULT")
    print("="*60)
    print(f"Average confidence : {result.confidence:.1%}")
    print(f"Total lines found  : {len(result.lines)}")

    if result.low_conf_blocks:
        print(f"Low confidence blocks ({len(result.low_conf_blocks)}):")
        for text, conf in result.low_conf_blocks:
            print(f"  ⚠ '{text}' — {conf:.1%}")

    print("\n── Extracted Text ──")
    print(result.full_text)
    print("="*60)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python extractor.py <path_to_image>")
        print("Example: python extractor.py data/samples/report.jpg")
        sys.exit(1)

    input_path = Path(sys.argv[1])

    print(f"Running full pipeline on: {input_path}")
    result = preprocess_and_extract(input_path, save_processed=True, gpu=True)
    print_result(result)