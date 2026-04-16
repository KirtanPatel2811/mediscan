"""
src/ocr/preprocess.py
---------------------
Image preprocessing pipeline for MediScan.
Converts scanned lab report images into clean, OCR-ready images.

Pipeline:
    raw image → resize → denoise → deskew → binarize → OCR-ready image
"""

import cv2
import numpy as np
from pathlib import Path
from PIL import Image


# ── Constants ────────────────────────────────────────────────────────────────

TARGET_DPI   = 300          # minimum DPI for reliable OCR
MIN_WIDTH_PX = 1000         # resize smaller images up to this width


# ── Core preprocessing steps ─────────────────────────────────────────────────

def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk and convert to grayscale numpy array."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray


def resize_if_needed(image: np.ndarray) -> np.ndarray:
    """
    Upscale small images to at least MIN_WIDTH_PX wide.
    Small images hurt OCR accuracy significantly.
    """
    h, w = image.shape[:2]
    if w < MIN_WIDTH_PX:
        scale  = MIN_WIDTH_PX / w
        new_w  = int(w * scale)
        new_h  = int(h * scale)
        image  = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return image


def denoise(image: np.ndarray) -> np.ndarray:
    """
    Remove scan noise using Non-Local Means denoising.
    Preserves text edges better than Gaussian blur.
    h=10 is a good balance — increase to 15 for very noisy scans.
    """
    denoised = cv2.fastNlMeansDenoising(image, h=10, templateWindowSize=7, searchWindowSize=21)
    return denoised


def deskew(image: np.ndarray) -> np.ndarray:
    """
    Detect and correct the tilt angle of a scanned document.
    Most lab report scans have a tilt between -10° and +10°.
    Uses the distribution of white pixels to estimate skew.
    """
    # Threshold to binary for skew detection
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find all non-zero (text) pixel coordinates
    coords = np.column_stack(np.where(binary > 0))

    if len(coords) < 100:
        # Not enough text pixels to estimate skew — return as-is
        return image

    # minAreaRect returns the angle of the bounding box around all text
    angle = cv2.minAreaRect(coords)[-1]

    # cv2.minAreaRect returns angles in [-90, 0)
    # Correct to a human-readable tilt angle
    if angle < -45:
        angle = 90 + angle
    else:
        angle = angle

    # Only correct if tilt is meaningful (> 0.3°) — avoids unnecessary warping
    if abs(angle) < 0.3:
        return image

    # Rotate image around its center
    (h, w)  = image.shape[:2]
    center  = (w // 2, h // 2)
    M       = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def binarize(image: np.ndarray) -> np.ndarray:
    """
    Convert grayscale image to clean black-and-white using adaptive thresholding.

    Why adaptive instead of global threshold?
    Lab reports often have uneven lighting (scanner edges are darker).
    Adaptive thresholding handles this by computing a local threshold
    for each small region of the image.
    """
    binary = cv2.adaptiveThreshold(
        image,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=31,       # size of neighbourhood area (must be odd)
        C=10                # constant subtracted from mean (tune for your reports)
    )
    return binary


def remove_borders(image: np.ndarray, border_px: int = 15) -> np.ndarray:
    """
    Crop away scanner border artifacts (dark edges common in flatbed scans).
    """
    h, w = image.shape[:2]
    cropped = image[border_px:h - border_px, border_px:w - border_px]
    return cropped


# ── Full pipeline ─────────────────────────────────────────────────────────────

def preprocess(image_path: str | Path, save_path: str | Path | None = None) -> np.ndarray:
    """
    Run the full preprocessing pipeline on a single image.

    Args:
        image_path : path to the raw scanned image (jpg, png, tiff)
        save_path  : optional path to save the processed image

    Returns:
        processed  : clean binary numpy array ready for OCR

    Pipeline order matters:
        1. Load + grayscale
        2. Resize      — more pixels = better OCR
        3. Denoise     — remove scan noise before deskew
        4. Deskew      — straighten before binarize (tilt + binary = bad edges)
        5. Binarize    — sharp black/white for OCR engine
        6. Remove borders
    """
    image = load_image(r"C:\Users\kirta\Downloads\large.png")
    image = resize_if_needed(image)
    image = denoise(image)
    image = deskew(image)
    image = binarize(image)
    image = remove_borders(image)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), image)

    return image


def preprocess_batch(
    input_dir:  str | Path,
    output_dir: str | Path,
    extensions: tuple = (".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp")
) -> list[Path]:
    """
    Run preprocessing on all images in a directory.

    Args:
        input_dir  : folder containing raw scanned images
        output_dir : folder to save processed images
        extensions : image file types to process

    Returns:
        list of saved output paths
    """
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in extensions]

    if not image_files:
        print(f"No images found in {input_dir}")
        return []

    saved_paths = []
    for img_path in sorted(image_files):
        out_path = output_dir / f"processed_{img_path.name}"
        try:
            preprocess(img_path, save_path=out_path)
            print(f"  ✓ {img_path.name}")
            saved_paths.append(out_path)
        except Exception as e:
            print(f"  ✗ {img_path.name} — {e}")

    print(f"\nProcessed {len(saved_paths)}/{len(image_files)} images → {output_dir}")
    return saved_paths


# ── Quick test (run this file directly to verify) ─────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python preprocess.py <path_to_image>")
        print("Example: python preprocess.py data/samples/report.jpg")
        sys.exit(1)

    input_path  = Path(sys.argv[1])
    output_path = Path("data/processed") / f"processed_{input_path.name}"

    print(f"Input  : {input_path}")
    print(f"Output : {output_path}")

    result = preprocess(input_path, save_path=output_path)

    print(f"Done — output shape: {result.shape}")
    print(f"Saved to: {output_path}")