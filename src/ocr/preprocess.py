"""
src/ocr/preprocess.py
---------------------
Smart image preprocessing pipeline for MediScan.
Detects image quality and applies only the processing steps needed.

Key insight: already-clean digital reports need MINIMAL preprocessing.
Aggressive binarization on clean images HURTS OCR accuracy.

Pipeline (adaptive):
    raw image → quality check → scale up if needed → light denoise →
    deskew only if tilted → binarize only if needed → OCR-ready image
"""

import cv2
import numpy as np
from pathlib import Path


# ── Constants ─────────────────────────────────────────────────────────────────

MIN_WIDTH_PX    = 1400   # upscale images smaller than this
SKEW_THRESHOLD  = 0.5    # degrees — only deskew if tilt exceeds this
NOISE_THRESHOLD = 15     # std dev — images cleaner than this skip denoising


# ── Quality detection ─────────────────────────────────────────────────────────

def assess_quality(image: np.ndarray) -> dict:
    """
    Assess image quality to decide what processing is needed.
    Clean digital scans have low noise and high brightness.
    """
    blurred     = cv2.GaussianBlur(image, (5, 5), 0)
    noise_level = float(np.std(image.astype(np.float32) - blurred.astype(np.float32)))
    brightness  = float(np.mean(image))
    skew_angle  = estimate_skew_angle(image)
    is_clean    = noise_level < NOISE_THRESHOLD and brightness > 180

    return {
        "is_clean"     : is_clean,
        "noise_level"  : round(noise_level, 2),
        "brightness"   : round(brightness, 2),
        "skew_angle"   : round(skew_angle, 2),
        "needs_deskew" : abs(skew_angle) > SKEW_THRESHOLD,
        "needs_denoise": noise_level >= NOISE_THRESHOLD,
        "shape"        : image.shape[:2],
    }


# ── Individual steps ──────────────────────────────────────────────────────────

def load_image(image_path: str | Path) -> np.ndarray:
    """Load image and convert to grayscale."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def scale_up(image: np.ndarray) -> np.ndarray:
    """Upscale small images for better OCR."""
    h, w = image.shape[:2]
    if w < MIN_WIDTH_PX:
        scale = MIN_WIDTH_PX / w
        image = cv2.resize(image, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_CUBIC)
    return image


def light_denoise(image: np.ndarray) -> np.ndarray:
    """Light median blur — safe on clean images."""
    return cv2.medianBlur(image, 3)


def heavy_denoise(image: np.ndarray) -> np.ndarray:
    """Heavy NL-means denoise — for noisy physical scans only."""
    return cv2.fastNlMeansDenoising(image, h=10,
                                    templateWindowSize=7,
                                    searchWindowSize=21)


def estimate_skew_angle(image: np.ndarray) -> float:
    """Estimate document tilt in degrees."""
    _, binary = cv2.threshold(image, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 100:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    return angle


def deskew(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image to correct detected skew."""
    if abs(angle) < SKEW_THRESHOLD:
        return image
    h, w   = image.shape[:2]
    center = (w // 2, h // 2)
    M      = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def binarize_light(image: np.ndarray) -> np.ndarray:
    """
    Light CLAHE contrast enhancement.
    Use for clean images — preserves fine text without blowing out regions.
    """
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    return clahe.apply(image)


def binarize_aggressive(image: np.ndarray) -> np.ndarray:
    """Full adaptive threshold — for genuinely bad physical scans only."""
    return cv2.adaptiveThreshold(
        image, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31, C=10
    )


def remove_borders(image: np.ndarray, px: int = 10) -> np.ndarray:
    """Trim scanner border artifacts."""
    h, w = image.shape[:2]
    return image[px:h - px, px:w - px]


# ── Smart pipeline ────────────────────────────────────────────────────────────

def preprocess(
    image_path : str | Path,
    save_path  : str | Path | None = None,
    verbose    : bool = True
) -> np.ndarray:
    """
    Smart preprocessing pipeline.
    Assesses image quality first, then applies only what's needed.

      Clean digital report → scale + light enhance only
      Noisy physical scan  → full denoise + deskew + binarize
    """
    image   = load_image(r"D:\JupyterProjects\TF_GPU\mediscan\data\samples\large.png")
    image   = scale_up(image)
    quality = assess_quality(image)

    if verbose:
        print(f"  Quality → brightness:{quality['brightness']:.0f}  "
              f"noise:{quality['noise_level']:.1f}  "
              f"skew:{quality['skew_angle']:.2f}°  "
              f"clean:{quality['is_clean']}")

    if quality["is_clean"]:
        if verbose: print("  Mode → LIGHT (clean digital report)")
        image = light_denoise(image)
        if quality["needs_deskew"]:
            image = deskew(image, quality["skew_angle"])
        image = binarize_light(image)
    else:
        if verbose: print("  Mode → HEAVY (noisy physical scan)")
        image = heavy_denoise(image)
        if quality["needs_deskew"]:
            image = deskew(image, quality["skew_angle"])
        image = binarize_aggressive(image)
        image = remove_borders(image)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), image)
        if verbose: print(f"  Saved → {save_path}")

    return image


def preprocess_batch(
    input_dir  : str | Path,
    output_dir : str | Path,
    extensions : tuple = (".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp")
) -> list[Path]:
    """Run preprocessing on all images in a directory."""
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_files = [f for f in input_dir.iterdir()
                   if f.suffix.lower() in extensions]
    if not image_files:
        print(f"No images found in {input_dir}")
        return []
    saved = []
    for img_path in sorted(image_files):
        out = output_dir / f"processed_{img_path.name}"
        try:
            preprocess(img_path, save_path=out, verbose=True)
            print(f"  ✓ {img_path.name}")
            saved.append(out)
        except Exception as e:
            print(f"  ✗ {img_path.name} — {e}")
    print(f"\nDone: {len(saved)}/{len(image_files)} → {output_dir}")
    return saved


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.ocr.preprocess <image_path>")
        sys.exit(1)
    p   = Path(sys.argv[1])
    out = Path("data/processed") / f"processed_{p.name}"
    result = preprocess(p, save_path=out, verbose=True)
    print(f"Output shape: {result.shape}")