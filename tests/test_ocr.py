"""
tests/test_ocr.py
-----------------
Unit tests for OCR preprocessing pipeline.
Tests image quality assessment and preprocessing logic.
No GPU required.
"""

import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ocr.preprocess import (
    assess_quality, resize_if_needed, binarize_light,
    binarize_aggressive, light_denoise, MIN_WIDTH_PX
)


class TestPreprocess:

    def _make_clean_image(self, w=1200, h=1600) -> np.ndarray:
        """Create a synthetic clean white image with black text."""
        import cv2
        img = np.ones((h, w), dtype=np.uint8) * 240
        cv2.putText(img, "Haemoglobin  15  g/dL",
                    (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        return img

    def _make_noisy_image(self, w=800, h=1000) -> np.ndarray:
        """Create a synthetic noisy/dark image."""
        img = np.random.randint(50, 200, (h, w), dtype=np.uint8)
        return img

    def test_assess_quality_clean(self):
        img    = self._make_clean_image()
        result = assess_quality(img)
        assert result["is_clean"] is True
        assert result["brightness"] > 180

    def test_assess_quality_noisy(self):
        img    = self._make_noisy_image()
        result = assess_quality(img)
        assert result["is_clean"] is False

    def test_resize_upscales_small_image(self):
        small = np.ones((500, 400), dtype=np.uint8) * 255
        result = resize_if_needed(small)
        assert result.shape[1] >= MIN_WIDTH_PX

    def test_resize_leaves_large_image(self):
        large = np.ones((2000, 1600), dtype=np.uint8) * 255
        result = resize_if_needed(large)
        assert result.shape == large.shape

    def test_binarize_light_preserves_shape(self):
        img    = self._make_clean_image()
        result = binarize_light(img)
        assert result.shape == img.shape

    def test_binarize_aggressive_binary_output(self):
        img    = self._make_clean_image()
        result = binarize_aggressive(img)
        unique = np.unique(result)
        assert set(unique).issubset({0, 255})

    def test_light_denoise_preserves_shape(self):
        img    = self._make_noisy_image()
        result = light_denoise(img)
        assert result.shape == img.shape

    def test_quality_assessment_has_required_keys(self):
        img    = self._make_clean_image()
        result = assess_quality(img)
        for key in ["is_clean", "noise_level", "brightness",
                    "skew_angle", "needs_deskew", "needs_denoise"]:
            assert key in result
