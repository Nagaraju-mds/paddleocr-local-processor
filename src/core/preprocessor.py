"""
PaddleOCR Local File Processor
===========================================
Core module: Image Preprocessor

Applies a configurable chain of image transformations
BEFORE passing the image to PaddleOCR to improve accuracy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger("preprocessor")


class Preprocessor:
    """
    Applies image preprocessing steps to improve OCR accuracy.

    Pipeline (all steps are individually togglable in config.yaml):
      1. Grayscale conversion
      2. Contrast enhancement (CLAHE)
      3. Denoising (OpenCV non-local means)
      4. Deskew (auto-rotation correction)
      5. Resize upscale (for small text)
    """

    def __init__(self) -> None:
        self._cfg = get_config().preprocessing

    def process(self, image_path: str | Path) -> str:
        """
        Apply preprocessing to the image at image_path.

        Returns the path to the (possibly new) processed image.
        If preprocessing is disabled or all steps are off, returns the original path.
        """
        if not self._cfg.get("enabled", True):
            return str(image_path)

        try:
            import cv2  # type: ignore
            import numpy as np
        except ImportError:
            logger.warning("opencv-python not installed — skipping preprocessing")
            return str(image_path)

        img = cv2.imread(str(image_path))
        if img is None:
            logger.warning("Could not read image for preprocessing: %s", image_path)
            return str(image_path)

        modified = False

        # ── 1. Grayscale ──────────────────────────────────────────────────
        if self._cfg.get("grayscale", True):
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)  # keep 3-channel for OCR
            modified = True

        # ── 2. Contrast enhancement ───────────────────────────────────────
        if self._cfg.get("contrast_enhance", False):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            modified = True

        # ── 3. Denoising ──────────────────────────────────────────────────
        if self._cfg.get("denoise", False):
            img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
            modified = True

        # ── 4. Deskew ─────────────────────────────────────────────────────
        if self._cfg.get("deskew", False):
            img = self._deskew(img, cv2)
            modified = True

        # ── 5. Resize ─────────────────────────────────────────────────────
        factor = float(self._cfg.get("resize_factor", 1.0))
        if factor != 1.0:
            h, w = img.shape[:2]
            img = cv2.resize(img, (int(w * factor), int(h * factor)), interpolation=cv2.INTER_CUBIC)
            modified = True

        if modified:
            # Save preprocessed image next to original (overwrite in-place)
            out_path = str(image_path)
            cv2.imwrite(out_path, img)
            logger.debug("Preprocessing applied to %s", out_path)
            return out_path

        return str(image_path)

    @staticmethod
    def _deskew(img, cv2) -> any:
        """Detect text skew angle and rotate the image to straighten text."""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.bitwise_not(gray)
            coords = cv2.findNonZero(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
            if coords is None:
                return img
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            if abs(angle) < 0.5:  # skip tiny angles
                return img
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        except Exception as e:
            logger.debug("Deskew skipped: %s", e)
            return img

