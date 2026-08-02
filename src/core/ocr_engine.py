"""
PaddleOCR Local File Processor
===========================================
Core module: OCR Engine (PaddleOCR Wrapper)

Supports PaddleOCR 3.x (uses predict() API).

Provides:
  - Lazy initialization (model loaded once, reused for all files)
  - Structured result objects (OcrLine, OcrResult)
  - Confidence filtering
  - Clean text extraction
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger("engine")


@dataclass
class OcrLine:
    """Represents a single detected text line."""
    text: str
    confidence: float
    bounding_box: Optional[List[List[int]]] = None  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]


@dataclass
class OcrResult:
    """Full OCR result for a single image."""
    source_file: str
    page_number: Optional[int] = None        # For multi-page PDFs
    lines: List[OcrLine] = field(default_factory=list)
    processing_time_ms: float = 0.0
    error: Optional[str] = None

    @property
    def full_text(self) -> str:
        """Join all detected lines into plain text."""
        return "\n".join(line.text for line in self.lines)

    @property
    def success(self) -> bool:
        return self.error is None and len(self.lines) > 0

    @property
    def total_chars(self) -> int:
        return sum(len(line.text) for line in self.lines)

    @property
    def avg_confidence(self) -> float:
        if not self.lines:
            return 0.0
        return sum(ln.confidence for ln in self.lines) / len(self.lines)


class OCREngine:
    """
    Singleton-style PaddleOCR 3.x engine.

    PaddleOCR 3.x API:
        ocr = PaddleOCR(lang='en', ...)
        for res in ocr.predict(img_path):
            texts  = res.rec_texts    # List[str]
            scores = res.rec_scores   # List[float]
            polys  = res.dt_polys     # List[polygon]

    Example:
        engine = OCREngine()
        result = engine.process_image("page_0.png")
        print(result.full_text)
    """

    _instance: Optional["OCREngine"] = None

    def __new__(cls) -> "OCREngine":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._ocr = None
        self._cfg = get_config().ocr
        logger.info(
            "OCREngine created (lang=%s, gpu=%s)",
            self._cfg.get("language", "en"),
            self._cfg.get("use_gpu", False),
        )

    def _ensure_loaded(self) -> None:
        """Lazy-load PaddleOCR model on first use."""
        if self._ocr is not None:
            return
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PaddleOCR is not installed.\n"
                "Run the setup script:  .\\setup_env.ps1\n"
                "Or manually:  pip install paddlepaddle==3.3.1 "
                "-i https://www.paddlepaddle.org.cn/packages/stable/cpu/ && "
                "pip install paddleocr"
            ) from exc

        # ── Disable oneDNN (Intel MKL) optimization ────────────────────────
        # PP-OCRv6 models have a known bug with oneDNN's attribute converter
        # (ConvertPirAttribute2RuntimeAttribute doesn't support DoubleAttribute).
        # Disabling oneDNN falls back to plain CPU inference which works correctly.
        import os
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        try:
            import paddle  # type: ignore
            paddle.set_flags({"FLAGS_use_mkldnn": False})
        except Exception:
            pass  # paddle may not expose set_flags in all versions

        # ── Patch paddlex engine config BEFORE model loads ─────────────────
        # By default paddlex resolves run_mode="mkldnn" + enable_new_ir=True on CPU.
        # Both cause "ConvertPirAttribute2RuntimeAttribute not support DoubleAttribute"
        # on Windows. Forcing run_mode="paddle" + enable_new_ir=False uses the
        # classic CPU path which works correctly.
        self._patch_paddlex_engine()

        logger.info("Loading PaddleOCR model (first call — may download models ~200MB)...")
        t0 = time.time()

        # PaddleOCR 3.x constructor — disable heavy optional sub-models for speed.
        # Enable use_doc_orientation_classify / use_doc_unwarping in config if needed.
        kwargs: dict = dict(
            lang=self._cfg.get("language", "en"),
            use_doc_orientation_classify=self._cfg.get("use_doc_orientation_classify", False),
            use_doc_unwarping=self._cfg.get("use_doc_unwarping", False),
            use_textline_orientation=self._cfg.get("use_textline_orientation", False),
        )

        # ocr_version selects the model family.
        # PP-OCRv4 is recommended for CPU (v5/v6 have oneDNN DoubleAttribute bugs).
        ocr_version = self._cfg.get("ocr_version", "PP-OCRv4")
        if ocr_version:
            kwargs["ocr_version"] = ocr_version
            logger.info("Using OCR version: %s", ocr_version)
        # Optional score threshold
        thresh = self._cfg.get("confidence_threshold")
        if thresh is not None:
            kwargs["text_rec_score_thresh"] = float(thresh)

        # Optional custom model dirs (det / rec)
        if self._cfg.get("det_model_dir"):
            kwargs["text_detection_model_dir"] = self._cfg["det_model_dir"]
        if self._cfg.get("rec_model_dir"):
            kwargs["text_recognition_model_dir"] = self._cfg["rec_model_dir"]

        self._ocr = PaddleOCR(**kwargs)
        logger.info("PaddleOCR model loaded in %.1f s", time.time() - t0)

    def process_image(
        self,
        image_path: str | Path,
        page_number: Optional[int] = None,
    ) -> OcrResult:
        """
        Run OCR on a single image file using PaddleOCR 3.x predict() API.

        Args:
            image_path:   Path to the image (PNG, JPG, TIFF, …).
            page_number:  Optional page index (for PDF-sourced images).

        Returns:
            OcrResult with detected text lines and confidence scores.
        """
        self._ensure_loaded()
        image_path = str(image_path)
        result = OcrResult(source_file=image_path, page_number=page_number)
        confidence_threshold = float(self._cfg.get("confidence_threshold", 0.5))

        t0 = time.time()
        try:
            # PaddleOCR 3.x: predict() returns a generator of result objects.
            raw_results = list(self._ocr.predict(image_path))
            result.processing_time_ms = (time.time() - t0) * 1000

            if not raw_results:
                logger.debug("No text detected in %s", image_path)
                return result

            for page_res in raw_results:
                if page_res is None:
                    continue

                # PaddleOCR 3.x OCRResult is dict-like — use key access, not getattr.
                texts  = page_res.get("rec_texts",  None) or []
                scores = page_res.get("rec_scores", None) or []
                polys  = page_res.get("rec_polys",  None) or []

                for idx, (text, score) in enumerate(zip(texts, scores)):
                    text = str(text).strip()
                    conf = float(score)
                    if conf >= confidence_threshold and text:
                        bbox = list(polys[idx]) if idx < len(polys) else None
                        result.lines.append(
                            OcrLine(text=text, confidence=conf, bounding_box=bbox)
                        )

            logger.debug(
                "Page %s: %d lines, avg_conf=%.2f (%.0f ms)",
                page_number,
                len(result.lines),
                result.avg_confidence,
                result.processing_time_ms,
            )
        except Exception as exc:
            result.error = str(exc)
            logger.error("OCR failed on %s: %s", image_path, exc, exc_info=True)

        return result

    @staticmethod
    def _patch_paddlex_engine() -> None:
        """
        Monkey-patch paddlex's resolve_paddle_static_engine_config so that
        CPU inference always uses run_mode='paddle' (no oneDNN/mkldnn) and
        enable_new_ir=False (no PIR executor).

        This avoids the Windows-only bug:
          ConvertPirAttribute2RuntimeAttribute not support
          [pir::ArrayAttribute<pir::DoubleAttribute>]
          (onednn_instruction.cc)
        """
        try:
            import paddlex.inference.models.runners.paddle_static.runner as _runner
        except ImportError:
            return  # paddlex not installed, nothing to patch

        if getattr(_runner, "_engine_cfg_patched", False):
            return  # already patched

        _orig = _runner.resolve_paddle_static_engine_config

        def _patched(model_name, config):
            cfg = _orig(model_name, config)
            # Force safe CPU inference: disable oneDNN and PIR executor
            cfg["run_mode"] = "paddle"
            cfg["enable_new_ir"] = False
            return cfg

        _runner.resolve_paddle_static_engine_config = _patched
        _runner._engine_cfg_patched = True
        logger.debug("Patched paddlex engine config: run_mode=paddle, enable_new_ir=False")

    @classmethod
    def reset(cls) -> None:
        """Force re-initialization on next use (e.g., after config change)."""
        if cls._instance:
            cls._instance._ocr = None
            cls._instance._initialized = False
        cls._instance = None

