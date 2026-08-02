"""
PaddleOCR Local File Processor
===========================================
Handler module: PDF Handler

Converts each PDF page to an image using PyMuPDF (fitz),
then runs PaddleOCR on each page image.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from src.core.ocr_engine import OCREngine, OcrResult
from src.core.postprocessor import Postprocessor
from src.core.preprocessor import Preprocessor
from src.handlers.base_handler import BaseHandler
from src.utils.config import get_config
from src.utils.file_utils import TempDirectory
from src.utils.logger import get_logger

logger = get_logger("pdf_handler")


class PDFHandler(BaseHandler):
    """
    Handles PDF files.

    Flow per PDF:
      1. Open PDF with PyMuPDF
      2. For each page → render to PNG image at configured DPI
      3. Apply Preprocessor to the image
      4. Run OCREngine.process_image()
      5. Apply Postprocessor to results
    """

    SUPPORTED = [".pdf"]

    def __init__(self) -> None:
        self._engine = OCREngine()
        self._pre = Preprocessor()
        self._post = Postprocessor()
        self._pdf_cfg = get_config().pdf

    @property
    def supported_extensions(self) -> List[str]:
        return self.SUPPORTED

    def can_handle(self, file_path: str | Path) -> bool:
        return Path(file_path).suffix.lower() in self.SUPPORTED

    def process(self, file_path: str | Path) -> List[OcrResult]:
        file_path = Path(file_path)
        logger.info("Processing PDF: %s", file_path.name)

        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise RuntimeError(
                "PyMuPDF is not installed. Run:\n  pip install pymupdf"
            )

        dpi = int(self._pdf_cfg.get("dpi", 300))
        page_range: Optional[List[int]] = self._pdf_cfg.get("page_range")
        img_fmt = self._pdf_cfg.get("image_format", "png")
        matrix = fitz.Matrix(dpi / 72, dpi / 72)  # 72 pt = 1 inch base

        results: List[OcrResult] = []

        with TempDirectory(prefix="ocr_pdf_") as tmp:
            doc = fitz.open(str(file_path))
            total_pages = len(doc)

            start, end = self._resolve_page_range(page_range, total_pages)
            logger.info("  Pages: %d-%d of %d (DPI=%d)", start + 1, end, total_pages, dpi)

            for page_idx in range(start, end):
                page = doc[page_idx]
                img_path = tmp.path / f"page_{page_idx:04d}.{img_fmt}"

                # Render page to image
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                pix.save(str(img_path))
                pix = None  # free memory

                # Preprocess
                processed_path = self._pre.process(img_path)

                # OCR
                ocr_result = self._engine.process_image(
                    processed_path, page_number=page_idx + 1
                )
                ocr_result.source_file = str(file_path)

                # Postprocess
                ocr_result = self._post.process(ocr_result)
                results.append(ocr_result)

                logger.debug(
                    "  Page %d/%d → %d lines",
                    page_idx + 1, total_pages, len(ocr_result.lines)
                )

            doc.close()

        total_chars = sum(r.total_chars for r in results)
        logger.info("  Done: %d pages, %d characters", len(results), total_chars)
        return results

    @staticmethod
    def _resolve_page_range(
        page_range: Optional[List[int]], total: int
    ) -> Tuple[int, int]:
        """Convert optional [start, end] config to zero-based (start, end) tuple."""
        if not page_range or len(page_range) < 2:
            return 0, total
        start = max(0, int(page_range[0]))
        end = min(total, int(page_range[1]))
        return start, end

