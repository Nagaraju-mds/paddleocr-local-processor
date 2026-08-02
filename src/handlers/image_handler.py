"""
PaddleOCR Local File Processor
===========================================
Handler module: Image Handler

Handles raster image files (PNG, JPG, TIFF, BMP, WebP).
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from src.core.ocr_engine import OCREngine, OcrResult
from src.core.postprocessor import Postprocessor
from src.core.preprocessor import Preprocessor
from src.handlers.base_handler import BaseHandler
from src.utils.logger import get_logger

logger = get_logger("image_handler")


class ImageHandler(BaseHandler):
    """
    Handles direct image files.

    Flow:
      1. Optionally preprocess the image
      2. Run OCREngine on the image
      3. Postprocess the result
    """

    SUPPORTED = [".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"]

    def __init__(self) -> None:
        self._engine = OCREngine()
        self._pre = Preprocessor()
        self._post = Postprocessor()

    @property
    def supported_extensions(self) -> List[str]:
        return self.SUPPORTED

    def can_handle(self, file_path: str | Path) -> bool:
        return Path(file_path).suffix.lower() in self.SUPPORTED

    def process(self, file_path: str | Path) -> List[OcrResult]:
        file_path = Path(file_path)
        logger.info("Processing image: %s", file_path.name)

        # Preprocess a copy (don't modify the original)
        import shutil, tempfile
        with tempfile.TemporaryDirectory(prefix="ocr_img_") as tmp_dir:
            tmp_img = Path(tmp_dir) / file_path.name
            shutil.copy2(str(file_path), str(tmp_img))
            processed_path = self._pre.process(tmp_img)

            result = self._engine.process_image(processed_path, page_number=1)
            result.source_file = str(file_path)
            result = self._post.process(result)

        logger.info("  Done: %d lines, %d characters", len(result.lines), result.total_chars)
        return [result]

