"""
PaddleOCR Local File Processor
===========================================
Core module: Text Post-processor

Cleans and normalizes extracted OCR text.
"""

from __future__ import annotations

import re
from typing import List

from src.core.ocr_engine import OcrResult
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger("postprocessor")


class Postprocessor:
    """
    Cleans extracted OCR text:
      - Removes excessive whitespace
      - Removes empty / very short lines
      - Normalizes line endings
    """

    def __init__(self) -> None:
        self._cfg = get_config().postprocessing

    def process(self, result: OcrResult) -> OcrResult:
        """Clean lines in an OcrResult in-place. Returns the same object."""
        if not self._cfg.get("enabled", True):
            return result

        min_len = int(self._cfg.get("min_line_length", 2))
        remove_ws = self._cfg.get("remove_extra_whitespace", True)
        remove_empty = self._cfg.get("remove_empty_lines", True)

        cleaned = []
        for line in result.lines:
            text = line.text
            if remove_ws:
                text = re.sub(r"[ \t]+", " ", text).strip()
            if remove_empty and len(text) < min_len:
                continue
            line.text = text
            cleaned.append(line)

        removed = len(result.lines) - len(cleaned)
        if removed:
            logger.debug("Postprocessor removed %d short/empty lines", removed)

        result.lines = cleaned
        return result

