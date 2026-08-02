"""
PaddleOCR Local File Processor
===========================================
Output module: Text Writer
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from src.core.ocr_engine import OcrResult
from src.utils.config import get_config
from src.utils.file_utils import make_output_path
from src.utils.logger import get_logger

logger = get_logger("text_writer")


class TextWriter:
    """Writes extracted OCR text to plain .txt files."""

    def __init__(self) -> None:
        self._cfg = get_config().output

    def write(
        self,
        results: List[OcrResult],
        source_file: str | Path,
        output_dir: str | Path,
    ) -> Path:
        """
        Write all page results from one source file to a single .txt file.

        Returns the output file path.
        """
        out_path = make_output_path(source_file, output_dir, "", ".txt")
        encoding = self._cfg.get("encoding", "utf-8")

        lines = []
        for r in results:
            if len(results) > 1 and r.page_number is not None:
                lines.append(f"\n{'='*60}")
                lines.append(f"  PAGE {r.page_number}")
                lines.append(f"{'='*60}\n")
            lines.append(r.full_text)

        text = "\n".join(lines).strip()
        out_path.write_text(text, encoding=encoding)
        logger.info("Text output → %s (%d chars)", out_path.name, len(text))
        return out_path

