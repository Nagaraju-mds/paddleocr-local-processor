"""
PaddleOCR Local File Processor
===========================================
Pipeline module: Processing Pipeline

Ties together:
  Handler (file→images) → OCR Engine → Preprocessor → Postprocessor → Writers

This is the single entry point for processing any supported file.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from src.core.ocr_engine import OcrResult
from src.handlers.base_handler import BaseHandler
from src.handlers.image_handler import ImageHandler
from src.handlers.pdf_handler import PDFHandler
from src.output.csv_writer import CsvWriter
from src.output.json_writer import JsonWriter
from src.output.text_writer import TextWriter
from src.utils.config import get_config
from src.utils.file_utils import ensure_dir
from src.utils.logger import get_logger

logger = get_logger("pipeline")


@dataclass
class FileResult:
    """Summary result for one processed file."""
    file_path: str
    success: bool
    output_files: List[str] = field(default_factory=list)
    total_pages: int = 0
    total_chars: int = 0
    duration_ms: float = 0.0
    error: Optional[str] = None


class Pipeline:
    """
    Main processing pipeline.

    Usage:
        pipeline = Pipeline(output_dir="output")
        result = pipeline.process_file("invoice.pdf")
        results = pipeline.process_directory("input/")
    """

    def __init__(self, output_dir: Optional[str] = None) -> None:
        cfg = get_config()
        self._output_dir = Path(output_dir or cfg.paths.get("output_dir", "output"))
        self._output_formats = cfg.output.get("formats", ["txt", "json"])

        # Register handlers (order matters — first match wins)
        self._handlers: List[BaseHandler] = [
            PDFHandler(),
            ImageHandler(),
        ]

        # Writers
        self._writers = {
            "txt": TextWriter(),
            "json": JsonWriter(),
            "csv": CsvWriter(),
        }

    # ── Public API ─────────────────────────────────────────────────────────

    def process_file(self, file_path: str | Path) -> FileResult:
        """Process a single file and write all configured outputs."""
        file_path = Path(file_path)
        t0 = time.time()
        result = FileResult(file_path=str(file_path), success=False)

        if not file_path.exists():
            result.error = f"File not found: {file_path}"
            logger.error(result.error)
            return result

        handler = self._find_handler(file_path)
        if handler is None:
            result.error = f"No handler for file type: {file_path.suffix}"
            logger.warning(result.error)
            return result

        try:
            # Process → OCR results (list of pages)
            ocr_results: List[OcrResult] = handler.process(file_path)
            result.total_pages = len(ocr_results)
            result.total_chars = sum(r.total_chars for r in ocr_results)

            # Write outputs
            for fmt in self._output_formats:
                writer = self._writers.get(fmt)
                if writer is None:
                    logger.warning("Unknown output format: %s", fmt)
                    continue
                out_dir = self._output_dir / fmt
                out_path = writer.write(ocr_results, file_path, out_dir)
                result.output_files.append(str(out_path))

            result.success = True

        except Exception as exc:
            result.error = str(exc)
            logger.exception("Failed to process %s: %s", file_path.name, exc)

        result.duration_ms = (time.time() - t0) * 1000
        return result

    def process_directory(
        self,
        input_dir: str | Path,
        recursive: bool = False,
    ) -> List[FileResult]:
        """Process all supported files in a directory."""
        from src.utils.file_utils import list_files

        input_dir = Path(input_dir)
        cfg = get_config()
        exts = cfg.batch.get("supported_extensions", [".pdf", ".png", ".jpg", ".jpeg"])
        files = list_files(input_dir, extensions=exts, recursive=recursive)

        if not files:
            logger.warning("No supported files found in %s", input_dir)
            return []

        logger.info("Found %d file(s) to process in %s", len(files), input_dir)
        results: List[FileResult] = []
        for f in files:
            results.append(self.process_file(f))

        return results

    # ── Internals ──────────────────────────────────────────────────────────

    def _find_handler(self, file_path: Path) -> Optional[BaseHandler]:
        for handler in self._handlers:
            if handler.can_handle(file_path):
                return handler
        return None

