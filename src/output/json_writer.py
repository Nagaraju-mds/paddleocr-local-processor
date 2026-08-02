"""
PaddleOCR Local File Processor
===========================================
Output module: JSON Writer

Produces a structured JSON file containing:
  - Source file metadata
  - Per-page results
  - Per-line text, confidence (optional), bounding box (optional)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from src.core.ocr_engine import OcrResult
from src.utils.config import get_config
from src.utils.file_utils import make_output_path
from src.utils.logger import get_logger

logger = get_logger("json_writer")


class JsonWriter:
    """Writes extracted OCR results to structured .json files."""

    def __init__(self) -> None:
        self._cfg = get_config().output

    def write(
        self,
        results: List[OcrResult],
        source_file: str | Path,
        output_dir: str | Path,
    ) -> Path:
        out_path = make_output_path(source_file, output_dir, "", ".json")
        encoding = self._cfg.get("encoding", "utf-8")
        include_conf = self._cfg.get("include_confidence", True)
        include_bbox = self._cfg.get("include_bounding_boxes", False)

        pages = []
        for r in results:
            page_data: dict = {
                "page": r.page_number,
                "char_count": r.total_chars,
                "avg_confidence": round(r.avg_confidence, 4),
                "processing_time_ms": round(r.processing_time_ms, 1),
                "lines": [],
            }
            if r.error:
                page_data["error"] = r.error
            for line in r.lines:
                entry: dict = {"text": line.text}
                if include_conf:
                    entry["confidence"] = round(line.confidence, 4)
                if include_bbox and line.bounding_box:
                    entry["bbox"] = line.bounding_box
                page_data["lines"].append(entry)
            pages.append(page_data)

        payload = {
            "source_file": str(source_file),
            "total_pages": len(results),
            "total_chars": sum(r.total_chars for r in results),
            "pages": pages,
        }

        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding=encoding,
        )
        logger.info("JSON output → %s", out_path.name)
        return out_path

