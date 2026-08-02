"""
PaddleOCR Local File Processor
===========================================
Output module: CSV Writer

Produces a flat CSV where each row is one detected text line.
Columns: source_file, page, line_num, text, confidence
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

from src.core.ocr_engine import OcrResult
from src.utils.config import get_config
from src.utils.file_utils import make_output_path
from src.utils.logger import get_logger

logger = get_logger("csv_writer")


class CsvWriter:
    """Writes extracted OCR results to a flat .csv file."""

    def __init__(self) -> None:
        self._cfg = get_config().output

    def write(
        self,
        results: List[OcrResult],
        source_file: str | Path,
        output_dir: str | Path,
    ) -> Path:
        out_path = make_output_path(source_file, output_dir, "", ".csv")
        encoding = self._cfg.get("encoding", "utf-8")
        include_conf = self._cfg.get("include_confidence", True)

        fieldnames = ["source_file", "page", "line_num", "text"]
        if include_conf:
            fieldnames.append("confidence")

        with out_path.open("w", newline="", encoding=encoding) as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in results:
                for idx, line in enumerate(r.lines, start=1):
                    row = {
                        "source_file": Path(source_file).name,
                        "page": r.page_number or 1,
                        "line_num": idx,
                        "text": line.text,
                    }
                    if include_conf:
                        row["confidence"] = round(line.confidence, 4)
                    writer.writerow(row)

        total = sum(len(r.lines) for r in results)
        logger.info("CSV output → %s (%d rows)", out_path.name, total)
        return out_path

