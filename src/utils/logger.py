"""
PaddleOCR Local File Processor
===========================================
Utility module: Logging Setup
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

from src.utils.config import get_config


def setup_logging(log_file: Optional[str] = None, level: Optional[str] = None) -> logging.Logger:
    """
    Configure the root logger with:
      - Rotating file handler
      - Rich console handler (colored output)
    """
    cfg = get_config().logging_cfg
    log_level_str = level or cfg.get("level", "INFO")
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)
    log_path = log_file or cfg.get("log_file", "logs/ocr-processor.log")

    # Ensure log directory exists
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    # Root logger
    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    # ── Rotating file handler ──────────────────────────────────────────────
    max_bytes = cfg.get("max_size_mb", 10) * 1024 * 1024
    file_handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=max_bytes,
        backupCount=cfg.get("backup_count", 5),
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # ── Console handler ────────────────────────────────────────────────────
    if cfg.get("console_output", True):
        try:
            from rich.logging import RichHandler
            console_handler = RichHandler(
                rich_tracebacks=True,
                show_time=True,
                show_path=False,
            )
            console_handler.setFormatter(logging.Formatter("%(message)s"))
        except ImportError:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    # Suppress noisy third-party loggers
    for noisy in ["ppocr", "paddle", "PIL", "fitz"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger("ocr")


def get_logger(name: str) -> logging.Logger:
    """Get a named logger (auto-prefixed with 'ocr.')"""
    return logging.getLogger(f"ocr.{name}")

