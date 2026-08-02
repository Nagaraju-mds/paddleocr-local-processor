"""
PaddleOCR Local File Processor
===========================================
Handler module: Base Handler (Abstract Interface)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from src.core.ocr_engine import OcrResult


class BaseHandler(ABC):
    """
    Abstract base class for all file type handlers.

    Each handler is responsible for:
      1. Converting its file type to a sequence of images
      2. Returning a list of OcrResult (one per page/image)
    """

    @abstractmethod
    def can_handle(self, file_path: str | Path) -> bool:
        """Return True if this handler supports the given file."""
        ...

    @abstractmethod
    def process(self, file_path: str | Path) -> List[OcrResult]:
        """
        Process the file and return OCR results.

        Returns:
            A list of OcrResult objects (one per page for PDFs,
            one for image files).
        """
        ...

    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """List of file extensions this handler supports."""
        ...

