"""
PaddleOCR Local File Processor
===========================================
Utility module: File Utilities
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Generator, List, Optional


def list_files(
    directory: str,
    extensions: Optional[List[str]] = None,
    recursive: bool = False,
) -> List[Path]:
    """
    List files in a directory, optionally filtered by extension.

    Args:
        directory: Directory path to scan.
        extensions: List of extensions to include, e.g. ['.pdf', '.png'].
                    None means all files.
        recursive:  If True, scan sub-directories as well.

    Returns:
        Sorted list of matching Path objects.
    """
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    pattern = "**/*" if recursive else "*"
    files: List[Path] = []

    for p in sorted(root.glob(pattern)):
        if not p.is_file():
            continue
        if extensions is None or p.suffix.lower() in extensions:
            files.append(p)

    return files


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_stem(path: str | Path) -> str:
    """Return file stem without extension, safe for use as output filename."""
    return Path(path).stem


def make_output_path(
    input_path: str | Path,
    output_dir: str | Path,
    suffix: str,
    extension: str,
) -> Path:
    """
    Build an output file path.

    Example:
        input_path = input/pdfs/invoice.pdf
        output_dir = output/text
        suffix     = "_ocr"
        extension  = ".txt"
        → output/text/invoice_ocr.txt
    """
    stem = safe_stem(input_path)
    filename = f"{stem}{suffix}{extension}"
    return ensure_dir(output_dir) / filename


def human_size(num_bytes: int) -> str:
    """Format bytes as a human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


class TempDirectory:
    """
    Context manager for a temporary directory that is automatically cleaned up.

    Usage:
        with TempDirectory() as tmp:
            img_path = tmp.path / "page_0.png"
    """

    def __init__(self, prefix: str = "ocr_"):
        self.prefix = prefix
        self._dir: Optional[tempfile.TemporaryDirectory] = None
        self.path: Optional[Path] = None

    def __enter__(self) -> "TempDirectory":
        self._dir = tempfile.TemporaryDirectory(prefix=self.prefix)
        self.path = Path(self._dir.name)
        return self

    def __exit__(self, *_) -> None:
        if self._dir:
            try:
                self._dir.cleanup()
            except Exception:
                pass

