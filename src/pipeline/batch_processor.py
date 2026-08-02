"""
PaddleOCR Local File Processor
===========================================
Pipeline module: Batch Processor (parallel workers)
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

from src.pipeline.pipeline import FileResult, Pipeline
from src.utils.config import get_config
from src.utils.file_utils import list_files
from src.utils.logger import get_logger

logger = get_logger("batch")


class BatchProcessor:
    """
    Processes multiple files in parallel using a thread pool.

    Example:
        batch = BatchProcessor()
        results = batch.run("input/")
        batch.print_summary(results)
    """

    def __init__(self, output_dir: Optional[str] = None, max_workers: Optional[int] = None) -> None:
        cfg = get_config()
        self._output_dir = output_dir or cfg.paths.get("output_dir", "output")
        self._max_workers = max_workers or cfg.batch.get("max_workers", 4)
        self._extensions = cfg.batch.get(
            "supported_extensions", [".pdf", ".png", ".jpg", ".jpeg"]
        )

    def run(
        self,
        input_dir: str | Path,
        recursive: bool = False,
    ) -> List[FileResult]:
        """Discover and process all supported files in input_dir."""
        input_dir = Path(input_dir)
        files = list_files(input_dir, extensions=self._extensions, recursive=recursive)

        if not files:
            logger.warning("No supported files found in: %s", input_dir)
            return []

        logger.info(
            "Batch: %d file(s) | workers=%d | output=%s",
            len(files), self._max_workers, self._output_dir,
        )

        results: List[FileResult] = []
        t0 = time.time()

        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            # Each worker gets its own Pipeline instance (thread-safe)
            future_to_file = {
                pool.submit(self._process_one, f): f for f in files
            }
            for future in as_completed(future_to_file):
                try:
                    res = future.result()
                except Exception as exc:
                    f = future_to_file[future]
                    res = FileResult(file_path=str(f), success=False, error=str(exc))
                    logger.error("Worker error on %s: %s", f.name, exc)
                results.append(res)

        elapsed = time.time() - t0
        logger.info("Batch complete in %.1f s", elapsed)
        self.print_summary(results, elapsed)
        return results

    def _process_one(self, file_path: Path) -> FileResult:
        pipeline = Pipeline(output_dir=self._output_dir)
        return pipeline.process_file(file_path)

    @staticmethod
    def print_summary(results: List[FileResult], elapsed: float = 0.0) -> None:
        """Print a rich table summary to the console."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(title="OCR Batch Summary", show_lines=True)
            table.add_column("File", style="cyan", no_wrap=True)
            table.add_column("Status", justify="center")
            table.add_column("Pages", justify="right")
            table.add_column("Chars", justify="right")
            table.add_column("Time (s)", justify="right")
            table.add_column("Output", style="dim")

            ok = fail = 0
            for r in results:
                if r.success:
                    ok += 1
                    status = "[green]✓ OK[/green]"
                else:
                    fail += 1
                    status = "[red]✗ FAIL[/red]"

                table.add_row(
                    Path(r.file_path).name,
                    status,
                    str(r.total_pages),
                    f"{r.total_chars:,}",
                    f"{r.duration_ms / 1000:.1f}",
                    ", ".join(Path(o).name for o in r.output_files) or (r.error or ""),
                )

            console.print(table)
            console.print(
                f"[bold]Total:[/bold] {len(results)} | "
                f"[green]{ok} succeeded[/green] | "
                f"[red]{fail} failed[/red] | "
                f"Elapsed: {elapsed:.1f} s"
            )

        except ImportError:
            # Fallback plain text
            print("\n" + "=" * 60)
            print("OCR BATCH SUMMARY")
            print("=" * 60)
            ok = fail = 0
            for r in results:
                if r.success:
                    ok += 1
                    print(f"  ✓  {Path(r.file_path).name} | {r.total_pages} pages | {r.total_chars:,} chars")
                else:
                    fail += 1
                    print(f"  ✗  {Path(r.file_path).name} | ERROR: {r.error}")
            print(f"\nTotal: {len(results)} | OK: {ok} | Failed: {fail} | {elapsed:.1f}s")
            print("=" * 60)

