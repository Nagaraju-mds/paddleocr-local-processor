#!/usr/bin/env python3
"""
PaddleOCR Local File Processor — CLI Entry Point
"""

import sys
import os

# ── Must be set BEFORE paddle is imported anywhere ────────────────────────────
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_DISABLE_ONEDNN"] = "1"

# ── Fix Unicode output on Windows console ─────────────────────────────────────
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Ensure project root is on sys.path ────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import click

from src.utils.config import get_config
from src.utils.logger import setup_logging, get_logger


@click.group()
@click.option(
    "--config",
    default=None,
    help="Path to config.yaml (default: auto-detect in project root)",
)
@click.option(
    "--log-level",
    default=None,
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    help="Override logging level",
)
@click.pass_context
def cli(ctx, config, log_level):
    """PaddleOCR Local File Processor — process PDFs and images locally."""
    ctx.ensure_object(dict)
    get_config(config)  # Initialize config singleton
    setup_logging(level=log_level)
    ctx.obj["logger"] = get_logger("cli")


# ── Command: process (single file) ────────────────────────────────────────────
@cli.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option(
    "--output", "-o",
    default=None,
    help="Output directory (default: from config.yaml → output/)",
)
@click.option(
    "--format", "-f",
    multiple=True,
    type=click.Choice(["txt", "json", "csv"]),
    help="Output formats (can specify multiple: -f txt -f json)",
)
@click.pass_context
def process(ctx, file_path, output, format):
    """Process a SINGLE file (PDF or image)."""
    logger = ctx.obj["logger"]

    # Override output formats if provided on CLI
    if format:
        get_config()._data["output"]["formats"] = list(format)

    from src.pipeline.pipeline import Pipeline
    pipeline = Pipeline(output_dir=output)

    logger.info("Processing: %s", file_path)
    result = pipeline.process_file(file_path)

    if result.success:
        click.echo(f"\n✅  Done!")
        click.echo(f"   Pages     : {result.total_pages}")
        click.echo(f"   Characters: {result.total_chars:,}")
        click.echo(f"   Time      : {result.duration_ms/1000:.1f}s")
        click.echo(f"   Output    :")
        for out in result.output_files:
            click.echo(f"     → {out}")
    else:
        click.echo(f"\n❌  Failed: {result.error}", err=True)
        sys.exit(1)


# ── Command: batch (directory) ─────────────────────────────────────────────────
@cli.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.option(
    "--output", "-o",
    default=None,
    help="Output directory (default: from config.yaml → output/)",
)
@click.option(
    "--workers", "-w",
    default=None,
    type=int,
    help="Number of parallel workers (default: from config.yaml)",
)
@click.option(
    "--recursive", "-r",
    is_flag=True,
    default=False,
    help="Scan sub-directories recursively",
)
@click.option(
    "--format", "-f",
    multiple=True,
    type=click.Choice(["txt", "json", "csv"]),
    help="Output formats",
)
@click.pass_context
def batch(ctx, input_dir, output, workers, recursive, format):
    """Process ALL supported files in INPUT_DIR."""
    if format:
        get_config()._data["output"]["formats"] = list(format)

    from src.pipeline.batch_processor import BatchProcessor
    processor = BatchProcessor(output_dir=output, max_workers=workers)
    results = processor.run(input_dir, recursive=recursive)

    failed = [r for r in results if not r.success]
    if failed:
        sys.exit(1)


# ── Command: check (dependency check) ─────────────────────────────────────────
@cli.command()
def check():
    """Check if all required dependencies are installed."""
    import importlib

    checks = [
        ("paddleocr",   "pip install paddleocr"),
        ("paddle",      "pip install paddlepaddle  (or paddlepaddle-gpu)"),
        ("fitz",        "pip install pymupdf"),
        ("cv2",         "pip install opencv-python"),
        ("PIL",         "pip install Pillow"),
        ("yaml",        "pip install pyyaml"),
        ("click",       "pip install click"),
        ("rich",        "pip install rich"),
    ]

    all_ok = True
    for mod, install_cmd in checks:
        try:
            importlib.import_module(mod)
            click.echo(f"  ✅  {mod}")
        except ImportError:
            click.echo(f"  ❌  {mod}  →  {install_cmd}")
            all_ok = False

    if all_ok:
        click.echo("\n🎉  All dependencies are installed!")
    else:
        click.echo("\n⚠️   Some dependencies are missing. Install them and retry.")
        sys.exit(1)


if __name__ == "__main__":
    cli()

