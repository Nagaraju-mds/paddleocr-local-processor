#!/usr/bin/env python3
"""
PaddleOCR MCP Server
====================
Exposes your local PaddleOCR pipeline as MCP (Model Context Protocol) tools.

This lets any MCP-compatible AI assistant (GitHub Copilot, Claude Desktop,
Cursor, etc.) call OCR operations directly — no API keys, no cloud, fully local.

Start the server:
    python mcp_server.py

Configure in Claude Desktop / Copilot / Cursor mcp.json:
    {
      "mcpServers": {
        "paddleocr": {
          "command": "python",
          "args": ["C:/path/to/PaddleOCRProject/mcp_server.py"]
        }
      }
    }

USE CASES:
  1. "Extract text from invoice.pdf"       → AI calls ocr_process_file()
  2. "Process all PDFs in my inbox folder" → AI calls ocr_process_directory()
  3. "What is the total on this receipt?"  → AI calls ocr_process_file() then reasons
  4. "Summarize this contract"             → AI extracts + summarizes in one turn
  5. "Find all dates in these documents"   → AI batch-extracts + searches
  6. "Parse this resume and list skills"   → AI extracts + structures data
"""

import os
import sys
import json
from pathlib import Path

# ── Project root on path ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Disable oneDNN before any paddle import ───────────────────────────────────
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_DISABLE_ONEDNN"] = "1"

from mcp.server.mcpserver import MCPServer
from src.utils.config import get_config
from src.utils.logger import setup_logging

# Initialize config & logging
get_config()

# ── MCP Server ────────────────────────────────────────────────────────────────
mcp = MCPServer(
    name="PaddleOCR",
    instructions=(
        "Local OCR server powered by PaddleOCR. "
        "Can extract text from PDF files and images (PNG, JPG, TIFF, BMP). "
        "All processing is 100% local — no data leaves your machine."
    ),
)


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 1: Process a single file
# ─────────────────────────────────────────────────────────────────────────────
@mcp.tool()
def ocr_process_file(
    file_path: str,
    output_format: str = "txt",
    confidence_threshold: float = 0.5,
) -> str:
    """
    Extract text from a single PDF or image file using PaddleOCR.

    Args:
        file_path:            Absolute or relative path to the file
                              (PDF, PNG, JPG, TIFF, BMP, WebP).
        output_format:        Output format: "txt" (plain text, default),
                              "json" (structured with confidence scores),
                              "both" (txt + json).
        confidence_threshold: Minimum OCR confidence to include a line (0.0-1.0).
                              Lower = include more text but may include errors.

    Returns:
        Extracted text (if output_format="txt") or JSON string (if "json"),
        or both concatenated (if "both").
    """
    from src.pipeline.pipeline import Pipeline
    from src.utils.config import get_config

    # Apply runtime confidence override
    cfg = get_config()
    cfg._data["ocr"]["confidence_threshold"] = confidence_threshold

    # Resolve formats
    fmt_list = ["txt", "json"] if output_format == "both" else [output_format]
    cfg._data["output"]["formats"] = fmt_list

    output_dir = PROJECT_ROOT / "output"
    pipeline = Pipeline(output_dir=str(output_dir))
    result = pipeline.process_file(file_path)

    if not result.success:
        return f"ERROR: {result.error}"

    # Return extracted text
    response_parts = []
    for out_path in result.output_files:
        p = Path(out_path)
        if p.exists():
            response_parts.append(f"=== {p.name} ===\n{p.read_text(encoding='utf-8')}")

    summary = (
        f"\n\n--- Summary ---\n"
        f"Pages: {result.total_pages} | "
        f"Characters: {result.total_chars:,} | "
        f"Time: {result.duration_ms/1000:.1f}s"
    )
    return "\n\n".join(response_parts) + summary


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 2: Process a whole directory
# ─────────────────────────────────────────────────────────────────────────────
@mcp.tool()
def ocr_process_directory(
    input_dir: str,
    recursive: bool = False,
    file_types: str = "all",
) -> str:
    """
    Extract text from ALL supported files in a directory (batch mode).

    Args:
        input_dir:   Path to the directory containing files to process.
        recursive:   If True, also scan sub-directories.
        file_types:  Filter: "all", "pdf", or "images" (PNG/JPG/TIFF).

    Returns:
        Batch summary with per-file status and extracted character counts.
    """
    from src.pipeline.batch_processor import BatchProcessor
    from src.utils.config import get_config

    cfg = get_config()

    # Apply file type filter
    ext_map = {
        "pdf":    [".pdf"],
        "images": [".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"],
        "all":    [".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"],
    }
    cfg._data["batch"]["supported_extensions"] = ext_map.get(file_types, ext_map["all"])

    output_dir = PROJECT_ROOT / "output"
    processor = BatchProcessor(output_dir=str(output_dir), max_workers=4)
    results = processor.run(input_dir, recursive=recursive)

    if not results:
        return f"No supported files found in: {input_dir}"

    lines = [f"Batch OCR Results — {len(results)} file(s)\n" + "=" * 50]
    total_chars = 0
    for r in results:
        status = "OK" if r.success else "FAIL"
        chars = r.total_chars
        total_chars += chars
        time_s = r.duration_ms / 1000
        lines.append(
            f"[{status}] {Path(r.file_path).name:40s} "
            f"{r.total_pages:>3} page(s)  {chars:>7,} chars  {time_s:.1f}s"
            + (f"\n       ERROR: {r.error}" if not r.success else "")
        )

    lines.append(
        f"\n{'='*50}\n"
        f"Total: {len(results)} files | "
        f"{sum(1 for r in results if r.success)} succeeded | "
        f"{total_chars:,} total chars"
    )
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 3: Read a previously extracted result
# ─────────────────────────────────────────────────────────────────────────────
@mcp.tool()
def ocr_read_result(filename: str, format: str = "txt") -> str:
    """
    Read the OCR result for a previously processed file.

    Args:
        filename: The source filename (e.g., "invoice.pdf" or "invoice").
                  Extension is optional.
        format:   "txt" or "json".

    Returns:
        The previously extracted text or JSON, or an error if not found.
    """
    stem = Path(filename).stem
    out_dir = PROJECT_ROOT / "output" / format
    result_file = out_dir / f"{stem}.{format}"

    if not result_file.exists():
        available = [p.name for p in out_dir.glob(f"*.{format}")] if out_dir.exists() else []
        return (
            f"Result not found: {result_file}\n"
            f"Available results: {', '.join(available) or 'none yet'}\n"
            f"Use ocr_process_file() to extract text first."
        )

    return result_file.read_text(encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 4: List available input files
# ─────────────────────────────────────────────────────────────────────────────
@mcp.tool()
def ocr_list_files(directory: str = "input", recursive: bool = False) -> str:
    """
    List all OCR-supported files in a directory.

    Args:
        directory:  Directory to scan (default: project input/ folder).
        recursive:  Also scan sub-directories.

    Returns:
        List of files with sizes, grouped by type.
    """
    from src.utils.file_utils import list_files

    scan_dir = PROJECT_ROOT / directory if not Path(directory).is_absolute() else Path(directory)
    if not scan_dir.exists():
        return f"Directory not found: {scan_dir}"

    exts = [".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"]
    files = list_files(str(scan_dir), extensions=exts, recursive=recursive)

    if not files:
        return f"No supported files found in {scan_dir}"

    lines = [f"Files in {scan_dir} ({len(files)} total)\n" + "-" * 50]
    by_type: dict = {}
    for f in files:
        ext = f.suffix.lower()
        by_type.setdefault(ext, []).append(f)

    for ext, group in sorted(by_type.items()):
        lines.append(f"\n{ext.upper()} files ({len(group)}):")
        for f in group:
            size_kb = f.stat().st_size / 1024
            rel = f.relative_to(scan_dir)
            lines.append(f"  {rel}  ({size_kb:.1f} KB)")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 5: Extract structured data (invoice, resume, etc.)
# ─────────────────────────────────────────────────────────────────────────────
@mcp.tool()
def ocr_extract_and_analyze(
    file_path: str,
    document_type: str = "auto",
    question: str = "",
) -> str:
    """
    Extract text AND perform AI-guided structured data extraction.

    This tool first runs OCR on the file, then returns the text formatted
    for the AI to analyze. The AI can then extract specific fields.

    Args:
        file_path:     Path to the PDF or image file.
        document_type: Hint for the AI: "invoice", "resume", "receipt",
                       "contract", "form", "table", "auto".
        question:      Optional specific question about the document
                       (e.g., "What is the total amount?").

    Returns:
        Extracted text with metadata for downstream AI analysis.
    """
    from src.pipeline.pipeline import Pipeline

    output_dir = PROJECT_ROOT / "output"
    pipeline = Pipeline(output_dir=str(output_dir))
    result = pipeline.process_file(file_path)

    if not result.success:
        return f"OCR failed: {result.error}"

    txt_file = output_dir / "txt" / f"{Path(file_path).stem}.txt"
    extracted_text = txt_file.read_text(encoding="utf-8") if txt_file.exists() else ""

    # Build a context prompt the AI can use to answer the question
    doc_hint = {
        "invoice":  "This is an INVOICE. Extract: vendor, date, items, subtotal, tax, total, payment terms.",
        "resume":   "This is a RESUME/CV. Extract: name, contact info, skills, experience, education.",
        "receipt":  "This is a RECEIPT. Extract: store name, date, items, total, payment method.",
        "contract": "This is a CONTRACT. Extract: parties, dates, key terms, obligations.",
        "form":     "This is a FORM. Extract all field names and their values.",
        "table":    "This document contains TABLES. Extract all table data as structured lists.",
        "auto":     "Analyze the document and extract all key information.",
    }.get(document_type, "Analyze the document and extract all key information.")

    output = [
        f"=== OCR EXTRACTED TEXT ===",
        f"File: {Path(file_path).name}",
        f"Pages: {result.total_pages} | Characters: {result.total_chars:,}",
        f"Processing time: {result.duration_ms/1000:.1f}s",
        f"",
        f"--- DOCUMENT CONTENT ---",
        extracted_text,
        f"",
        f"--- ANALYSIS INSTRUCTIONS ---",
        doc_hint,
    ]

    if question:
        output.append(f"\nSPECIFIC QUESTION: {question}")

    return "\n".join(output)


# ─────────────────────────────────────────────────────────────────────────────
# TOOL 6: Get pipeline status / config
# ─────────────────────────────────────────────────────────────────────────────
@mcp.tool()
def ocr_status() -> str:
    """
    Check the OCR server status, configuration, and available models.

    Returns:
        Server info: Python version, PaddleOCR version, current config,
        model cache location, and output directory contents.
    """
    import paddle  # type: ignore

    cfg = get_config()
    output_dir = PROJECT_ROOT / "output"
    model_cache = Path.home() / ".paddlex" / "official_models"

    # Count cached models
    cached_models = list(model_cache.iterdir()) if model_cache.exists() else []

    # Count existing results
    txt_results = list((output_dir / "txt").glob("*.txt")) if (output_dir / "txt").exists() else []
    json_results = list((output_dir / "json").glob("*.json")) if (output_dir / "json").exists() else []

    info = {
        "server": "PaddleOCR MCP Server",
        "python_version": sys.version.split()[0],
        "paddle_version": paddle.__version__,
        "paddleocr_version": __import__("paddleocr").__version__,
        "config": {
            "language": cfg.ocr.get("language"),
            "ocr_version": cfg.ocr.get("ocr_version"),
            "confidence_threshold": cfg.ocr.get("confidence_threshold"),
            "pdf_dpi": cfg.pdf.get("dpi"),
            "output_formats": cfg.output.get("formats"),
        },
        "model_cache": {
            "path": str(model_cache),
            "downloaded_models": [m.name for m in cached_models],
        },
        "results": {
            "txt_files": len(txt_results),
            "json_files": len(json_results),
            "output_dir": str(output_dir),
        },
    }
    return json.dumps(info, indent=2)


# ─────────────────────────────────────────────────────────────────────────────
# MCP Resource: expose result files as readable resources
# ─────────────────────────────────────────────────────────────────────────────
@mcp.resource("ocr://results/{filename}")
def get_ocr_result(filename: str) -> str:
    """Access a previously extracted OCR result as an MCP resource."""
    stem = Path(filename).stem
    txt_file = PROJECT_ROOT / "output" / "txt" / f"{stem}.txt"
    if txt_file.exists():
        return txt_file.read_text(encoding="utf-8")
    return f"Result not found for: {filename}"


# ─────────────────────────────────────────────────────────────────────────────
# MCP Prompt: pre-built AI prompts
# ─────────────────────────────────────────────────────────────────────────────
@mcp.prompt()
def analyze_invoice(file_path: str) -> str:
    """Pre-built prompt: extract and structure invoice data from a PDF/image."""
    return (
        f"Please extract text from '{file_path}' using the ocr_extract_and_analyze tool "
        f"with document_type='invoice', then structure the results as JSON with these fields: "
        f"vendor_name, invoice_number, invoice_date, due_date, line_items (array), "
        f"subtotal, tax, total_amount, currency, payment_terms."
    )


@mcp.prompt()
def analyze_resume(file_path: str) -> str:
    """Pre-built prompt: extract and structure resume/CV data."""
    return (
        f"Please extract text from '{file_path}' using the ocr_extract_and_analyze tool "
        f"with document_type='resume', then structure the results as JSON with these fields: "
        f"full_name, email, phone, location, summary, skills (array), "
        f"work_experience (array of: company, title, dates, responsibilities), "
        f"education (array of: degree, institution, year)."
    )


@mcp.prompt()
def summarize_document(file_path: str) -> str:
    """Pre-built prompt: extract and summarize any document."""
    return (
        f"Please extract text from '{file_path}' using ocr_extract_and_analyze, "
        f"then provide: 1) A 3-sentence summary, 2) Key entities (names, dates, amounts), "
        f"3) Document type and purpose, 4) Any action items or important dates."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio
    print("Starting PaddleOCR MCP Server (stdio transport)...", flush=True)
    print(f"Project root: {PROJECT_ROOT}", flush=True)
    print("Tools: ocr_process_file, ocr_process_directory,", flush=True)
    print("       ocr_read_result, ocr_list_files,", flush=True)
    print("       ocr_extract_and_analyze, ocr_status", flush=True)
    asyncio.run(mcp.run_stdio_async())

