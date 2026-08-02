"""
Tests for PaddleOCR Local File Processor
"""
import sys
import os
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.utils.config import Config, get_config
from src.utils.file_utils import list_files, make_output_path, TempDirectory
from src.core.ocr_engine import OcrLine, OcrResult
from src.core.postprocessor import Postprocessor


# ── Config tests ──────────────────────────────────────────────────────────────

class TestConfig:
    def test_defaults_loaded(self):
        cfg = Config()
        assert cfg.ocr.get("language") == "en"
        assert cfg.pdf.get("dpi") == 300

    def test_deep_merge(self):
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 99, "z": 10}}
        result = Config._deep_merge(base, override)
        assert result["a"]["x"] == 1    # preserved
        assert result["a"]["y"] == 99   # overridden
        assert result["a"]["z"] == 10   # added
        assert result["b"] == 3         # preserved


# ── File Utils tests ──────────────────────────────────────────────────────────

class TestFileUtils:
    def test_list_files_extension_filter(self, tmp_path):
        (tmp_path / "a.pdf").write_text("x")
        (tmp_path / "b.png").write_text("x")
        (tmp_path / "c.txt").write_text("x")
        pdfs = list_files(str(tmp_path), extensions=[".pdf"])
        assert len(pdfs) == 1
        assert pdfs[0].suffix == ".pdf"

    def test_list_files_no_filter(self, tmp_path):
        for name in ["a.pdf", "b.png", "c.txt"]:
            (tmp_path / name).write_text("x")
        files = list_files(str(tmp_path))
        assert len(files) == 3

    def test_temp_directory_cleanup(self):
        with TempDirectory() as tmp:
            assert tmp.path.exists()
            test_file = tmp.path / "test.txt"
            test_file.write_text("hello")
        # After context exit, dir should be gone
        assert not tmp.path.exists()

    def test_make_output_path(self, tmp_path):
        out = make_output_path("input/docs/invoice.pdf", tmp_path, "", ".txt")
        assert out.name == "invoice.txt"
        assert out.parent.exists()


# ── OcrResult tests ───────────────────────────────────────────────────────────

class TestOcrResult:
    def test_full_text(self):
        result = OcrResult(source_file="test.png")
        result.lines = [
            OcrLine(text="Hello World", confidence=0.95),
            OcrLine(text="Second line", confidence=0.88),
        ]
        assert result.full_text == "Hello World\nSecond line"

    def test_avg_confidence(self):
        result = OcrResult(source_file="test.png")
        result.lines = [
            OcrLine(text="A", confidence=0.9),
            OcrLine(text="B", confidence=0.8),
        ]
        assert abs(result.avg_confidence - 0.85) < 0.001

    def test_total_chars(self):
        result = OcrResult(source_file="test.png")
        result.lines = [OcrLine(text="abc", confidence=0.9), OcrLine(text="de", confidence=0.9)]
        assert result.total_chars == 5

    def test_success_false_when_error(self):
        result = OcrResult(source_file="x.png", error="Something went wrong")
        assert not result.success

    def test_success_false_when_no_lines(self):
        result = OcrResult(source_file="x.png")
        assert not result.success


# ── Postprocessor tests ───────────────────────────────────────────────────────

class TestPostprocessor:
    def _make_result(self, texts):
        result = OcrResult(source_file="test.png")
        result.lines = [OcrLine(text=t, confidence=0.9) for t in texts]
        return result

    def test_removes_short_lines(self):
        result = self._make_result(["Hello", "x", "World"])
        pp = Postprocessor()
        pp.process(result)
        texts = [l.text for l in result.lines]
        assert "x" not in texts
        assert "Hello" in texts

    def test_strips_whitespace(self):
        result = self._make_result(["  Hello   World  "])
        pp = Postprocessor()
        pp.process(result)
        assert result.lines[0].text == "Hello World"

    def test_empty_input(self):
        result = self._make_result([])
        pp = Postprocessor()
        pp.process(result)
        assert result.lines == []


# ── Output writer tests ───────────────────────────────────────────────────────

class TestTextWriter:
    def test_single_page(self, tmp_path):
        from src.output.text_writer import TextWriter
        result = OcrResult(source_file="doc.pdf", page_number=1)
        result.lines = [OcrLine(text="Hello from OCR", confidence=0.95)]
        writer = TextWriter()
        out = writer.write([result], "doc.pdf", tmp_path)
        content = out.read_text(encoding="utf-8")
        assert "Hello from OCR" in content

    def test_multi_page_has_separators(self, tmp_path):
        from src.output.text_writer import TextWriter
        results = [
            OcrResult(source_file="doc.pdf", page_number=1),
            OcrResult(source_file="doc.pdf", page_number=2),
        ]
        results[0].lines = [OcrLine(text="Page one text", confidence=0.9)]
        results[1].lines = [OcrLine(text="Page two text", confidence=0.9)]
        writer = TextWriter()
        out = writer.write(results, "doc.pdf", tmp_path)
        content = out.read_text(encoding="utf-8")
        assert "PAGE 1" in content
        assert "PAGE 2" in content


class TestJsonWriter:
    def test_json_structure(self, tmp_path):
        from src.output.json_writer import JsonWriter
        result = OcrResult(source_file="scan.png", page_number=1)
        result.lines = [OcrLine(text="Test line", confidence=0.9)]
        writer = JsonWriter()
        out = writer.write([result], "scan.png", tmp_path)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["total_pages"] == 1
        assert data["pages"][0]["lines"][0]["text"] == "Test line"


# ── Pipeline integration test (mocked OCR) ────────────────────────────────────

class TestPipelineMocked:
    def test_process_file_success(self, tmp_path):
        """Test pipeline with mocked OCR engine (no actual GPU/models needed)."""
        from src.pipeline.pipeline import Pipeline
        from src.core.ocr_engine import OcrResult, OcrLine, OCREngine

        # Create a dummy PNG file
        dummy_img = tmp_path / "test.png"
        try:
            from PIL import Image
            img = Image.new("RGB", (200, 100), color=(255, 255, 255))
            img.save(str(dummy_img))
        except ImportError:
            dummy_img.write_bytes(b"")

        # Mock the OCR engine to avoid loading real models
        mock_result = OcrResult(source_file=str(dummy_img), page_number=1)
        mock_result.lines = [OcrLine(text="Mocked OCR Text", confidence=0.99)]

        with patch.object(OCREngine, "process_image", return_value=mock_result):
            pipeline = Pipeline(output_dir=str(tmp_path / "out"))
            result = pipeline.process_file(dummy_img)

        assert result.success
        assert result.total_chars > 0

