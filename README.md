# PaddleOCR Local File Processor

A **production-grade, pure Python** OCR pipeline using **PaddleOCR** to process
PDF files and images entirely on your local machine — no cloud required.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         CLI / Python API                            │
│                           main.py                                   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │      Pipeline        │  ◄── single entry point
                    │  pipeline/pipeline.py│      for all file types
                    └──────────┬──────────┘
                               │  dispatches to
           ┌───────────────────┼───────────────────┐
           ▼                                       ▼
  ┌─────────────────┐                   ┌──────────────────┐
  │   PDFHandler    │                   │  ImageHandler    │
  │  (PDF → images) │                   │  (PNG/JPG/TIFF)  │
  └────────┬────────┘                   └────────┬─────────┘
           │  uses                               │  uses
           └──────────────┬────────────────────--┘
                          ▼
           ┌──────────────────────────┐
           │      Preprocessor        │   ← grayscale, denoise, deskew
           │   core/preprocessor.py   │
           └──────────────┬───────────┘
                          ▼
           ┌──────────────────────────┐
           │       OCR Engine         │   ← PaddleOCR (singleton, lazy-load)
           │   core/ocr_engine.py     │
           └──────────────┬───────────┘
                          ▼
           ┌──────────────────────────┐
           │      Postprocessor       │   ← whitespace cleanup, line filter
           │  core/postprocessor.py   │
           └──────────────┬───────────┘
                          ▼
           ┌──────────────────────────┐
           │  Writers (TXT/JSON/CSV)  │   ← output/text_writer.py etc.
           └──────────────────────────┘
```

### Key Design Patterns

| Pattern         | Where Used                       | Why                                    |
|-----------------|----------------------------------|----------------------------------------|
| **Singleton**   | `OCREngine`                      | Load the 200MB model once, reuse it    |
| **Strategy**    | `PDFHandler` / `ImageHandler`    | Swap file-type logic without touching pipeline |
| **Pipeline**    | `Pipeline` → pre/ocr/post/write  | Clear, testable processing chain       |
| **Factory**     | `Pipeline._find_handler()`       | Auto-select the right handler per file |
| **Config-first**| `config.yaml` + `Config` class   | All tuning via YAML, no code changes   |

---

## Project Structure

```
PaddleOCRProject/
├── main.py                          # CLI entry point (Click)
├── config.yaml                      # All settings (language, DPI, formats…)
├── requirements.txt                 # Python dependencies
│
├── src/
│   ├── core/
│   │   ├── ocr_engine.py            # PaddleOCR singleton wrapper + result types
│   │   ├── preprocessor.py          # Image preprocessing (OpenCV)
│   │   └── postprocessor.py         # Text cleanup
│   │
│   ├── handlers/
│   │   ├── base_handler.py          # Abstract interface
│   │   ├── pdf_handler.py           # PDF → page images → OCR
│   │   └── image_handler.py         # Direct image OCR
│   │
│   ├── pipeline/
│   │   ├── pipeline.py              # Single-file processing pipeline
│   │   └── batch_processor.py       # Parallel batch processing
│   │
│   ├── output/
│   │   ├── text_writer.py           # Plain .txt output
│   │   ├── json_writer.py           # Structured .json output
│   │   └── csv_writer.py            # Flat .csv output
│   │
│   └── utils/
│       ├── config.py                # YAML config loader (singleton)
│       ├── logger.py                # Rotating file + rich console logging
│       └── file_utils.py            # Directory scan, temp dirs, path helpers
│
├── tests/
│   └── test_ocr_processor.py        # Unit + integration tests (mocked OCR)
│
├── input/
│   ├── pdfs/                        # Drop your PDF files here
│   └── images/                      # Drop your image files here
│
├── output/
│   ├── text/                        # .txt results
│   ├── json/                        # .json results
│   └── csv/                         # .csv results
│
└── logs/
    └── ocr-processor.log            # Rotating log file
```

---

## Installation

### 1. Create a virtual environment (recommended)

```powershell
cd "C:\Users\Nagaraju M\IdeaProjects\test\PaddleOCRProject"
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install dependencies

```powershell
# CPU version (works on all machines):
pip install -r requirements.txt

# GPU version (requires CUDA 11.x or 12.x):
pip install paddlepaddle-gpu paddleocr pymupdf opencv-python Pillow pyyaml click rich
```

### 3. Verify installation

```powershell
python main.py check
```

Expected output:
```
  ✅  paddleocr
  ✅  paddle
  ✅  fitz
  ✅  cv2
  ✅  PIL
  ✅  yaml
  ✅  click
  ✅  rich

🎉  All dependencies are installed!
```

---

## Usage

### Process a single PDF

```powershell
python main.py process input/pdfs/invoice.pdf
```

### Process a single image

```powershell
python main.py process input/images/scan.png
```

### Custom output directory and formats

```powershell
python main.py process input/pdfs/contract.pdf --output results/ --format txt --format json
```

### Batch process a whole directory

```powershell
python main.py batch input/ --output output/ --workers 4
```

### Batch recursively (all sub-folders)

```powershell
python main.py batch input/ --recursive
```

### Use as a Python library

```python
from src.utils.config import get_config
from src.utils.logger import setup_logging
from src.pipeline.pipeline import Pipeline
from src.pipeline.batch_processor import BatchProcessor

# Initialize
get_config()
setup_logging()

# Single file
pipeline = Pipeline(output_dir="output")
result = pipeline.process_file("input/pdfs/invoice.pdf")
print(f"Extracted {result.total_chars} characters in {result.duration_ms:.0f}ms")

# Batch
batch = BatchProcessor(output_dir="output", max_workers=4)
results = batch.run("input/")
BatchProcessor.print_summary(results)
```

---

## Configuration Reference (`config.yaml`)

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `ocr` | `language` | `en` | OCR language (`en`, `ch`, `fr`, `de`, `ja`, `ko`…) |
| `ocr` | `use_angle_cls` | `true` | Detect rotated text |
| `ocr` | `use_gpu` | `false` | Use CUDA GPU |
| `ocr` | `confidence_threshold` | `0.5` | Min confidence to keep a line |
| `pdf` | `dpi` | `300` | Render DPI (150=fast, 300=balanced, 600=quality) |
| `pdf` | `page_range` | `null` | `null`=all pages, or `[0, 5]` for first 5 pages |
| `preprocessing` | `enabled` | `true` | Enable image preprocessing |
| `preprocessing` | `grayscale` | `true` | Convert to grayscale |
| `preprocessing` | `denoise` | `false` | Apply denoising (good for scanned docs) |
| `preprocessing` | `deskew` | `false` | Auto-correct text skew |
| `preprocessing` | `contrast_enhance` | `false` | CLAHE contrast boost |
| `preprocessing` | `resize_factor` | `1.0` | Scale factor (1.5 = upscale 50% for small text) |
| `postprocessing` | `min_line_length` | `2` | Discard lines shorter than this |
| `output` | `formats` | `[txt, json]` | Output formats: `txt`, `json`, `csv` |
| `output` | `include_confidence` | `true` | Add confidence scores to JSON/CSV |
| `batch` | `max_workers` | `4` | Parallel workers |
| `logging` | `level` | `INFO` | Log level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |

---

## Output Formats

### Plain Text (`.txt`)
```
============================================================
  PAGE 1
============================================================

Invoice Number: INV-2024-001
Date: January 15, 2024
Total Amount: $1,250.00
```

### Structured JSON (`.json`)
```json
{
  "source_file": "input/pdfs/invoice.pdf",
  "total_pages": 2,
  "total_chars": 1842,
  "pages": [
    {
      "page": 1,
      "char_count": 950,
      "avg_confidence": 0.9312,
      "processing_time_ms": 423.1,
      "lines": [
        { "text": "Invoice Number: INV-2024-001", "confidence": 0.9821 },
        { "text": "Date: January 15, 2024",       "confidence": 0.9654 }
      ]
    }
  ]
}
```

### CSV (`.csv`)
```csv
source_file,page,line_num,text,confidence
invoice.pdf,1,1,"Invoice Number: INV-2024-001",0.9821
invoice.pdf,1,2,"Date: January 15, 2024",0.9654
```

---

## Running Tests

```powershell
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## Performance Tips

| Scenario | Recommended Config |
|---|---|
| Speed over quality (drafts) | `dpi: 150`, preprocessing `enabled: false` |
| Balanced (default) | `dpi: 300`, grayscale only |
| Maximum quality (contracts) | `dpi: 600`, `denoise: true`, `resize_factor: 1.5` |
| Scanned/rotated documents | `deskew: true`, `use_angle_cls: true` |
| Multiple languages | `language: ch` (Chinese+English), or run per-file |
| Large batch | `max_workers: 8` (on 8-core CPU) |

### Memory & Speed Benchmarks (CPU, i7, 16GB RAM)

| File Type | DPI | Time/Page |
|---|---|---|
| Clean PDF | 150 | ~1-2s |
| Clean PDF | 300 | ~3-5s |
| Scanned PDF | 300 | ~5-10s |
| PNG Image | — | ~2-4s |

*First run is slower (model download ~200MB, cached afterwards)*

---

## Supported Languages

`en` English · `ch` Chinese · `fr` French · `de` German · `es` Spanish ·
`pt` Portuguese · `it` Italian · `ar` Arabic · `ja` Japanese · `ko` Korean ·
`ru` Russian · `hi` Hindi · `vi` Vietnamese  
[Full list →](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.7/doc/doc_en/multi_languages_en.md)

---

## Extending the Project

### Add a new file type handler

1. Create `src/handlers/word_handler.py` extending `BaseHandler`
2. Register it in `Pipeline.__init__()`:  
   ```python
   self._handlers.append(WordHandler())
   ```

### Add a new output format

1. Create `src/output/excel_writer.py` with a `write()` method
2. Register in `Pipeline.__init__()`:  
   ```python
   self._writers["xlsx"] = ExcelWriter()
   ```

---

## License

- **PaddleOCR**: Apache 2.0
- **This project**: MIT

