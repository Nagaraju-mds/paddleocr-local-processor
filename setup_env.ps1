# ============================================================
# PaddleOCR Project - Windows Setup Script
# Run: .\setup_env.ps1
# ============================================================

Write-Host ""
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host "  PaddleOCR Project - Environment Setup" -ForegroundColor Cyan
Write-Host "=============================================" -ForegroundColor Cyan
Write-Host ""

# ── 1. Find Python 3.8-3.12 ───────────────────────────────────────────────────
$pythonExe = $null
$candidates = @(
    "C:\Program Files\Python312\python.exe",
    "C:\Program Files\Python311\python.exe",
    "C:\Program Files\Python310\python.exe",
    "C:\Python312\python.exe",
    "C:\Python311\python.exe",
    "C:\Python310\python.exe"
)
foreach ($p in $candidates) {
    if (Test-Path $p) { $pythonExe = $p; break }
}
if (-not $pythonExe) {
    # Try py launcher
    foreach ($ver in @("3.12","3.11","3.10")) {
        $test = & py "-$ver" --version 2>$null
        if ($LASTEXITCODE -eq 0) {
            $pythonExe = "py -$ver"
            break
        }
    }
}
if (-not $pythonExe) {
    Write-Host "ERROR: Python 3.8-3.12 not found." -ForegroundColor Red
    Write-Host "PaddlePaddle does NOT support Python 3.13 or 3.14 yet." -ForegroundColor Yellow
    Write-Host "Download Python 3.12 from: https://www.python.org/downloads/release/python-3127/" -ForegroundColor Yellow
    exit 1
}

Write-Host "Using Python: $pythonExe" -ForegroundColor Green

# ── 2. Create virtual environment ─────────────────────────────────────────────
$venvPath = ".\.venv"
if (Test-Path $venvPath) {
    Write-Host "Removing existing .venv..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $venvPath
}
Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Cyan
if ($pythonExe -like "py *") {
    $ver = $pythonExe.Split(" ")[1]
    & py $ver -m venv .venv
} else {
    & $pythonExe -m venv .venv
}
if ($LASTEXITCODE -ne 0) { Write-Host "Failed to create venv" -ForegroundColor Red; exit 1 }

# ── 3. Activate ───────────────────────────────────────────────────────────────
& ".\.venv\Scripts\Activate.ps1"
Write-Host "Virtual environment activated (Python $(python --version))" -ForegroundColor Green

# ── 4. Upgrade pip ────────────────────────────────────────────────────────────
python -m pip install --upgrade pip --quiet

# ── 5. Install PaddlePaddle from official index ───────────────────────────────
Write-Host ""
Write-Host "Installing PaddlePaddle 3.3.1 (CPU) from official index (~105MB)..." -ForegroundColor Cyan
pip install paddlepaddle==3.3.1 `
    -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ `
    --trusted-host www.paddlepaddle.org.cn
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: PaddlePaddle install failed." -ForegroundColor Red
    Write-Host "Check your internet connection and try again." -ForegroundColor Yellow
    exit 1
}

# ── 6. Install remaining dependencies ─────────────────────────────────────────
Write-Host ""
Write-Host "Installing remaining dependencies..." -ForegroundColor Cyan
pip install paddleocr pymupdf opencv-python Pillow pyyaml click rich pytest pytest-cov
if ($LASTEXITCODE -ne 0) { Write-Host "WARNING: Some packages failed to install" -ForegroundColor Yellow }

# ── 7. Verify ─────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "Running dependency check..." -ForegroundColor Cyan
python main.py check

Write-Host ""
Write-Host "=============================================" -ForegroundColor Green
Write-Host "  Setup complete!" -ForegroundColor Green
Write-Host "=============================================" -ForegroundColor Green
Write-Host ""
Write-Host "Quick start:" -ForegroundColor Cyan
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "  python main.py process input/pdfs/your_file.pdf" -ForegroundColor White
Write-Host "  python main.py batch input/ --workers 4" -ForegroundColor White
Write-Host ""

