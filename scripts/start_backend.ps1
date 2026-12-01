# Start FastAPI Backend Server on port 8000
$ErrorActionPreference = "Stop"
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  MicroScan AI - Starting Backend API    " -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

Set-Location -Path "$PSScriptRoot\.."
Write-Host "Current Directory: $(Get-Location)" -ForegroundColor Green
Write-Host "Starting Uvicorn at http://127.0.0.1:8000..." -ForegroundColor Yellow
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
