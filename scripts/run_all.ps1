# MicroScan AI - Single launcher for Backend and Frontend
$ErrorActionPreference = "Stop"
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "   MicroScan AI: AI-Powered Microplastic Detection       " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$root = "$PSScriptRoot\.."
Set-Location -Path $root

Write-Host "[1/2] Launching Backend Server in background job..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload"

Start-Sleep -Seconds 3

Write-Host "[2/2] Launching Frontend Development Server..." -ForegroundColor Yellow
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\frontend'; npm run dev"

Write-Host "`nBoth services launched successfully!" -ForegroundColor Green
Write-Host "Backend API & Docs: http://127.0.0.1:8000/docs" -ForegroundColor White
Write-Host "Frontend Application: http://localhost:5173" -ForegroundColor White
Write-Host "Integrated Production UI: http://127.0.0.1:8000/ui" -ForegroundColor White
