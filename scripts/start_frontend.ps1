# Start React Frontend Dev Server on port 5173
$ErrorActionPreference = "Stop"
Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "  MicroScan AI - Starting Frontend       " -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

Set-Location -Path "$PSScriptRoot\..\frontend"
Write-Host "Current Directory: $(Get-Location)" -ForegroundColor Green
Write-Host "Starting Vite at http://localhost:5173..." -ForegroundColor Yellow
npm run dev
