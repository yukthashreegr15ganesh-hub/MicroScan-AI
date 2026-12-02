<#
.SYNOPSIS
    Downloads and verifies MicroScan AI v1.0.0 production model weights from GitHub Releases.

.DESCRIPTION
    Fetches the three essential production checkpoints:
      1. phase7_yolov8s_champion.pt -> models/particle_detector/phase7_yolov8s_champion.pt
      2. phase2_5_best.pt            -> models/particle_detector/phase2_5_best.pt
      3. best_model.pt               -> ml/saved_models/best_model.pt
    Verifies exact byte sizes and SHA-256 checksums, detects incomplete downloads,
    and avoids overwriting valid existing checkpoints without explicit user confirmation.

.PARAMETER ReleaseTag
    GitHub release tag to download from (default: v1.0.0).

.PARAMETER RepoUrl
    GitHub repository base URL (default: https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI).

.PARAMETER VerifyOnly
    Verify existing local checkpoints without downloading anything.

.PARAMETER Force
    Overwrite existing files without interactive confirmation.
#>
[CmdletBinding()]
param(
    [string]$ReleaseTag = "v1.0.0",
    [string]$RepoUrl = "https://github.com/yukthashreegr15ganesh-hub/MicroScan-AI",
    [switch]$VerifyOnly,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

# Resolve project root relative to this script (scripts/download_models.ps1 -> project root)
$ProjectRoot = Split-Path -Parent $PSScriptRoot

$Models = @(
    @{
        Name          = "YOLOv8s Champion Particle Detector"
        AssetName     = "phase7_yolov8s_champion.pt"
        RelativePath  = "models\particle_detector\phase7_yolov8s_champion.pt"
        ExpectedBytes = 22526691
        ExpectedSha   = "F831C5AB793A540F804D572A7CBC558C980F150987E14D9EA6135E69AE686147"
    },
    @{
        Name          = "YOLOv8n Fallback Particle Detector"
        AssetName     = "phase2_5_best.pt"
        RelativePath  = "models\particle_detector\phase2_5_best.pt"
        ExpectedBytes = 6234083
        ExpectedSha   = "3AEE5C508D2356EC8FB504C9F4DA33E94DCA9A664F3047597B9B88C9CFB58CD1"
    },
    @{
        Name          = "EfficientNet-B0 Whole-Slide Classifier"
        AssetName     = "best_model.pt"
        RelativePath  = "ml\saved_models\best_model.pt"
        ExpectedBytes = 16319590
        ExpectedSha   = "2D114C261F9EC8AA8110E18B9BCADB1663B208BC152A88E9571C8EEA33F0E3F1"
    }
)

function Test-ModelIntegrity {
    param(
        [string]$FilePath,
        [long]$ExpectedBytes,
        [string]$ExpectedSha
    )
    if (-not (Test-Path -LiteralPath $FilePath)) {
        return @{ Valid = $false; Reason = "File not found" }
    }
    $item = Get-Item -LiteralPath $FilePath
    if ($item.Length -ne $ExpectedBytes) {
        return @{
            Valid  = $false
            Reason = "Size mismatch: expected $ExpectedBytes bytes, got $($item.Length) bytes"
        }
    }
    $actualSha = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToUpper()
    if ($actualSha -ne $ExpectedSha.ToUpper()) {
        return @{
            Valid  = $false
            Reason = "SHA-256 mismatch: expected $ExpectedSha, got $actualSha"
        }
    }
    return @{ Valid = $true; Reason = "Exact size and SHA-256 match" }
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " MicroScan AI Production Model Manager ($ReleaseTag)" -ForegroundColor Cyan
Write-Host " Project Root: $ProjectRoot" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# Ensure TLS 1.2+ for GitHub HTTPS downloads on Windows PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$allValid = $true

foreach ($model in $Models) {
    $destPath = Join-Path $ProjectRoot $model.RelativePath
    $destDir  = Split-Path -Parent $destPath

    Write-Host "`n[$($model.Name)]" -ForegroundColor White
    Write-Host "  Target: $($model.RelativePath)"

    $check = Test-ModelIntegrity -FilePath $destPath -ExpectedBytes $model.ExpectedBytes -ExpectedSha $model.ExpectedSha

    if ($VerifyOnly) {
        if ($check.Valid) {
            Write-Host "  [OK] $($check.Reason) ($($model.ExpectedBytes) bytes)" -ForegroundColor Green
        } else {
            Write-Host "  [FAIL] $($check.Reason)" -ForegroundColor Red
            $allValid = $false
        }
        continue
    }

    if (Test-Path -LiteralPath $destPath) {
        if ($check.Valid -and -not $Force) {
            Write-Host "  [SKIP] Valid checkpoint already present (SHA-256 verified)." -ForegroundColor Green
            continue
        }
        if (-not $Force) {
            $statusMsg = if ($check.Valid) { "Valid file already exists" } else { "Existing file failed verification ($($check.Reason))" }
            $reply = Read-Host "  $statusMsg at '$($model.RelativePath)'. Overwrite with download? [y/N]"
            if ($reply -notin @("y", "Y", "yes", "YES")) {
                Write-Host "  [ABORTED] Preserved existing file without overwriting." -ForegroundColor Yellow
                if (-not $check.Valid) { $allValid = $false }
                continue
            }
        }
    }

    if (-not (Test-Path -LiteralPath $destDir)) {
        New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    }

    $downloadUrl = "$RepoUrl/releases/download/$ReleaseTag/$($model.AssetName)"
    $tempPath    = "$destPath.download.tmp"

    if (Test-Path -LiteralPath $tempPath) {
        Remove-Item -LiteralPath $tempPath -Force
    }

    Write-Host "  Downloading: $downloadUrl"
    try {
        Invoke-WebRequest -Uri $downloadUrl -OutFile $tempPath -UseBasicParsing
    } catch {
        if (Test-Path -LiteralPath $tempPath) {
            Remove-Item -LiteralPath $tempPath -Force
        }
        Write-Host "  [ERROR] Download failed: $($_.Exception.Message)" -ForegroundColor Red
        Write-Host "          Verify that GitHub Release '$ReleaseTag' has been published at $RepoUrl/releases" -ForegroundColor Yellow
        $allValid = $false
        continue
    }

    $tmpCheck = Test-ModelIntegrity -FilePath $tempPath -ExpectedBytes $model.ExpectedBytes -ExpectedSha $model.ExpectedSha
    if (-not $tmpCheck.Valid) {
        Remove-Item -LiteralPath $tempPath -Force
        Write-Host "  [ERROR] Incomplete or corrupted download rejected: $($tmpCheck.Reason)" -ForegroundColor Red
        $allValid = $false
        continue
    }

    Move-Item -LiteralPath $tempPath -Destination $destPath -Force
    Write-Host "  [VERIFIED] Downloaded and verified SHA-256 ($($model.ExpectedBytes) bytes)." -ForegroundColor Green
}

Write-Host "`n============================================================" -ForegroundColor Cyan
if ($allValid) {
    Write-Host " ALL 3 PRODUCTION MODEL CHECKPOINTS VERIFIED READY." -ForegroundColor Green
    exit 0
} else {
    Write-Host " ONE OR MORE CHECKPOINTS ARE MISSING OR FAILED VERIFICATION." -ForegroundColor Red
    exit 1
}
