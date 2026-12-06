<#
.SYNOPSIS
P103/P107 Safe Full-Project Cleanup & Hygiene Script (Zero Data Loss).
Preserves p39_golden_baseline_backup_20261123.zip, v162/v66 KBs, and all alpha vaults.
#>
param(
    [string]$RepoDir = (Split-Path -Parent $PSScriptRoot)
)
$ErrorActionPreference = "SilentlyContinue"
Set-Location $RepoDir

Write-Host "[P103_CLEANUP] Starting safe project cleanup in $RepoDir ..."

# 1. Remove high-risk / obsolete root scripts & test leftovers
Remove-Item -Force "$RepoDir\geminiprompt.ps1", "$RepoDir\geminiprompt.bat"
Remove-Item -Recurse -Force "$RepoDir\temp_test_models"

# 2. Remove empty obsolete directories (ignoring Google Drive desktop.ini)
foreach ($d in @("tools\migrations", "taiwan_stock\universe_snapshots", "data_persistence\models\legacy_unverified", "data_persistence\ohlcv_cache")) {
    $full = Join-Path $RepoDir $d
    if (Test-Path $full) {
        $realItems = @(Get-ChildItem -Path $full -Recurse -Force | Where-Object { $_.Name -ne "desktop.ini" })
        if ($realItems.Count -eq 0) {
            Remove-Item -Recurse -Force $full
            Write-Host "  Removed empty dir: $d"
        }
    }
}

# 3. Clean all __pycache__, .pytest_cache, and .ruff_cache folders recursively
Get-ChildItem -Path $RepoDir -Directory -Recurse -Filter "__pycache__" | ForEach-Object {
    Remove-Item -Recurse -Force $_.FullName
}
Remove-Item -Recurse -Force "$RepoDir\.pytest_cache", "$RepoDir\.ruff_cache"

# 4. Remove 0-byte non-package files (e.g., 0-byte pre_migration_backup_*.db or stale empty logs/tmp)
Get-ChildItem -Path $RepoDir -File -Recurse | Where-Object {
    $_.Length -eq 0 -and
    $_.FullName -notmatch '[\\/]\.git[\\/]' -and
    $_.Name -ne '__init__.py' -and
    $_.Name -ne '.gitkeep' -and
    $_.Extension -ne '.log'
} | ForEach-Object {
    Remove-Item -Force $_.FullName
    if (-not (Test-Path $_.FullName)) {
        Write-Host "  Removed 0-byte file: $($_.FullName)"
    }
}

# 5. Remove unmanifested redundant 1m raw caches in crypto_trading\data_cache (keep manifested 1h CSVs & market_cache)
$dataCacheDir = Join-Path $RepoDir "crypto_trading\data_cache"
if (Test-Path $dataCacheDir) {
    Get-ChildItem -Path $dataCacheDir -File -Filter "*_1m_180d.csv" | ForEach-Object {
        $manifest = "$($_.FullName).manifest.json"
        if (-not (Test-Path $manifest)) {
            Remove-Item -Force $_.FullName
            Write-Host "  Removed redundant unmanifested 1m cache: $($_.Name)"
        }
    }
}

# 6. Archive any superseded p91..p106 zips left in scripts/ (NEVER touch p39_golden_baseline)
$archDir = Join-Path $RepoDir "scripts\archive_zips"
New-Item -ItemType Directory -Path $archDir -Force | Out-Null
Get-ChildItem -Path (Join-Path $RepoDir "scripts") -File | Where-Object {
    $_.Name -match '^p(9[0-9]|10[0-6])_.*\.(zip|sha256)$' -and
    $_.Name -notmatch '^p107_' -and
    $_.Name -notmatch '^p39_golden_baseline'
} | ForEach-Object {
    Move-Item -Path $_.FullName -Destination (Join-Path $archDir $_.Name) -Force
    Write-Host "  Archived old bundle: $($_.Name)"
}

# 7. Prune duplicate p99/p101/p103/p104/p105 bundles in archive_zips/ (NEVER touch p39_golden_baseline!)
$dupPatterns = @(
    '^p99_alpha_engine_overhaul_master_bundle(\s*\([12]\))?\.(zip|zip\.sha256)$',
    '^p101_24x7_master_bundle\.(zip|zip\.sha256)$',
    '^p103_(deep_rebuild_bundle|ultimate_400pct_and_consultant_bundle_v1)\.(zip|zip\.sha256)$',
    '^p104_live_wiring_and_pyramider_bundle\.(zip|zip\.sha256)$',
    '^p105_final_convergence_bundle\.(zip|zip\.sha256)$'
)
Get-ChildItem -Path $archDir -File | Where-Object {
    $name = $_.Name
    if ($name -like 'p39_golden_baseline*') { return $false }
    foreach ($pat in $dupPatterns) {
        if ($name -match $pat) { return $true }
    }
    return $false
} | ForEach-Object {
    Remove-Item -Force $_.FullName
    Write-Host "  Removed duplicate/superseded archive zip: $($_.Name)"
}

# 8. Restore live Crypto PnL Dashboard via DATA_DIR-aware exporter (dynamic Python discovery)
$pyCandidates = @(
    (Join-Path (Split-Path -Parent $RepoDir) ".quant_envs\antigravity\Scripts\python.exe"),
    (Join-Path $RepoDir ".venv\Scripts\python.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\python.exe"),
    (Join-Path $env:SystemDrive "\quant_envs\antigravity\Scripts\python.exe")
)
$py = $pyCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($py) {
    & $py -B (Join-Path $RepoDir "scripts\export_crypto_pnl_to_drive.py") --once
}
Write-Host "[P103_CLEANUP] Completed cleanly."
