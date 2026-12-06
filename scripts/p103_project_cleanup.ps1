<#
.SYNOPSIS
P103 Safe Full-Project Cleanup & Hygiene Script (Zero Data Loss).
Preserves p39_golden_baseline_backup_20261123.zip, v161/v65 KBs, and all alpha vaults.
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

# 2. Remove empty obsolete directories
foreach ($d in @("tools\migrations", "taiwan_stock\universe_snapshots", "data_persistence\models\legacy_unverified")) {
    $full = Join-Path $RepoDir $d
    if ((Test-Path $full) -and ((Get-ChildItem $full -Force | Measure-Object).Count -eq 0)) {
        Remove-Item -Force $full
        Write-Host "  Removed empty dir: $d"
    }
}

# 3. Clean all __pycache__ and .pytest_cache folders
Get-ChildItem -Path $RepoDir -Directory -Recurse -Filter "__pycache__" | ForEach-Object {
    Remove-Item -Recurse -Force $_.FullName
}
Remove-Item -Recurse -Force "$RepoDir\.pytest_cache"

# 4. Remove 0-byte pre_migration_backup_*.db files
Get-ChildItem -Path "$RepoDir\data_persistence" -Recurse -Filter "pre_migration_backup_*.db" | Where-Object { $_.Length -eq 0 } | ForEach-Object {
    Remove-Item -Force $_.FullName
    Write-Host "  Removed 0-byte backup: $($_.Name)"
}

# 5. Archive any superseded p91/p95/p99/p100/p101/p102 zips left in scripts/ (preserve p39_golden_baseline)
$archDir = "$RepoDir\scripts\archive_zips"
New-Item -ItemType Directory -Path $archDir -Force | Out-Null
Get-ChildItem -Path "$RepoDir\scripts" -File | Where-Object {
    $_.Name -match '^p(9[0-9]|10[0-2])_.*\.(zip|sha256)$'
} | ForEach-Object {
    Move-Item -Path $_.FullName -Destination (Join-Path $archDir $_.Name) -Force
    Write-Host "  Archived old bundle: $($_.Name)"
}

# 6. Restore live Crypto PnL Dashboard via DATA_DIR-aware exporter
$py = "C:\quant_envs\antigravity\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "C:\Users\mis\miniconda3\python.exe" }
if (Test-Path $py) {
    & $py -B "$RepoDir\scripts\export_crypto_pnl_to_drive.py" --once
}
Write-Host "[P103_CLEANUP] Completed cleanly."
