# P108 Safe Project Cleanup & Consolidation Script
# STRICT GUARD: NEVER deletes .env or p39_golden_baseline_backup_20261123.zip
param([switch]$DryRun)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path

$Targets = @(
    "crypto_trading\data_cache\BTC_USDT_1m_180d.csv",
    "crypto_trading\data_cache\ETH_USDT_1m_180d.csv",
    "crypto_trading\data_cache\SOL_USDT_1m_180d.csv",
    "README_P107_PATCH_FOR_AI.md"
)

foreach ($rel in $Targets) {
    $full = Join-Path $RepoRoot $rel
    if (Test-Path $full) {
        if ($DryRun) { Write-Host "[DRY-RUN] Would remove: $rel" }
        else { Remove-Item $full -Force; Write-Host "[REMOVED] $rel" }
    }
}

# Clean polluted taiwan_stock/reports/*.md
$TwReports = Join-Path $RepoRoot "taiwan_stock\reports"
if (Test-Path $TwReports) {
    Get-ChildItem $TwReports -Filter "morning_report_*.md" | ForEach-Object {
        if ($DryRun) { Write-Host "[DRY-RUN] Would remove report: $($_.Name)" }
        else { Remove-Item $_.FullName -Force; Write-Host "[REMOVED] taiwan_stock\reports\$($_.Name)" }
    }
}

# Clean superseded archive_zips (STRICTLY preserving p39_golden_baseline_backup_20261123.zip)
$ArchDir = Join-Path $RepoRoot "scripts\archive_zips"
if (Test-Path $ArchDir) {
    Get-ChildItem $ArchDir -File | Where-Object { $_.Name -ne "p39_golden_baseline_backup_20261123.zip" } | ForEach-Object {
        if ($DryRun) { Write-Host "[DRY-RUN] Would remove old zip: $($_.Name)" }
        else { Remove-Item $_.FullName -Force; Write-Host "[REMOVED] scripts\archive_zips\$($_.Name)" }
    }
}
Write-Host "[P108_CLEANUP_COMPLETE]"
