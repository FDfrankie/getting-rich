<#
.SYNOPSIS
  P120 Safe Non-Destructive Project Cleanup & Consolidation Script (Antigravity Quant)
.DESCRIPTION
  Safely archives superseded KB snapshots, applied P108-P120 patch scripts, duplicate
  Drive conflict copies, and zombie AI instruction pointers while strictly protecting
  `.env` and `scripts/archive_zips/p39_golden_baseline_backup_20261123.zip`.
.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\p120_safe_project_cleanup.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\p120_safe_project_cleanup.ps1 -WhatIf
#>
[CmdletBinding(SupportsShouldProcess=$true)]
param()

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$ScriptsDir = Join-Path $Root "scripts"
$PatchArchive = Join-Path $ScriptsDir "archive_patches"
$KbDir = Join-Path $Root ([System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String("QlJBSU5f5a6Y5pa555+l6K2Y5bqr6IiH56CU56m257SA6YyE")))
$KbArchive = Join-Path $KbDir "_archive"
$KbSnapArchive = Join-Path $KbArchive "kb_snapshots"
$KbRepArchive = Join-Path $KbArchive "reports"
$DataDir = Join-Path $Root "data_persistence"
$GoldenBackup = Join-Path $ScriptsDir "archive_zips\p39_golden_baseline_backup_20261123.zip"

$moved = 0
$deleted = 0

function Move-Safe([string]$Src, [string]$DstDir) {
    if (-not (Test-Path -LiteralPath $Src)) { return }
    $fullSrc = (Resolve-Path -LiteralPath $Src).Path
    if ($fullSrc -ieq $GoldenBackup -or (Split-Path -Leaf $fullSrc) -ieq ".env") {
        Write-Warning "[PROTECTED] Skipped: $fullSrc"
        return
    }
    if (-not (Test-Path -LiteralPath $DstDir)) {
        if ($PSCmdlet.ShouldProcess($DstDir, "Create directory")) {
            New-Item -ItemType Directory -Path $DstDir -Force | Out-Null
        }
    }
    $leaf = Split-Path -Leaf $fullSrc
    $target = Join-Path $DstDir $leaf
    if (Test-Path -LiteralPath $target) {
        $base = [System.IO.Path]::GetFileNameWithoutExtension($leaf)
        $ext  = [System.IO.Path]::GetExtension($leaf)
        $target = Join-Path $DstDir ("{0}_{1}{2}" -f $base, (Get-Date -Format "yyyyMMddHHmmss"), $ext)
    }
    if ($PSCmdlet.ShouldProcess($fullSrc, "Move to $target")) {
        Move-Item -LiteralPath $fullSrc -Destination $target -Force
        $script:moved++
    }
}

# 1. Verify golden backup is intact before starting
if (Test-Path -LiteralPath $GoldenBackup) {
    Write-Host "[OK] Golden backup verified: $GoldenBackup"
}

# 2. Clean __pycache__ & empty tools/
foreach ($cacheDir in @(
    (Join-Path $ScriptsDir "__pycache__"),
    (Join-Path $Root "worldquant_brain\__pycache__")
)) {
    if (Test-Path -LiteralPath $cacheDir) {
        if ($PSCmdlet.ShouldProcess($cacheDir, "Remove __pycache__")) {
            Remove-Item -LiteralPath $cacheDir -Recurse -Force -ErrorAction SilentlyContinue
            $deleted++
        }
    }
}

$ToolsDir = Join-Path $Root "tools"
if ((Test-Path -LiteralPath $ToolsDir) -and ((Get-ChildItem -LiteralPath $ToolsDir -Force | Measure-Object).Count -eq 0)) {
    if ($PSCmdlet.ShouldProcess($ToolsDir, "Remove empty tools/ directory")) {
        Remove-Item -LiteralPath $ToolsDir -Force
        $deleted++
    }
}

# 3. Archive zombie root AI instruction docs (replaced by PATCH_REGISTRY.json)
foreach ($rootDoc in @(
    "P107_FINAL_PATCH_INSTRUCTIONS_FOR_AI.md",
    "P107_FINAL_PATCH_INSTRUCTIONS_FOR_AI.gdoc",
    "APPLY_P108_NOW_FOR_AI.md",
    "APPLY_P108_NOW_FOR_AI.gdoc"
)) {
    Move-Safe (Join-Path $Root $rootDoc) $PatchArchive
}

# 4. Archive superseded/applied scripts & Drive duplicate conflict copies in scripts/
$ArchivePatterns = @(
    "apply_p108*.py", "apply_p109*.py", "apply_p111*.py", "apply_p112*.py",
    "apply_p113*.py", "apply_p114*.py", "apply_p115*.py", "apply_p116*.py",
    "apply_p117*.py", "apply_p118*.py", "apply_p119*.py", "apply_p120*.py",
    "p108_*", "p109_*", "p110_*", "p111_*",
    "sweep_all_unsubmitted_alphas.py",
    "sweep_all_unsubmitted_alphas_v2.py",
    "build_local_us_panel_cache.py",
    "train_models.py",
    "validate_lgbm_oos_and_costs.py",
    "crawl_brain_live_catalog*.py",
    "* (1).*"
)
foreach ($pat in $ArchivePatterns) {
    Get-ChildItem -Path $ScriptsDir -Filter $pat -File -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.Name -ne "p120_safe_project_cleanup.ps1") {
            Move-Safe $_.FullName $PatchArchive
        }
    }
}

# 5. Consolidate BRAIN KB folder: keep top 2 newest KB versions active, archive older v* snapshots
if (Test-Path -LiteralPath $KbDir) {
    $kbFiles = Get-ChildItem -Path $KbDir -Filter "worldquant_brain_official_kb_v*.json.gz" -File -ErrorAction SilentlyContinue |
        Sort-Object {
            if ($_.Name -match "_v(\d+)_") { [int]$Matches[1] } else { 0 }
        } -Descending

    if ($kbFiles.Count -gt 2) {
        $kbFiles | Select-Object -Skip 2 | ForEach-Object {
            Move-Safe $_.FullName $KbSnapArchive
        }
    }

    # Archive superseded audit reports (keep 20261207_v4 active)
    foreach ($rep in @(
        "antigravity_quant_full_audit_and_fix_report_20261206*",
        "antigravity_quant_master_audit_and_survey_gaps_20261206_v2*",
        "antigravity_quant_master_audit_and_survey_gaps_20261206_v3*"
    )) {
        Get-ChildItem -Path $KbDir -Filter $rep -File -ErrorAction SilentlyContinue | ForEach-Object {
            Move-Safe $_.FullName $KbRepArchive
        }
    }

    # Merge competing legacy archive folders into single _archive/
    $legacyName = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String("5q235Y+y54mI5pysX2FyY2hpdmU="))
    foreach ($legacyArch in @("_archive_superseded", $legacyName)) {
        $legacyPath = Join-Path $KbDir $legacyArch
        if (Test-Path -LiteralPath $legacyPath) {
            Get-ChildItem -LiteralPath $legacyPath -File -ErrorAction SilentlyContinue | ForEach-Object {
                if ($_.Extension -in ".py", ".ps1") {
                    Move-Safe $_.FullName $PatchArchive
                } elseif ($_.Name -like "*.json.gz") {
                    Move-Safe $_.FullName $KbSnapArchive
                } else {
                    Move-Safe $_.FullName $KbRepArchive
                }
            }
            if ((Get-ChildItem -LiteralPath $legacyPath -Force -ErrorAction SilentlyContinue | Measure-Object).Count -eq 0) {
                if ($PSCmdlet.ShouldProcess($legacyPath, "Remove empty legacy archive folder")) {
                    Remove-Item -LiteralPath $legacyPath -Force -ErrorAction SilentlyContinue
                    $deleted++
                }
            }
        }
    }
}

# 6. Clean stale snapshot & 0-byte empty logs in data_persistence/
if (Test-Path -LiteralPath $DataDir) {
    Move-Safe (Join-Path $DataDir "consultant_platform_capabilities_live_20261205.json") $PatchArchive
    Move-Safe (Join-Path $DataDir "PROJECT_CLEANUP_AUDIT.md") $PatchArchive
    Get-ChildItem -Path $DataDir -Filter "*.log" -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -eq 0 } | ForEach-Object {
        if ($PSCmdlet.ShouldProcess($_.FullName, "Remove 0-byte empty log")) {
            Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue
            $deleted++
        }
    }
}

# 7. Final safety summary
$summary = [ordered]@{
    status = "OK"
    archived_moved = $moved
    junk_deleted = $deleted
    golden_backup_intact = (Test-Path -LiteralPath $GoldenBackup)
    dotenv_in_drive_warning = (Test-Path -LiteralPath (Join-Path $Root ".env"))
}
Write-Host ($summary | ConvertTo-Json -Compress)
if ($summary.dotenv_in_drive_warning) {
    Write-Warning "[SECURITY REMINDER] Plaintext .env is still in Google Drive root. Manually move it to C:\quant_envs\secrets\.env, delete the Drive copy (and empty Trash), and rotate exposed keys."
}
