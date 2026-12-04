param(
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$dir = Split-Path -Parent $PSScriptRoot
if (Test-Path "$dir\data_persistence\watchdog.paused") { exit 0 }
$isDryRun = $DryRun.IsPresent -or ($env:QUANT_WATCHDOG_DRY_RUN -eq "1")

$auditLog = if ($env:QUANT_WATCHDOG_AUDIT_LOG) { $env:QUANT_WATCHDOG_AUDIT_LOG } else { "$dir\data_persistence\watchdog_audit.log" }
$authStatePath = if ($env:QUANT_AUTH_STATE_PATH) { $env:QUANT_AUTH_STATE_PATH } else { "C:\quant_envs\state\brain_auth_state.json" }
$wdStatePath = if ($env:QUANT_WATCHDOG_STATE_PATH) { $env:QUANT_WATCHDOG_STATE_PATH } else { "C:\quant_envs\state\watchdog_restart_state.json" }

function Write-Audit([string]$msg) {
    try {
        $auditDir = Split-Path -Parent $auditLog
        if ($auditDir -and -not (Test-Path $auditDir)) { New-Item -ItemType Directory -Path $auditDir -Force | Out-Null }
        $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        Add-Content -Path $auditLog -Value "[$ts] $msg" -Encoding UTF8 -ErrorAction SilentlyContinue
        if ((Test-Path $auditLog) -and ((Get-Item $auditLog).Length -gt 65536)) {
            $tail = Get-Content -Path $auditLog -Tail 150 -ErrorAction SilentlyContinue
            Set-Content -Path $auditLog -Value $tail -Encoding UTF8 -ErrorAction SilentlyContinue
        }
    } catch {}
}

function Write-JsonAtomic([string]$path, $obj) {
    $parent = Split-Path -Parent $path
    if ($parent -and -not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    $tmp = "$path.$PID.tmp"
    $json = $obj | ConvertTo-Json -Depth 6
    [System.IO.File]::WriteAllText($tmp, $json, [System.Text.UTF8Encoding]::new($false))
    Move-Item -Path $tmp -Destination $path -Force
}

function Send-WebhookAlert([string]$title, [string]$content) {
    $url = $env:ALERT_WEBHOOK_URL
    if ([string]::IsNullOrWhiteSpace($url) -or $isDryRun) { return }
    try {
        $text = "**$title**`n$content"
        if ($text.Length -gt 1900) { $text = $text.Substring(0, 1900) }
        $body = @{ content = $text; text = $text } | ConvertTo-Json -Compress
        Invoke-RestMethod -Uri $url.Trim() -Method Post -ContentType "application/json" -Body $body -TimeoutSec 8 | Out-Null
    } catch {}
}

function Parse-UtcTimestamp([string]$raw) {
    if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
    try {
        return [DateTimeOffset]::Parse($raw, [System.Globalization.CultureInfo]::InvariantCulture, [System.Globalization.DateTimeStyles]::AssumeUniversal)
    } catch {
        return $null
    }
}

function Resolve-QuantPython {
    $candidates = @(
        "C:\quant_envs\antigravity\Scripts\python.exe",
        "C:\quant_envs\venv\Scripts\python.exe",
        (Join-Path (Split-Path -Parent $dir) ".quant_envs\antigravity\Scripts\python.exe"),
        (Join-Path $env:USERPROFILE "miniconda3\python.exe")
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    Write-Warning "No quant Python interpreter found; falling back to PATH python (dependencies may be missing)"
    return "python"
}

$pyExe = Resolve-QuantPython

# 1. Keep Quant_BrainMiner running as a single instance (with P80 429/Biometrics awareness & Crash-Loop Backoff)
try {
    if ($env:QUANT_FORCE_ZERO_MINERS -eq "1") {
        $minerProcs = @()
    } else {
        $minerProcs = @(Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_brain_miner\.py(?:\s|["'']|$)' } | Sort-Object CreationDate -Descending)
    }
    if ($minerProcs.Count -eq 0) {
        $nowUtc = [DateTimeOffset]::UtcNow
        $skipAuth = $false
        if (Test-Path $authStatePath) {
            try {
                $authObj = Get-Content -Path $authStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
                $bioReq = [bool]($authObj.biometrics_required)
                $blockedDt = Parse-UtcTimestamp ([string]$authObj.auth_429_blocked_until_utc)
                if ($bioReq -or ($null -ne $blockedDt -and $blockedDt -gt $nowUtc)) {
                    $skipAuth = $true
                    Write-Audit "SKIPPED Quant_BrainMiner (AUTH_COOLDOWN_ACTIVE)"
                }
            } catch {}
        }

        if (-not $skipAuth) {
            $wdState = @{ restart_timestamps_utc = @(); backoff_until_utc = $null; crash_loop_count = 0 }
            if (Test-Path $wdStatePath) {
                try {
                    $loaded = Get-Content -Path $wdStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
                    if ($null -ne $loaded.restart_timestamps_utc) { $wdState.restart_timestamps_utc = @($loaded.restart_timestamps_utc) }
                    $wdState.backoff_until_utc = $loaded.backoff_until_utc
                    $wdState.crash_loop_count = [int]($loaded.crash_loop_count)
                } catch {}
            }

            $backoffDt = Parse-UtcTimestamp ([string]$wdState.backoff_until_utc)
            if ($null -ne $backoffDt -and $backoffDt -gt $nowUtc) {
                $nextIso = $backoffDt.ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
                Write-Audit "BACKOFF Quant_BrainMiner (crash_loop_count=$($wdState.crash_loop_count), next_retry_utc=$nextIso)"
            } else {
                $cutoff = $nowUtc.AddMinutes(-20)
                $recent = @()
                foreach ($tsItem in $wdState.restart_timestamps_utc) {
                    $dtItem = Parse-UtcTimestamp ([string]$tsItem)
                    if ($null -ne $dtItem -and $dtItem -ge $cutoff) {
                        $recent += $dtItem.ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
                    }
                }
                if ($recent.Count -ge 3) {
                    $clCount = [int]$wdState.crash_loop_count + 1
                    $backoffMinsList = @(30, 60, 120)
                    $idx = [Math]::Min($clCount - 1, $backoffMinsList.Count - 1)
                    $mins = $backoffMinsList[$idx]
                    $nextDt = $nowUtc.AddMinutes($mins)
                    $nextIso = $nextDt.ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
                    $wdState.restart_timestamps_utc = $recent
                    $wdState.crash_loop_count = $clCount
                    $wdState.backoff_until_utc = $nextIso
                    Write-JsonAtomic $wdStatePath $wdState
                    Write-Audit "BACKOFF Quant_BrainMiner (crash_loop_count=$clCount, next_retry_utc=$nextIso)"
                    Send-WebhookAlert "[CRITICAL] WATCHDOG_BACKOFF" "Quant_BrainMiner crash-loop backoff (count=$clCount, next_retry_utc=$nextIso)"
                } else {
                    $recent += $nowUtc.ToString("yyyy-MM-ddTHH:mm:ssZ")
                    $wdState.restart_timestamps_utc = $recent
                    $wdState.backoff_until_utc = $null
                    Write-JsonAtomic $wdStatePath $wdState
                    if (-not $isDryRun) {
                        Start-ScheduledTask -TaskName "Quant_BrainMiner" -ErrorAction SilentlyContinue
                    }
                    Write-Audit "STARTED Quant_BrainMiner (0 instances found)"
                }
            }
        }
    } else {
        if ($minerProcs.Count -gt 1) {
            $minerProcs | Select-Object -Skip 1 | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Write-Audit "DEDUP Quant_BrainMiner (kept newest PID=$($minerProcs[0].ProcessId))"
        }
        $activeProc = $minerProcs[0]
        if ($null -ne $activeProc.CreationDate -and ((Get-Date) - $activeProc.CreationDate).TotalMinutes -gt 20) {
            if (Test-Path $wdStatePath) {
                try {
                    $loaded = Get-Content -Path $wdStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
                    $curCl = [int]($loaded.crash_loop_count)
                    $curRt = if ($null -ne $loaded.restart_timestamps_utc) { @($loaded.restart_timestamps_utc) } else { @() }
                    if ($curCl -gt 0 -or $null -ne $loaded.backoff_until_utc -or $curRt.Count -gt 0) {
                        $wdState = @{ restart_timestamps_utc = @(); backoff_until_utc = $null; crash_loop_count = 0 }
                        Write-JsonAtomic $wdStatePath $wdState
                        Write-Audit "RESET Quant_BrainMiner crash_loop_count=0 (uptime>20m, PID=$($activeProc.ProcessId))"
                    }
                } catch {}
            }
        }
    }
} catch {
    Write-Audit "ERR BrainMiner watchdog: $($_.Exception.Message)"
}

if ($isDryRun) { exit 0 }

# 2. Keep headless_crypto_bot.py running as a single instance on 2-year verified 4h CTA Trend profile (P78)
try {
    $cryptoProcs = @(Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_crypto_bot\.py(?:\s|["'']|$)' } | Sort-Object CreationDate -Descending)
    if ($cryptoProcs.Count -eq 0) {
        $env:CRYPTO_STRATEGY_PROFILE = "cta_trend_4h"
        $env:CRYPTO_BOT_SYMBOLS = "ETH/USDT,SOL/USDT"
        $env:CRYPTO_SYMBOL_TIMEFRAMES = "ETH/USDT:4h,SOL/USDT:4h"
        $env:PYTHONIOENCODING = "utf-8"
        $env:PYTHONUTF8 = "1"
        $botOut = "$dir\data_persistence\headless_crypto_bot.log"
        $botErr = "$dir\data_persistence\headless_crypto_bot_err.log"
        $p = Start-Process -FilePath $pyExe -ArgumentList "-B -u `"$dir\scripts\headless_crypto_bot.py`"" -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardOutput $botOut -RedirectStandardError $botErr -PassThru
        Write-Audit "STARTED headless_crypto_bot.py PID=$($p.Id) profile=cta_trend_4h tf=ETH/SOL:4h"
    } elseif ($cryptoProcs.Count -gt 1) {
        $cryptoProcs | Select-Object -Skip 1 | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Write-Audit "DEDUP headless_crypto_bot.py (kept newest PID=$($cryptoProcs[0].ProcessId))"
    }
} catch {
    Write-Audit "ERR CryptoBot watchdog: $($_.Exception.Message)"
}

# 3. Single Throttled Cloud Crypto PnL Dashboard Sync (600s fallback threshold avoids racing headless_crypto_bot's 300s exporter)
try {
    $pnlFile = "$dir\data_persistence\crypto_pnl_status.json"
    $needsSync = $true
    if (Test-Path $pnlFile) {
        $ageSec = ((Get-Date) - (Get-Item $pnlFile).LastWriteTime).TotalSeconds
        if ($ageSec -lt 600) {
            $needsSync = $false
        }
    }
    if ($needsSync) {
        Start-Process -FilePath $pyExe -ArgumentList "-B -u `"$dir\scripts\export_crypto_pnl_to_drive.py`" --once" -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardError "$dir\data_persistence\pnl_sync_err.log"
        Write-Audit "SYNCED crypto_pnl_status.json"
    }
} catch {
    Write-Audit "ERR PnL sync: $($_.Exception.Message)"
}
