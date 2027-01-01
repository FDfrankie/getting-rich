param(
    [switch]$DryRun
)

$ErrorActionPreference = "Continue"
$dir = Split-Path -Parent $PSScriptRoot
if (Test-Path "$dir\data_persistence\watchdog.paused") { exit 0 }
$isDryRun = $DryRun.IsPresent -or ($env:QUANT_WATCHDOG_DRY_RUN -eq "1")

$wdMutexName = if ($isDryRun) { "Local\AntigravityQuantWatchdogDryRun_$PID" } else { "Global\AntigravityQuantWatchdog" }
$wdMutex = [System.Threading.Mutex]::new($false, $wdMutexName)
$wdMutexAcquired = $false
try {
    try {
        $wdMutexAcquired = $wdMutex.WaitOne(0)
    } catch [System.Threading.AbandonedMutexException] {
        $wdMutexAcquired = $true
    }
    if (-not $wdMutexAcquired) {
        exit 0
    }

$localStateDir = if ($env:QUANT_LOCAL_STATE_DIR) { $env:QUANT_LOCAL_STATE_DIR.Trim() } else { "C:\quant_envs\state" }
# P118_EXPORT_LOCAL_STATE_DIR: Keep lockfiles off Google Drive
$env:QUANT_LOCAL_STATE_DIR = $localStateDir
$localRuntimeDir = if ($env:QUANT_LOCAL_RUNTIME_DIR) { $env:QUANT_LOCAL_RUNTIME_DIR.Trim() } else { "C:\quant_envs\runtime" }
$env:QUANT_LOCAL_RUNTIME_DIR = $localRuntimeDir
$localLogsDir = Join-Path $localRuntimeDir "logs"
if (-not (Test-Path $localLogsDir)) { New-Item -ItemType Directory -Path $localLogsDir -Force | Out-Null }
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)

$auditLog = if ($env:QUANT_WATCHDOG_AUDIT_LOG) { $env:QUANT_WATCHDOG_AUDIT_LOG } else { Join-Path $localLogsDir "watchdog_audit.log" }
$authStatePath = if ($env:QUANT_AUTH_STATE_PATH) { $env:QUANT_AUTH_STATE_PATH } else { Join-Path $localStateDir "brain_auth_state.json" }
$wdStatePath = if ($env:QUANT_WATCHDOG_STATE_PATH) { $env:QUANT_WATCHDOG_STATE_PATH } else { Join-Path $localStateDir "watchdog_restart_state.json" }

function Write-Audit([string]$msg) {
    try {
        $auditDir = Split-Path -Parent $auditLog
        if ($auditDir -and -not (Test-Path $auditDir)) { New-Item -ItemType Directory -Path $auditDir -Force | Out-Null }
        $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
        [System.IO.File]::AppendAllText($auditLog, "[$ts] $msg`n", $utf8NoBom)
        if ((Test-Path $auditLog) -and ((Get-Item $auditLog).Length -gt 65536)) {
            $tail = @(Get-Content -Path $auditLog -Tail 150 -Encoding UTF8 -ErrorAction SilentlyContinue)
            [System.IO.File]::WriteAllLines($auditLog, [string[]]$tail, $utf8NoBom)
        }
    } catch {}
}

function Write-JsonAtomic([string]$path, $obj) {
    $parent = Split-Path -Parent $path
    if ($parent -and -not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    $tmp = "$path.$PID.tmp"
    $json = $obj | ConvertTo-Json -Depth 6
    [System.IO.File]::WriteAllText($tmp, $json, $utf8NoBom)
    Move-Item -Path $tmp -Destination $path -Force
}

function Send-WebhookAlert([string]$title, [string]$content) {
    if ($isDryRun) { return }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($title)
        $alertKey = ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace("-", "").Substring(0, 16)
    } finally {
        $sha.Dispose()
    }
    $dedupFile = Join-Path $localStateDir "watchdog_alert_dedup.json"
    $nowUtc = [DateTimeOffset]::UtcNow
    try {
        if (Test-Path $dedupFile) {
            $dd = Get-Content -Path $dedupFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($dd.key -eq "$alertKey") {
                $lastDt = Parse-UtcTimestamp ([string]$dd.sent_at_utc)
                if ($null -ne $lastDt -and ($nowUtc - $lastDt).TotalMinutes -lt 30) {
                    return
                }
            }
        }
        Write-JsonAtomic $dedupFile @{ key = "$alertKey"; sent_at_utc = $nowUtc.ToString("yyyy-MM-ddTHH:mm:ssZ"); title = $title }
    } catch {}
    $url = $env:ALERT_WEBHOOK_URL
    if ([string]::IsNullOrWhiteSpace($url)) { return }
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

function Get-LatestEstResetUtc {
    param(
        [DateTimeOffset]$NowUtc = [DateTimeOffset]::UtcNow
    )
    try {
        $nyTz = [System.TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")
    } catch {
        $nyTz = [System.TimeZoneInfo]::CreateCustomTimeZone("EST", [TimeSpan]::FromHours(-5), "EST", "EST")
    }
    $nowNy = [System.TimeZoneInfo]::ConvertTime($NowUtc, $nyTz)
    $resetNy = $nowNy.Date.AddMinutes(5)
    if ($nowNy.TimeOfDay -lt [TimeSpan]::FromMinutes(5)) {
        $resetNy = $nowNy.Date.AddDays(-1).AddMinutes(5)
    }
    $resetOffset = $nyTz.GetUtcOffset($resetNy)
    $resetDto = [DateTimeOffset]::new($resetNy, $resetOffset)
    return $resetDto.ToUniversalTime()
}

function Test-BrainAuthCooldownActive {
    param(
        [string]$AuthStatePath,
        [string]$LocalStateDir,
        [DateTimeOffset]$NowUtc = [DateTimeOffset]::UtcNow
    )
    if (-not (Test-Path $AuthStatePath)) { return $false }
    try {
        $authObj = Get-Content -Path $AuthStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
        $bioReq = [bool]($authObj.biometrics_required)
        $blockedDt = Parse-UtcTimestamp ([string]$authObj.auth_429_blocked_until_utc)
        $latestEstReset = Get-LatestEstResetUtc -NowUtc $NowUtc
        try {
            $nyTz = [System.TimeZoneInfo]::FindSystemTimeZoneById("Eastern Standard Time")
        } catch {
            $nyTz = [System.TimeZoneInfo]::CreateCustomTimeZone("EST", [TimeSpan]::FromHours(-5), "EST", "EST")
        }
        $estResetDayStr = [System.TimeZoneInfo]::ConvertTime($latestEstReset, $nyTz).ToString("yyyy-MM-dd")
        $bioExactRaw = [string]($authObj.biometrics_set_at_utc)
        if ([string]::IsNullOrWhiteSpace($bioExactRaw)) { $bioExactRaw = [string]($authObj.updated_at_utc) }
        if ([string]::IsNullOrWhiteSpace($bioExactRaw)) { $bioExactRaw = [string]($authObj.last_auth_attempt_utc) }
        $bioExactDt = Parse-UtcTimestamp $bioExactRaw
        $bioUtcDate = ""
        $bioRawTs = if (-not [string]::IsNullOrWhiteSpace($bioExactRaw)) { $bioExactRaw } else { [string]($authObj.utc_date) }
        $bioDt = Parse-UtcTimestamp $bioRawTs
        if ($null -ne $bioDt) { $bioUtcDate = $bioDt.ToUniversalTime().ToString("yyyy-MM-dd") }
        $todayUtcDate = $NowUtc.ToUniversalTime().ToString("yyyy-MM-dd")
        $hotCookieFresh = $false
        $hotCookiePath = Join-Path $LocalStateDir "brain_session_cookies.json"
        if (-not (Test-Path $hotCookiePath)) { $hotCookiePath = Join-Path $LocalStateDir "brain_cookies.json" }
        if (Test-Path $hotCookiePath) {
            $hcMtimeUtc = [DateTimeOffset](Get-Item $hotCookiePath).LastWriteTimeUtc
            $hcAge = ($NowUtc - $hcMtimeUtc).TotalSeconds
            if ($hcAge -lt 14400 -and $null -ne $bioExactDt -and $hcMtimeUtc -gt $bioExactDt) { $hotCookieFresh = $true }
        }
        if ($bioReq -and (-not $hotCookieFresh)) {
            $bioActive = $false
            if ($null -ne $bioExactDt) {
                $bioActive = ($bioExactDt -ge $latestEstReset)
            } elseif (-not [string]::IsNullOrWhiteSpace([string]$authObj.est_reset_date)) {
                $bioActive = ([string]$authObj.est_reset_date -eq $estResetDayStr)
            } elseif ($bioUtcDate -ne "") {
                $bioActive = ($bioUtcDate -eq $todayUtcDate) -and ($null -eq $blockedDt -or $blockedDt -gt $latestEstReset)
            } else {
                $bioActive = $true
            }
            if ($bioActive) { return $true }
        }
        if ($null -ne $blockedDt -and $blockedDt -gt $NowUtc -and (-not $hotCookieFresh)) {
            if ($null -eq $bioExactDt -or $bioExactDt -ge $latestEstReset) {
                return $true
            }
        }
    } catch {}
    return $false
}

$pyExe = Resolve-QuantPython

# 1. Keep Quant_BrainMiner running as a single instance (with P80 429/Biometrics awareness & Crash-Loop Backoff)
try {
    if ($env:QUANT_FORCE_ZERO_MINERS -eq "1") {
        $minerProcs = @()
    } else {
        $minerProcs = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction Stop | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_brain_miner\.py(?:\s|["'']|$)' } | Sort-Object CreationDate)
    }
    if ($minerProcs.Count -eq 0) {
        $nowUtc = [DateTimeOffset]::UtcNow
        $skipAuth = Test-BrainAuthCooldownActive -AuthStatePath $authStatePath -LocalStateDir $localStateDir -NowUtc $nowUtc
        if ($skipAuth) {
            Write-Audit "SKIPPED Quant_BrainMiner (AUTH_COOLDOWN_ACTIVE)"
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
                    $startedMinerOk = $true
                    if (-not $isDryRun) {
                        Start-ScheduledTask -TaskName "Quant_BrainMiner" -ErrorAction SilentlyContinue
                        Start-Sleep -Seconds 2
                        $chkBm = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_brain_miner\.py(?:\s|["'']|$)' })
                        $startedMinerOk = ($chkBm.Count -gt 0)
                    }
                    if ($startedMinerOk) {
                        $recent += $nowUtc.ToString("yyyy-MM-ddTHH:mm:ssZ")
                        $wdState.restart_timestamps_utc = $recent
                        $wdState.backoff_until_utc = $null
                        Write-JsonAtomic $wdStatePath $wdState
                        Write-Audit "STARTED Quant_BrainMiner (0 instances found, verified alive)"
                    } else {
                        Write-Audit "WARN Quant_BrainMiner Start-ScheduledTask did not spawn alive python process yet"
                    }
                }
            }
        }
    } else {
        if ($minerProcs.Count -gt 1) {
            $minerProcs | Select-Object -Skip 1 | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Write-Audit "DEDUP Quant_BrainMiner (kept oldest stable PID=$($minerProcs[0].ProcessId))"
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
        $p462Tag = "P462_BRAIN_MINER_STALE_HEARTBEAT_MONITOR"
        $brainStatusCandidates = @(
            (Join-Path $localStateDir "brain_pending_status.json"),
            "$dir\data_persistence\brain_pending_status.json"
        ) | Where-Object { Test-Path $_ }
        $brainStatusFile = if ($brainStatusCandidates.Count -gt 0) {
            ($brainStatusCandidates | ForEach-Object { Get-Item $_ } | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
        } else {
            "$dir\data_persistence\brain_pending_status.json"
        }
        if (-not $isDryRun -and (Test-Path $brainStatusFile) -and $null -ne $activeProc.CreationDate) {
            $brainCooldownActive = Test-BrainAuthCooldownActive -AuthStatePath $authStatePath -LocalStateDir $localStateDir -NowUtc ([DateTimeOffset]::UtcNow)
            $brainStatusAge = ((Get-Date) - (Get-Item $brainStatusFile).LastWriteTime).TotalSeconds
            if (-not $brainCooldownActive) {
                try {
                    $bStatusObj = Get-Content -Path $brainStatusFile -Raw -Encoding UTF8 | ConvertFrom-Json
                    $bLastErr = [string]($bStatusObj.miner_stats.last_batch_error)
                    $bUpdatedDt = Parse-UtcTimestamp ([string]($bStatusObj.updated_at_utc))
                    if ($null -eq $bUpdatedDt) {
                        $bUpdatedDt = [DateTimeOffset](Get-Item $brainStatusFile).LastWriteTimeUtc
                    }
                    $latestEstResetP462 = Get-LatestEstResetUtc -NowUtc ([DateTimeOffset]::UtcNow)
                    $estResetCrossed = ($bUpdatedDt -lt $latestEstResetP462)
                    if (($bLastErr -match "DAILY_SIM_LIMIT_STANDBY|AUTH_STANDBY_WAITING_RESET") -and $brainStatusAge -lt 90000 -and (-not $estResetCrossed)) {
                        $brainCooldownActive = $true
                    }
                } catch {}
            }
            if (-not $brainCooldownActive) {
                $minerUptimeSec = ((Get-Date) - $activeProc.CreationDate).TotalSeconds
                if ($brainStatusAge -gt 1800 -and $minerUptimeSec -gt 600) {
                    $p462CdFile = Join-Path $localStateDir "p462_recycle_cooldown.txt"
                    $p462CdOk = $true
                    if (Test-Path $p462CdFile) {
                        if ((((Get-Date) - (Get-Item $p462CdFile).LastWriteTime).TotalMinutes) -lt 30) { $p462CdOk = $false }
                    }
                    if (-not $p462CdOk) {
                        Write-Audit "SKIPPED P462_STALE_BRAIN_MINER recycle: cooldown (<30m)"
                    } else {
                        Write-Audit "P462_STALE_BRAIN_MINER brain_pending_status.json (age=$([int]$brainStatusAge)s > 1800s, uptime=$([int]$minerUptimeSec)s) -> recycling hung Quant_BrainMiner"
                        $minerProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
                        Start-Sleep -Seconds 2
                        $remMiners = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_brain_miner\.py(?:\s|["'']|$)' })
                        if ($remMiners.Count -eq 0) {
                            Start-ScheduledTask -TaskName "Quant_BrainMiner" -ErrorAction SilentlyContinue
                            Start-Sleep -Seconds 2
                            $newMiners = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_brain_miner\.py(?:\s|["'']|$)' })
                            Write-Audit "RESTARTED Quant_BrainMiner (P462 stale heartbeat recovery, alive=$($newMiners.Count))"
                            Send-WebhookAlert "[WARN] WATCHDOG_BRAIN_RECYCLE" "Quant_BrainMiner recycled (stale $([int]$brainStatusAge)s > 1800s, alive=$($newMiners.Count))"
                            Set-Content -Path $p462CdFile -Value ([DateTimeOffset]::UtcNow.ToString("o")) -Encoding UTF8 -Force
                        } else {
                            Write-Audit "WARN P462 recycle skipped restart: $($remMiners.Count) stale miner PID(s) still exiting"
                        }
                    }
                }
            }
        }
    }
} catch {
    Write-Audit "ERR BrainMiner watchdog: $($_.Exception.Message)"
}

if ($isDryRun) { exit 0 }

# 2. P98 Heartbeat Freshness Monitor (kill stale hung crypto bot BEFORE launch check so same-cycle restart runs)
$cryptoProcs = @()
try {
    $cryptoProcs = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction Stop | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_crypto_bot\.py(?:\s|["'']|$)' } | Sort-Object CreationDate)
    $hbCandidates = @(
        (Join-Path $localStateDir "crypto_bot_heartbeat.json"),
        "$dir\data_persistence\crypto_bot_heartbeat.json"
    ) | Where-Object { Test-Path $_ }
    $hbFile = $null
    if ($hbCandidates.Count -gt 0) {
        $hbFile = ($hbCandidates | Sort-Object { (Get-Item $_).LastWriteTime } -Descending | Select-Object -First 1)
    }
    if ($hbFile -and ($cryptoProcs.Count -gt 0)) {
        $hbAge = ((Get-Date) - (Get-Item $hbFile).LastWriteTime).TotalSeconds
        $hbPidAlive = $false
        try {
            $hbObj = Get-Content -Path $hbFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($null -ne $hbObj.pid -and [int]$hbObj.pid -gt 0) {
                $hbPidAlive = $null -ne (Get-Process -Id ([int]$hbObj.pid) -ErrorAction SilentlyContinue)
            }
        } catch {}
        $procUptime = 9999
        try {
            if ($cryptoProcs[0].CreationDate) {
                $procUptime = ((Get-Date) - $cryptoProcs[0].CreationDate).TotalSeconds
            }
        } catch {}
        if ($hbAge -gt 900 -and $procUptime -gt 180 -and (-not $hbPidAlive -or $hbAge -gt 1800)) {
            $cryptoWdStatePath = Join-Path $localStateDir "crypto_watchdog_backoff.json"
            $cwSkip = $false
            if (Test-Path $cryptoWdStatePath) {
                try {
                    $cwObj = Get-Content -Path $cryptoWdStatePath -Raw -Encoding UTF8 | ConvertFrom-Json
                    $cwUntil = Parse-UtcTimestamp ([string]$cwObj.backoff_until_utc)
                    if ($null -ne $cwUntil -and $cwUntil -gt [DateTimeOffset]::UtcNow) {
                        $cwSkip = $true
                        Write-Audit "BACKOFF CryptoBot recycle skipped until $($cwUntil.ToString('u'))"
                    }
                } catch {}
            }
            if (-not $cwSkip) {
                $cwNext = [DateTimeOffset]::UtcNow.AddMinutes(5).ToString("yyyy-MM-ddTHH:mm:ssZ")
                Write-JsonAtomic $cryptoWdStatePath @{ backoff_until_utc = $cwNext }
                Write-Audit "STALE crypto_bot_heartbeat.json (age=$([int]$hbAge)s > 900s, uptime=$([int]$procUptime)s, hbPidAlive=$hbPidAlive) -> recycling hung crypto bot for same-cycle restart"
                $cryptoProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
                Start-Sleep -Seconds 1
                $cryptoProcs = @()
            }
        }
    }
} catch {
    Write-Audit "ERR CryptoBot heartbeat check: $($_.Exception.Message)"
}

try {
    $p422StateDir = $localStateDir
    $p422FlagPaths = @(
        (Join-Path $p422StateDir "crypto_restart_request.flag"),
        "$dir\data_persistence\crypto_restart_request.flag"
    )
    $p422HitFlags = @($p422FlagPaths | Where-Object { Test-Path $_ })
    if ($p422HitFlags.Count -gt 0) {
        if ($cryptoProcs.Count -eq 0) {
            $cryptoProcs = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction Stop | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_crypto_bot\.py(?:\s|["'']|$)' } | Sort-Object CreationDate)
        }
        Write-Audit "P422_WATCHDOG_CRYPTO_RESTART_FLAG: recycling headless_crypto_bot.py on restart flag (count=$($cryptoProcs.Count))"
        if ($cryptoProcs.Count -gt 0) {
            $cryptoProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 2
        }
        $p425Tag = "P425_VERIFY_CRYPTO_EXIT_BEFORE_CONSUMING_FLAG"
        $p422Remaining = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_crypto_bot\.py(?:\s|["'']|$)' } | Sort-Object CreationDate)
        if ($p422Remaining.Count -eq 0) {
            $cryptoProcs = @()
            foreach ($fp in $p422HitFlags) {
                Remove-Item -Path $fp -Force -ErrorAction SilentlyContinue
            }
        } else {
            $cryptoProcs = $p422Remaining
            Write-Audit "P425_DEFERRED_ELEVATED_KILL: headless_crypto_bot.py still alive (count=$($p422Remaining.Count)), keeping restart flag for elevated watchdog"
        }
    }
} catch {
    Write-Audit "ERR P422 crypto restart flag check: $($_.Exception.Message)"
}

# 3. Keep headless_crypto_bot.py running as a single instance on Prejudge-approved (strategy, symbol, tf) profiles (P86)
# P118_RESPECT_DOTENV_AUTO_SUBMIT: Do not override .env BRAIN_AUTO_SUBMIT_ENABLED
try {
    if ($cryptoProcs.Count -eq 0) {
        $cryptoProcs = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction Stop | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]headless_crypto_bot\.py(?:\s|["'']|$)' } | Sort-Object CreationDate)
    }
    if ($cryptoProcs.Count -eq 0) {
        $chosenProfile = "vol_target_tsmom_4h"
        $chosenSymbols = "BTC/USDT,ETH/USDT,BNB/USDT,LINK/USDT,SUI/USDT"
        $chosenTfs = "BTC/USDT:4h,ETH/USDT:4h,BNB/USDT:4h,LINK/USDT:4h,SUI/USDT:4h"
        $chosenSymProfiles = ""
        $chosenSecProfiles = ""
        $apObj = $null
        $approvedJsonPath = "$dir\data_persistence\approved_crypto_profiles.json"
        if (Test-Path $approvedJsonPath) {
            try {
                $apObj = Get-Content -Path $approvedJsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
                $eligible = @($apObj.profiles | Where-Object { $_.verdict -in @("PROMOTE", "PAPER_ONLY") })
                if ($eligible.Count -gt 0) {
                    $ranked = @($eligible | Sort-Object -Property @{Expression = { if ($_.verdict -eq "PROMOTE") { 1 } else { 0 } }; Descending = $true }, @{Expression = { [double]$_.full_net_return_pct }; Descending = $true }, @{Expression = { [double]$_.crypto_fitness }; Descending = $true })
                    $chosenProfile = [string]$ranked[0].strategy_name
                    $symList = @()
                    $tfList = @()
                    $profList = @()
                    $secProfList = @()
                    foreach ($row in $ranked) {
                        $sRaw = ([string]$row.symbol).ToUpper().Trim()
                        if ($sRaw -and ($sRaw -notmatch '/') -and $sRaw.EndsWith("USDT") -and $sRaw.Length -gt 4) {
                            $sNorm = $sRaw.Substring(0, $sRaw.Length - 4) + "/USDT"
                        } else {
                            $sNorm = $sRaw
                        }
                        $tfNorm = ([string]$row.timeframe).ToLower().Trim()
                        $pName = ([string]$row.strategy_name).ToLower().Trim()
                        if ($sNorm -and $tfNorm -and $pName) {
                            if ($symList -notcontains $sNorm) {
                                $symList += $sNorm
                                $tfList += "${sNorm}:${tfNorm}"
                                $profList += "${sNorm}:${pName}:${tfNorm}"
                            } else {
                                $secEntry = "${pName}:${sNorm}:${tfNorm}"
                                if ($secProfList -notcontains $secEntry) {
                                    $secProfList += $secEntry
                                }
                            }
                        }
                    }
                    if ($symList.Count -gt 0) {
                        $chosenSymbols = ($symList -join ",")
                        $chosenTfs = ($tfList -join ",")
                        $chosenSymProfiles = ($profList -join ",")
                    }
                    $chosenSecProfiles = ($secProfList -join ",")
                }
            } catch {
                Write-Audit "WARN Failed reading approved_crypto_profiles.json, using safe multi-symbol fallback: $($_.Exception.Message)"
            }
        }
        $env:CRYPTO_STRATEGY_PROFILE = $chosenProfile
        $env:CRYPTO_BOT_SYMBOLS = $chosenSymbols
        $env:CRYPTO_SYMBOL_TIMEFRAMES = $chosenTfs
        $env:CRYPTO_SYMBOL_PROFILES = $chosenSymProfiles
        $env:CRYPTO_MULTI_FAMILY_ENABLED = "true"
        $env:CRYPTO_SECONDARY_PROFILES = if ($chosenSecProfiles) { $chosenSecProfiles } else { "" }
        $isLiveEntryApproved = $false
        if ($null -ne $apObj -and $apObj.live_order_entry_approved -eq $true) {
            $isLiveEntryApproved = $true
        }
        if (-not $isLiveEntryApproved) {
            if (-not $env:CRYPTO_TREND_SLEEVE_TESTNET_ENABLED) { $env:CRYPTO_TREND_SLEEVE_TESTNET_ENABLED = "true" }
            if (-not $env:CRYPTO_TREND_SLEEVE_BUDGET_RATIO) { $env:CRYPTO_TREND_SLEEVE_BUDGET_RATIO = "0.75" }
            if (-not $env:CRYPTO_VT_VOL_ESTIMATOR) { $env:CRYPTO_VT_VOL_ESTIMATOR = "yz" }
            if (-not $env:CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED) { $env:CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED = "true" }
            if (-not $env:CRYPTO_MULTI_SLEEVE_NETTING_ENABLED) { $env:CRYPTO_MULTI_SLEEVE_NETTING_ENABLED = "true" }
            if (-not $env:CRYPTO_SLEEVE_C_FULL_UNIVERSE) { $env:CRYPTO_SLEEVE_C_FULL_UNIVERSE = "true" }
        }
        $env:PYTHONIOENCODING = "utf-8"
        $env:PYTHONUTF8 = "1"
        $botOut = Join-Path $localLogsDir "headless_crypto_bot_stdout.log"
        $botErr = Join-Path $localLogsDir "headless_crypto_bot_err.log"
        $p = Start-Process -FilePath $pyExe -ArgumentList "-B -u `"$dir\scripts\headless_crypto_bot.py`"" -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardOutput $botOut -RedirectStandardError $botErr -PassThru
        Write-Audit "STARTED headless_crypto_bot.py PID=$($p.Id) profile=$chosenProfile syms=$chosenSymbols tf=$chosenTfs sleeve=$($env:CRYPTO_TREND_SLEEVE_TESTNET_ENABLED) vol=$($env:CRYPTO_VT_VOL_ESTIMATOR) dpeg=$($env:CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED) netting=$($env:CRYPTO_MULTI_SLEEVE_NETTING_ENABLED)"
    } elseif ($cryptoProcs.Count -gt 1) {
        $cryptoProcs | Select-Object -Skip 1 | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        Write-Audit "DEDUP headless_crypto_bot.py (kept oldest stable PID=$($cryptoProcs[0].ProcessId))"
    }
} catch {
    Write-Audit "ERR CryptoBot watchdog: $($_.Exception.Message)"
}

# 4. Single Throttled Cloud Crypto PnL Dashboard Sync (600s fallback threshold avoids racing headless_crypto_bot's 300s exporter)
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
        $pnlSyncErr = Join-Path $localLogsDir "pnl_sync_err.log"
        Start-Process -FilePath $pyExe -ArgumentList "-B -u `"$dir\scripts\export_crypto_pnl_to_drive.py`" --once" -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardError $pnlSyncErr
        Write-Audit "SYNCED crypto_pnl_status.json"
    }
} catch {
    Write-Audit "ERR PnL sync: $($_.Exception.Message)"
}

# 4.4 LINE Webhook Server (P139): keep scripts\line_webhook_server.py alive as a single background instance (starts with BrainMiner at logon, self-heals on crash)
try {
    $lineWebhookScript = Join-Path $dir "scripts\line_webhook_server.py"
    if ((-not $isDryRun) -and (Test-Path $lineWebhookScript)) {
        $lineWebProcs = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction Stop | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]line_webhook_server\.py(?:\s|["'']|$)' } | Sort-Object CreationDate)
        if ($lineWebProcs.Count -eq 0) {
            $env:PYTHONIOENCODING = "utf-8"
            $env:PYTHONUTF8 = "1"
            $lineOut = Join-Path $localLogsDir "line_webhook_stdout.log"
            $lineErr = Join-Path $localLogsDir "line_webhook_err.log"
            $lp = Start-Process -FilePath $pyExe -ArgumentList "-B -u `"$lineWebhookScript`"" -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardOutput $lineOut -RedirectStandardError $lineErr -PassThru
            Write-Audit "STARTED line_webhook_server.py PID=$($lp.Id)"
        } elseif ($lineWebProcs.Count -gt 1) {
            $lineWebProcs | Select-Object -Skip 1 | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Write-Audit "DEDUP line_webhook_server.py (kept oldest PID=$($lineWebProcs[0].ProcessId))"
        }
    }
} catch {
    Write-Audit "WARN P139 LINE webhook supervisor failed: $($_.Exception.Message)"
}

# 4.4b LINE Public Tunnel: keep scripts\line_ops_cli.py tunnel alive as a single background instance (auto-updates LINE Webhook URL)
# P215 4.4b Active Health Probe & Auto-Heal
try {
    $lineOpsCli = Join-Path $dir "scripts\line_ops_cli.py"
    if ((-not $isDryRun) -and (Test-Path $lineOpsCli)) {
        $tunnelProcs = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction Stop | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match '(?:^|[\s"''\\/])scripts[\\/]line_ops_cli\.py["'']?\s+tunnel(?:\s|["'']|$)' } | Sort-Object CreationDate)
        $needTunnelRestart = $false
        $tunnelHealReason = ""
        if ($tunnelProcs.Count -gt 1) {
            $tunnelProcs | Select-Object -Skip 1 | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Write-Audit "DEDUP line_ops_cli.py tunnel (kept oldest PID=$($tunnelProcs[0].ProcessId))"
            $tunnelProcs = @($tunnelProcs[0])
        }
        if ($tunnelProcs.Count -eq 1) {
            $procAgeSec = 999
            try {
                $procAgeSec = ((Get-Date) - $tunnelProcs[0].CreationDate).TotalSeconds
            } catch {
                $procAgeSec = 999
            }
            if ($procAgeSec -ge 45) {
                $cfAlive = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'cloudflared%' OR Name LIKE 'ssh%'" -ErrorAction SilentlyContinue | Where-Object { ($_.Name -like "cloudflared*" -or $_.Name -like "ssh*") -and $_.CommandLine -match '127\.0\.0\.1:8788' })
                $healthRaw = ""
                try {
                    $healthRaw = (& curl.exe -s --noproxy "*" --max-time 4 "http://127.0.0.1:8789/health" 2>$null) -join ""
                } catch {
                    $healthRaw = ""
                }
                if ($cfAlive.Count -eq 0) {
                    $needTunnelRestart = $true
                    $tunnelHealReason = "cloudflared_missing"
                } elseif ([string]::IsNullOrWhiteSpace($healthRaw)) {
                    $needTunnelRestart = $true
                    $tunnelHealReason = "health_8789_unresponsive"
                } elseif (($procAgeSec -ge 240) -and ($healthRaw -notmatch '"ok"\s*:\s*true')) {
                    $needTunnelRestart = $true
                    $tunnelHealReason = "tunnel_unverified_240s"
                }
            }
        }
        if (($tunnelProcs.Count -eq 0) -or $needTunnelRestart) {
            if ($needTunnelRestart) {
                $tunnelProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
                Start-Sleep -Milliseconds 600
            }
            $orphanCf = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'cloudflared%' OR Name LIKE 'ssh%'" -ErrorAction SilentlyContinue | Where-Object { ($_.Name -like "cloudflared*" -or $_.Name -like "ssh*") -and $_.CommandLine -match '127\.0\.0\.1:8788' })
            $orphanCf | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            $env:PYTHONIOENCODING = "utf-8"
            $env:PYTHONUTF8 = "1"
            $tunOut = Join-Path $localLogsDir "line_tunnel_stdout.log"
            $tunErr = Join-Path $localLogsDir "line_tunnel_err.log"
            $tp = Start-Process -FilePath $pyExe -ArgumentList "-B -u `"$lineOpsCli`" tunnel" -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardOutput $tunOut -RedirectStandardError $tunErr -PassThru
            if ($needTunnelRestart) {
                Write-Audit "AUTO-HEAL line_ops_cli.py tunnel ($tunnelHealReason) -> PID=$($tp.Id)"
            } else {
                Write-Audit "STARTED line_ops_cli.py tunnel PID=$($tp.Id)"
            }
        }
    }
} catch {
    Write-Audit "WARN LINE tunnel supervisor failed: $($_.Exception.Message)"
}

# 4.5 LINE Messaging API 4h BRAIN Biometrics Mobile Login Reminder (P138)
if (-not $isDryRun) {
    $lineOpsCli = Join-Path $dir "scripts\line_ops_cli.py"
    if (Test-Path $lineOpsCli) {
        try {
            & $pyExe -B $lineOpsCli biometrics --check | Out-Null
        } catch {
            Write-Audit "WARN P138 LINE reminder check failed: $($_.Exception.Message)"
        }
    }
    # 4.6 Quant_WebUI permanently disabled by owner policy; monitor RcloneCryptoLocalBisync health
    try {
        $rcInfo = Get-ScheduledTaskInfo -TaskName "RcloneCryptoLocalBisync" -ErrorAction SilentlyContinue
        if ($null -ne $rcInfo -and $rcInfo.LastTaskResult -ne 0 -and $rcInfo.LastTaskResult -ne 267009) {
            Write-Audit "WARN RcloneCryptoLocalBisync LastTaskResult=$($rcInfo.LastTaskResult)"
        }
    } catch {}
    # 4.7 Hourly Continuous Backtest & Live Feedback Loop (P484/P499 split stdout/stderr)
    $fbStatePath = "$dir\data_persistence\continuous_feedback_state.json"
    $quantOpsCli = Join-Path $dir "scripts\quant_ops_cli.py"
    if ((Test-Path $quantOpsCli) -and ((-not (Test-Path $fbStatePath)) -or (((Get-Date) - (Get-Item $fbStatePath).LastWriteTime).TotalMinutes -ge 60))) {
        try {
            $fbProcs = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue | Where-Object { $_.Name -like "python*" -and $_.CommandLine -match 'quant_ops_cli\.py.*feedback-loop' })
            $fbCdFile = Join-Path $localStateDir "feedback_loop_trigger_cooldown.txt"
            $fbCdOk = $true
            if (Test-Path $fbCdFile) {
                if ((((Get-Date) - (Get-Item $fbCdFile).LastWriteTime).TotalMinutes) -lt 60) { $fbCdOk = $false }
            }
            if ($fbProcs.Count -gt 0) {
                Write-Audit "SKIPPED hourly feedback-loop trigger: already running (count=$($fbProcs.Count))"
            } elseif (-not $fbCdOk) {
                Write-Audit "SKIPPED hourly feedback-loop trigger: cooldown (<60m)"
            } else {
                $fbOut = Join-Path $localLogsDir "continuous_feedback.out.log"
                $fbErr = Join-Path $localLogsDir "continuous_feedback.err.log"
                Start-Process -FilePath $pyExe -ArgumentList "-B `"$quantOpsCli`" feedback-loop --scope all" -WorkingDirectory $dir -WindowStyle Hidden -RedirectStandardOutput $fbOut -RedirectStandardError $fbErr
                Set-Content -Path $fbCdFile -Value ([DateTimeOffset]::UtcNow.ToString("o")) -Encoding UTF8 -Force
                Write-Audit "TRIGGERED background hourly continuous feedback-loop (P499)"
            }
        } catch {
            Write-Audit "WARN continuous feedback-loop trigger failed: $($_.Exception.Message)"
        }
    }
    # 4.8 Orphan lockfile hygiene (P499)
    try {
        $authLock = Join-Path $localStateDir "brain_auth_state.json.lock"
        if ((Test-Path $authLock) -and (((Get-Date) - (Get-Item $authLock).LastWriteTime).TotalMinutes -gt 30)) {
            $minerLiveForLock = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'headless_brain_miner\.py' })
            if ($minerLiveForLock.Count -eq 0) {
                try {
                    $lfs = New-Object System.IO.FileStream($authLock, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None, 4096, [System.IO.FileOptions]::DeleteOnClose)
                    $lfs.Dispose()
                    Write-Audit "CLEANED stale brain_auth_state.json.lock (0 live miners, atomic DeleteOnClose)"
                } catch {}
            }
        }
        $syncPauseLock = Join-Path $localRuntimeDir "sync_pause.lock"
        if ((Test-Path $syncPauseLock) -and (((Get-Date) - (Get-Item $syncPauseLock).LastWriteTime).TotalHours -gt 2)) {
            Remove-Item -Path $syncPauseLock -Force -ErrorAction SilentlyContinue
            Write-Audit "CLEANED stale sync_pause.lock (>2h)"
        }
        $chaoBiName = ([char]0x7092) + ([char]0x5e63)
        $hbLocks = @("$dir\data_persistence\crypto_bot_heartbeat.lock", "C:\quant\$chaoBiName\data_persistence\crypto_bot_heartbeat.lock", (Join-Path $localStateDir "crypto_bot_heartbeat.lock"))
        $cryptoLiveForLock = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^python' -and $_.CommandLine -match 'headless_crypto_bot\.py' })
        foreach ($hl in $hbLocks) {
            if (-not (Test-Path $hl)) { continue }
            $lockPid = 0
            $lockReadFailed = $false
            try {
                $fs = [System.IO.File]::Open($hl, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
                try {
                    $sr = New-Object System.IO.StreamReader($fs)
                    try {
                        $rawLock = $sr.ReadToEnd()
                        if ($rawLock) { $lockPid = [int]($rawLock.Trim()) }
                    } finally { $sr.Dispose() }
                } finally { $fs.Dispose() }
            } catch [System.IO.IOException] {
                $lockReadFailed = $true
            } catch {
                $lockReadFailed = $true
            }
            $isAlive = $false
            if ($lockReadFailed) {
                $isAlive = $true
            } elseif ($lockPid -gt 0) {
                $isAlive = $null -ne (Get-Process -Id $lockPid -ErrorAction SilentlyContinue)
            } elseif ($cryptoLiveForLock.Count -gt 0) {
                $isAlive = $true
            }
            if (-not $isAlive -and $cryptoLiveForLock.Count -eq 0 -and (((Get-Date) - (Get-Item $hl).LastWriteTime).TotalMinutes -gt 2)) {
                try {
                    $hfs = New-Object System.IO.FileStream($hl, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None, 4096, [System.IO.FileOptions]::DeleteOnClose)
                    $hfs.Dispose()
                    Write-Audit "CLEANED orphan crypto_bot_heartbeat.lock ($hl, dead PID=$lockPid, atomic DeleteOnClose)"
                } catch {}
            }
        }
    } catch {
        Write-Audit "WARN orphan lock cleanup failed: $($_.Exception.Message)"
    }
}

# 5. Drive Hygiene (keep SQLite & recursive __pycache__/.pytest_cache out of Google Drive)
try {
    $cloudVaultDb = "$dir\worldquant_brain\alpha_vault.db"
    if (Test-Path $cloudVaultDb) {
        if (-not (Test-Path $localStateDir)) { New-Item -ItemType Directory -Path $localStateDir -Force | Out-Null }
        $localVaultDb = Join-Path $localStateDir "alpha_vault.db"
        if (-not (Test-Path $localVaultDb)) {
            Move-Item -Path $cloudVaultDb -Destination $localVaultDb -Force -ErrorAction SilentlyContinue
            Write-Audit "MOVED cloud worldquant_brain\alpha_vault.db -> $localVaultDb"
        } else {
            Remove-Item -Path $cloudVaultDb -Force -ErrorAction SilentlyContinue
            Write-Audit "CLEANED duplicate cloud worldquant_brain\alpha_vault.db (canonical at $localVaultDb)"
        }
    }
    $pcLastFile = Join-Path $localStateDir "pycache_clean_last.txt"
    $doPcClean = (-not (Test-Path $pcLastFile)) -or ((((Get-Date) - (Get-Item $pcLastFile).LastWriteTime).TotalMinutes) -ge 60)
    if ($doPcClean) {
        Get-ChildItem -Path $dir -Directory -Recurse -Filter "__pycache__" -ErrorAction SilentlyContinue | ForEach-Object {
            Remove-Item -Path $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
        }
        Set-Content -Path $pcLastFile -Value ([DateTimeOffset]::UtcNow.ToString("o")) -Encoding UTF8 -Force
    }
    foreach ($cacheDir in @("$dir\.pytest_cache", "$dir\.ruff_cache")) {
        if (Test-Path $cacheDir) {
            Remove-Item -Path $cacheDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
} catch {
    Write-Audit "ERR P98 hygiene: $($_.Exception.Message)"
}
} finally {
    if ($wdMutexAcquired) {
        try { $wdMutex.ReleaseMutex() } catch {}
    }
    $wdMutex.Dispose()
}
