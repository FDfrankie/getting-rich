@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem P275_REBOOT_LAUNCHER_V2
rem 自動定位專案根目錄
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"

if not exist "%REPO_DIR%\scripts\headless_brain_miner.py" (
    echo [錯誤] 找不到專案資料夾（請確認 Google Drive G 槽已掛載完成）：%REPO_DIR%
    pause
    exit /b 1
)

cd /d "%REPO_DIR%"
if not exist "data_persistence" mkdir "data_persistence"
if exist "data_persistence\watchdog.paused" del /f /q "data_persistence\watchdog.paused" >nul 2>&1

rem 狀態資料庫與執行日誌一律隔離至本機磁碟，避免 Google Drive 同步鎖定
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
if not defined QUANT_LOCAL_STATE_DIR set "QUANT_LOCAL_STATE_DIR=C:\quant_envs\state"
if not defined QUANT_LOCAL_RUNTIME_DIR set "QUANT_LOCAL_RUNTIME_DIR=C:\quant_envs\runtime"
set "LOG_DIR=%QUANT_LOCAL_RUNTIME_DIR%\logs"
if not exist "%QUANT_LOCAL_STATE_DIR%" mkdir "%QUANT_LOCAL_STATE_DIR%"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

rem 尋找 Python（優先使用 miniconda3 / quant_envs pythonw.exe 以免殘留黑窗）
set "PYW=%USERPROFILE%\miniconda3\pythonw.exe"
if not exist "%PYW%" set "PYW=C:\Users\mis\miniconda3\pythonw.exe"
if not exist "%PYW%" set "PYW=C:\quant_envs\antigravity\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%USERPROFILE%\miniconda3\python.exe"
if not exist "%PYW%" set "PYW=C:\Users\mis\miniconda3\python.exe"
if not exist "%PYW%" set "PYW=C:\quant_envs\antigravity\Scripts\python.exe"
if not exist "%PYW%" set "PYW=%REPO_DIR%\.venv\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%REPO_DIR%\.venv\Scripts\python.exe"
if not exist "%PYW%" (
    for /f "delims=" %%I in ('where pythonw.exe 2^>nul') do if not defined FOUND_PYW set "FOUND_PYW=%%I"
    if defined FOUND_PYW set "PYW=%FOUND_PYW%"
)
if not exist "%PYW%" (
    for /f "delims=" %%I in ('where python.exe 2^>nul') do if not defined FOUND_PY set "FOUND_PY=%%I"
    if defined FOUND_PY set "PYW=%FOUND_PY%"
)

if not exist "%PYW%" (
    echo [錯誤] 找不到可用的 Python / pythonw.exe！
    pause
    exit /b 1
)

echo 使用 Python：%PYW%
echo 專案路徑：%REPO_DIR%
echo 本機狀態/日誌：%QUANT_LOCAL_STATE_DIR% ^| %LOG_DIR%

rem 避免 Web UI 內建挖礦與獨立 headless_brain_miner 重複搶 BRAIN 配額；BRAIN_AUTO_SUBMIT_ENABLED 由 .env 控制
set "BRAIN_DISABLE_WEB_UI_MINER=true"

echo.
echo [1/5] 檢查並於背景啟動 Web UI (Port 8999)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); $portOpen = $false; try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8999); $portOpen = $true; $c.Close() } catch {}; if (-not $portOpen) { if (Test-Path (Join-Path $env:REPO_DIR 'web_ui\app.py')) { $p = Start-Process -FilePath $env:PYW -ArgumentList @('-B','-u','web_ui\app.py') -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'web_ui_stdout.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'web_ui_stderr.log') -PassThru; Write-Output (' -> 已啟動 Web UI (PID=' + $p.Id + ')') } else { Write-Output ' -> 略過 (未找到 web_ui\app.py)' } } else { Write-Output ' -> Web UI 已在執行中' }"

echo [2/5] 檢查並於背景啟動 Alpha 獨立挖礦 (headless_brain_miner 8x10)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); $ps = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'headless_brain_miner\.py' }; if (-not $ps) { $p = Start-Process -FilePath $env:PYW -ArgumentList @('-B','-u','scripts\headless_brain_miner.py','--duration-minutes','0','--workers','8','--batch-size','10') -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'headless_miner.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'headless_miner_err.log') -PassThru; Write-Output (' -> 已啟動 Alpha 挖礦 (PID=' + $p.Id + ', workers=8, batch-size=10)') } else { Write-Output (' -> Alpha 挖礦已在執行中 (PID=' + (($ps | Select-Object -ExpandProperty ProcessId) -join ',') + ')') }"

echo [3/5] 檢查並於背景啟動 Crypto 交易機器人 (headless_crypto_bot)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); $ps = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'headless_crypto_bot\.py' }; if (-not $ps) { $p = Start-Process -FilePath $env:PYW -ArgumentList @('-B','-u','scripts\headless_crypto_bot.py') -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'headless_crypto_bot_stdout.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'headless_crypto_bot_err.log') -PassThru; Write-Output (' -> 已啟動 headless_crypto_bot.py (PID=' + $p.Id + ')') } else { Write-Output (' -> headless_crypto_bot.py 已在執行中 (PID=' + (($ps | Select-Object -ExpandProperty ProcessId) -join ',') + ')') }"

echo [4/5] 檢查並於背景啟動 LINE Webhook 伺服器 (Port 8788)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); $ps = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'line_webhook_server\.py' }; if (-not $ps) { $p = Start-Process -FilePath $env:PYW -ArgumentList @('-B','-u','scripts\line_webhook_server.py') -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'line_webhook_stdout.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'line_webhook_stderr.log') -PassThru; Write-Output (' -> 已啟動 line_webhook_server.py (PID=' + $p.Id + ')') } else { Write-Output (' -> line_webhook_server.py 已在執行中 (PID=' + (($ps | Select-Object -ExpandProperty ProcessId) -join ',') + ')') }"

rem P373_REBOOT_WAIT_WEBHOOK_HEALTH
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); $ok=$false; for($i=0;$i -lt 15;$i++){ try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8788/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok=$true; break } } catch {}; Start-Sleep -Seconds 1 }; if ($ok) { Write-Output ' -> LINE Webhook 8788 健康檢查通過' } else { Write-Output ' -> [提醒] LINE Webhook 8788 尚未回傳 200，Tunnel 將自動續等' }; $tp = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'line_ops_cli\.py.*tunnel' }; if (-not $tp) { Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'cloudflared*' -and $_.CommandLine -match '127\.0\.0\.1:8788' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } }"

echo [5/5] 檢查並於背景啟動 LINE 公網通道 (Tunnel)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); $ps = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'line_ops_cli\.py.*tunnel' }; if (-not $ps) { $argsList = @('-B','-u','scripts\line_ops_cli.py','tunnel'); $p = Start-Process -FilePath $env:PYW -ArgumentList $argsList -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'line_tunnel_stdout.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'line_tunnel_stderr.log') -PassThru; Write-Output (' -> 已啟動 LINE Tunnel (PID=' + $p.Id + ', ' + ($argsList -join ' ') + ')') } else { Write-Output (' -> LINE Tunnel 已在執行中 (PID=' + (($ps | Select-Object -ExpandProperty ProcessId) -join ',') + ')') }"

echo.
echo 完成！全部 5 項核心自動化服務已於背景靜默運作，視窗將於 3 秒後自動關閉...
timeout /t 3 /nobreak >nul
exit /b 0
