@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem 自動定位專案根目錄
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"

if not exist "%REPO_DIR%\web_ui\app.py" (
  echo [錯誤] 找不到專案資料夾：%REPO_DIR%
  pause
  exit /b 1
)

cd /d "%REPO_DIR%"
if not exist "data_persistence" mkdir "data_persistence"
if exist "data_persistence\watchdog.paused" del /f /q "data_persistence\watchdog.paused" >nul 2>&1

rem 狀態資料庫與執行日誌一律隔離至本機磁碟，避免 Google Drive 同步鎖定
if not defined QUANT_LOCAL_STATE_DIR set "QUANT_LOCAL_STATE_DIR=C:\quant_envs\state"
if not defined QUANT_LOCAL_RUNTIME_DIR set "QUANT_LOCAL_RUNTIME_DIR=C:\quant_envs\runtime"
set "LOG_DIR=%QUANT_LOCAL_RUNTIME_DIR%\logs"
if not exist "%QUANT_LOCAL_STATE_DIR%" mkdir "%QUANT_LOCAL_STATE_DIR%"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

rem 尋找 Python（優先使用 C:\quant_envs\antigravity\Scripts\pythonw.exe / python.exe）
set "PYW=C:\quant_envs\antigravity\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=C:\quant_envs\antigravity\Scripts\python.exe"
if not exist "%PYW%" set "PYW=%REPO_DIR%\..\.quant_envs\antigravity\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%REPO_DIR%\..\.quant_envs\antigravity\Scripts\python.exe"
if not exist "%PYW%" set "PYW=%USERPROFILE%\miniconda3\pythonw.exe"
if not exist "%PYW%" set "PYW=%USERPROFILE%\miniconda3\python.exe"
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
echo [1/3] 檢查並於背景啟動 Web UI (Port 8999)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$portOpen = $false; try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8999); $portOpen = $true; $c.Close() } catch {}; if (-not $portOpen) { Start-Process -FilePath $env:PYW -ArgumentList @('-B','-u','web_ui\app.py') -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'web_ui_stdout.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'web_ui_stderr.log') | Out-Null; Write-Output '  -> 已啟動 Web UI' } else { Write-Output '  -> Web UI 已在執行中' }"

echo [2/3] 檢查並於背景啟動 Alpha 獨立挖礦 (headless_brain_miner 8x10)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$running = $false; try { $ps = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'headless_brain_miner\.py' }; if ($ps) { $running = $true } } catch {}; if (-not $running) { Start-Process -FilePath $env:PYW -ArgumentList @('-B','-u','scripts\headless_brain_miner.py','--duration-minutes','0','--workers','8','--batch-size','10') -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'headless_miner.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'headless_miner_err.log') | Out-Null; Write-Output '  -> 已啟動 Alpha 挖礦 (workers=8, batch-size=10)' } else { Write-Output '  -> Alpha 挖礦已在執行中' }"

echo [3/3] 檢查並於背景啟動 Crypto 交易機器人 (headless_crypto_bot)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$running = $false; try { $ps = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'headless_crypto_bot\.py' }; if ($ps) { $running = $true } } catch {}; if (-not $running) { Start-Process -FilePath $env:PYW -ArgumentList @('-B','-u','scripts\headless_crypto_bot.py') -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'headless_crypto_bot_stdout.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'headless_crypto_bot_err.log') | Out-Null; Write-Output '  -> 已啟動 headless_crypto_bot.py' } else { Write-Output '  -> headless_crypto_bot.py 已在執行中' }"

echo.
echo 等待 Web UI 就緒並自動開啟瀏覽器...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ok = $false; for ($i=0; $i -lt 16; $i++) { try { $c = New-Object System.Net.Sockets.TcpClient('127.0.0.1', 8999); $c.Close(); $ok = $true; break } catch { Start-Sleep -Milliseconds 500 } }; if ($ok) { Start-Process 'http://127.0.0.1:8999'; Write-Output '  -> 成功開啟 http://127.0.0.1:8999' } else { Write-Output ('  -> [警告] Port 8999 尚未回應，請查看 ' + (Join-Path $env:LOG_DIR 'web_ui_stderr.log')); exit 2 }"
if errorlevel 2 (
  echo.
  echo --- 最近錯誤日誌 ^(web_ui_stderr.log^) ---
  if exist "%LOG_DIR%\web_ui_stderr.log" type "%LOG_DIR%\web_ui_stderr.log"
  pause
  exit /b 1
)

echo.
echo 完成！Web UI、Alpha 挖礦與 CryptoBot 已於背景運作，視窗將於 3 秒後自動關閉...
timeout /t 3 /nobreak >nul
exit /b 0
