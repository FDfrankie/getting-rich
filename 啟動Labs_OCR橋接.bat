@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem P275_LABS_OCR_LAUNCHER_V1
rem 自動定位專案根目錄
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"

if not exist "%REPO_DIR%\scripts\labs_ocr_bridge.py" (
    echo [錯誤] 找不到 scripts\labs_ocr_bridge.py（請確認 Google Drive G 槽已掛載完成）：%REPO_DIR%
    pause
    exit /b 1
)

cd /d "%REPO_DIR%"

set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
if not defined QUANT_LOCAL_STATE_DIR set "QUANT_LOCAL_STATE_DIR=C:\quant_envs\state"
if not defined QUANT_LOCAL_RUNTIME_DIR set "QUANT_LOCAL_RUNTIME_DIR=C:\quant_envs\runtime"
set "LOG_DIR=%QUANT_LOCAL_RUNTIME_DIR%\logs"
if not exist "%QUANT_LOCAL_STATE_DIR%" mkdir "%QUANT_LOCAL_STATE_DIR%"
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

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
echo.
echo [Labs OCR] 檢查並於背景啟動 BRAIN Labs OCR 橋接 (labs_ocr_bridge.py)...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); $ps = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'labs_ocr_bridge\.py' }; if (-not $ps) { Start-Process -FilePath $env:PYW -ArgumentList @('-B','-u','scripts\labs_ocr_bridge.py') -WorkingDirectory $env:REPO_DIR -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:LOG_DIR 'labs_ocr_bridge_stdout.log') -RedirectStandardError (Join-Path $env:LOG_DIR 'labs_ocr_bridge_stderr.log') | Out-Null; Start-Sleep -Seconds 2; $chk = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match 'labs_ocr_bridge\.py' }; if ($chk) { Write-Output (' -> 已於背景啟動 labs_ocr_bridge.py (PID: ' + (($chk | Select-Object -ExpandProperty ProcessId) -join ',') + ')') } else { Write-Output (' -> [警告] 啟動後未偵測到進程，請查看 ' + (Join-Path $env:LOG_DIR 'labs_ocr_bridge_stderr.log')) } } else { Write-Output (' -> labs_ocr_bridge.py 已在背景執行中 (PID: ' + (($ps | Select-Object -ExpandProperty ProcessId) -join ',') + ')') }"

echo.
echo 完成！請保持瀏覽器 BRAIN Labs 分頁開啟，視窗將於 3 秒後自動關閉...
timeout /t 3 /nobreak >nul
exit /b 0
