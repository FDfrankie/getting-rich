@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
cd /d "%REPO_DIR%"
title Antigravity Quant Platform (Port 8999)

set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "BRAIN_DISABLE_WEB_UI_MINER=true"
set "CRYPTO_DISABLE_WEB_UI_BOT=true"
if not defined QUANT_LOCAL_STATE_DIR set "QUANT_LOCAL_STATE_DIR=C:\quant_envs\state"
if not defined QUANT_LOCAL_RUNTIME_DIR set "QUANT_LOCAL_RUNTIME_DIR=C:\quant_envs\runtime"

if not exist "%REPO_DIR%\web_ui\app.py" (
    echo [錯誤] 找不到 web_ui\app.py（請確認 Google Drive G 槽已掛載完成）：%REPO_DIR%
    pause
    exit /b 1
)

set "VENV_PY=C:\quant_envs\antigravity\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=%REPO_DIR%\..\.quant_envs\antigravity\Scripts\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=%USERPROFILE%\miniconda3\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=C:\Users\mis\miniconda3\python.exe"
if not exist "%VENV_PY%" set "VENV_PY=%REPO_DIR%\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    for /f "delims=" %%I in ('where python.exe 2^>nul') do if not defined FOUND_PY set "FOUND_PY=%%I"
    if defined FOUND_PY set "VENV_PY=%FOUND_PY%"
)
if not exist "%VENV_PY%" (
    echo [錯誤] 找不到可用的 Python 直譯器！
    pause
    exit /b 1
)

if "%~1"=="" (
    if exist "%REPO_DIR%\data_persistence\watchdog.paused" del /f /q "%REPO_DIR%\data_persistence\watchdog.paused" >nul 2>&1
)

netstat -ano | findstr /R /C:":8999 .*LISTENING" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [INFO] Antigravity Quant Web UI 已在 Port 8999 執行中。
    if "%~1"=="" start http://127.0.0.1:8999
    exit /b 0
)

echo Starting Antigravity Quant Web UI on http://127.0.0.1:8999 ...
if /I not "%~1"=="--watchdog" if /I not "%~1"=="--no-browser" (
    start "" cmd /c "timeout /t 5 /nobreak >nul & start http://127.0.0.1:8999"
)

:SERVER_LOOP
netstat -ano | findstr /R /C:":8999 .*LISTENING" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [INFO] Port 8999 已被其他程序使用，略過重複啟動。
    exit /b 0
)
"%VENV_PY%" -B -u web_ui\app.py
if exist "%REPO_DIR%\data_persistence\watchdog.paused" (
    echo [INFO] 偵測到 data_persistence\watchdog.paused，停止自動重啟。
    exit /b 0
)
echo [%DATE% %TIME%] web_ui\app.py 已停止 (exit code %ERRORLEVEL%)，3 秒後自動重啟...
timeout /t 3 /nobreak >nul
goto SERVER_LOOP
