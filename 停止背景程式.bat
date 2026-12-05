@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 停止背景程式 (Quant BrainMiner & WebUI)
echo ============================================================
echo   正在停止背景挖礦程式與 Web UI ...
echo ============================================================
echo.

rem 自動定位專案根目錄並寫入 watchdog.paused 防止自動重啟
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
if not exist "%REPO_DIR%\web_ui\app.py" set "REPO_DIR=G:\我的雲端硬碟\炒幣"
if exist "%REPO_DIR%\data_persistence" (
    echo paused > "%REPO_DIR%\data_persistence\watchdog.paused"
)

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference = 'SilentlyContinue'; " ^
  "foreach ($t in @('Quant_BrainMiner', 'Quant_WebUI', 'Quant_Watchdog')) { " ^
  "  $task = Get-ScheduledTask -TaskName $t; " ^
  "  if ($task) { Stop-ScheduledTask -TaskName $t; Write-Host ('[排程] 已送出停止指令: ' + $t) } " ^
  "}; " ^
  "Start-Sleep -Seconds 1; " ^
  "$pattern = 'headless_brain_miner|headless_crypto_bot|web_ui[\\/\.](app\.py|server)'; " ^
  "$procs = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match $pattern }; " ^
  "if ($procs) { " ^
  "  foreach ($p in $procs) { " ^
  "    Stop-Process -Id $p.ProcessId -Force; " ^
  "    Write-Host ('[行程] 已終止 PID=' + $p.ProcessId + ' (' + $p.Name + ')') " ^
  "  } " ^
  "} else { " ^
  "  Write-Host '[行程] 目前沒有執行中的 headless_brain_miner 或 web_ui 行程。' " ^
  "}; " ^
  "Start-Sleep -Seconds 1; " ^
  "$remain = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match $pattern }; " ^
  "if ($remain) { " ^
  "  Write-Host '[警告] 仍有殘留行程，請以系統管理員身分再執行一次。' " ^
  "} else { " ^
  "  Write-Host '[完成] 所有背景挖礦與 Web UI 行程皆已完全停止。' " ^
  "}"

echo.
pause
exit /b 0
