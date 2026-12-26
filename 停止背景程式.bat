@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 停止背景程式 (Quant BrainMiner, CryptoBot, LINE & WebUI)
echo ============================================================
echo   正在停止全部背景挖礦、交易、LINE 與 Web UI 程式 ...
echo ============================================================
echo.

rem 自動定位專案根目錄並寫入 watchdog.paused 防止自動重啟
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
if exist "%REPO_DIR%\data_persistence" (
    echo paused > "%REPO_DIR%\data_persistence\watchdog.paused"
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); $ErrorActionPreference = 'SilentlyContinue'; foreach ($t in @('Quant_Watchdog', 'Quant_BrainMiner', 'Quant_CryptoBot', 'Quant_WebUI', 'Quant_LineWebhook', 'Quant_LineTunnel')) { $task = Get-ScheduledTask -TaskName $t; if ($task) { Stop-ScheduledTask -TaskName $t; Write-Host ('[排程] 已送出停止指令: ' + $t) } }; Start-Sleep -Seconds 1; $pyPattern = 'headless_brain_miner|headless_crypto_bot|web_ui[\\/\.](app\.py|server)|line_webhook_server|line_tunnel_runner|line_ops_cli|labs_ocr_bridge'; $procs = @(Get-CimInstance Win32_Process | Where-Object { ($_.Name -like 'python*' -and $_.CommandLine -match $pyPattern) -or ($_.Name -like 'wscript*' -and $_.CommandLine -match 'silent_run\.vbs') -or ($_.Name -like 'cloudflared*' -and $_.CommandLine -match '127\.0\.0\.1:8788') -or ($_.Name -like 'ssh*' -and $_.CommandLine -match '127\.0\.0\.1:8788') }); if ($procs.Count -gt 0) { foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force; Write-Host ('[行程] 已終止 PID=' + $p.ProcessId + ' (' + $p.Name + ')') } } else { Write-Host '[行程] 目前沒有執行中的背景行程。' }; Start-Sleep -Seconds 1; $remain = @(Get-CimInstance Win32_Process | Where-Object { ($_.Name -like 'python*' -and $_.CommandLine -match $pyPattern) -or ($_.Name -like 'cloudflared*' -and $_.CommandLine -match '127\.0\.0\.1:8788') -or ($_.Name -like 'ssh*' -and $_.CommandLine -match '127\.0\.0\.1:8788') }); if ($remain.Count -gt 0) { Write-Host '[警告] 仍有殘留行程，請以系統管理員身分再執行一次。' -ForegroundColor Yellow } else { Write-Host '[完成] 所有背景挖礦、CryptoBot、LINE、OCR 與 Web UI 行程皆已完全停止。' -ForegroundColor Green }"

echo.
pause
exit /b 0
