@echo off
chcp 65001 >nul
setlocal EnableExtensions
title 加密貨幣即時盈虧狀態
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$f = Join-Path $env:REPO_DIR 'data_persistence\crypto_pnl_status.json'; " ^
  "$run = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'headless_crypto_bot\.py' }; " ^
  "Write-Host '============================================================'; " ^
  "if ($run) { Write-Host '  背景狀態: 執行中 (RUNNING)' -ForegroundColor Green } else { Write-Host '  背景狀態: 未執行 (STOPPED)' -ForegroundColor Yellow }; " ^
  "if (Test-Path $f) { " ^
  "  $d = Get-Content $f -Raw -Encoding UTF8 | ConvertFrom-Json; " ^
  "  Write-Host \"  交易模式: $($d.trading_mode) | 更新時間(台北): $($d.updated_at_taipei)\"; " ^
  "  Write-Host \"  帳戶淨值: $($d.exchange.total_equity_usdt) USDT | 可用餘額: $($d.exchange.free_balance_usdt) USDT\"; " ^
  "  $pnl = [double]($d.sqlite.realized_pnl_usdt); $sign = if ($pnl -ge 0) { '+' } else { '' }; " ^
  "  Write-Host \"  已實現損益: $sign$pnl USDT (總平倉: $($d.sqlite.total_closes) 筆 / 勝率: $($d.sqlite.win_rate_pct)%)\" -ForegroundColor Cyan; " ^
  "  Write-Host '------------------------------------------------------------'; " ^
  "  if ($d.sqlite.recent_closes) { $d.sqlite.recent_closes | Select-Object -First 5 | Format-Table timestamp, symbol, action, price, amount, pnl_usdt -AutoSize }; " ^
  "} else { " ^
  "  Write-Host '  尚未找到 data_persistence\crypto_pnl_status.json（請先啟動 Quant_CryptoBot）' " ^
  "}; " ^
  "Write-Host '============================================================'"
pause
