# Antigravity Quant Engine (`FDfrankie/getting-rich`)

24/7 雙軌全自動量化研究與交易平台，整合 **WorldQuant BRAIN / IQC 2026 Alpha 工廠** 與 **加密貨幣 USDT-M 永續合約自動化操盤系統**。

> **唯一架構真值與 AI 協作手冊請見 [`GEMINI.md`](./GEMINI.md) 與機器可讀總表 [`PROJECT_MANIFEST.json`](./PROJECT_MANIFEST.json)**。

## 核心狀態摘要（P88–P91）

- **WorldQuant BRAIN / IQC 2026 (`worldquant_brain/`)**：
  - Consultant 11 區域多市場探索（含 `<4 op` Pure-PV1 非美 Pyramid 種子與 `CRYPTO_PV1_NON_US_PYRAMID`）、Bailey & López de Prado DSR（實證 `n_trials=19,972`）、Atom `dataset_id` 自動補全、SuperAlpha Top-10 正交籃（骨架去重 + `<= 5 op` + 缺值 fail-closed）、P89 本地延遲-1 FastExpr 預篩器 (`local_alpha_prescreener.py`) 與 UTC 午夜 429 斷路待機。
  - `.env` / `C:\quant_envs\secrets\.env` 統一設定 `BRAIN_AUTO_SUBMIT_ENABLED=false`（僅採集模擬與歸檔）。
- **加密貨幣 USDT-M (`crypto_trading/`, `portfolio/`)**：
  - 主力 `DonchianTrend4hStrategy`（P78–P88：Garman-Klass 波動率、4h Taker Imbalance、Hurst/CUSUM、Deribit DVOL/週五到期保護、1D 嚴格因果 MTF、Bounded Penalty >= 0.50、急殺 `taker_ioc_crash` 與 `bot_runner` 20% No-Trade Band 防碎單）。
  - `Quant_Watchdog` 依 Prejudge 白名單 (`data_persistence/approved_crypto_profiles.json`) 嚴禁啟動 `REJECT` 策略；最新 Prejudge 實證 `ETHUSDT 4h cta_trend_4h` 獲 **PROMOTE**（`+41.95%`、Sharpe `1.54`、PF `2.02`、`3/3` Folds+）。
- **即時報表目錄 (`data_persistence/`)**：
  - `CRYPTO_STRATEGY_PREJUDGE_REPORT.md` / `approved_crypto_profiles.json`
  - `CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.md`
  - `CRYPTO_PNL_DASHBOARD.md`
  - `PROJECT_CLEANUP_AUDIT.md`
  - `brain_pending_status.json` / `qualified_alpha_formulas_vault.json`

## 常用驗證與報表指令

```powershell
# 1. Prejudge 歷史多折預判
C:\Users\mis\miniconda3\python.exe -B scripts/crypto_strategy_prejudge.py --symbols BTCUSDT ETHUSDT SOLUSDT

# 2. Walk-Forward OOS 回測
C:\Users\mis\miniconda3\python.exe -B scripts/backtest_crypto_usdt_walkforward.py --symbols BTCUSDT ETHUSDT SOLUSDT

# 3. 離線單元測試（PYTHONDONTWRITEBYTECODE=1）
C:\Users\mis\miniconda3\python.exe -B -m pytest tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
```
