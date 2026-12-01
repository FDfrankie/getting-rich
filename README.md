# Antigravity Quant Engine (`FDfrankie/getting-rich`)

24/7 雙軌全自動量化研究與交易平台，整合 **WorldQuant BRAIN / IQC 2026 Alpha 工廠** 與 **加密貨幣 USDT-M P61 頂尖交易員結構模仿引擎（費波那契掛單埋伏 × 經驗貝氏 K 線條件機率 × 浮盈零風險加碼 × 波動率目標動態槓桿 × 跨幣強弱輪動）**。

> **完整架構、資料表、知識庫索引與 AI 協作規範請詳見根目錄 [`GEMINI.md`](./GEMINI.md)**。

## 快速狀態總覽（截至 2026-12-01 P65 + V129）

- **知識庫規模**：`crypto_quant_kb_v37.json`（**2,391 篇**獨立加密貨幣論文）+ `worldquant_brain_official_kb_v128_clean_quant.json.gz`（**18,509 篇**硬核美股量化論文 + **624 篇**官方文章 = **19,133 筆**，Google Doc **135 章**）。
- **加密貨幣核心策略（P65 + V129 實盤對齊）**：
  - `FibCondProbKLineStrategy`（P61–P65 + V129）：費波那契 0.618/0.382 掛單埋伏（Maker）+ 10 種 SPA 驗證 K 線 + 經驗貝氏條件機率 + 保本鎖後浮盈加碼 + 0.75x–2.75x 波動率目標槓桿 + 跨幣種相對強度輪動 + 15m Quarter-Hour OFI + 瀑布後降倉 + **V129-R9 Rough-Vol 跳躍聚類 / Hurst 持續性濾網**；實盤與 `watchdog_check.ps1` 預設運行 **`BTC/USDT`（5m）+ `SOL/USDT`（3m）**，並採用真實 `TakerBuyBaseVol` 主動買入量、`4.2x ATR` 停利 / `1.6x ATR` 停損。
  - **嚴格 2bps 穿透 Walk-Forward OOS 驗證**：`FibCondProb_Elite_5m_Maker`（BTCUSDT 77.6% 勝率、**+3.94%**、Sharpe **6.02**、MaxDD 2.11%）；`FibCondProb_Elite_3m_Maker`（SOLUSDT 70.7% 勝率、**+3.29%**、Sharpe **4.29**、MaxDD 2.22%；ETHUSDT 71.4% 勝率、**+1.74%**、Sharpe **2.47**、MaxDD 2.42%）。
- **WorldQuant BRAIN 狀態**：顧問保留庫保護 **137 顆**高分 Alpha；P60/P63/P64 已修復 3 槽 429 限流、900s 輪詢逾時、`univ1` 單位不相容與裸 400/403 誤刪問題；目前 `.env` 與 GitHub Workflow 皆設為 `BRAIN_AUTO_SUBMIT_ENABLED=false`（已達 Gold 準備進合約，暫停自動送出）。
- **G 槽報表索引（供所有人與 AI 檢視）**：
  - `data_persistence/CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.md`：加密貨幣 Walk-Forward OOS 回測報表
  - `data_persistence/CRYPTO_PNL_DASHBOARD.md`：加密貨幣即時盈虧與持倉儀表板
  - `data_persistence/brain_pending_status.json`：WorldQuant BRAIN 候選池與保留庫即時遙測

## 常用指令速查

```powershell
# 1. 執行真實 Binance USDT-M Walk-Forward OOS 對決回測（注意：幣種以空白分隔）
C:\Users\mis\miniconda3\python.exe scripts/backtest_crypto_usdt_walkforward.py --symbols BTCUSDT ETHUSDT SOLUSDT

# 2. 執行 P60–P65 核心回歸單元測試
C:\Users\mis\miniconda3\python.exe -m pytest -q tests/test_p60_alpha_quality_and_crypto_upgrade.py tests/test_p62_ambush_hold_and_all_in_one.py tests/test_p63_official_dataset_operator_utilization.py tests/test_p64_v109_dual_track_upgrade.py tests/test_p65_crypto_live_fib_parity.py
```
