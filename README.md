# Antigravity Quant Engine (`FDfrankie/getting-rich`)

24/7 雙軌全自動量化研究與交易平台，整合 **WorldQuant BRAIN / IQC 2026 Alpha 工廠** 與 **加密貨幣 USDT-M P61 頂尖交易員結構模仿引擎（費波那契掛單埋伏 × 經驗貝氏 K 線條件機率 × 浮盈零風險加碼 × 波動率目標動態槓桿 × 跨幣強弱輪動）**。

> **完整架構、資料表、知識庫索引與 AI 協作規範請詳見根目錄 [`GEMINI.md`](./GEMINI.md) 與機器可讀總表 [`PROJECT_MANIFEST.json`](./PROJECT_MANIFEST.json)**。

## 快速狀態總覽（截至 2026-12-04 P81 Dual-Track KB + Safe Pruning + KB v63/v154）

- **知識庫規模**：`crypto_quant_kb_v63.json.gz`（最新加密貨幣量化前沿文獻）+ `worldquant_brain_official_kb_v154_clean_quant.json.gz`（最新 BRAIN Consultant 量化 + 官方知識庫；舊版已安全精簡並保留單一 fallback 於 `BRAIN_官方知識庫與研究紀錄/歷史版本_archive/`）。
- **WorldQuant BRAIN Consultant 升級（P78–P81）**：
  - 完整修復 Bronze-to-Consultant 不相容問題並加入 Session Cookie 持久化、UTC 午夜 429/`persona` 斷路器、Watchdog Crash-Loop 指數退避、動態 30-Pyramid 5:3 插槽配置、SuperAlpha Top-10 正交籃、Peer Lead-Lag / Intraday-Overnight / Options VRP `<5`-op 模板與 Bailey-Lopez de Prado DSR 排序閘門。
  - **行動計畫輸出**：`scripts/build_consultant_action_plans.py` 產生 `data_persistence/consultant_reserve_port_plan.json`（206 顆待活化階梯 / 104 顆 Power Pool / 100 筆跨區移植任務）與 `data_persistence/consultant_pyramid_and_superalpha_plan.json`（30 Pyramid 缺口與 12 顆正交 SuperAlpha 選股組合）。
  - `.env` 目前設為 `BRAIN_AUTO_SUBMIT_ENABLED=false`（僅採集與模擬測試，絕不未經允許自動提交）。
- **加密貨幣核心策略（P61–P77 + V129）**：
  - `FibCondProbKLineStrategy`（P61–P77）：費波那契 0.618/0.382 掛單埋伏（Maker）+ 10 種 SPA 驗證 K 線 + 經驗貝氏條件機率 + 保本鎖後浮盈加碼 + 0.75x–2.75x 波動率目標槓桿 + 跨幣種相對強度輪動 + 15m Quarter-Hour OFI + 瀑布後降倉 + V129-R9 Rough-Vol 跳躍聚類 / Hurst 持續性 + P66 BRAIN 短週期均值回歸因子 + P72 VPIN+TFI 逆向毒流防護 + P73/P74 Price-Duration 強度縮放與 24 根死盤阻斷 + 6.0x 淨成本門檻 + P75 `TOP_LS_ZSCORE` 大戶擁擠反向縮放 + **P76 `3.0x ATR` 極端軋空／瀑布 V 轉防護** + **P77 `±12 bps` 淨正報酬保本鎖**；實盤預設 **`BTC/USDT`（5m）+ `SOL/USDT`（3m）**。
  - **最新 Walk-Forward OOS 驗證**：`SOLUSDT 3m`（**PASS**，Win `85.3%`、Net **+5.38%**、Sharpe **9.25**、PF `3.61`、MaxDD `0.82%`）；`BTCUSDT 5m`（**PASS**，Win `74.4%`、Net **+3.23%**、Sharpe **4.84**、PF `1.60`、MaxDD `1.46%`）。
- **WorldQuant BRAIN 狀態**：顧問保留庫保護 **137 顆**高分 Alpha；P60/P63/P64 已修復 3 槽 429 限流、900s 輪詢逾時、`univ1` 單位不相容與裸 400/403 誤刪問題；目前 `.env` 與 GitHub Workflow 皆設為 `BRAIN_AUTO_SUBMIT_ENABLED=false`（已達 Gold 準備進合約，暫停自動送出）。
- **G 槽報表索引（供所有人與 AI 檢視）**：
  - `data_persistence/CRYPTO_STRATEGY_PREJUDGE_REPORT.md`：P66 加密貨幣多折歷史預判與 `PROMOTE`/`PAPER_ONLY`/`REJECT` 評等報表
  - `data_persistence/CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.md`：加密貨幣 Walk-Forward OOS 回測報表
  - `data_persistence/CRYPTO_PNL_DASHBOARD.md`：加密貨幣即時盈虧與持倉儀表板
  - `data_persistence/brain_pending_status.json`：WorldQuant BRAIN 候選池與保留庫即時遙測

## 常用指令速查

```powershell
# 1. 執行 P66 BRAIN 式歷史多折策略預判（先於過去資料判定 PROMOTE/REJECT）
C:\Users\mis\miniconda3\python.exe scripts/crypto_strategy_prejudge.py --symbols BTCUSDT ETHUSDT SOLUSDT

# 2. 執行真實 Binance USDT-M Walk-Forward OOS 對決回測（注意：幣種以空白分隔）
C:\Users\mis\miniconda3\python.exe scripts/backtest_crypto_usdt_walkforward.py --symbols BTCUSDT ETHUSDT SOLUSDT

# 3. 執行 P60–P81 核心回歸單元測試
C:\Users\mis\miniconda3\python.exe -m pytest -q tests/test_p81_kb_dual_track_and_repo_manifest.py tests/test_p80_watchdog_backoff_and_dynamic_pyramid.py tests/test_p79_auth_429_hardening.py tests/test_p79_consultant_master_upgrade.py tests/test_p60_alpha_quality_and_crypto_upgrade.py tests/test_p61_fib_condprob_kline_and_docs.py tests/test_p62_ambush_hold_and_all_in_one.py tests/test_p63_official_dataset_operator_utilization.py tests/test_p64_v109_dual_track_upgrade.py tests/test_p65_crypto_live_fib_parity.py tests/test_p66_brain_alpha_crypto_and_prejudge.py tests/test_p67_live_parity_and_event_funnel.py tests/test_p68_paper_state_persistence.py tests/test_p70_process_detection_and_clean_warnings.py tests/test_p71_fast_lazy_bot_startup.py tests/test_p72_kb_vpin_and_live_parity.py tests/test_p73_price_duration_and_paper_stop_parity.py tests/test_p74_fee_hurdle_and_timestamp_parity.py tests/test_p75_ls_crowding_and_restart_state_parity.py tests/test_p76_squeeze_reversal_guard.py tests/test_p77_net_positive_breakeven_lock.py tests/test_p78_consultant_multiregion_rules.py
```
