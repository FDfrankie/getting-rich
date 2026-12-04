# GEMINI.md — Antigravity Quant Engine 全專案架構、研究知識庫與 AI 協作終極手冊

> **最後更新**：2026-12-05 04:55:00+08:00（整合至 **P86/P87 Crypto Profitability Engine & Strictly Causal MTF (`1D/4H/1H`) + Prejudge 白名單路由 + Full Offline Remediation (P85)**；`approved_crypto_profiles.json` 嚴禁 `REJECT` 策略）  
> **GitHub 倉庫**：`FDfrankie/getting-rich`（本機同步路徑：`G:\我的雲端硬碟\炒幣`）  
> **適用對象**：所有 AI 模型（Gemini、Claude、GPT、Antigravity Agent）與人類量化工程師。閱讀本檔即可 100% 掌握專案目錄、資料庫結構、交易風控、WorldQuant BRAIN 挖礦與送出鐵律、頂尖交易員結構模仿加密貨幣引擎以及 Windows 排程維運規範。

## 一、專案定位與雙軌核心目標

本專案是一套 **24/7 雙軌全自動量化研究與交易平台**，由兩大完全解耦、各自獨立閉環的子系統構成：

1. **Track A — 加密貨幣 USDT-M 永續合約自動化操盤系統 (`crypto_trading/`, `portfolio/`)**
   - 標的：`BTC/USDT`、`ETH/USDT`、`SOL/USDT`（支援 Binance Testnet / Demo、Bitunix Live、Local Paper）。
   - **已驗證 Walk-Forward 基準**：`CondProb_MTF_KLine_3m_Maker`（BTCUSDT 3m Maker）在同期大盤暴跌 `-19.86%` 下達成 **77.59% 勝率、+1.657% 淨報酬、Profit Factor 1.469、年化 Sharpe 2.965、MaxDD 1.60%**；同策略改用 Taker（5.0 bps）立刻虧損 `-4.159% / Sharpe -8.27`。
   - **P61 旗艦「頂尖交易員結構模仿」引擎 (`crypto_trading/strategies/fib_condprob_kline_strategy.py`)**：
     1. **費波那契 0.618 / 0.382 提前掛單埋伏（Resting Maker Limit Ambush）**：於大時框順勢回撤位提前掛 Maker 限價單，實現 **0 滑價 + 純 Maker 費率（1.8–2.0 bps）** 成交。
     2. **10 種 SPA 檢定驗證 K 線微結構型態 + 經驗貝氏條件機率**：嚴格因果擴張視窗 Beta-Binomial 更新 `P(Win | Pattern, Fib_Zone, HTF_Regime)`，強制 `EV_bps >= 3.5 × 往返手續費`。
     3. **保本鎖後浮盈零風險加碼（Profit-Locked Pyramiding）+ 波動率目標動態槓桿（0.75x–2.75x）**：第一倉浮盈 >= 1.6×ATR 鎖住保本後才允許加碼 +50%，且帳面回撤 >= 4% 自動降槓桿 0.65×。
     4. **跨幣種相對強度輪動（Relative Strength Rotation）**：對比 BTC 48 根 K 線相對強度，強勢領漲幣放大多單、弱勢落後幣放大空單。

2. **Track B — WorldQuant BRAIN / IQC 2026 自動 Alpha 工廠 (`worldquant_brain/`)**
   - 24/7 無頭背景挖礦 (`scripts/headless_brain_miner.py`)，涵蓋自動資料集探索、MCTS/結構變異、官方 API 模擬、自我相關性檢查、逆序送出與顧問級高分 Alpha 保護庫。
   - **嚴格研究範圍**：僅限硬核量化金融（資產定價、市場微結構、衍生品定價、統計套利、量化 ML/AI、另類數據、交易執行與 QuantOps），嚴禁無關微產業雜訊。

## 二、專案目錄地圖（供所有模型快速定位）

```text
G:\我的雲端硬碟\炒幣\
├── PROJECT_MANIFEST.json                          # ★ AI 單一機器可讀真值清單 (< 8 KB)
├── GEMINI.md                                      # ★ 本檔：全專案 AI 協作架構手冊（唯一權威入口）
├── README.md                                      # 專案快速上手與常用指令總覽
├── worldquant_brain/                              # WorldQuant BRAIN / IQC 2026 核心模組
│   ├── brain_client.py                            # 官方 API 客戶端、Session 池重置(P60)、Cookie/429 UTC 斷路器(P79)、DSR/Persona 防護(P80-P81)
│   ├── multi_sim_client.py                        # 全域 Bronze 3 槽 / Consultant 8 槽、2s 節流鎖(P60)、QUICK/FULL 切換
│   ├── alpha_miner.py / alpha_template_expander.py # 連續挖礦引擎、V108/V154 研究種子、Peer Lead-Lag / Intraday-Overnight / Options VRP `<5`-op 模板(P81)
│   ├── consultant_rules.py                        # P78–P81 Consultant 多區域、30-Pyramid 5:3 動態配置、SuperAlpha Top-10 正交籃、DSR 決勝
│   ├── kb_v154_alpha_seeds.py                     # P79-v2/P81 KB v154 量化金融研究種子（28 顆 0-error `<5` op 驗證）
│   ├── alpha_vault.py / canonical_ast.py          # SQLite Alpha 倉庫（含 region 欄位遷移）、原子 JSON 匯出與 AST 結構雜湊
│   ├── pre_submission_gate.py / iqc_scoring.py    # 官方提交硬門檻、P80 Rollout/4-Gate、P81 Bailey & Lopez de Prado DSR 閘門
│   ├── local_alpha_prescreener.py                 # P89 嚴格延遲-1 本地 FastExpr 評估與自相關預篩器
│   └── sqlite_resilience.py                       # Windows Drive 鎖定隔離與安全重試連線
├── crypto_trading/                                # 加密貨幣自動化交易引擎
│   ├── bot_runner.py                              # CryptoTradingBot（P81/P88 per-bar `taker_ioc_crash` vs Maker 回撤限價掛單）
│   ├── derivatives_data_loader.py                 # 因果衍生品載入 + P81 雙向欄位別名正規化 (FUNDING_RATE_8H <-> funding_rate)
│   ├── mtf_structure.py                           # P87 嚴格因果多時框 1D/4H/1H 結構對齊、S/R 防撞牆與 RSI 背離濾網
│   ├── meta_labeling.py                           # Triple-Barrier + P81 4h CTA 因果 Meta-Labeling (`crypto_ppo` 已標記 ARCHIVED)
│   ├── multi_symbol_runner.py                     # MultiSymbolBotManager 多幣種並行與組合風控
│   ├── settings.py / instruments.py               # TradingMode 驗證、8 幣種精確規格與 `OrderExecutionService` 動態精度解析（P81-Final）
│   └── strategies/
│       ├── donchian_trend_4h_strategy.py          # ★ P78–P88 主力 4h CTA (GK波動率 + Vol Squeeze + Bounded Penalty>=0.50 + Fast-Crash `taker_ioc_crash` + 4h Taker + Hurst/CUSUM + 週末降載 + Deribit DVOL + 1D MTF + Meta-Prob)
│       ├── regime_adaptive_router.py              # ★ P86 因果 Regime-Adaptive 雙引擎路由 (`ER/Hurst` TREND/CHOP 切換 + CrossSectional/Carry 中性籃)
│       ├── fib_condprob_kline_strategy.py         # ★ P61 費波那契埋伏 + 經驗貝氏 K 線 + 浮盈加碼 + 強弱輪動引擎
│       ├── conditional_prob_rl_strategy.py        # Walk-Forward 過關 3m 條件機率引擎 (Sharpe 2.965)
│       ├── institutional_alpha_router.py          # 機構多策略路由引擎 (3m MakerBNB Sharpe 1.696)
│       ├── perp_carry_basis_strategy.py           # 已標記 ARCHIVED / DO_NOT_DEPLOY (P88 審計凍結)
│       └── momentum_breakout.py                   # 舊版基準策略（實盤停用，僅供介面繼承）
├── portfolio/
│   ├── risk_allocator.py                          # 組合層級槓桿、Conformal 97.5% VaR 與 HRP 相關性折扣控制
│   └── multi_engine_allocator.py                  # P90 多引擎組合最佳化與閒置資金 Carry 評估
├── data_persistence/                              # 雲端同步遙測與快照目錄（非熱寫入 DB 本體）
│   ├── brain_pending_status.json / qualified_alpha_formulas_vault.json
│   ├── crypto_pnl_status.json / CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.*
│   ├── headless_miner*.log / headless_crypto_bot*.log / watchdog_audit.log
│   └── state_paths.py                             # 自動將熱寫入 SQLite 導向 C:\quant_envs\state\
├── scripts/                                       # 24/7 背景服務、回測與雲端同步腳本
│   ├── headless_brain_miner.py / headless_crypto_bot.py / watchdog_check.ps1
│   ├── export_crypto_pnl_to_drive.py / backtest_crypto_usdt_walkforward.py
│   └── archive_zips/                              # 已應用並封存之歷史 p*.zip 升級包
├── tests/                                         # 離線 pytest / unittest 自動化驗證套件
└── BRAIN_官方知識庫與研究紀錄/                      # Google Drive ID: 1kTr0HW48m6aQmL7SUECLj4BQ9F4RfmT8
    ├── crypto_quant_kb_v63.json.gz                # ★ 最新版加密貨幣量化前沿知識庫 (由 crypto_quant_kb_v13.json -> v57 -> v63 演進；舊版已歸檔至 歷史版本_archive/)
    ├── worldquant_brain_official_kb_v154_clean_quant.json.gz # ★ 最新版硬核量化 + Consultant 官方知識庫 (由 worldquant_brain_official_kb_v103_clean_quant.json.gz -> v148 -> v154 演進)
    ├── 歷史版本_archive/                          # 已歸檔之舊版 KB 快照與日期備份 (含 v57 / v148 等)
    ├── WorldQuant BRAIN 官方指南與 Alpha 研究知識庫 (Google Doc, 135 章)
    └── 加密貨幣量化研究與 1m/3m 實戰知識庫 (Google Doc, 12 節)
```

## 三、SQLite 持久化與雲端鎖定隔離架構

- **熱寫入本機路徑**：`C:\quant_envs\state\alpha_vault.db` 與 `C:\quant_envs\state\system_state.db`（由 `data_persistence/state_paths.py` 自動導向）。
- **嚴禁直接於 Google Drive 掛載路徑對 SQLite 進行高頻寫入**：所有雲端鏡像一律透過 `sqlite3.backup()` 或原子暫存檔 `os.replace()` 定期回寫至 `data_persistence/`，杜絕 `database is locked`。
- **核心資料表（16 表架構）**：嚴禁將 `*.db*`、`.env`、`*.pkl` 納入 Git 版本控制。

## 四、WorldQuant BRAIN 送出政策與 P60–P79-v2 關鍵護欄

1. **Bronze vs Consultant 雙模式護欄（已修復 9 項相容性缺口）**：
   - **Bronze 模式 (`BRAIN_CONSULTANT_MODE=false`)**：維持 `worst_first` 逆序送出、每日上限 `2` 顆、Multi-Sim 3 槽與 `CONSULTANT_RESERVE` 保護（`Sharpe >= 1.50` / `Fitness >= 1.20`）。
   - **Consultant 模式 (`BRAIN_CONSULTANT_MODE=true`)**：
     - 啟用 **11 區域多市場輪動**（`USA, GLB, EUR, ASI, JPN, CHN, IND, KOR, TWN, HKG, DEU`；`ASIA/JPN/IND` 等自動強制 `maxTrade="ON"`；注意 `.env` `BRAIN_REGIONS` 若出現 `JN` 應為 `JPN`）。
     - **Value Factor 嚴格驗證 (`two_stage_funnel.py` / `brain_client.py`)**：D1 `Sharpe >= 1.58`、`Fitness >= 1.00`、`Turnover <= 0.30`（`IND <= 0.40`）、`Margin >= 5 bps`；介於 `1.25–1.58` 或換手 `0.30–0.70` 者自動導入 Stage-2 `NEAR_MISS` 壓縮修復。
     - **Stage-1 `QUICK` / Stage-2 `FULL`**（`apply_consultant_quick_mode`）與 **8 槽並發 / `4` 顆/日 `cluster_ladder` 送出上限**；Power Pool 本地自相關閾值 `< 0.50`、Regular `< 0.70`（依 `region` 分區比對）。
     - **429 `BIOMETRICS_THROTTLED` / `persona` 斷路器、Cookie 持久化與 Watchdog 指數退避**：
       - 已移除 `.github/workflows/brain_miner.yml` 雲端每小時 Cron（與 `crypto_and_taiwan_cron.yml` 每小時幣圈 Cron），改為僅手動 `workflow_dispatch`，杜絕美國 Runner 與台北本機跨 IP 互搶導致 429 / Biometrics 封鎖。
       - 選配 `ALERT_WEBHOOK_URL`（`notifications/alert_manager.py` `notify_alert()`）已接入 `BrainClient` 429/Persona 斷路、`PortfolioRiskAllocator` 停機/回撤與 `Quant_Watchdog` Crash-Loop 退避；`qualified_alpha_formulas_vault.json` 統一僅保留 `data_persistence/` 單一正本。
       - `brain_client.py` 將 Session Cookies 原子持久化至 `C:\quant_envs\state\brain_session_cookies.json`，登入前先探測輕量 `GET /users/self`（通過即完全跳過 `POST /authentication`）。
       - 跨行程 Auth 狀態鎖 (`C:\quant_envs\state\brain_auth_state.json`) 強制每日預設最多 `8` 次登入 (`BRAIN_MAX_DAILY_AUTH_ATTEMPTS`) 與 `120s` 冷卻；遇 HTTP `429`、`BIOMETRICS_THROTTLED` 或 `401/403 WWW-Authenticate: persona` 立即寫入 `biometrics_required` 與 `auth_429_blocked_until_utc = 次日 UTC 00:05:00Z` 並拋出 `AuthDailyLimitError`。
       - `headless_brain_miner.py` 遇 `AuthDailyLimitError` 改為 `wait_in_auth_standby()` 30 分鐘心跳待機；`scripts/watchdog_check.ps1` 亦檢查 `brain_auth_state.json`（冷卻期直接 `SKIPPED`）並對 20 分鐘內 >= 3 次重啟實施 `30m -> 60m -> 120m` Crash-Loop 指數退避（狀態存於 `C:\quant_envs\state\watchdog_restart_state.json`）。
     - **P80 動態 30-Pyramid 5:3 插槽配置、漸進式放行與 SuperAlpha Top-10 籃子 (`consultant_rules.py` / `pre_submission_gate.py`)**：
       - `compute_dynamic_slot_allocation()` 依 `Region × Category` 即時缺口，將 8 槽動態分配為 **5 槽探索（~62.5%，優先低擁擠非美市場 `EUR/ASI/IND/TWN/KOR/GLB/HKG/JPN`）+ 3 槽 Stage-2 `FULL` 修復與跨區移植（~37.5%）**。
       - **漸進式送出放行與 4-Gate 過擬合預檢**：選配 `BRAIN_ROLLOUT_DAILY_CAP` 可安全限縮每日有效配額 `min(預設上限, rollout_cap)`；所有 `consultant_reserve` 活化候選均須通過 4 關 Overfit Probe 檢核。
       - **SuperAlpha Top-10 正交選股籃**：`assemble_superalpha_candidate_basket()`（輸出至 `data_persistence/superalpha_basket_plan.json`）嚴控兩兩相關係數 `< 0.45` 並最大化跨區與跨領域多樣性。
2. **Reserve 活化、跨區移植與 Pyramid / SuperAlpha 行動計畫 (`scripts/build_consultant_action_plans.py`)**：
   - 彙整 `consultant_retest_master_vault.json`（1,579 顆）與本地 Vault 生成 `data_persistence/consultant_reserve_port_plan.json`（`206` 顆可活化階梯、`104` 顆符合 Power Pool、`100` 筆 10 家族×10 區域跨區 `QUICK` 移植任務）與 `data_persistence/consultant_pyramid_and_superalpha_plan.json`（`30` 座 Pyramid 缺口追趕、`12` 顆正交 SuperAlpha 元件、Top-10 過擬合探針）。
   - **送出開關嚴格尊重 `.env` (`BRAIN_AUTO_SUBMIT_ENABLED=false`)**：啟動時僅當 `auto_submit=true` 才將 Reserve 排入待送出佇列，否則僅執行跨區移植與探索模擬。
3. **P60 並發、連線與品質護欄**：
   - `multi_sim_client.py` 採用 `BoundedSemaphore`（Bronze 3 槽 / Consultant 8 槽）與 2s 全域 POST 節流鎖；`brain_client.py` TLS Socket 自動重置；封殺巢狀 `ts_decay_linear(...)` 與非數值中繼欄位；所有 `V154_KB_SURVEY_ALPHA_SEEDS`（25 顆）皆通過 `lint_fastexpr` 與 `< 5` op 驗證。

## 五、加密貨幣操盤獲利核心與 P65–P77 策略切換規範

- **實盤晉升硬門檻 (`backtest_crypto_usdt_walkforward.py`)**：`net_return > 0`、`Sharpe >= 1.00`、`Profit Factor >= 1.25`、`MaxDD <= 15.0%`、`Trades >= 15`（採嚴格 2bps 穿透 Maker 成交模型；最新實證 `SOLUSDT 3m +5.38% / Sharpe 9.25 / PF 3.61 / MaxDD 0.82%`、`BTCUSDT 5m +3.23% / Sharpe 4.84 / PF 1.60 / MaxDD 1.46%`）。
- **環境變數切換 (`CRYPTO_STRATEGY_PROFILE`)**：
   - `cta_trend_4h`（P78–P87 4h CTA Maker Pullback 引擎；只讀 `BTC/USDT 4h` Lead-Lag 基準，**Watchdog 改依 `approved_crypto_profiles.json` 白名單動態啟動**，自動排除 `REJECT` 如 `SOLUSDT 4h`；Watchdog 600s PnL 同步防寫競爭）。
   - `regime_adaptive` / `regime_adaptive_router`：P86 因果 `ER(20)/Hurst(64)` 雙引擎路由（`TREND` 走 `DonchianTrend4hStrategy`，`CHOP` 走 `FibCondProbKLineStrategy`，支援 6–8 幣種 Carry/Cross-Sectional 中性配置）。
   - `fib_condprob_3m` / `fib_condprob_5m` / `elite_fib_3m`：P61–P77 頂尖交易員結構模仿引擎（15s 輪詢；費波那契埋伏 + 貝氏 K 線 + 保本浮盈加碼 + 2.75x 波動率目標槓桿 + 跨幣強弱輪動 + 15m Quarter-Hour OFI + 瀑布後降倉護欄 + P66 BRAIN 短週期反轉 Alpha + P72 VPIN+TFI 逆向毒流防護 + P73/P74 Price-Duration 強度縮放與 24 根死盤阻斷 + 6.0x 淨成本門檻 + P75 `TOP_LS_ZSCORE` 大戶擁擠反向縮放 + **P76 `3.0x ATR` 極端軋空／瀑布 V 轉防護** + **P77 `±12 bps` 淨正報酬保本鎖**）。
   - `condprob_3m`：舊版 3m 條件機率引擎（Prejudge 實證 `ETHUSDT 3m` 獲 `PROMOTE`）。
   - `institutional_3m`：多因子機構路由版。
- **G 槽即時報告（所有 AI 可直接檢視）**：
  - 加密貨幣 Walk-Forward OOS 回測：`data_persistence/CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.md`（及 `.json`）
  - 加密貨幣多折歷史預判報告：`data_persistence/CRYPTO_STRATEGY_PREJUDGE_REPORT.md`（及 `.json` + `approved_crypto_profiles.json` 白名單）
  - 加密貨幣即時盈虧儀表板：`data_persistence/CRYPTO_PNL_DASHBOARD.md`（及 `crypto_pnl_status.json`）
  - BRAIN Alpha 狀態與保留庫：`data_persistence/brain_pending_status.json`、`data_persistence/qualified_alpha_formulas_vault.json`
- **BRAIN 送出凍結狀態（2026-11-30）**：`.env` 與 `.github/workflows/brain_miner.yml` 皆設為 `BRAIN_AUTO_SUBMIT_ENABLED=false`（已達 Gold 準備進合約，暫停自動送出 Alpha，僅持續挖礦歸檔）。

4. **P88–P90 目標導向與組合/預篩護欄（自原 `docs/` 合併精華）**：
   - **Objective-Aware Alpha Lane 預設配比**：`RETURN 30% / SHARPE 30% / CAPACITY 15% / BALANCED 25%`（隨機探索 `<= 10%`），高換手須區分有效週轉率，禁止僅以統一拉高 Decay 壓抑有效 Alpha；所有送出仍受官方硬閘門節制。
   - **P88–P90 模組**：`worldquant_brain/local_alpha_prescreener.py`（嚴格 delay-1 本地 FastExpr 評估 + 自相關預篩）與 `portfolio/multi_engine_allocator.py`（多引擎權重配置 + 閒置資金 Carry 評估）。

## 六、Windows 排程、測試與安全重啟鐵律

1. **推送前測試（必須 100% 通過；2026-11-29 起標準直譯器為 miniconda，`C:\quant_envs\antigravity` 與 `G:\.quant_envs` 均不存在，排程亦已改用此直譯器）**：
   `C:\Users\mis\miniconda3\python.exe -m pytest -q tests/test_p91_audit_remediation.py tests/test_p88_p90_master.py tests/test_p86_crypto_profitability_engine.py tests/test_mtf_structure.py tests/test_p85_wave1_brain_and_isolation.py tests/test_p85_wave2_crypto_exec_risk_math.py tests/test_p85_wave3_sqlite_webui_stocks_ci.py tests/test_p83_full_corpus_quant_weapons.py tests/test_p82_deep_logic_bugfixes.py tests/test_p81_final_closure.py tests/test_p81_hotfix_ci_and_alerts.py tests/test_p81_kb_dual_track_and_repo_manifest.py tests/test_p80_watchdog_backoff_and_dynamic_pyramid.py tests/test_p79_auth_429_hardening.py tests/test_p79_consultant_master_upgrade.py tests/test_p60_alpha_quality_and_crypto_upgrade.py tests/test_p61_fib_condprob_kline_and_docs.py tests/test_p62_ambush_hold_and_all_in_one.py tests/test_p63_official_dataset_operator_utilization.py tests/test_p64_v109_dual_track_upgrade.py tests/test_p65_crypto_live_fib_parity.py tests/test_p66_brain_alpha_crypto_and_prejudge.py tests/test_p67_live_parity_and_event_funnel.py tests/test_p68_paper_state_persistence.py tests/test_p70_process_detection_and_clean_warnings.py tests/test_p71_fast_lazy_bot_startup.py tests/test_p72_kb_vpin_and_live_parity.py tests/test_p73_price_duration_and_paper_stop_parity.py tests/test_p74_fee_hurdle_and_timestamp_parity.py tests/test_p75_ls_crowding_and_restart_state_parity.py tests/test_p76_squeeze_reversal_guard.py tests/test_p77_net_positive_breakeven_lock.py tests/test_p78_consultant_multiregion_rules.py`
2. **Git 提交規範**：永遠顯式指定 `git add <files...>`，嚴禁 `git add -A` 或 `git add .`。
3. **乾淨重啟規範（僅在 `git push origin main` 成功後執行）**：
   ```powershell
   Stop-ScheduledTask -TaskName "Quant_BrainMiner" -ErrorAction SilentlyContinue
   Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*headless_brain_miner*" -or $_.CommandLine -like "*headless_crypto_bot*" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
   Start-Sleep 2
   Start-ScheduledTask -TaskName "Quant_BrainMiner"
   Enable-ScheduledTask -TaskName "Quant_Watchdog" -ErrorAction SilentlyContinue | Out-Null
   Start-ScheduledTask -TaskName "Quant_Watchdog" -ErrorAction SilentlyContinue
   Start-Sleep 4
   Get-ScheduledTask -TaskName "Quant_*" | Select-Object TaskName, State
   Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like "*headless_brain_miner*" -or $_.CommandLine -like "*headless_crypto_bot*" } | Select-Object ProcessId, CreationDate, CommandLine
   ```
