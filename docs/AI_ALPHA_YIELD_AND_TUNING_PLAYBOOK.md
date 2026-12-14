# AI Alpha Yield & Tuning Playbook (Mandatory Canonical Contract)

> **MANDATORY FIRST READ** for ALL AI agents (`Antigravity / agy`, `Claude Code`, `Codex`, `Gemini`, 15m Tuner, Hourly Auditor) operating on `FDfrankie/getting-rich`. Encode strictly as **UTF-8 No BOM + LF (`\n`)**. (Ignore/delete any `.gdoc` mirror stub if Google Drive creates one.)

---

## 1. 安全紅線（Non-Negotiable Safety Red Lines）
1. **`.env` 允許直接修改設定，但嚴禁刪除、洩漏或提交進 Git**：可直接讀取與更新工作區 `.env` 及 [`c:\quant_envs\secrets\.env`](file:///c:/quant_envs/secrets/.env) 的參數、旗標或 Token／Cookie，但**絕不可刪除 `.env`、把完整金鑰／密碼印進日誌或報告，或將任何憑證提交／推送至 Git**。
2. **嚴禁刪除本機 SQLite 資料庫與最新知識庫**：不可刪除 `C:\quant_envs\state\*.db`（`alpha_vault.db`、`crypto_testnet.db`、`system_state.db`、`kb_search_index.sqlite`），不可刪除 `BRAIN_官方知識庫與研究紀錄/` 下之最新組合（`v454` 全量底包 + 最新 `v###` 增量包 + `crypto_quant_kb_v67.json.gz`）；亦嚴禁將 `.db` / `.sqlite` 放入雲端同步目錄。
3. **嚴禁強制關閉自動送審**：絕不可將 `BRAIN_AUTO_SUBMIT_ENABLED` 設為 `false`。
4. **嚴禁未經明確批准開啟實盤下單**：絕不可在未獲明確核准時將 `live_order_entry_approved` 設為 `true`。
5. **Windows Task Scheduler 單實例重啟規則**：重啟 `Quant_BrainMiner`、`Quant_CryptoBot`、`Quant_LineWebhook` 或 `Quant_LineTunnel` 前，必須先以 `Get-CimInstance Win32_Process` 依 `CommandLine` 終止所有殘留 `python.exe` 子進程，再啟動排程任務。（註：`p39_golden_baseline_backup_20261123.zip` 已退役，不再列入保護清單。）

---

## 2. 單一資源總地圖（Unified AI Resource Map）
- **本機運行狀態與資料庫（`C:\quant_envs\state\` / `QUANT_LOCAL_STATE_DIR`）**：
  - `C:\quant_envs\state\alpha_vault.db`：已驗證 Alpha 金庫、候選池（`brain_candidate_pool`）、每日送審額度、拒審紀錄（`brain_rejected_alphas`）、相關性快取（`brain_alpha_corr_cache`）、探索回饋庫（`funnel_reference_db`）與 `ai_tuned_ingest_history` 永久去重表。
  - `C:\quant_envs\state\crypto_testnet.db` / `system_state.db`：Crypto Testnet / Live 交易流水、訂單與 Cohort PnL 紀錄。
  - `C:\quant_envs\state\kb_search_index.sqlite`：5-Namespace（`brain`、`crypto`、`catalog`、`vault`、`reports`）FTS5 全量檢索庫（禁止直接打開原始 `.json.gz`，請用 `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`）。
  - `C:\quant_envs\state\brain_pending_status.json`、`brain_miner_cumulative_stats.json`、`line_tunnel_state.json`：常駐程序本機即時遙測快取。
- **運行期匯出回饋（`data_persistence/`）**：
  - `data_persistence/brain_pending_status.json`：待送出佇列、`pyramid_coverage` 金字塔覆蓋缺口、動態配槽與統計快照。
  - `data_persistence/qualified_alpha_formulas_vault.json`：已達標公式完整典藏金庫（含 Consultant Reserve）。
  - `data_persistence/failed_checks_feedback.json`：由 `miner_service.sync_vault_snapshot_to_drive()` 同步產出之近期 `FAILED_CHECKS` / `FAILED_CORR` 與卡住 `> 48h` `PENDING`（含 `RReoNlgn`、`xAl7r1Pn`、`E5mn6LYP`、`Jjo5kqEA` 等）精準死因回饋（含失敗 check 名稱、region、expression、settings、建議對策）。
- **15 分鐘 AI 調參救援池（`ai_tuned_alphas/`）**：
  - 外部 15 分鐘調參批次投遞區（`ai_tuned_batch_*.json`），由 [`worldquant_brain/ai_tuned_pool_loader.py`](../worldquant_brain/ai_tuned_pool_loader.py) 載入並經 [`worldquant_brain/miner_service.py`](../worldquant_brain/miner_service.py) 以 **Priority 0.5** 優先派發 FULL 10Y Multi-Sim（`AI_TUNED_RESCUE` 保護，不經骨架去重丟棄）。
- **知識庫與編譯腳本（`BRAIN_官方知識庫與研究紀錄/`）**：
  - 保留 `worldquant_brain_official_kb_v454_clean_quant.json.gz` + 最新單一增量 `worldquant_brain_official_kb_v###_clean_quant.json.gz` + `crypto_quant_kb_v67.json.gz`（搭配 `consultant_retest_master_vault.json` 與 `worldquant_brain_qualified_alphas_latest.xlsx`）。
  - 編譯與查詢統一入口：[`scripts/kb_pipeline.py`](../scripts/kb_pipeline.py)（`compile` / `index` / `query`；舊腳本 `compile_kb_for_ai_and_runtime.py`、`index_all_project_data.py`、`query_kb_index.py` 保留薄相容層）。
- **治理與規則文件索引（`docs/`）**：
  - [`docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md`](AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md) — **唯一必讀產出率鐵律、安全紅線與資源總地圖**
  - [`docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md`](AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md) — 每小時自動審計補丁格式與批次套用規則
  - [`docs/AI_QUANT_HOT_INDEX.md`](AI_QUANT_HOT_INDEX.md) — 5-Namespace FTS5 熱索引摘要與 2X/3X 主題規則
  - [`docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md`](AI_SURVEY_AND_LIFECYCLE_REGISTRY.md) — P0~P4 調研優先序與模組權責對照表
  - [`docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`](BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md) — BRAIN 官方 5 軌送審與 3 段式英文說明規範

---

## 3. 產出率提升 5 大鐵律（Five Iron Laws of Alpha Yield & Tuning）

1. **禁止盲調：先讀 `data_persistence/failed_checks_feedback.json` 再對症下藥**
   - `CONCENTRATED_WEIGHT` → 將 `truncation` 收緊至 `0.03~0.05`，外層包 `rank(...)` / `group_rank(..., subindustry|industry)` / `winsorize(..., std=3|4)` 分散權重。
   - `HIGH_TURNOVER` → 提高 `decay` 至 `4~12`，加入 `hump(..., hump=0.002~0.005)` 或 `ts_decay_linear(..., 5~10)` / `trade_when(...)` 壓低換手率。
   - `LOW_2Y_SHARPE` → 縮短時間窗 lookback（如 `126/252` 降為 `20/40/63`），並避開近期已失效的純 PV 反轉樣板。
   - `LOW_SUB_UNIVERSE_SHARPE` / `LOW_ROBUST_UNIVERSE_SHARPE` / `LOW_ASI_JPN_SHARPE` → 切換高覆蓋率基本面/分析師欄位，並改採 `SUBINDUSTRY` / `INDUSTRY` 或 2X 主題中性化（`FAST` / `CROWDING` / `SLOW_AND_FAST` / `REVERSION_AND_MOMENTUM`）。
   - `FAILED_CORR` / `PROD_CORRELATION` / `SELF_CORRELATION`（>= 0.70）→ 切換 2X Risk-Handled 中性化（`GLB->FAST`、`ASI->CROWDING`、`USA/EUR->SLOW_AND_FAST`）或更換數據集/藍海區域，勿重複微調原參數。
2. **優先主攻 Power Pool 賽道**
   - 嚴格鎖定 `<= 8` 運算子、`<= 3` 欄位、`self_corr < 0.50`、`Sharpe >= 1.00`、`Fitness >= 1.00`、`simulationMode="FULL"`，優先把大量 `Sharpe 1.30~1.57` 高 Fitness 候選透過精簡結構轉化為可直接提交的 `[POWER_POOL_PURE]` / `[POWER_POOL_COMBINED]`。
3. **強制填補 `pyramid_coverage` 空白金字塔**
   - 依 `brain_pending_status.json` 的 `pyramid_coverage.missing_targets` 主動補齊 `GLB / KOR / TWN / HKG / IND / GBR / CHN` 的 `fundamental / analyst / model / risk / other` 空白格，避免算力過度集中於 `ASI (anl4 / mdl68)` 或 `EUR (anl8 / fnd17)`；凡 `ASI / JPN / HKG / KOR / TWN`（含 `CHN`）必設 `maxTrade="ON"`。
4. **Gold-Safe 零浪費護欄**
   - 嚴禁輸出 Expert+ 鎖定運算子（`regression_neut`, `ts_ir`, `ts_max`, `ts_min`, `clamp`, `keep`, `convert`, `scale_down`, `ts_kurtosis`, `ts_theilsen`, `ts_vector_neut`, `ts_vector_proj`, `group_sum`）與科學記號（如 `1e-6` 必須改為 `0.000001`）。
   - 任何進場批次之 `AI_TUNED_RESCUE` 必須保留於 `worldquant_brain/miner_service.py` 的 `is_rescue` 與 `_has_protected_job` 白名單內，不得被去重或局部快篩誤殺。
5. **送審池衛生與 KB 全量利用**
   - 凡卡在 `PENDING > 48h` 之候選（含 `RReoNlgn`、`xAl7r1Pn`、`E5mn6LYP`、`Jjo5kqEA` 等）須於 `failed_checks_feedback.json` 揭露確切卡關主因，立即依原因分流淘汰或交由 15 分鐘調參生成低相關新變體修復，不可長期佔用佇列。
   - 每次全專案體檢必透過 FTS5（`scripts/query_kb_index.py`）程式化檢索 `42,771+` 筆知識庫並將新規與有效配方直接寫入程式碼或種子樣板。
