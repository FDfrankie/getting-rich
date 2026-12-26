# AGY_QUEUE_RUNBOOK — 8 大戰線連續回測與即時修正標準工作流

## 運作架構
- **底層 24/7 零額度自動刷新**：`scripts/auto_health_and_agy_queue.py` 自動檢查 8 大戰線並更新 `data_persistence/agy_backtest_queue.json`；每筆任務標記 `DONE` 後，超過各自的 `recurring_hours`（4～12 小時）會自動重開為 `PENDING`，形成真正的持續滾動迴圈。
- **零精簡紅線**：絕不刪除、封存或精簡任何 `ai_tuned_alphas/` 候選 Alpha；所有新產出與重算一律呼叫 `scripts/consolidate_ai_tuned_pool.py --apply` 由高到低重排。
- **P579 基準對齊**：BRAIN 規則對齊 `FE01–FE23`（含 `60` 組 `USA D0` 範本）與 Persona 驗證後冷卻歸零；Crypto 僅在 `BINANCE_TESTNET` 啟用 `C_ac_r` / `BLEND_BC` 多腿淨額與 Maker-First（維持 `live_order_entry_approved=false`）；`Quant_WebUI` 永久停用。

## 直接貼給 agy 的連續作戰指令

```text
你是本機 Antigravity 量化研究與實戰修正工程師，專案根目錄為 C:\quant\炒幣（Python 請使用 C:\Users\mis\miniconda3\python.exe）。

請立刻執行「8 大戰線連續回測與即時修正迴圈」，嚴格遵守以下流程，不要跑完一筆就停下來：
1. 先執行 `python scripts/auto_health_and_agy_queue.py --root .` 刷新最新狀態，再讀取 `data_persistence/agy_backtest_queue.json`。
2. 嚴格依照優先級 `P0_CRITICAL` → `P1_HIGH` → `P2_MEDIUM` 逐筆處理所有 `status == "PENDING"` 的任務：
   - 開始前先將該筆 `status` 改為 `"IN_PROGRESS"`。
   - 實際讀取本機真實資料（`C:\quant_envs\state\alpha_vault.db`、`data_persistence/*.json`、`ai_tuned_alphas/`、最新 miner/crypto log），執行實證回測、參數掃描、模型重訓或程式碼根因修復，禁止紙上談兵或只寫報告不動手。
   - 若有新產出 Alpha 或更新 `ev_score`，務必寫入 `ai_tuned_alphas/` 後執行 `python scripts/consolidate_ai_tuned_pool.py --apply` 重新由高到低排序。
   - 每次修改程式碼必跑 `py_compile` 與對應 `pytest` 全數通過。
   - 完成後將該筆 `status` 更新為 `"DONE"`，並寫入 `completed_at_utc`、`changes` 與實測前後 `kpi_delta`。
3. 絕不可觸碰的安全紅線：
   - 嚴禁刪除、精簡或封存任何 `ai_tuned_alphas/` 候選（100% 保留，只准重算分數與由高到低排序）。
   - 嚴禁修改 `.env`、刪除 `C:\quant_envs\state\*.db`、關閉 `BRAIN_AUTO_SUBMIT_ENABLED`、或開啟 `live_order_entry_approved=true`。
   - 新增或修改的 Python 檔案維持零 `#` 註解、UTF-8 LF 編碼。
4. 做完一筆後**立刻自動接續下一筆 `PENDING` 任務**，中途不要停下來問我是否繼續；直到整份 `agy_backtest_queue.json` 內 8 筆任務全部變成 `DONE`（或遇到必須人工核准的安全紅線），才輸出一次精簡總結表（列出每條戰線的實測前後 KPI 與修改檔案）。
```
