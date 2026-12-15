MANDATORY FIRST READ: docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md
MANDATORY MULTI-AI PATCH CONTRACT: docs/AI_COLLAB_SKILL.md

# Antigravity Quant — Master Control Contract & AI Resource Map

> **Single Source of Truth**: This file is the primary operational contract and unified resource map for all AI agents (`agy`, Claude Code, Codex, Gemini) operating on `FDfrankie/getting-rich`, paired with [`docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md`](docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md). Keep edits BOM-free UTF-8 with pure LF (`\n`).

## 1. AI Fast-Bootstrap (Read First Every Session)
1. Inspect `_staging/` for pending `PATCH_P###_AUTO_*.md` or `PENDING_UPGRADE_*.json`: apply ascending by `P###`, verify, and Delete-After-Apply.
2. Check [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json) (`head_applied_patch`, `next_patch_id`, `active_kb`), [`PROJECT_MANIFEST.json`](PROJECT_MANIFEST.json), and [`docs/AI_QUANT_HOT_INDEX.md`](docs/AI_QUANT_HOT_INDEX.md).
3. Never open raw 20+ MB `BRAIN_官方知識庫與研究紀錄/*.json.gz` files directly; query **100%** of all 5 namespaces in `< 50 ms`:
   ```powershell
   python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8
   ```

## 2. Unified AI Resource Map
- **本機運行狀態與資料庫 (`C:\quant_envs\state\` / `QUANT_LOCAL_STATE_DIR`)**:
  - `C:\quant_envs\state\alpha_vault.db`: Verified alpha vault, candidate pool, submission quotas, and `ai_tuned_ingest_history` permanent deduplication table.
  - `C:\quant_envs\state\crypto_testnet.db` & `C:\quant_envs\state\system_state.db`: Crypto Testnet / Live trade journal, orders, and PnL cohorts.
  - `C:\quant_envs\state\kb_search_index.sqlite`: Local FTS5 index across all 5 namespaces (`brain`, `crypto`, `catalog`, `vault`, `reports`).
  - `C:\quant_envs\state\brain_pending_status.json`, `brain_miner_cumulative_stats.json`, `line_tunnel_state.json`: Live telemetry snapshots synced off Google Drive SQLite locks.
- **AI 調參救援池 (`ai_tuned_alphas/`)**:
  - 15-minute external AI tuning batch drop zone (`ai_tuned_batch_*.json`), consumed by [`worldquant_brain/ai_tuned_pool_loader.py`](worldquant_brain/ai_tuned_pool_loader.py) and dispatched by [`worldquant_brain/miner_service.py`](worldquant_brain/miner_service.py) at **Priority 0.5** as FULL 10Y Multi-Sim (`AI_TUNED_RESCUE`, deduplicated in `ai_tuned_ingest_history`).
  - Old batch files whose candidates are all `DISPATCHED` and older than 3 days may be pruned during daily hygiene checks.
- **知識庫與全量索引 (`BRAIN_官方知識庫與研究紀錄/`)**:
  - Retain ONLY the full base snapshot `worldquant_brain_official_kb_v454_clean_quant.json.gz` + the single newest incremental snapshot `worldquant_brain_official_kb_v###_clean_quant.json.gz` (preserving `v596` when pinned) + `crypto_quant_kb_v67.json.gz` (alongside active runtime files `consultant_retest_master_vault.json` and `worldquant_brain_qualified_alphas_latest.xlsx`).
  - Unified KB CLI: [`scripts/kb_pipeline.py`](scripts/kb_pipeline.py) (`compile` / `index` / `query`).
  - Runtime compiled artifacts: `data_persistence/kb_runtime_seeds.json`, `data_persistence/crypto_kb_runtime_rules.json`, `data_persistence/kb_catalog_summary.json`.
- **治理與規則文件索引（全部一覽）**:
  - [`docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md`](docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md) — 每小時自動審計補丁格式、批次套用流程與 KB 保留規則
  - [`docs/AI_QUANT_HOT_INDEX.md`](docs/AI_QUANT_HOT_INDEX.md) — 高頻 FTS5 知識庫熱索引、2X/3X 主題規則與實作樣板
  - [`docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md`](docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md) — P0~P4 調研優先序與套件權責對照表
  - [`docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`](docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md) — BRAIN 官方 5 軌提交與 3 段式英文說明規範
- **核心模組與常駐服務地圖**:
  - **WorldQuant BRAIN 挖礦 / 送審**: [`worldquant_brain/`](worldquant_brain/), [`scripts/headless_brain_miner.py`](scripts/headless_brain_miner.py), [`worldquant_brain/submit_api.py`](worldquant_brain/submit_api.py), [`worldquant_brain/alpha_factory_v2.py`](worldquant_brain/alpha_factory_v2.py)
  - **Crypto Testnet StatArb**: [`crypto_trading/`](crypto_trading/), [`portfolio/`](portfolio/), [`scripts/headless_crypto_bot.py`](scripts/headless_crypto_bot.py) (`BINANCE_TESTNET` / `LOCAL_PAPER` / `BITUNIX_LIVE`)
  - **LINE 雙向 Webhook 與 Rich Menu**: [`notifications/`](notifications/), [`scripts/line_webhook_server.py`](scripts/line_webhook_server.py), [`scripts/line_ops_cli.py`](scripts/line_ops_cli.py) (unified CLI for `biometrics` / `rich-menu` / `tunnel`)
  - **自動補丁區**: [`_staging/`](_staging/) (`PATCH_P###_AUTO_*.md`, always Delete-After-Apply)

## 3. Non-Negotiable Safety Red Lines
1. Local `.env` files (workspace `.env` and `c:\quant_envs\secrets\.env`) MAY be read and updated directly to configure runtime flags, sync settings, or refresh tokens/cookies for the user, but MUST NEVER be deleted, printed in plain text to logs/artifacts, or committed/pushed to Git.
2. Never delete local runtime SQLite DBs in `C:\quant_envs\state\*.db` or the active KBs (`v454` full base + latest `v###` incremental + `crypto_quant_kb_v67.json.gz`); never keep `.db`/`.sqlite` files inside cloud-synced drives.
3. Never set `BRAIN_AUTO_SUBMIT_ENABLED=false`; never set `live_order_entry_approved=true` without explicit user approval.
4. Never run `git add -A` or `git add .`; always stage explicit paths and write all JSON, scripts, and docs as **BOM-free UTF-8 with pure LF (`\n`)**.
5. **Windows Task Scheduler Single-Instance Restart Rule**: Before starting/restarting `Quant_BrainMiner`, `Quant_CryptoBot`, `Quant_LineWebhook`, or `Quant_LineTunnel`, query `Get-CimInstance Win32_Process` filtered by `CommandLine` and terminate any lingering `python.exe` child processes first.

## 4. Verification Gate
```powershell
python -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
python -B scripts/generate_project_manifest.py --check
```

## Code Comment Policy (NO_CODE_COMMENTS_RULE)
- Do NOT add `#` comments in any new or modified code files (to save tokens and avoid constraining AI).
- Preserve only functional line-1 shebangs (`#!`) or PEP 263 encoding headers when strictly required.
