MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md

# Antigravity Quant — Master Control Contract & AI Resource Map

> **Single Source of Truth**: This file + [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md) govern ALL AI agents (`agy`, Claude Code, Codex, Gemini) operating on `FDfrankie/getting-rich`. Keep all edits BOM-free UTF-8 with pure LF (`\n`).

## 1. AI Fast-Bootstrap (Read First Every Session)
1. Inspect `_staging/` for pending `PATCH_P###_AUTO_*.md` or `install_p*.py`: apply ascending by `P###`, verify, and Delete-After-Apply.
2. Check [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json) (`head_applied_patch`, `next_patch_id`, `active_kb`), [`PROJECT_MANIFEST.json`](PROJECT_MANIFEST.json), and [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md).
3. Never open raw `.json.gz` KB files directly; query **100%** of all 5 namespaces (`brain`, `crypto`, `catalog`, `vault`, `reports`) in `< 50 ms`:
   ```powershell
   python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8
   ```

## 2. Unified AI Resource Map
- **Local Runtime State & SQLite DBs (`C:\quant_envs\state\` / `QUANT_LOCAL_STATE_DIR`)**:
  - `C:\quant_envs\state\alpha_vault.db`: Verified alpha vault, candidate pool, submission quotas, failed checks, and `ai_tuned_ingest_history`.
  - `C:\quant_envs\state\crypto_testnet.db` & `C:\quant_envs\state\system_state.db`: Crypto Testnet / Live trade journal, orders, and PnL cohorts.
  - `C:\quant_envs\state\kb_search_index.sqlite`: Local FTS5 index across all 5 namespaces.
  - `C:\quant_envs\state\brain_pending_status.json`, `brain_miner_cumulative_stats.json`, `line_tunnel_state.json`: Live telemetry snapshots off Google Drive SQLite locks.
- **AI Tuned Rescue Pool (`ai_tuned_alphas/`)**:
  - Drop zone for 15m tuning batches (`ai_tuned_batch_*.json`), dispatched by [`worldquant_brain/ai_tuned_pool_loader.py`](worldquant_brain/ai_tuned_pool_loader.py) & [`worldquant_brain/miner_service.py`](worldquant_brain/miner_service.py) at **Priority 0.5** (`AI_TUNED_RESCUE` FULL 10Y).
- **Knowledge Base & Compilation (`BRAIN_官方知識庫與研究紀錄/`)**:
  - Retain Vol-1 base `worldquant_brain_official_kb_v230_clean_quant.json.gz` (under `_archive/kb_snapshots/`), newest `worldquant_brain_official_kb_v###_clean_quant.json.gz`, `survey_consolidated_latest.json.gz`, and `crypto_quant_kb_v67.json.gz` (plus `consultant_retest_master_vault.json` and `worldquant_brain_qualified_alphas_latest.xlsx`).
  - Unified KB CLI: [`scripts/kb_pipeline.py`](scripts/kb_pipeline.py) (`compile` / `index` / `query`).
  - Runtime compiled artifacts: `data_persistence/kb_runtime_seeds.json`, `data_persistence/crypto_kb_runtime_rules.json`, `data_persistence/kb_catalog_summary.json`, `data_persistence/failed_checks_feedback.json`.
- **Canonical Docs & Unified CLIs**:
  - [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md) — Single consolidated runbook covering Yield Playbook, 5 BRAIN Submission Tracks, Multi-AI Patch Contract, Hourly Audit Protocol, Survey Lifecycle Registry, and auto-compiled KB Hot Index.
  - [`scripts/quant_ops_cli.py`](scripts/quant_ops_cli.py) — Unified Ops CLI (`manifest` / `verify` / `package` / `inspect-sims` / `survey-sync`).
  - [`scripts/line_ops_cli.py`](scripts/line_ops_cli.py) — Unified LINE Ops CLI (`tunnel` / `rich-menu` / `biometrics`).
  - [`scripts/headless_brain_miner.py`](scripts/headless_brain_miner.py), [`scripts/headless_crypto_bot.py`](scripts/headless_crypto_bot.py), [`scripts/line_webhook_server.py`](scripts/line_webhook_server.py).

## 3. Non-Negotiable Safety Red Lines
1. Workspace `.env` and `c:\quant_envs\secrets\.env` MAY be read/updated locally, NEVER deleted, logged/printed in plaintext, or committed/pushed to Git.
2. NEVER delete `C:\quant_envs\state\*.db` or active KBs (`v230` + newest `v###` + `survey_consolidated_latest.json.gz` + `crypto_quant_kb_v67.json.gz`); NEVER store `.db`/`.sqlite` in cloud-synced folders.
3. NEVER set `BRAIN_AUTO_SUBMIT_ENABLED=false`; NEVER set `live_order_entry_approved=true` without explicit owner confirmation.
4. NEVER run `git add -A` or `git add .`; always stage explicit paths and write JSON/scripts/docs as **BOM-free UTF-8 with pure LF (`\n`)**.
5. **Windows Task Scheduler Single-Instance Restart Rule**: Before restarting `Quant_BrainMiner`, `Quant_CryptoBot`, `Quant_LineWebhook`, or `Quant_LineTunnel`, query `Get-CimInstance Win32_Process` filtered by `CommandLine` and terminate lingering `python.exe` child processes first.

## 4. Verification Gate
```powershell
python -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
python -B scripts/quant_ops_cli.py manifest --check
python -B scripts/quant_ops_cli.py verify
```

## Code Comment Policy (NO_CODE_COMMENTS_RULE)
- Do NOT add `#` comments in any new or modified Python code files (preserve only line-1 shebangs or PEP 263 headers when strictly required).
