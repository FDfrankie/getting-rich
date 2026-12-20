MANDATORY FIRST READ: AGENTS.md | docs/AI_DELTA.md | docs/QUANT_OPS_RUNBOOK.md

# Antigravity Quant — Master Control Contract & AI Resource Map

> **Single Source of Truth**: This file + [`docs/AI_DELTA.md`](docs/AI_DELTA.md) (~20 lines rolling changes) + [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md) govern ALL AI agents (`agy`, Claude Code, Codex, Gemini) operating on `FDfrankie/getting-rich`. Keep all edits BOM-free UTF-8 with pure LF (`\n`).

## 1. AI Fast-Bootstrap (Read First Every Session — Token-Saving Order)
1. **Python Interpreter on Windows**: Always use `C:\Users\mis\miniconda3\python.exe` (bare `python` may resolve to MSYS2 without `pytest`/quant deps).
2. Read [`docs/AI_DELTA.md`](docs/AI_DELTA.md) (last 10 updates + active gotchas in <400 tokens) BEFORE scanning git logs or full docs.
3. Inspect `_staging/` for pending `PATCH_P###_AUTO_*.md` or `install_p*.py`: audit against live contracts, fix flaws if any, apply ascending by `P###`, verify, and **Delete-After-Apply**.
4. Check [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json) (`head_applied_patch`, `next_patch_id`, `active_kb`), [`PROJECT_MANIFEST.json`](PROJECT_MANIFEST.json), [`docs/SURVEY_DIGEST.md`](docs/SURVEY_DIGEST.md) (<850 tokens Survey summary), and [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md) (only as needed). Update `docs/AI_DELTA.md` via `scripts/quant_ops_cli.py delta` after shipping any change.
5. Never open raw `.json.gz` KB files directly; query **100%** of all 5 namespaces (`brain`, `crypto`, `catalog`, `vault`, `reports`) in `< 50 ms`:
   ```powershell
   C:\Users\mis\miniconda3\python.exe scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8
   C:\Users\mis\miniconda3\python.exe scripts/kb_pipeline.py query --theme CRYPTO_FUNDING_BASIS --q "funding" --verbatim --top 5
   ```

## 2. Live Runtime Snapshot & Architecture Constraints
| Component | Live Mode / Tier | Key Constraints & Active Design |
| :--- | :--- | :--- |
| **WorldQuant BRAIN** | `GOLD` (`FJ10089`), 10 unlocked regions (`USA/EUR/GBR/GLB/IND/DEU/ASI/JPN/CHN/AMR`; `HKG/KOR/TWN` locked) | `85` live unlocked ops (`tail`/`pasteurize`/`regression_neut` capability-gated OFF unless unlocked; fallback: `winsorize`/`vector_neut`). Default daily cap via `.env` (`BRAIN_MAX_DAILY_SUBMISSIONS=1`), `8×10` Multi-Sim AIMD, `ASI/JPN` AI-pool batches capped `<= 5` for FULL (`<= 10` for QUICK via `P434`). `FE21` blocks `Unit[Universe:1]`/`univ*`; `FE22` blocks `(region, delay)` invalid fields (`bonus_share_rate` CHN-D1 only, `bookvalue_ps` blocked D0/non-covered, `fnd6_oancf` blocked D0 -> use `cashflow_op`); `FE23` blocks top-level `Unit[Group]` endings (`densify`/`bucket`/`group_cartesian_product`/bare group fields). |
| **15m Cloud AI Pool** | `ai_tuned_alphas/` (`ai_tuned_batch_master.json` + `_archive/`) | Consolidated master pool (`56,082` pending items; 249 legacy scattered files archived to `_archive/`), consumed at Priority `0.5` (`AI_TUNED_RESCUE`) via [`worldquant_brain/ai_tuned_pool_loader.py`](worldquant_brain/ai_tuned_pool_loader.py) with `P446` large-master cursor streaming fast-path (`<= 1,500` items/call), `P420` `USA D0` priority + `P423`/`P434` adaptive `QUICK`/`FULL` fast-drain (`BRAIN_AI_TUNED_SIM_MODE=AUTO|QUICK|FULL`), deduped by `ai_tuned_ingest_history` + `afv2_quarantine`, and lint-gated (`FE01`–`FE23`). |
| **Crypto Perpetuals** | `BINANCE_TESTNET` (`live_order_entry_approved=false`) | 4-strategy stack (`DonchianTrend4hStrategy`, `FibCondProbKLineStrategy`, `ConditionalProbRLStrategy`, `CrossSectionalStatArbRunner`) + `PositionLifecycleMixin` (`1.5%` hard SL cap, `P416`/`P418`/`P441` SL `None`-guard, restart ratchet persistence & resting maker fill SL floor) + `P430`/`P431`/`P433` regime shock, OI alignment, squeeze guard & net carry + `crypto_kb_runtime_rules.json` (`v67` + Survey thresholds). |
| **LINE & WebUI** | Pinggy/Cloudflared Tunnel + Local `8789/8788` | Webhook (`scripts/line_webhook_server.py`), `P413` natural Q&A replies & biometrics notice dedup, `P418` chunked `git add`, `P419`/`P422` elevated Watchdog recycle (`crypto_restart_request.flag`), Push 429 fallback to free Reply. Web UI (`web_ui/`) serves Gold Consultant War Room (`/api/brain/war_room`), `P447` live `pending_telemetry` (`/api/brain/status`) & dual-ledger `pnl_telemetry` (`/api/crypto/account`), USDT + 4-strategy Risk Guardrail Card (`1.5%` SL / `2.5x` lev / 8h funding / net carry), and live FTS5 KB search (`/api/kb/search`, unified digest + 3 shards via `scripts/kb_pipeline.py`). |
| **Local C: Mirror** | `C:\quant\炒幣` (`RcloneCryptoLocalBisync`) | Two-way `rclone bisync` mirror of `G:\我的雲端硬碟\炒幣` via `C:\quant\sync_crypto.ps1` + `C:\quant\rclone-filters.txt` (`--conflict-resolve newer --resilient`). After bulk edits/cleanups on `G:`, run `powershell -NoProfile -ExecutionPolicy Bypass -File C:\quant\sync_crypto.ps1` to sync instantly for local Gemini access. |

## 3. Unified AI Resource Map
- **Local Runtime State & SQLite DBs (`C:\quant_envs\state\` / `QUANT_LOCAL_STATE_DIR`)**:
  - `C:\quant_envs\state\alpha_vault.db`: Verified alpha vault, candidate pool, submission quotas, failed checks, and `ai_tuned_ingest_history`.
  - `C:\quant_envs\state\crypto_testnet.db` & `C:\quant_envs\state\system_state.db`: Crypto Testnet / Live trade journal, orders, and PnL cohorts.
  - `C:\quant_envs\state\kb_search_index.sqlite`: Local FTS5 index across all 5 namespaces.
  - `C:\quant_envs\state\brain_pending_status.json`, `brain_miner_cumulative_stats.json`, `line_tunnel_state.json`: Live telemetry snapshots off Google Drive SQLite locks.
- **AI Tuned Rescue Pool (`ai_tuned_alphas/`)**:
  - Drop zone for 15m tuning batches (`ai_tuned_batch_*.json`), dispatched by [`worldquant_brain/ai_tuned_pool_loader.py`](worldquant_brain/ai_tuned_pool_loader.py) & [`worldquant_brain/miner_service.py`](worldquant_brain/miner_service.py) at **Priority 0.5** (`AI_TUNED_RESCUE`, adaptive `QUICK`/`FULL` via `P423` with `P420` `USA D0` priority).
- **Knowledge Base & Compilation (`BRAIN_官方知識庫與研究紀錄/`)**:
  - Single-latest active set: `worldquant_brain_official_kb_v783_clean_quant.json.gz` (Vol-4 cumulative; Vol-1 `v230` under `_archive/kb_snapshots/`), `brain_quant_kb_ai_digest.json`, 3 unified shards (`brain_quant_kb_shard_brain_and_practitioner.jsonl.gz`, `brain_quant_kb_shard_journals_core_archive.jsonl.gz`, `brain_quant_kb_shard_journals_recent_2024_2026.jsonl.gz`), `survey_consolidated_latest.json.gz` (`14,353` verbatim entries across 10 canonical themes), and `crypto_quant_kb_v67.json.gz` (plus `worldquant_brain_qualified_alphas_latest.xlsx`).
  - Unified KB CLI: [`scripts/kb_pipeline.py`](scripts/kb_pipeline.py) (`compile` / `index` / `query`, `162,389` FTS5 searchable docs across all 5 namespaces).
  - Runtime compiled artifacts: `data_persistence/kb_runtime_seeds.json` (`4,075` Gold-safe seeds, `3,955` Power Pool eligible), `data_persistence/crypto_kb_runtime_rules.json` (`10,387` actionable rules), `data_persistence/kb_catalog_summary.json`, `data_persistence/failed_checks_feedback.json`, `data_persistence/survey_consolidated_meta.json`.
- **Canonical Docs & Unified CLIs**:
  - [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md) — Single consolidated runbook covering Yield Playbook, 5 BRAIN Submission Tracks, Multi-AI Patch Contract, Hourly Audit Protocol, Survey Lifecycle Registry, and auto-compiled KB Hot Index.
  - [`scripts/quant_ops_cli.py`](scripts/quant_ops_cli.py) — Unified Ops CLI (`manifest` / `verify` / `package` / `inspect-sims` / `survey-sync`).
  - [`scripts/line_ops_cli.py`](scripts/line_ops_cli.py) — Unified LINE Ops CLI (`tunnel` / `rich-menu` / `biometrics`).
  - [`scripts/headless_brain_miner.py`](scripts/headless_brain_miner.py), [`scripts/headless_crypto_bot.py`](scripts/headless_crypto_bot.py), [`scripts/line_webhook_server.py`](scripts/line_webhook_server.py).

## 4. Non-Negotiable Safety Red Lines
1. Workspace `.env` and `c:\quant_envs\secrets\.env` MAY be read/updated locally, NEVER deleted, logged/printed in plaintext, or committed/pushed to Git.
2. NEVER delete `C:\quant_envs\state\*.db` or active KBs (`v230` + newest `v###` + `survey_consolidated_latest.json.gz` + `crypto_quant_kb_v67.json.gz`); NEVER store `.db`/`.sqlite` in cloud-synced folders.
3. NEVER set `BRAIN_AUTO_SUBMIT_ENABLED=false`; NEVER set `live_order_entry_approved=true` without explicit owner confirmation; NEVER add arbitrary single-coin notional caps to Crypto trend strategies.
4. NEVER run `git add -A` or `git add .`; always stage explicit paths and write JSON/scripts/docs as **BOM-free UTF-8 with pure LF (`\n`)**.
5. **Windows Task Scheduler Single-Instance Restart Rule**: Before restarting `Quant_BrainMiner`, `Quant_CryptoBot`, `Quant_LineWebhook`, or `Quant_LineTunnel`, query `Get-CimInstance Win32_Process` filtered by `Name -match '^python' -and CommandLine` (NEVER match unguarded `CommandLine` against your own PowerShell wrapper!) and terminate lingering `python.exe` child processes first.

## 5. Verification Gate
```powershell
C:\Users\mis\miniconda3\python.exe -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py manifest --check
C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py verify
```

## Code Comment Policy (NO_CODE_COMMENTS_RULE)
- Do NOT add `#` comments in any new or modified Python code files (preserve only line-1 shebangs or PEP 263 headers when strictly required).
