# AI Survey Priority Order & File Lifecycle Registry

> **Purpose**: Eliminate wasted context tokens, guesswork, and repository clutter across all AI agents (`Antigravity`, `Claude`, `Gemini`). Every agent MUST follow this survey order and lifecycle protocol.

---

## 1. AI Survey Priority Order (`P0 -> P4`)

Survey strictly from **P0** down to **P4**; stop as soon as you have the minimum context needed for your task.

| Priority | Scope | Exact Files / Commands to Read | Why First |
| :--- | :--- | :--- | :--- |
| **P0 — Governance & Runtime Truth** | Contracts, patch head, region/package counts, hot KB digest | `AGENTS.md`, `PATCH_REGISTRY.json`, `PROJECT_MANIFEST.json`, `docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md`, `docs/AI_QUANT_HOT_INDEX.md` | Gives current patch ID, active KBs, unlocked/GM regions, safety red lines, and canonical scripts in <5K tokens. |
| **P1 — Domain Rules & Full-KB Search** | Submission cutoffs & on-demand full-KB query | `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`, `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`, `data_persistence/kb_runtime_seeds.json`, `data_persistence/crypto_kb_runtime_rules.json`, `data_persistence/kb_catalog_summary.json` | Queries 100% of indexed BRAIN + Crypto records in `<50 ms` without opening raw 20+ MB `.json.gz` files. |
| **P2 — Core Quant Engines** | Trading & Alpha generation engines | `worldquant_brain/` (`consultant_rules.py`, `submit_api.py`, `miner_service.py`, `two_stage_funnel.py`, `sim_api.py`, `auth_session.py`, `pre_submission_gate.py`, `fastexpr_linter.py`), `crypto_trading/` (`bot_runner.py`, `multi_symbol_runner.py`, `risk_manager.py`, `position_lifecycle.py`, `floating_profit_pyramider.py`, `strategies/`), `portfolio/risk_allocator.py`, `quant_core/` | Authoritative business logic and risk/submission invariants. |
| **P3 — Platform, UI, Ops & CI** | Web UI, telemetry, alerts, persistence, stocks, runners, CI | `web_ui/`, `observability/`, `notifications/`, `data_persistence/`, `model_governance/`, `taiwan_stock/`, `us_stock/`, `scripts/`, `.github/workflows/` | Operational wiring, dashboards, DB isolation, and scheduled workflows. |
| **P4 — Verification & Historical Audits** | Offline test suite & static reference audits | `tests/`, `docs/references/BRAIN_OFFICIAL_DATASETS_OPERATORS_AUDIT_2026_11_28.json` | Run offline pytest + manifest check (`AGENTS.md` Verification Gate) before concluding any change. |

---

## 2. Package & File Ownership Registry

| Package / Directory | Responsibility & Canonical Role | Lifecycle & Hygiene Rule |
| :--- | :--- | :--- |
| `worldquant_brain/` | WorldQuant BRAIN Research Consultant mining, AST canonicalization/linting, prescreening, Multi-Sim client, submission & SuperAlpha pipelines (`consultant_rules.py`, `two_stage_funnel.py`, `submit_api.py`, `miner_service.py`, `sim_api.py`, `auth_session.py`, etc.) | Source `.py` + package docs (`README.md`, `operators_cheatsheet.md`, `data_fields_guide.md`). Panel caches & `alpha_vault.db` belong in `QUANT_LOCAL_STATE_DIR` (`C:\quant_envs\state`), never in Drive. |
| `crypto_trading/` | USDT-M perpetual trading runner (`bot_runner.py`, `multi_symbol_runner.py`, `risk_manager.py`, `position_lifecycle.py`, `floating_profit_pyramider.py`, `order_manager.py`, `bitunix_client.py`, `strategies/`) | Active strategies exported via `strategies/__init__.py`; keep `ARCHIVED = True` legacy strategies out of active exports. No runtime DBs/logs inside package. |
| `portfolio/` | Portfolio-level risk & allocation (`multi_engine_allocator.py`, `risk_allocator.py`) | Pure library code; Wasserstein CVaR / Conformal VaR fail-closed rules. |
| `quant_core/` | Shared cross-track math & infrastructure (`bcave_detector.py`, `db.py`, `multiple_testing.py`, `settings.py`, `shared_factors.py`) | Shared primitives reused by both `worldquant_brain/` and `crypto_trading/`. |
| `model_governance/` | ML model promotion, drift & governance (`governance.py`) | Keep pure and offline-testable; no stale unverified `.joblib`/`.pkl` artifacts tracked. |
| `taiwan_stock/` | Taiwan equity scanner, TWSE calendar/T86, ML ranker & reports (`config.py`, `report_generator.py`, `universe_registry.py`, etc.) | Runtime reports (`morning_report_*.md`) & `taiwan_universe.db` stay local/gitignored. |
| `us_stock/` | US equity ML ranker & SEC EDGAR client (`ml_ranker.py`, `sec_edgar_client.py`) | Pure source modules; no local cache DBs in repo. |
| `web_ui/` | Operator dashboard & API (`server.py`, `control_routes.py`, `auth.py`, `sse_hub.py`, `telemetry_reader.py`, `trading_snapshot_api.py`, `static/`) | Pure semantic `static/index.html` + modular ES `/js/*.js` + `/css/app.css`; auth fail-closed on `/api/events/stream`. |
| `observability/` | Single Source of Truth 7-domain telemetry & audit log (`telemetry.py`, `audit_log.py`) | Canonical home of `build_seven_domain_observability()`; imported by `web_ui/server.py`. |
| `notifications/` | Alert dispatching & webhook delivery (`alert_manager.py`) | Non-blocking alerting; no hardcoded secrets. |
| `data_persistence/` | DB migrations, env loader, Drive sync helpers, and compiled KB JSON artifacts (`kb_runtime_seeds.json`, `crypto_kb_runtime_rules.json`, `kb_catalog_summary.json`, `approved_crypto_profiles.json`, `consultant_platform_capabilities.json`) | Live SQLite DBs (`system_state.db`, `taiwan_universe.db`, `alpha_vault.db`) and `.log` / `market_cache/` MUST live under `QUANT_LOCAL_STATE_DIR` (`C:\quant_envs\state` / `C:\quant_envs\runtime`), NEVER in Drive. |
| `docs/` | Governance, yield/tuning playbook, submission rules, hourly audit handoff, hot KB index, and frozen reference audits (`AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md`, `AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md`, `AI_SURVEY_AND_LIFECYCLE_REGISTRY.md`, `BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`, `AI_QUANT_HOT_INDEX.md`, `references/`) | `AI_QUANT_HOT_INDEX.md` is auto-generated by `scripts/compile_kb_for_ai_and_runtime.py` — do not hand-edit stale metrics there. |
| `scripts/` | Canonical operational CLIs (`compile_kb_for_ai_and_runtime.py`, `query_kb_index.py`, `generate_project_manifest.py`, `headless_brain_miner.py`, `headless_crypto_bot.py`, `sweep_all_unsubmitted_alphas_v3.py`, `crawl_brain_full_authenticated_catalog.py`, `build_regional_panel_caches.py`, `watchdog_check.ps1`) | **Zero legacy `apply_p*.py` or `archive_patches/` clutter.** Edit canonical modules directly; use `_staging/` for transient work and delete after apply. |
| `tests/` | Offline unit, contract & regression pytest suite | Every `pytest` run MUST exclude live markers in CI/offline gate; isolate from `.env` and Drive DBs via `conftest.py` / `tmp_path` / `monkeypatch`. |
| `.github/workflows/` | CI & scheduled automation (`future-offline-ci.yml`, `brain_miner.yml`, `crypto_and_taiwan_cron.yml`) | Enforces `gitleaks`, `generate_project_manifest.py --check`, `compileall`, and offline `pytest`. |
| `kaggle_notebooks/` | Standalone GPU training notebooks & generator (`generate_notebooks.py`, `*.ipynb`) | Covered by `tests/test_p3_hardening_fixes.py` and package READMEs. |
| `_staging/` | Transient AI dropzone (`_staging/README.md` tracked; `_staging/*` gitignored) | Subject to mandatory **Delete-After-Apply** below. |

---

## 3. Transient `_staging/` & Delete-After-Apply Protocol

1. **Where Transient Files Go**: Any temporary survey summary, KB delta JSON, scratch diff, or one-off migration script created during an active task MUST be placed inside `_staging/` (never in repo root, `scripts/`, `docs/`, or `data_persistence/`).
2. **Never Leave Applied Patchers Behind**: Do **not** create `scripts/apply_p*.py` or `scripts/archive_patches/` artifacts. Modify canonical modules and tests directly.
3. **Verification Gate Before Cleanup**: Before deleting transient files or concluding a task, run:
   ```powershell
   python -B -m pytest tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
   python -B scripts/generate_project_manifest.py --check
   ```
   (If `.py` files were added/removed in `CORE_PACKAGES`, regenerate `PROJECT_MANIFEST.json` first with `python -B scripts/generate_project_manifest.py`, then verify with `--check`.)
4. **Immediate Delete-After-Apply**: Once changes are merged into canonical files/KBs and the Verification Gate passes, immediately delete the transient files from `_staging/` so only `_staging/README.md` remains.
5. **Encoding & Staging Discipline**: Every JSON, Markdown, Python, YAML, and script file MUST be written as **BOM-free UTF-8 with pure LF (`\n`)**. Never run `git add -A` or `git add .`; stage explicit paths only.

---

## 4. Protected Permanent Files Whitelist

The following files are **permanent protected anchors** and MUST NEVER be deleted, archived, or overwritten with placeholder stubs:

- `AGENTS.md`
- `CLAUDE.md`
- `GEMINI.md`
- `README.md`
- `PATCH_REGISTRY.json`
- `PROJECT_MANIFEST.json`
- `docs/references/BRAIN_OFFICIAL_DATASETS_OPERATORS_AUDIT_2026_11_28.json`
- `.env` *(runtime config & secrets — MAY be updated directly when needed, NEVER delete, print secrets in logs/docs, or stage/commit in git)*
- `docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md`
- `docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md`
- `docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md`
- `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`
- `_staging/README.md`
- Active KB set in `BRAIN_官方知識庫與研究紀錄/`: full base `worldquant_brain_official_kb_v454_clean_quant.json.gz` + single newest incremental `worldquant_brain_official_kb_v*_clean_quant.json.gz` + `crypto_quant_kb_v67.json.gz` (plus compiled runtime artifacts in `data_persistence/`).
