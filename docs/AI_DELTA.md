MANDATORY FIRST READ: AGENTS.md | docs/AI_DELTA.md | docs/QUANT_OPS_RUNBOOK.md

# Antigravity Quant — Rolling AI Delta Feed (Last 10 Updates)

> **Token-Saver SSOT** (head=P413 | next=P414 | brain_kb=worldquant_brain_official_kb_v759_clean_quant.json.gz | crypto_kb=crypto_quant_kb_v67.json.gz): Auto-maintained rolling changelog. Read this + `AGENTS.md` first instead of scanning git history.

| ID | UTC | Scope | Change & Active Rule |
| :--- | :--- | :--- | :--- |
| P413 | 2026-12-17 20:09Z | LINE/Prescreen | Cleaned LINE Bot replies (dedup biometrics notices, remove HTTP 429 spam on reports, natural Q&A routing) + restored KOR pop_prescreened_batch default |
| P412 | 2026-12-17 19:44Z | BRAIN | Fixed 15m dispatch stall + 60s field-index loop, added funnel_reference_db SQLite indexes, 256-LRU + scan cap, unblocked AMR across 6 modules |
| P411 | 2026-12-17 19:44Z | QuantCore/Survey | Applied P411 numeric/str/overflow guards in multiple_testing/pre_screen/bcave_detector; synced 9,215-entry survey |
| P410 | 2026-12-17 19:16Z | Crypto/Survey | 45% coin cap/1.2% risk, Donchian min_er=0.24+cost_gated, StatArb derivs+IC-IR+GTX, lossless 10-theme SURVEY_DIGEST |
| P409 | 2026-12-17 18:47Z | BRAIN/Crypto/AI | USA D0 seed+cadence, AMR unlocked, 1.5% level-0 SL cap, AI_DELTA + quant-handoff |
| P408 | 2026-12-17 18:47Z | Crypto/Paths | Safe SOL_USDT_USDT CSV write + state_paths env_key strip |
| P407 | 2026-12-17 18:47Z | AI Pool | archive_and_prune_ai_tuned_pool.py (AMR unlocked, SSOT lint, 48h retention) |
| P406 | 2026-12-17 18:46Z | BRAIN | 8x10 AIMD, ai_streak<4, pack10 loader cache, fnd6_ebit->ebitda |
| P405 | 2026-12-17 18:46Z | KB/BRAIN/Crypto | v759+v67+survey compile, tail/FE22 gate, ASI/JPN<=5 |
