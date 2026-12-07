# Antigravity Quant — Claude / AI Entrypoint

1. Follow the P0 -> P4 survey order in `docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md` and read `PATCH_REGISTRY.json`, `docs/AI_QUANT_HOT_INDEX.md`, and `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md` first (never open raw `.json.gz` KBs).
2. Query 100% of surveyed BRAIN + Crypto KBs on demand via `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`.
3. Place transient deltas or scratch scripts only in `_staging/` and delete them immediately after verification (Delete-After-Apply).
4. Follow `AGENTS.md`: never touch `.env` or `scripts/archive_zips/p39_golden_baseline_backup_20261123.zip`, keep SQLite DBs on local disk (`QUANT_LOCAL_STATE_DIR`), never use `git add -A` or `git add .`, and write BOM-free UTF-8 with LF (`\n`).
