# Antigravity Quant — Claude / AI Entrypoint

1. Read `PATCH_REGISTRY.json`, `docs/AI_QUANT_HOT_INDEX.md`, and `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md` first (never open raw `.json.gz` KBs).
2. Query **100%** of all 5 project namespaces (`brain`, `crypto`, `catalog`, `vault`, `reports`) in `<50 ms` via:
   `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`
3. Follow `AGENTS.md`: never touch `.env` or `scripts/archive_zips/p39_golden_baseline_backup_20261123.zip`, keep SQLite DBs strictly on local disk (`QUANT_LOCAL_STATE_DIR` / `C:\quant_envs\state`), and never use `git add -A` or `git add .`.
