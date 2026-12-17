# Transient Staging Dropzone (`_staging/`)

This directory is the **only** approved dropzone for temporary AI artifacts during active research, survey, or multi-step patching:

- Survey deltas and scratch notes (`*.md`, `*.json`)
- One-off migration/patch helper scripts before merging into canonical modules
- Ad-hoc verification outputs that do not belong in `C:\quant_envs\state` or `data_persistence/`

## Mandatory Lifecycle Rules (Delete-After-Apply)

1. **Git-Ignored by Default**: `.gitignore` ignores `_staging/*` while keeping `!_staging/README.md` tracked.
2. **Delete-After-Apply**: Immediately after a delta, patch, or survey change is merged into canonical modules/docs and passes the verification gate:
   - `C:\Users\mis\miniconda3\python.exe -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q`
   - `C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py manifest --check`
   - `C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py verify`
   you **MUST delete** the temporary file(s) you placed in `_staging/`.
3. **Never Store Secrets or SQLite DBs Here**: Never place `.env`, API keys, session cookies, `.db`, `.sqlite`, or large `.json.gz` backups inside `_staging/` (`AGENTS.md` Safety Red Lines 1 & 2).
4. **Never Leave Legacy `apply_p*.py` Scripts in `scripts/`**: Put any temporary helper in `_staging/` during work and delete it before reporting completion.
