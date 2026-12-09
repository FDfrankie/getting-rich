# Antigravity Quant — AI Agent Contract (Thin Layer)

## AI Fast-Bootstrap (Read First Every Session)
- Check `_staging/PENDING_UPGRADE_*.json` first: if present, execute its `apply_cmd`, verify, and delete the `_staging/` transient bundle (Delete-After-Apply).
- Single Source of Truth: `PATCH_REGISTRY.json` (`head_applied_patch`, `next_patch_id`, `active_kb`), `PROJECT_MANIFEST.json`, and `docs/AI_QUANT_HOT_INDEX.md`.

## Architecture & Source of Truth
- **Repository**: GitHub `FDfrankie/getting-rich` (portable workspace root; never hardcode local drive letters).
- **Manifest & Patch Registry**: `PROJECT_MANIFEST.json` (generated via `python -B scripts/generate_project_manifest.py`) and `PATCH_REGISTRY.json` (single source of truth for `next_patch_id`, active KBs, and canonical scripts).
- **Dual Tracks**:
  1. **WorldQuant BRAIN (`worldquant_brain/`)**: Research Consultant (Gold), 10 Gold base regions (`USA, JPN, AMR, GBR, EUR, DEU, ASI, IND, GLB, CHN`) + 3 Grand Master campaign-unlocked regions (`KOR, HKG, TWN`, live `2026-12-07`–`2027-01-03`) = 13 live-unlocked regions, `8 x 10 = 80` max concurrent Multi-Sim capacity, 4h Biometrics TTL.
  2. **Crypto USDT-M (`crypto_trading/`, `portfolio/`)**: `LOCAL_PAPER` / `BITUNIX_LIVE` multi-symbol runner (`3m/5m` + `cta_trend_4h` on `BTC/USDT:4h`, `ETH/USDT:4h`).

## AI Survey Priority Order & File Lifecycle
- Follow the strict **P0 -> P4 Survey Priority Order** and **Package Ownership Registry** in [`docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md`](docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md) before reading or modifying source modules.
- **Transient `_staging/` & Delete-After-Apply**: Put temporary survey deltas, notes, or one-off migration helpers ONLY in `_staging/`, verify changes through the Verification Gate, and delete the transient files immediately after apply. Never accumulate `apply_p*.py` or `archive_patches/` clutter in `scripts/`.

## AI Knowledge & Data Access Protocol (100% Zero-Waste Utilization)
- **Never** open raw 20+ MB `BRAIN_官方知識庫與研究紀錄/*.json.gz` files directly.
- Read `docs/AI_QUANT_HOT_INDEX.md` (~2.5K tokens) + `PATCH_REGISTRY.json` + `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md` first.
- To query **100%** of all surveyed BRAIN + Crypto records in `<50 ms`, run:
  `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`
- Machine-readable runtime artifacts compiled by `python scripts/compile_kb_for_ai_and_runtime.py`:
  - `data_persistence/kb_runtime_seeds.json` (verified placeholder-free Gold-safe BRAIN FastExpr seeds)
  - `data_persistence/crypto_kb_runtime_rules.json` (distilled Crypto KB pillars & actionable rules)
  - `data_persistence/kb_catalog_summary.json` (complete map of all indexed sections & pillars)

## Non-Negotiable Safety Red Lines
1. Never touch `.env` or `scripts/archive_zips/p39_golden_baseline_backup_20261123.zip`.
2. Keep `alpha_vault.db`, `kb_search_index.sqlite`, and all runtime SQLite DBs strictly on local disk (`QUANT_LOCAL_STATE_DIR`), NEVER inside cloud-synced drives.
3. Never run `git add -A` or `git add .`; always stage files explicitly and verify no `.env`, keys, DBs, or `__pycache__` are tracked.
4. Before restarting `Quant_BrainMiner` or `Quant_CryptoBot`, kill orphan Python processes first so scheduled tasks stay single-instance.
5. Always write JSON, script, and governance files as **BOM-free UTF-8 with pure LF (`\n`)** (never PowerShell 5.1 `Set-Content -Encoding UTF8`).

## Verification Gate
```powershell
python -B -m pytest tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
python -B scripts/generate_project_manifest.py --check
```

- **5-Namespace Zero-Orphan Search (`scripts/index_all_project_data.py` + `scripts/query_kb_index.py`)**: Query `--kb all|brain|crypto|catalog|vault|reports` to access 100% of BRAIN KBs, Crypto KBs, authenticated operators/datasets/Alphas=0 fields, historical retest vault, and live strategy reports in `<50 ms`.
