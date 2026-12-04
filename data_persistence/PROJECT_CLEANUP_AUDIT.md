# Project Cleanup & P88-P90 Consolidation Audit

- **Completed (Taipei)**: `2026-12-05 05:06:00+08:00`
- **SHA-256 Verified Bundle**: `p88_p90_master_upgrade_bundle.zip` (`477ef4777221cf55770a3003bb97b8af2b518f1770a5dd9b10b09316e919bc2d`) -> applied and moved into `scripts/archive_zips/`.

## 1. Consolidated & Removed `docs/`
- Merged active **Objective-Aware Alpha Lane** rules (`RETURN 30% / SHARPE 30% / CAPACITY 15% / BALANCED 25%`) and **P88–P90** architecture notes (`local_alpha_prescreener.py`, `multi_engine_allocator.py`, bounded penalty floor, `taker_ioc_crash`, `PerpCarryBasisStrategy` `ARCHIVED/DO_NOT_DEPLOY`) into [GEMINI.md](../GEMINI.md) and [PROJECT_MANIFEST.json](../PROJECT_MANIFEST.json).
- Verified file dependencies via regex & full offline pytest: only `docs/references/BRAIN_OFFICIAL_DATASETS_OPERATORS_AUDIT_2026_11_28.json` is loaded from disk (by `tests/test_p63_official_dataset_operator_utilization.py`), so that single JSON file was retained.
- Removed all remaining stale files under `docs/` (`docs/archive/`, `docs/references/*` except the P63 audit JSON, `docs/adr/`, `docs/research/`, `docs/handbook/`, and legacy root `.md` docs) via `git rm -r docs` + selective restore of the single referenced JSON.

## 2. Removed Stale Reports, Caches & Bundles
- Deleted stale `reports/project_hygiene_audit_latest.json` and unused `reports/` directory.
- Purged 14 regenerable `__pycache__/` directories and `.pytest_cache/`.
- Confirmed `.gitignore` excludes `__pycache__/`, `*.pyc`, `.pytest_cache/`, `data_persistence/*.log`, and `scripts/archive_zips/`.
- Archived `p88_p90_master_upgrade_bundle.zip` (and `.sha256.gdoc`) into `scripts/archive_zips/`.

## 3. Verified Active Knowledge Base Root (`BRAIN_官方知識庫與研究紀錄/`)
- Retained active canonical KBs only:
  - `worldquant_brain_official_kb_v154_clean_quant.json.gz`
  - `crypto_quant_kb_v63.json.gz`
  - `worldquant_brain_qualified_alphas_latest.xlsx`
  - `consultant_retest_master_vault.json` / `.csv` & `.gdoc` pointers
- No superseded `v140`–`v153`, `v49`–`v62`, or redundant `.docx` files remain in root.
