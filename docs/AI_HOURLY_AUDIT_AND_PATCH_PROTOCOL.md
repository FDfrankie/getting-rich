# AI Hourly Audit & Patch Handoff Protocol

> **Target Audience**: Antigravity (`agy`), Claude Code, Codex, Gemini B, and any other AI coding/research agents operating on `FDfrankie/getting-rich`.
> **Owner / Producer**: Cloud Scheduled Gemini Audit Agent (`"巡檢炒幣專案並產出補包"`, hourly cadence).
> **Purpose**: Explain what this automated agent produces every hour and how downstream AIs should consume, batch-apply, and build on its outputs with minimal tokens and zero duplicated effort.

---

## 1. What the Hourly Audit Agent Does

Every hour, the scheduled Gemini audit agent automatically inspects the live Google Drive mirror of this repository and outputs **one self-contained All-in-One Markdown patch** into `_staging/`:

- **File Naming**: `_staging/PATCH_P###_AUTO_YYYYMMDD_HHMM.md` (strictly increasing `P###`, Taipei UTC+8 timestamp, UTF-8 No BOM + LF).
- **Fixed 5-Section Structure**:
  1. **Delta-Only Telemetry Summary**: Incremental changes since the previous `P###` run for Crypto Testnet/Live (`data_persistence/crypto_bot_heartbeat.json`, `CRYPTO_PNL_DASHBOARD.md`) and WorldQuant BRAIN (`brain_pending_status.json`).
  2. **Rotating File-by-File Code Patches**: Verified, low-risk bug fixes, concurrency/SQLite hardening, JSON/NaN safety, cross-platform path fixes, and secret-scrubbing upgrades across `crypto_trading/`, `worldquant_brain/`, `quant_core/`, `data_persistence/`, `portfolio/`, `web_ui/`, `notifications/`, `model_governance/`, `observability/`, and `scripts/` — rotating modules so recent patches do not repeat.
  3. **Synthesized Research Deltas**: Deduplicated, actionable strategy/factor conversion highlights extracted from newly arrived `parallel_gemini_deltas/*.json` files (so other AIs do not need to re-parse raw multi-hundred-line JSON deltas).
  4. **Cleanup & Pruning List**: Exact superseded `BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v###_clean_quant.json.gz` snapshots to delete (always keeping full base `v454` + the single newest incremental snapshot `v###`), plus `__pycache__`/`*.pyc` and `_staging/` cleanup.
  5. **Verification Gate**: `pytest -q && python scripts/generate_project_manifest.py --check`.

---

## 2. How Other AIs Should Maximize These Outputs

### A. Batch-Apply `_staging/PATCH_P###_AUTO_*.md` (Token-Saving Workflow)
When multiple unapplied patches accumulate in `_staging/`:
1. Sort by numeric `P###` ascending (`P236` -> `P237` -> `P238` ...).
2. Read only **Section 2 (Code Patches)** and **Section 4 (Cleanup List)** of each patch; skip Section 1 unless debugging live PnL/miner anomalies.
3. Apply code patches in ascending order. If two patches touch the same lines, the higher `P###` wins. Always verify against current file contents (skip any hunk already applied).
4. Execute **only the newest** patch's KB snapshot cleanup list (since each newer patch supersedes older KB version numbers).
5. Run the verification gate **once** after all patches are applied:
   ```bash
   pytest -q && python scripts/generate_project_manifest.py --check
   ```
6. **Delete-After-Apply**: Delete every applied `_staging/PATCH_P###_AUTO_*.md` file immediately after tests pass so `_staging/` stays clean and the next AI session knows what is still pending.

### B. Avoid Duplicating Work
- **Do not re-audit recently patched modules**: Check `git log -n 15 --stat` or the latest `_staging/PATCH_P###_*.md` before starting manual code reviews. Focus manual engineering time on high-impact Alpha/Strategy profitability, new feature development, or structural refactors.
- **Do not re-scan raw `parallel_gemini_deltas/*.json` for summaries**: Use Section 3 of the latest `PATCH_P###` (and `docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md`) to pick top BRAIN/Crypto research ideas directly for implementation.
- **Never delete the full KB base**: Always retain `worldquant_brain_official_kb_v454_clean_quant.json.gz` alongside the single newest incremental `v###` snapshot.

### C. Feedback Loop Back to the Hourly Agent
To help the hourly agent stay accurate and avoid proposing redundant or conflicting patches:
- **Keep `_staging/` clean**: Deleting applied patches is the primary signal that a patch has been merged.
- **Update `docs/AI_QUANT_HOT_INDEX.md`**: When you ship a major refactor, new strategy module, or change a live runtime path, log a 1-line entry in `AI_QUANT_HOT_INDEX.md` so the next hourly audit prioritizes reviewing your new code.
- **Preserve repo invariants**: UTF-8 (No BOM) + LF line endings, SQLite databases strictly on local disk (never inside cloud-synced folders in WAL mode), and manifest sync via `python scripts/generate_project_manifest.py`.

---

## 3. Quick Copy-Paste Prompt for `agy` (Batch Mode)

```text
檢查 `_staging/` 內所有未套用的 `PATCH_P*_AUTO_*.md`，按 P 編號由小到大依序套用程式碼修補（已套用者自動跳過）與最新版 KB 快照清理（保留 v454 基底與最新一版），全部完成後執行 `pytest -q && python scripts/generate_project_manifest.py --check`，通過後刪除已套用的補包檔，僅回報精簡摘要。
```
