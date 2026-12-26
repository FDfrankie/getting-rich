---
name: quant-handoff
description: Token-efficient bootstrap and cross-AI delta handoff workflow for Antigravity Quant (getting-rich). Use at the start of any coding, ops, or audit session to minimize token waste, and at the end of any edit/patch to keep docs/AI_DELTA.md, PATCH_REGISTRY.json, and PROJECT_MANIFEST.json synchronized for all other AI agents.
---
# quant-handoff

Keep every AI session aligned in under 400 tokens instead of re-reading full docs or raw git history.

## Session Start (Fast Bootstrap)

1. Read `AGENTS.md` and `docs/AI_DELTA.md` first (~90 lines total); read `docs/SURVEY_DIGEST.md` (~40 lines) for distilled Survey rules/wiring status; skip reading full `docs/QUANT_OPS_RUNBOOK.md` unless you need a specific submission track or checklist.
2. Check `_staging/` for pending `install_p*.py` or `PATCH_P*_AUTO_*.md`. Audit every staged patch against live `shared_constants.py` and `fastexpr_linter.py` before running; fix unreasonable rules rather than applying blindly.
3. Query all 5 knowledge namespaces (incl. `55,900` verbatim Survey entries / `70,094` P579 audited records) in `< 50 ms` without opening `.json.gz`:
   `C:\Users\mis\miniconda3\python.exe -B scripts/kb_pipeline.py query --theme <THEME> --q "<keywords>" --verbatim --top 5`
4. Local C: mirror for Gemini: `C:\quant\炒幣` mirrors `G:\我的雲端硬碟\炒幣` via scheduled task `RcloneCryptoLocalBisync` (`C:\quant\sync_crypto.ps1`). Run `sync_crypto.ps1` after major edits so local Gemini always reads fresh files.

## Session End (Cross-AI Sync)

1. Verify zero `#` comments in modified/added `.py` files, `py_compile -W error`, targeted `pytest`, `quant_ops_cli.py manifest --check`, and `quant_ops_cli.py verify`.
2. Delete applied scripts from `_staging/` (keep `_staging/README.md` only).
3. Record one compact row in `docs/AI_DELTA.md` (auto-capped at last 10 entries):
   `C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py delta --id P<N> --scope "<Area>" --summary "<concise change & active gotcha>"`
4. Stage explicit file paths only (never `git add -A`, never `.env` or `.db`), commit, and push.
5. Single-instance restart Windows scheduled tasks by filtering `Win32_Process` on `Name -match '^python'` + `CommandLine` and killing stale child PIDs before `Start-ScheduledTask`.
