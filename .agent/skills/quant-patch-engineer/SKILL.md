---
name: quant-patch-engineer
description: Design, sandbox-test, and upload idempotent patch installers for the user's Antigravity Quant project (WorldQuant BRAIN miner, Binance crypto bot, LINE ops bot, and BRAIN Labs OCR bridge). Use whenever the user asks to fix a bug, upgrade system code, process LINE inbox engineering tasks, update LINE Rich Menu or webhook handlers, or deploy a zero-agy-quota patch to Google Drive _staging. Do NOT trigger for pure BRAIN Alpha formula tuning (use brain-alpha-tuner) or unrelated coding tasks.
---
# quant-patch-engineer

Build, verify, and apply updates directly to the Antigravity Quant local NTFS mirror (`C:\quant\炒幣`, synced with `G:\我的雲端硬碟\炒幣` via `RcloneCryptoLocalBisync`), or stage self-contained idempotent Python patch installers (`install_p<N>_<topic>.py`) as fallback.

## When to Use

- The user reports a runtime bug, service crash, OCR miss, or unexpected behavior in `Quant_BrainMiner`, `headless_crypto_bot.py`, `Quant_LineWebhook`, or `scripts/labs_ocr_bridge.py`.
- The user asks to add features, update the LINE Rich Menu, or handle engineering items from `OWNER_INBOX.md` / `data_persistence/line_task_queue.json`.
- The user requests a patch installer uploaded to Google Drive `_staging`.

## Steps

1. Inspect live code and project state before designing any edit.
   - Read `AGENTS.md`, `docs/AI_DELTA.md` (latest 10 deltas), and target source files (`worldquant_brain/`, `notifications/`, `scripts/`, `data_persistence/`).
   - Check root `PATCH_REGISTRY.json` (`next_patch_id`) AND `_staging/` so `P<N>` never collides (`max(next_patch_id, max_staging + 1)`).
   - Reuse SSOT helpers (`worldquant_brain.fastexpr_linter.lint_fastexpr`, `worldquant_brain.shared_constants`, `quant_core.io_utils`, `data_persistence.state_paths`) instead of duplicating regexes or lock lists (only `HKG/KOR/TWN` are locked; all 10 including `AMR` are unlocked).

2. Enforce standing safety red lines on every patch.
   - Never modify `.env`.
   - Never delete active local SQLite databases (`C:\quant_envs\state\*.db`) or active Knowledge Base files.
   - Never disable `BRAIN_AUTO_SUBMIT_ENABLED`.
- Never set `live_order_entry_approved=true` without explicit user approval in the current turn (new Crypto sleeves like `C_ac_r` / `BLEND_BC` run `BINANCE_TESTNET` only).
   - Never delete/prune unique candidates in `ai_tuned_alphas/` (Zero Pruning), and never start/restart `Quant_WebUI` (permanently disabled).

3. Author a single-file idempotent installer `install_p<N>_<topic>.py`.
   - Accept `--root` (default `.`) and resolve paths relative to `root`.
   - Write all modified or created text files with explicit UTF-8 encoding and LF line endings (`encoding="utf-8", newline="\n"`).
   - Make every patch safe to run multiple times in a row without duplicating blocks or corrupting files.
   - Include a dedicated unit test file `tests/test_p<N>_<topic>.py` covering both the happy path and regression cases.

4. Verify completely before staging or committing.
   - Run `install_p<N>_<topic>.py --root <tmp>` twice consecutively in a clean temp directory to prove idempotency.
   - Run `python -m py_compile` on every modified or created Python file.
   - Run `pytest -q` on the new test file and confirm all tests pass.

5. Stage and deliver copy-paste-ready handoff instructions.
   - Place `install_p<N>_<topic>.py` into `_staging/` and provide a direct link when uploading via Drive.
   - Whenever providing standalone code (such as a BRAIN Labs notebook cell or script), always deliver complete, self-contained, copy-paste-ready code rather than partial diffs.
   - Prefix Windows PowerShell commands with `cd "C:\quant\炒幣";` (or `G:\我的雲端硬碟\炒幣` when editing Drive directly) and invoke Python via `C:\Users\mis\miniconda3\python.exe` with `-B` and `-o cache_dir=C:\quant_envs\runtime\pytest_cache`.
   - Remind the user they can reply `套用最新補包` in LINE (and `完成任務 <ID>` if closing an inbox task) to apply with zero agy quota.

## Gotchas

- `schtasks /End /TN Quant_LineWebhook` can leave a child `python.exe` holding port `8788`. When restarting the LINE webhook server, terminate matching `line_webhook_server` processes before `schtasks /Run /TN Quant_LineWebhook` and wait 3 seconds before probing.
- Amazon DCV BRAIN Labs runs in an internet-blocked, clipboard-blocked `<canvas>` stream. Browser DOM scraping cannot read inside the canvas; use the Windows WinRT OCR bridge (`scripts/labs_ocr_bridge.py` + `scripts/win_ocr_image.ps1`) with `en-US` OCR preferred and 2x upscaling.
- Never assume the repo lives on the Windows Desktop. The active local NTFS repo path is `C:\quant\炒幣` (mirrored to `G:\我的雲端硬碟\炒幣` every 5 min via `C:\quant\sync_crypto.ps1`).
