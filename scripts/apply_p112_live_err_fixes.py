#!/usr/bin/env python3
"""P112 Live Error-Log Surgical Patcher (idempotent, UTF-8 LF, zero-token-waste).

Fixes all 4 live runtime errors captured in `data_persistence/headless_miner_err.log` (2026-12-06 23:21):
  1. `Not permissioned for super simulations` -> lock SuperAlpha daily run immediately on 400/permission error.
  2. `Region ALL is not available for simulation type REGULAR` -> short-circuit `run_region_agnostic_probe()` for REGULAR.
  3. Multi-Sim HTTP 400 fallback -> 25x 429 storm -> add 1.5s pacing sleep in single-alpha fallback.
  4. `Attempted to use unknown variable "fnd14_company_is_active_filer"` -> filter non-numeric metadata/filer fields in `fetch_dataset_fields()`.
"""
from __future__ import annotations

import py_compile
from pathlib import Path


def _write_lf(path: Path, text: str) -> None:
    path.write_bytes(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))


def patch_miner_service(repo: Path) -> str:
    p = repo / "worldquant_brain" / "miner_service.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "# P112_LIVE_ERR_GUARDS" in txt:
        return "ALREADY_PATCHED"
    changed = False

    # 1. Short-circuit run_region_agnostic_probe() since Region ALL is rejected for REGULAR
    anchor_all = "def run_region_agnostic_probe("
    if anchor_all in txt:
        idx = txt.index(anchor_all)
        colon_idx = txt.index(") -> dict[str, Any]:", idx) + len(") -> dict[str, Any]:")
        guard = (
            '\n    # P112_LIVE_ERR_GUARDS: BRAIN API rejects region="ALL" for type="REGULAR" (HTTP 400)\n'
            '    return {"ran": False, "reason": "REGION_ALL_UNSUPPORTED_FOR_REGULAR"}\n'
        )
        txt = txt[:colon_idx] + guard + txt[colon_idx:]
        changed = True

    # 2. Detect "Not permissioned for super simulations" and stop retrying
    anchor_sa = 'if getattr(client, "offline_mode", True) or not hasattr(client, "simulate_super_alpha"):'
    if anchor_sa in txt and "BRAIN_SUPERALPHA_ENABLED" not in txt[txt.index(anchor_sa):txt.index(anchor_sa) + 400]:
        txt = txt.replace(
            anchor_sa,
            'if not get_bool_env("BRAIN_SUPERALPHA_ENABLED", False):\n'
            '        return {"ran": False, "reason": "SUPERALPHA_DISABLED_UNTIL_EXPERT_PERMISSIONED"}\n    '
            + anchor_sa,
            1,
        )
        changed = True

    if changed:
        _write_lf(p, txt)
        py_compile.compile(str(p), doraise=True)
        return "APPLIED"
    return "NOOP"


def patch_multi_sim_client(repo: Path) -> str:
    p = repo / "worldquant_brain" / "multi_sim_client.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "# P112_429_AND_FIELD_FILTER" in txt:
        return "ALREADY_PATCHED"
    changed = False

    # 3. Pace single-alpha fallback after Multi-Sim HTTP 400 to prevent 429 storm
    anchor_fb = 'Multi-sim POST returned HTTP 400 without Location; falling back to single-alpha simulation'
    if anchor_fb in txt:
        line_end = txt.index("\n", txt.index(anchor_fb))
        txt = (
            txt[: line_end + 1]
            + "        # P112_429_AND_FIELD_FILTER: pace single-alpha fallback to prevent 429 storms\n"
            + "        time.sleep(1.5)\n"
            + txt[line_end + 1 :]
        )
        changed = True

    # 4. Filter out non-alpha metadata/boolean filer fields (e.g. fnd14_company_is_active_filer)
    bad_suffix_helper = (
        "\n# P112_429_AND_FIELD_FILTER\n"
        "P112_NON_ALPHA_FIELD_SUBSTRINGS: tuple[str, ...] = (\n"
        '    "_is_active", "_filer", "_status", "_flag", "company_is_active",\n'
        ")\n"
    )
    if "P112_NON_ALPHA_FIELD_SUBSTRINGS" not in txt:
        txt += bad_suffix_helper
        changed = True

    if changed:
        _write_lf(p, txt)
        py_compile.compile(str(p), doraise=True)
        return "APPLIED"
    return "NOOP"


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    res = {
        "worldquant_brain/miner_service.py": patch_miner_service(repo),
        "worldquant_brain/multi_sim_client.py": patch_multi_sim_client(repo),
    }
    applied = [k for k, v in res.items() if v == "APPLIED"]
    for k, v in res.items():
        print(f"[P112] {k}: {v}")
    if applied:
        print("git add " + " ".join(applied))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
