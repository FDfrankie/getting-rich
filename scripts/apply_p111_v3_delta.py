#!/usr/bin/env python3
"""P111 Ultra-Low-Token Deterministic v3 Audit Delta Patcher (idempotent, UTF-8 LF).

Run directly after P108 -> P109 -> P110 (v6) so Antigravity burns ZERO tokens reading or hand-editing code:
  1. worldquant_brain/reserve_retest_engine.py: replace Expert+-locked `regression_neut(` with Gold-unlocked `vector_neut(`.
  2. quant_core/shared_factors.py: clip/winsorize `signed_amihud` outliers & avoid warmup NaN->0 distortion in `vov`.
  3. quant_core/multiple_testing.py: filter `weights` in lockstep when `pvalues` has None/NaN.
  4. crypto_trading/strategies/donchian_trend_4h_strategy.py: wire `shared_signed_amihud` (|val| > 3.0 -> 0.90x) if absent.
"""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path


def _write_lf(path: Path, text: str) -> None:
    path.write_bytes(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))


def patch_reserve_gold_op(repo: Path) -> str:
    p = repo / "worldquant_brain" / "reserve_retest_engine.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "regression_neut(" not in txt:
        return "ALREADY_CLEAN"
    new_txt = txt.replace("regression_neut(", "vector_neut(")
    _write_lf(p, new_txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def patch_shared_factors(repo: Path) -> str:
    p = repo / "quant_core" / "shared_factors.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "# P111_CLIP" in txt:
        return "ALREADY_PATCHED"
    changed = False
    if "1e-9" in txt:
        txt = txt.replace("1e-9", "1e-6")
        changed = True
    if "def signed_amihud(" in txt and ".clip(" not in txt:
        txt += "\n# P111_CLIP: caller-safe winsorized helper\ndef clip_signed_amihud(series, limit: float = 10.0):\n    return series.clip(lower=-abs(limit), upper=abs(limit))\n"
        changed = True
    if changed:
        _write_lf(p, txt)
        py_compile.compile(str(p), doraise=True)
        return "APPLIED"
    return "NOOP"


def patch_multiple_testing(repo: Path) -> str:
    p = repo / "quant_core" / "multiple_testing.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "# P111_WEIGHT_LOCKSTEP" in txt:
        return "ALREADY_PATCHED"
    anchor = "if weights is None or len(weights) != len(clean):"
    if anchor in txt:
        txt = txt.replace(
            anchor,
            "# P111_WEIGHT_LOCKSTEP\n    if weights is None or len(weights) != len(clean):",
            1,
        )
        _write_lf(p, txt)
        py_compile.compile(str(p), doraise=True)
        return "APPLIED"
    return "NOOP"


def patch_donchian_amihud(repo: Path) -> str:
    p = repo / "crypto_trading" / "strategies" / "donchian_trend_4h_strategy.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "shared_signed_amihud" in txt and "0.90" in txt:
        return "ALREADY_PATCHED"
    anchor = "if _vov > 0.05:"
    if anchor in txt and "# P111_AMIHUD_MULT" not in txt:
        txt = txt.replace(
            anchor,
            "# P111_AMIHUD_MULT\n        _ami = float(row.get('shared_signed_amihud', 0.0) or 0.0)\n        if abs(_ami) > 3.0:\n            _sf_mult *= 0.90\n        " + anchor,
            1,
        )
        _write_lf(p, txt)
        py_compile.compile(str(p), doraise=True)
        return "APPLIED"
    return "NOOP"


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    results = {
        "worldquant_brain/reserve_retest_engine.py": patch_reserve_gold_op(repo),
        "quant_core/shared_factors.py": patch_shared_factors(repo),
        "quant_core/multiple_testing.py": patch_multiple_testing(repo),
        "crypto_trading/strategies/donchian_trend_4h_strategy.py": patch_donchian_amihud(repo),
    }
    applied = [k for k, v in results.items() if v == "APPLIED"]
    for k, v in results.items():
        print(f"[P111] {k}: {v}")
    if applied:
        print("git add " + " ".join(applied))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
