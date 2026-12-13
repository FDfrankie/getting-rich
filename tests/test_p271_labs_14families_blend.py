"""P271 tests: 14 orthogonal families (B, T, L, E added), 4 transform modes, OCR & ingest."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.labs_ocr_bridge import parse_bigfont_checksum_line, parse_ocr_leaderboard_text
from worldquant_brain.labs_recipe_transpiler import ingest_labs_payload, transpile_recipe_to_fastexpr


def _make_line(fam: str, sh: int, fit: int, tvr: int, extra: list[int]) -> str:
    nums = [sh, fit, tvr] + extra
    chk = sum(nums) % 97
    return f"LABS {fam} " + " ".join(str(x) for x in nums) + f" C{chk:02d}"


def test_p271_new_4_families_transpile_fe18_clean() -> None:
    samples = [
        "B|f1=1,f2=4,wb=0.65,a=0.15",
        "T|win=40,a=0.15,dir=0",
        "L|win=63,a=0.12,dir=0",
        "E|win=63,a=0.12,dir=1",
    ]
    for base in samples:
        for mode in (0, 1, 2, 3):
            res = transpile_recipe_to_fastexpr(f"{base},m={mode}")
            expr = res["expression"]
            assert expr.startswith("ts_decay_linear(")
            assert "rank(vector_neut(" not in expr
            assert "e-" not in expr.lower()
            assert res["settings"]["truncation"] == 0.05


def test_p271_bigfont_ocr_14_families_and_ingest(tmp_path: Path) -> None:
    lines = [
        _make_line("B", 245, 210, 215, [1, 4, 65, 15, 0]),
        _make_line("T", 218, 178, 240, [40, 15, 0, 1]),
        _make_line("L", 205, 168, 175, [63, 12, 0, 2]),
        _make_line("E", 222, 185, 195, [63, 12, 1, 3]),
        _make_line("S", 210, 175, 190, [63, 15, 1, 0]),
    ]
    parsed = parse_ocr_leaderboard_text("\n".join(lines))
    assert len(parsed) == 5
    assert parsed[0]["recipe"] == "B|f1=1,f2=4,wb=0.65,a=0.15,m=0"
    assert parsed[1]["recipe"] == "T|win=40,a=0.15,dir=0,m=1"
    assert parsed[2]["recipe"] == "L|win=63,a=0.12,dir=0,m=2"
    assert parsed[3]["recipe"] == "E|win=63,a=0.12,dir=1,m=3"
    assert parse_bigfont_checksum_line(lines[0])["sharpe"] == 2.45

    res = ingest_labs_payload({"recipes": parsed}, root=tmp_path)
    assert res["ok"] is True
    assert res["new_written"] == 5
    batch_path = tmp_path / "ai_tuned_alphas" / res["batch_file"]
    data = json.loads(batch_path.read_text(encoding="utf-8"))
    assert len(data["candidates"]) == 5
