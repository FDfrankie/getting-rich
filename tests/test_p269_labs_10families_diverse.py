"""P269 tests: 10 diverse families (F, P, S, D, V, G, K, Q, M, R), 4 transform modes, OCR & ingest."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.labs_ocr_bridge import parse_bigfont_checksum_line, parse_ocr_leaderboard_text
from worldquant_brain.labs_recipe_transpiler import ingest_labs_payload, transpile_recipe_to_fastexpr


def _make_line(fam: str, sh: int, fit: int, tvr: int, extra: list[int]) -> str:
    nums = [sh, fit, tvr] + extra
    chk = sum(nums) % 97
    return f"LABS {fam} " + " ".join(str(x) for x in nums) + f" C{chk:02d}"


def test_p269_all_10_families_and_4_modes() -> None:
    samples = [
        "F|wy=0.70,wc=0.30,wd=0.40,a=0.15",
        "P|ba=0.04,sa=0.18,wv=0.65",
        "S|win=63,a=0.15,dir=1",
        "D|win=126,a=0.12,dir=0",
        "V|win=40,a=0.20,dir=0",
        "G|wg=0.50,wv=0.40,a=0.22",
        "K|win=20,a=0.18,dir=0",
        "Q|wq=0.60,win=63,a=0.12",
        "M|wl=63,wr=0.50,a=0.15",
        "R|sub=2,a=0.18,dir=1",
    ]
    for base in samples:
        for mode in (0, 1, 2, 3):
            res = transpile_recipe_to_fastexpr(f"{base},m={mode}")
            expr = res["expression"]
            assert expr.startswith("ts_decay_linear(")
            assert "rank(vector_neut(" not in expr
            assert "e-" not in expr.lower()
            assert res["settings"]["truncation"] == 0.05


def test_p269_bigfont_ocr_10_families_and_legacy(tmp_path: Path) -> None:
    lines = [
        _make_line("F", 220, 185, 250, [70, 30, 40, 15, 1]),
        _make_line("P", 230, 195, 260, [4, 18, 65, 3]),
        _make_line("S", 210, 175, 190, [63, 15, 1, 0]),
        _make_line("D", 200, 170, 180, [126, 12, 0, 2]),
        _make_line("V", 215, 180, 220, [40, 20, 0, 1]),
        _make_line("G", 225, 190, 280, [50, 40, 22, 0]),
        _make_line("K", 205, 168, 210, [20, 18, 0, 3]),
        _make_line("Q", 198, 165, 160, [60, 63, 12, 2]),
        _make_line("M", 212, 178, 230, [63, 50, 15, 0]),
        _make_line("R", 235, 202, 240, [2, 18, 1, 1]),
        # Legacy P267 line without m
        _make_line("S", 195, 160, 195, [40, 15, 1]),
    ]
    parsed = parse_ocr_leaderboard_text("\n".join(lines))
    assert len(parsed) == 11
    assert parsed[5]["recipe"] == "G|wg=0.5,wv=0.4,a=0.22,m=0"
    assert parsed[6]["recipe"] == "K|win=20,a=0.18,dir=0,m=3"
    assert parsed[7]["recipe"] == "Q|wq=0.6,win=63,a=0.12,m=2"
    assert parsed[8]["recipe"] == "M|wl=63,wr=0.5,a=0.15,m=0"
    assert parsed[9]["recipe"] == "R|sub=2,a=0.18,dir=1,m=1"
    assert parsed[10]["recipe"] == "S|win=40,a=0.15,dir=1"
    assert parse_bigfont_checksum_line(lines[9])["sharpe"] == 2.35

    res = ingest_labs_payload({"recipes": parsed}, root=tmp_path)
    assert res["ok"] is True
    assert res["new_written"] == 11
    batch_path = tmp_path / "ai_tuned_alphas" / res["batch_file"]
    data = json.loads(batch_path.read_text(encoding="utf-8"))
    assert len(data["candidates"]) == 11
