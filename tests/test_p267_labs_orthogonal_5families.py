"""P267 tests: 5 orthogonalized families (F, P, S, D, V), big-font OCR parsing, and real loader validation."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.labs_ocr_bridge import parse_bigfont_checksum_line, parse_ocr_leaderboard_text
from worldquant_brain.labs_recipe_transpiler import ingest_labs_payload, transpile_recipe_to_fastexpr


def test_p267_transpile_all_orthogonal_families() -> None:
    samples = [
        "F|wy=0.80,wc=0.20,wd=0.50,a=0.15",
        "P|ba=0.04,sa=0.18,wv=0.70",
        "S|win=63,a=0.15,dir=1",
        "D|win=126,a=0.10,dir=0",
        "V|win=40,a=0.25,dir=0",
    ]
    for s in samples:
        res = transpile_recipe_to_fastexpr(s)
        expr = res["expression"]
        assert "group_rank(vector_neut(" in expr
        assert "subindustry)" in expr
        assert "e-" not in expr.lower()
        assert res["settings"]["truncation"] == 0.05


def test_p267_bigfont_parse_s_d_v_and_ingest(tmp_path: Path) -> None:
    # S: 215+180+210+63+15+1 = 684; 684 % 97 = 5
    s_line = "LABS S 215 180 210 63 15 1 C05"
    # D: 205+175+190+126+10+0 = 706; 706 % 97 = 27
    d_line = "LABS D 205 175 190 126 10 0 C27"
    # V: 225+195+240+40+25+0 = 725; 725 % 97 = 46
    v_line = "LABS V 225 195 240 40 25 0 C46"

    parsed = parse_ocr_leaderboard_text("\n".join([s_line, d_line, v_line]))
    assert [x["recipe"] for x in parsed] == [
        "S|win=63,a=0.15,dir=1",
        "D|win=126,a=0.1,dir=0",
        "V|win=40,a=0.25,dir=0",
    ]
    assert parse_bigfont_checksum_line(s_line)["sharpe"] == 2.15

    res = ingest_labs_payload({"recipes": parsed}, root=tmp_path)
    assert res["ok"] is True
    assert res["new_written"] == 3
    batch_path = tmp_path / "ai_tuned_alphas" / res["batch_file"]
    data = json.loads(batch_path.read_text(encoding="utf-8"))
    assert len(data["candidates"]) == 3
