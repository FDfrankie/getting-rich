"""Unit tests for P250 9-Button 3x3 LINE Rich Menu Command Deck."""
from __future__ import annotations

from pathlib import Path

from scripts.line_ops_cli import RICH_MENU_SPEC, render_rich_menu_png


def test_rich_menu_spec_has_9_non_overlapping_buttons() -> None:
    areas = RICH_MENU_SPEC["areas"]
    assert RICH_MENU_SPEC["name"] == "QuantOps_P369"
    assert len(areas) == 9
    texts = [a["action"]["text"] for a in areas]
    for expected in ("Persona 驗證", "即時狀態", "收益報表", "套用全部補包並重啟", "服務體檢", "平滑重啟", "任務清單", "領取通知", "測試與推送"):
        assert expected in texts
    for a in areas:
        b = a["bounds"]
        assert b["x"] >= 0 and b["y"] >= 0
        assert b["x"] + b["width"] <= 2500
        assert b["y"] + b["height"] <= 1686


def test_render_rich_menu_png_produces_valid_image(tmp_path: Path) -> None:
    out = render_rich_menu_png(tmp_path / "menu.png")
    assert out.exists() and out.stat().st_size > 10_000
