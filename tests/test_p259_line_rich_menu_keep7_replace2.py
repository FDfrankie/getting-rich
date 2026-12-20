"""P259 tests: Keep 7 original LINE Rich Menu buttons untouched, replace only 持倉與菁英 & 跑測試."""
from __future__ import annotations

import os

import json
from pathlib import Path

from notifications.line_bot_handler import (
    _build_profit_report,
    _build_status_report,
    handle_line_text_command,
)
import scripts.line_ops_cli as rm_mod


def test_rich_menu_keeps_7_original_replaces_only_2(tmp_path: Path) -> None:
    assert rm_mod.RICH_MENU_SPEC["name"] == "QuantOps_P369"
    assert len(rm_mod.BUTTON_CELLS) == 9
    expected = [
        (0, 0, "Persona 驗證"),
        (1, 0, "即時狀態"),
        (2, 0, "收益報表"),
        (0, 1, "套用全部補包並重啟"),
        (1, 1, "服務體檢"),
        (2, 1, "平滑重啟"),
        (0, 2, "任務清單"),
        (1, 2, "領取通知"),
        (2, 2, "測試與推送"),
    ]
    actual = [(c[0], c[1], c[5]) for c in rm_mod.BUTTON_CELLS]
    assert actual == expected
    out_png = rm_mod.render_rich_menu_png(tmp_path / "menu_p259.png")
    assert out_png.exists() and out_png.stat().st_size > 10_000


def test_labs_bridge_report_in_status_profit_and_command(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "labs_ingested_recipes.json").write_text(
        json.dumps({
            "seen": {
                "h1": {
                    "recipe": "F|wy=0.62,wc=0.38,wd=0.10,a=0.08",
                    "sharpe": 1.88,
                    "fitness": 1.12,
                    "turnover": 0.19,
                    "ingested_at": "2026-12-12T19:00:00+00:00",
                }
            },
            "batches": [
                {"batch_id": "labs_20261212_190000", "file": "ai_tuned_alphas/ai_tuned_batch_labs_20261212_190000.json", "count": 1, "created_utc": "2026-12-12T19:00:00+00:00"}
            ],
        }),
        encoding="utf-8",
    )
    assert "BRAIN Pending" in _build_status_report(tmp_path, tmp_path)
    assert "BRAIN Pending" in _build_profit_report(tmp_path, None)
    replied: list[str] = []
    out = handle_line_text_command(
        "Labs 橋接",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="tok",
        root=tmp_path,
        state_dir=tmp_path,
        replier=lambda _t, msgs: replied.extend(msgs),
    )
    assert out["action"] == "LABS_BRIDGE"
    assert "F|wy=0.62,wc=0.38,wd=0.10,a=0.08" in replied[-1]
