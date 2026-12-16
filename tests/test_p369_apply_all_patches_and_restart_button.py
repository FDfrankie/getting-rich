from __future__ import annotations

from pathlib import Path


def test_p369_rich_menu_button_and_empty_staging_auto_restart(tmp_path: Path, monkeypatch) -> None:
    from notifications import line_remote_ops as lro
    from scripts.line_ops_cli import BUTTON_CELLS, RICH_MENU_SPEC

    texts = [c[5] for c in BUTTON_CELLS]
    assert "套用全部補包並重啟" in texts
    assert RICH_MENU_SPEC["name"] == "QuantOps_P369"

    (tmp_path / "_staging").mkdir(parents=True, exist_ok=True)
    restarted_calls: list[bool] = []
    monkeypatch.setattr(lro, "_trigger_auto_smooth_restart", lambda r, include_crypto=True: (restarted_calls.append(include_crypto) or True))
    replied: list[list[str]] = []

    for cmd in ("套用全部補包並重啟", "套用最新補包"):
        res = lro.handle_remote_ops_command(
            cmd,
            proj_root=tmp_path,
            reply_token="tok_free",
            replier=lambda tok, msgs: replied.append(list(msgs)),
            pusher=lambda msg: None,
            async_exec=False,
        )
        assert res is not None and res["ok"] is True
        assert res["restart_scheduled"] is True
    assert len(restarted_calls) == 2
    assert all(restarted_calls)
