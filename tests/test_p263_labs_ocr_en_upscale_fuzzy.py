"""P263 tests: Chinese-locale fuzzy OCR parsing, window exclusion, and end-to-end ingest."""
from __future__ import annotations

import threading
from pathlib import Path

from scripts.labs_ocr_bridge import (
    DEFAULT_EXCLUDE_KEYWORDS,
    DEFAULT_WINDOW_KEYWORDS,
    match_window_title,
    normalize_ocr_line,
    parse_ocr_leaderboard_text,
    run_ocr_cycle,
)


def test_match_labs_window_titles_and_exclusions() -> None:
    assert match_window_title("WorldQuant BRAIN - Google Chrome", DEFAULT_WINDOW_KEYWORDS, DEFAULT_EXCLUDE_KEYWORDS)
    assert match_window_title("labs_wave.ipynb - JupyterLab - Google Chrome", DEFAULT_WINDOW_KEYWORDS, DEFAULT_EXCLUDE_KEYWORDS)
    assert match_window_title("BRAIN Labs - Microsoft Edge", DEFAULT_WINDOW_KEYWORDS, DEFAULT_EXCLUDE_KEYWORDS)
    assert not match_window_title("WorldQuant BRAIN - Google Gemini - Google Chrome", DEFAULT_WINDOW_KEYWORDS, DEFAULT_EXCLUDE_KEYWORDS)
    assert not match_window_title("Windows PowerShell", DEFAULT_WINDOW_KEYWORDS, DEFAULT_EXCLUDE_KEYWORDS)


def test_fuzzy_chinese_locale_ocr_parsing() -> None:
    noisy = (
        "01. S = + 3 · 00 F = + 3 • 70 T = 0 . 173 丨 F l wy = 0 · 83 , wc = 0 . 17 , wd = 0 . 55 , a = 0 . 15\n"
        "02. S=+2.27 F=+2.93 T=0.083 I F | wy=0.92,wc=0.08,wd=0.39,a=0.06\n"
        "05. S = + 2 . 50 F = + 1 . 96 T = 0 。 302 ｜ P / ba = 0 · 08 , sa = 0 . 18 , wv = 0 . 44\n"
    )
    items = parse_ocr_leaderboard_text(noisy)
    assert len(items) == 3
    assert items[0]["recipe"] == "F|wy=0.83,wc=0.17,wd=0.55,a=0.15"
    assert items[0]["sharpe"] == 3.0
    assert items[0]["fitness"] == 3.7
    assert items[0]["turnover"] == 0.173
    assert items[1]["recipe"] == "F|wy=0.92,wc=0.08,wd=0.39,a=0.06"
    assert items[2]["recipe"] == "P|ba=0.08,sa=0.18,wv=0.44"
    assert normalize_ocr_line("S = + 3 · 00") == "S=+3.00"


def test_p263_end_to_end_ingest(tmp_path: Path, monkeypatch) -> None:
    import scripts.line_webhook_server as srv_mod

    monkeypatch.setattr(srv_mod, "BASE_DIR", tmp_path)
    server = srv_mod.ExclusiveThreadingHTTPServer(("127.0.0.1", 0), srv_mod.LineWebhookHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        noisy_sample = (
            "01. S = + 3 · 00 F = + 3 • 70 T = 0 . 173 丨 F l wy = 0 · 83 , wc = 0 . 17 , wd = 0 . 55 , a = 0 . 15\n"
            "05. S = + 2 . 50 F = + 1 . 96 T = 0 . 302 | P | ba = 0 . 08 , sa = 0 . 18 , wv = 0 . 44\n"
        )
        res = run_ocr_cycle(
            ingest_url=f"http://127.0.0.1:{port}/labs_ingest",
            ocr_fn=lambda: noisy_sample,
        )
        assert res["ok"] is True
        assert res["ocr_parsed"] == 2
        assert res["new_written"] == 2
    finally:
        server.shutdown()
        server.server_close()
