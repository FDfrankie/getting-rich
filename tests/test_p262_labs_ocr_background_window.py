"""P262 tests: Background PrintWindow matching + OCR parsing + end-to-end ingest."""
from __future__ import annotations

import threading
from pathlib import Path

from scripts.labs_ocr_bridge import (
    DEFAULT_WINDOW_KEYWORDS,
    match_window_title,
    parse_ocr_leaderboard_text,
    run_ocr_cycle,
)


def test_match_labs_window_titles() -> None:
    assert match_window_title("Untitled.ipynb (4) - JupyterLab - Google Chrome", DEFAULT_WINDOW_KEYWORDS)
    assert match_window_title("BRAIN Labs - Microsoft Edge", DEFAULT_WINDOW_KEYWORDS)
    assert not match_window_title("Windows PowerShell", DEFAULT_WINDOW_KEYWORDS)


def test_background_bridge_end_to_end(tmp_path: Path, monkeypatch) -> None:
    import scripts.line_webhook_server as srv_mod

    monkeypatch.setattr(srv_mod, "BASE_DIR", tmp_path)
    server = srv_mod.ExclusiveThreadingHTTPServer(("127.0.0.1", 0), srv_mod.LineWebhookHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        sample = (
            "01. S=+3.16 F=+3.92 T=0.183 | F|wy=0.86,wc=0.14,wd=0.56,a=0.15\n"
            "02. S=+2.82 F=+2.41 T=0.298 | P|ba=0.02,sa=0.18,wv=0.73\n"
        )
        assert len(parse_ocr_leaderboard_text(sample)) == 2
        res = run_ocr_cycle(
            ingest_url=f"http://127.0.0.1:{port}/labs_ingest",
            ocr_fn=lambda: sample,
        )
        assert res["ok"] is True
        assert res["new_written"] == 2
    finally:
        server.shutdown()
        server.server_close()
