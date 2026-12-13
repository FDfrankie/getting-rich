"""P265 tests: Auto-fallback from blank PrintWindow to DWM desktop capture."""
from __future__ import annotations

import threading
from pathlib import Path

from scripts.labs_ocr_bridge import run_ocr_cycle


def test_p265_auto_fallback_from_blank_printwindow(tmp_path: Path, monkeypatch) -> None:
    import scripts.line_webhook_server as srv_mod

    monkeypatch.setattr(srv_mod, "BASE_DIR", tmp_path)
    server = srv_mod.ExclusiveThreadingHTTPServer(("127.0.0.1", 0), srv_mod.LineWebhookHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        res = run_ocr_cycle(
            ingest_url=f"http://127.0.0.1:{port}/labs_ingest",
            ocr_fn=lambda: "BRAIN Labs - Google Chrome\n",
            fallback_ocr_fn=lambda: "01. S=+3.00 F=+3.70 T=0.173 | F|wy=0.83,wc=0.17,wd=0.55,a=0.15\n",
        )
        assert res["ok"] is True
        assert res["capture_mode"] == "mock_fullscreen_fallback"
        assert res["ocr_parsed"] == 1
        assert res["new_written"] == 1
    finally:
        server.shutdown()
        server.server_close()
