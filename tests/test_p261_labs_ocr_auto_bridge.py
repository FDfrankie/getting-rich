"""P261 tests: Windows OCR noisy parsing + end-to-end /labs_ingest bridge."""
from __future__ import annotations

import threading
from pathlib import Path

from scripts.labs_ocr_bridge import parse_ocr_leaderboard_text, run_ocr_cycle


def test_parse_noisy_ocr_leaderboard() -> None:
    noisy_ocr = """
    === BRAIN Labs 無限演化中 | 已測: 30 支 (1.9 支/秒) ===
    01. S=+3.16 F=+3.92 T=0.183 I F|wy=0.86, wc=0.14, wd=0.56, a=0.15
    02. S = +2.82 F = +2.41 T = 0.298 l P¦ba=0.02,sa=0.18,wv=0.73
    03. S=+2.15 F=+2.33 T=0.159 | F l wy=0.56,wc=0.44,wd=0.45,a=0.25
    random unrelated chrome tab text
    """
    items = parse_ocr_leaderboard_text(noisy_ocr)
    assert len(items) == 3
    assert items[0]["recipe"] == "F|wy=0.86,wc=0.14,wd=0.56,a=0.15"
    assert items[1]["recipe"] == "P|ba=0.02,sa=0.18,wv=0.73"
    assert items[2]["recipe"] == "F|wy=0.56,wc=0.44,wd=0.45,a=0.25"


def test_run_ocr_cycle_posts_to_local_ingest(tmp_path: Path, monkeypatch) -> None:
    import scripts.line_webhook_server as srv_mod

    monkeypatch.setattr(srv_mod, "BASE_DIR", tmp_path)
    server = srv_mod.ExclusiveThreadingHTTPServer(("127.0.0.1", 0), srv_mod.LineWebhookHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        sample = "01. S=+3.16 F=+3.92 T=0.183 | F|wy=0.86,wc=0.14,wd=0.56,a=0.15"
        res1 = run_ocr_cycle(
            ingest_url=f"http://127.0.0.1:{port}/labs_ingest",
            ocr_fn=lambda: sample,
        )
        assert res1["ok"] is True
        assert res1["new_written"] == 1

        # Second identical cycle deduplicates cleanly
        res2 = run_ocr_cycle(
            ingest_url=f"http://127.0.0.1:{port}/labs_ingest",
            ocr_fn=lambda: sample,
        )
        assert res2["ok"] is True
        assert res2["new_written"] == 0
    finally:
        server.shutdown()
        server.server_close()
