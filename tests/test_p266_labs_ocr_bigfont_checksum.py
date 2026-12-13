"""P266 tests: Big-font punctuation-free checksum OCR parsing, O/l repair, bad-checksum rejection."""
from __future__ import annotations

import threading
from pathlib import Path

from scripts.labs_ocr_bridge import (
    parse_bigfont_checksum_line,
    parse_ocr_leaderboard_text,
    run_ocr_cycle,
)


def test_bigfont_checksum_and_digit_repair() -> None:
    # F: 300+370+173+83+17+55+15 = 1013; 1013 % 97 = 43
    f_line = "LABS F 3OO 370 l73 83 17 55 15 C43"
    item = parse_bigfont_checksum_line(f_line)
    assert item is not None
    assert item["recipe"] == "F|wy=0.83,wc=0.17,wd=0.55,a=0.15"
    assert item["sharpe"] == 3.0
    assert item["fitness"] == 3.7
    assert item["turnover"] == 0.173

    # P: 250+196+302+8+18+44 = 818; 818 % 97 = 42
    p_line = "LA8S P 250 196 302 8 18 44 C42"
    p_item = parse_bigfont_checksum_line(p_line)
    assert p_item is not None
    assert p_item["recipe"] == "P|ba=0.08,sa=0.18,wv=0.44"
    assert p_item["sharpe"] == 2.5

    # Corrupted checksum must be rejected
    assert parse_bigfont_checksum_line("LABS F 300 370 173 83 17 55 15 C99") is None


def test_p266_end_to_end_bigfont_ingest(tmp_path: Path, monkeypatch) -> None:
    import scripts.line_webhook_server as srv_mod

    monkeypatch.setattr(srv_mod, "BASE_DIR", tmp_path)
    server = srv_mod.ExclusiveThreadingHTTPServer(("127.0.0.1", 0), srv_mod.LineWebhookHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        text = (
            "LABS F 3OO 370 l73 83 17 55 15 C43\n"
            "LABS P 250 196 302 8 18 44 C42\n"
            "LABS F 300 370 173 83 17 55 15 C99\n"
        )
        assert len(parse_ocr_leaderboard_text(text)) == 2
        res = run_ocr_cycle(
            ingest_url=f"http://127.0.0.1:{port}/labs_ingest",
            ocr_fn=lambda: text,
        )
        assert res["ok"] is True
        assert res["ocr_parsed"] == 2
        assert res["new_written"] == 2
    finally:
        server.shutdown()
        server.server_close()
