"""P257 tests: BRAIN Labs auto-bridge + Gold-safe FastExpr transpiler."""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import _is_gold_safe_expression, load_ai_tuned_pool_batch
from worldquant_brain.labs_recipe_transpiler import (
    extract_recipes_from_text,
    ingest_labs_payload,
    transpile_recipe_to_fastexpr,
)


def test_transpile_all_three_families_gold_safe() -> None:
    recipes = [
        "F|wy=0.62,wc=0.38,wd=0.10,a=0.08",
        "A|wd=0.50,ws=0.40,a=0.08",
        "P|ba=0.04,sa=0.15,wv=0.35",
    ]
    for r in recipes:
        out = transpile_recipe_to_fastexpr(r)
        expr = out["expression"]
        assert _is_gold_safe_expression(expr), f"Not Gold-safe: {expr}"
        assert out["settings"]["language"] == "FASTEXPR"
        assert out["settings"]["simulationMode"] == "FULL"


def test_ingest_dedup_and_ai_tuned_pool_loader(tmp_path: Path) -> None:
    sample_text = (
        "=== BRAIN Labs 無限演化中 | 已測: 45 支 | 錯誤: 0 | 耗時: 120s ===\n"
        "01. S=+1.92 F=+1.15 T=0.180 | F|wy=0.62,wc=0.38,wd=0.10,a=0.08\n"
        "02. S=+1.68 F=+0.95 T=0.220 | A|wd=0.50,ws=0.40,a=0.08\n"
        "03. S=+1.10 F=+0.50 T=0.200 | P|ba=0.04,sa=0.15,wv=0.35\n"
        "04. S=+1.80 F=+0.80 T=0.720 | P|ba=0.08,sa=0.40,wv=0.60\n"
    )
    rows = extract_recipes_from_text(sample_text)
    assert len(rows) == 4

    res1 = ingest_labs_payload({"text": sample_text}, root=tmp_path)
    assert res1["ok"] is True
    assert res1["parsed"] == 4
    assert res1["qualified"] == 2
    assert res1["new_written"] == 2
    assert res1["batch_file"] is not None

    res2 = ingest_labs_payload({"text": sample_text}, root=tmp_path)
    assert res2["new_written"] == 0
    assert res2["skipped_dups"] == 2

    db_path = tmp_path / "alpha_vault.db"
    jobs = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=tmp_path / "ai_tuned_alphas")
    assert len(jobs) == 2
    assert all(j["settings"]["language"] == "FASTEXPR" for j in jobs)
    assert all(j["settings"]["simulationMode"] == "FULL" for j in jobs)


def test_line_webhook_server_labs_ingest_endpoint(tmp_path: Path, monkeypatch) -> None:
    import scripts.line_webhook_server as srv_mod

    monkeypatch.setattr(srv_mod, "BASE_DIR", tmp_path)
    server = srv_mod.ExclusiveThreadingHTTPServer(("127.0.0.1", 0), srv_mod.LineWebhookHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        req_opt = urllib.request.Request(f"http://127.0.0.1:{port}/labs_ingest", method="OPTIONS")
        with urllib.request.urlopen(req_opt, timeout=5) as resp:
            assert resp.status == 204
            assert resp.headers.get("Access-Control-Allow-Origin") == "https://platform.worldquantbrain.com"
            assert resp.headers.get("Access-Control-Allow-Private-Network") == "true"

        body = json.dumps({
            "text": "01. S=+1.75 F=+1.05 T=0.190 | F|wy=0.55,wc=0.45,wd=0.0,a=0.06"
        }).encode("utf-8")
        req_post = urllib.request.Request(
            f"http://127.0.0.1:{port}/labs_ingest",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_post, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["ok"] is True
            assert data["new_written"] == 1

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/labs_ingest/status", timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert st["ok"] is True
            assert st["total_ingested"] == 1
    finally:
        server.shutdown()
        server.server_close()
