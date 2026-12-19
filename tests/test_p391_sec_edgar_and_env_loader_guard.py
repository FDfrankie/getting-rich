from __future__ import annotations

from pathlib import Path

from data_persistence import env_loader
from us_stock.sec_edgar_client import compute_form4_cluster_buy_score, parse_company_facts_pit


def test_p391_sec_edgar_handles_invalid_payload_and_malformed_form4() -> None:
    assert parse_company_facts_pit(None).empty
    bad_as_of = compute_form4_cluster_buy_score([], "not-a-date")
    assert bad_as_of == {"distinct_insiders": 0, "total_buy_usd": 0.0, "cluster_buy_score": 0.0}

    filings = [
        {"filed": "2026-12-10", "transactionCode": "P", "insider_name": "Alice", "shares": "bad", "price": 10},
        {"filed": "2026-12-11", "transactionCode": "P", "insider_name": "Bob", "shares": 100, "price": 20},
        {"filed": "2026-12-12", "transactionCode": "P", "insider_name": "Carol", "shares": 50, "price": float("nan")},
    ]
    res = compute_form4_cluster_buy_score(filings, "2026-12-15")
    assert res["distinct_insiders"] == 1
    assert res["total_buy_usd"] == 2000.0
    assert res["cluster_buy_score"] >= 0.0


def test_p391_env_loader_accepts_str_repo_root_and_strips_inline_comment(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('KEY_PLAIN=abc # inline note\nKEY_QUOTED="x # keep"\n', encoding="utf-8")
    monkeypatch.setenv("QUANT_SECRETS_ENV_PATH", str(tmp_path / "missing.env"))
    resolved = env_loader.resolve_quant_env_path(repo_root=str(tmp_path))
    assert resolved == env_file

    monkeypatch.delenv("KEY_PLAIN", raising=False)
    monkeypatch.delenv("KEY_QUOTED", raising=False)
    env_loader._load_dotenv_fallback(env_file, override=True)
    import os
    assert os.environ["KEY_PLAIN"] == "abc"
    assert os.environ["KEY_QUOTED"] == "x # keep"
