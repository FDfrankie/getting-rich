"""P119 tests: Gemini hybrid Power Pool description engine (cached + fallback) & quality guards."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from worldquant_brain.consultant_rules import (
    _is_valid_three_part_description,
    generate_alpha_description_with_gemini_fallback,
)


def test_p119_deterministic_fallback_when_no_gemini_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    db_p = tmp_path / "desc_cache.db"
    expr = "Group_rank(ts_rank(anl4_afv4_eps_high / cap, 60), industry)"
    desc = generate_alpha_description_with_gemini_fallback(expr, region="USA", delay=1, db_path=db_p)
    assert _is_valid_three_part_description(desc)
    assert "anl4_afv4_eps_high" in desc


def test_p119_gemini_api_used_and_cached_when_key_present(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    db_p = tmp_path / "desc_cache.db"
    expr = "rank(ts_delta(close / cap, 5))"
    fake_text = (
        "Idea: Captures short-term mean reversion in inverse equity price scaled by market capitalization.\n\n"
        "Rationale for data used: close and cap jointly reflect valuation-scaled price dislocations across equities.\n\n"
        "Rationale for operators used: ts_delta(..., 5) isolates weekly shocks and rank() removes cross-sectional outliers."
    )
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.content = b"{}"
    fake_resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": fake_text}]}}]}

    with patch("requests.post", return_value=fake_resp) as mock_post:
        d1 = generate_alpha_description_with_gemini_fallback(expr, region="JPN", delay=1, db_path=db_p)
        d2 = generate_alpha_description_with_gemini_fallback(expr, region="JPN", delay=1, db_path=db_p)
        assert d1 == fake_text
        assert d2 == fake_text
        assert mock_post.call_count == 1  # Second call served from SQLite cache!
