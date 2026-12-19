from __future__ import annotations

from pathlib import Path


def test_p445_webui_gold_consultant_cockpit_assets() -> None:
    root = Path(__file__).resolve().parent.parent
    html = (root / "web_ui" / "static" / "index.html").read_text(encoding="utf-8")
    css = (root / "web_ui" / "static" / "css" / "app.css").read_text(encoding="utf-8")
    js = (root / "web_ui" / "static" / "js" / "brain_panel.js").read_text(encoding="utf-8")

    assert "default-src 'self'; script-src 'self'; style-src 'self'" in html
    assert "USDT 永續模擬" in html
    assert "GOLD CONSULTANT" in html
    assert 'id="cryptoGuardrailsBar"' in html
    assert 'id="brainGoldCockpitBar"' in html
    assert 'id="alphaFilterInput"' in html
    assert 'id="alphaStatusFilter"' in html
    assert 'id="brainChallengeProgressBar"' in html
    assert 'id="alphaList"' in html

    assert ".guardrail-strip" in css
    assert ".alpha-filter-bar" in css

    assert "let lastAlphaRows = [];" in js
    assert "function renderFilteredAlphas()" in js
    assert "alphaFilterInput" in js
    assert "alphaStatusFilter" in js
