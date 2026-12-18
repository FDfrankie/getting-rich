from pathlib import Path


def test_p424_agents_md_documents_p416_to_p423():
    text = Path("AGENTS.md").read_text(encoding="utf-8")
    assert "BRAIN_AI_TUNED_SIM_MODE=AUTO|QUICK|FULL" in text
    assert "crypto_restart_request.flag" in text
    assert "P418" in text and "P420" in text and "P422" in text and "P423" in text
    assert "AI_TUNED_RESCUE`, FULL 10Y)" not in text


def test_p424_ai_tuned_readme_documents_adaptive_quick_full():
    text = Path("ai_tuned_alphas/README.md").read_text(encoding="utf-8")
    assert "adaptive `QUICK`/`FULL`" in text
    assert "STAGE2_FULL_PROMOTE" in text
    assert "BRAIN_AI_TUNED_SIM_MODE=QUICK|FULL" in text
