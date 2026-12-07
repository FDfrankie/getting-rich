import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import compile_kb_for_ai_and_runtime as comp
import query_kb_index as qkb


def test_p125_strict_placeholder_and_slash_param_rejection():
    bad_examples = [
        "ts_backfill(a, 2)",
        "ts_backfill(a, 2/60)",
        "ts_backfill(field, 20)",
        "ts_backfill(dividend, 120/252)",
        "ts_backfill(anl4_eps_mean, 60)",
        "rank(x / y)",
        "group_rank(alpha, industry)",
        "ts_ir(close, 20)",
    ]
    for bad in bad_examples:
        ok, _ = comp._is_clean_executable_formula(bad)
        assert not ok, f"Should reject invalid/template expression: {bad}"

    good_examples = [
        "group_rank((rd_expense / sales) * (cash / assets), subindustry)",
        "rank(ts_delta(close, 5) / (adv20 + 0.000001))",
        "group_neutralize(implied_volatility_put_60 - implied_volatility_call_60, industry)",
    ]
    for good in good_examples:
        ok, reason = comp._is_clean_executable_formula(good)
        assert ok, f"Should accept valid expression {good!r}, got {reason}"


def test_p125_unified_compile_and_fts5_search(tmp_path: Path):
    brain_kb = tmp_path / "worldquant_brain_official_kb_v999_clean_quant.json.gz"
    crypto_kb = tmp_path / "crypto_quant_kb_v99_clean.json.gz"

    brain_payload = {
        "v999_test": [
            {
                "title": "KOR Neutralization Guide",
                "key_finding": "Use maxTrade=ON and CROWDING neutralization in KOR/TWN.",
                "expression": "group_rank((rd_expense / sales) * (cash / assets), subindustry)",
            },
            {
                "title": "Bad Doc Snippet",
                "key_finding": "See Mechanism",
                "expression": "ts_backfill(a, 2/60)",
            },
        ]
    }
    crypto_payload = {
        "papers": [
            {
                "id": "CKB-T1",
                "track": "crash_regime",
                "title": "Liquidation Cascade and Funding Rate Stress",
                "year": 2026,
                "venue": "Quant Finance",
                "key_finding": "Extreme negative funding precedes liquidation cascades.",
                "implementation_rule": "Scale 4h short breakout size up when funding flips negative.",
            }
        ]
    }
    with gzip.open(brain_kb, "wt", encoding="utf-8") as f:
        json.dump(brain_payload, f)
    with gzip.open(crypto_kb, "wt", encoding="utf-8") as f:
        json.dump(crypto_payload, f)

    out_root = tmp_path / "proj"
    state_dir = tmp_path / "local_state"
    res = comp.compile_kb(
        brain_kb_path=brain_kb,
        crypto_kb_path=crypto_kb,
        out_root=out_root,
        local_state_dir=state_dir,
    )
    assert res["status"] == "OK"
    assert res["executable_gold_safe_seeds"] == 1
    assert res["crypto_actionable_rules"] == 1
    assert (out_root / "docs" / "AI_QUANT_HOT_INDEX.md").exists()
    assert (out_root / "data_persistence" / "crypto_kb_runtime_rules.json").exists()
    assert (out_root / "data_persistence" / "kb_catalog_summary.json").exists()

    db_path = state_dir / "kb_search_index.sqlite"
    hits_brain = qkb.search_kb("KOR neutralization", kb="brain", top=3, index_path=db_path)
    assert len(hits_brain) == 1
    hits_crypto = qkb.search_kb("liquidation funding", kb="crypto", top=3, index_path=db_path)
    assert len(hits_crypto) == 1


def test_p125_ai_entrypoints_point_to_hot_index_and_query_tool():
    for fname in ("AGENTS.md", "CLAUDE.md", "GEMINI.md"):
        p = ROOT / fname
        if p.exists():
            raw = p.read_bytes()
            assert not raw.startswith(b"\xef\xbb\xbf"), f"{fname} must be BOM-free UTF-8"
            assert b"\r\n" not in raw, f"{fname} must use LF line endings"
            text = raw.decode("utf-8")
            assert "AI_QUANT_HOT_INDEX.md" in text, f"{fname} missing AI_QUANT_HOT_INDEX.md pointer"
            assert "query_kb_index.py" in text, f"{fname} missing query_kb_index.py pointer"


def test_p125_kb_runtime_seeds_and_gold_safe_ols_clean():
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.two_stage_funnel import build_gold_safe_ols_regression_neut

    junk_examples = [
        "rank(Margrabe(close, adv20))",
        "rank(f_proxy / m_proxy)",
        "group_neutralize(val_leg - short_leg, industry)",
        "rank(ts_mean(STR, 20))",
        "rank(Turn20)",
        "group_rank(close, my_group)",
        "rank(rival_tender_shock)",
        "group_sum(close, industry)",
    ]
    for expr in junk_examples:
        ok, _ = comp._is_clean_executable_formula(expr)
        assert not ok, f"Should reject non-catalog/placeholder/locked expr: {expr}"

    seeds_path = ROOT / "data_persistence" / "kb_runtime_seeds.json"
    assert seeds_path.is_file(), "data_persistence/kb_runtime_seeds.json missing"
    raw = json.loads(seeds_path.read_text(encoding="utf-8"))
    seeds = raw.get("seeds") if isinstance(raw, dict) else raw
    assert isinstance(seeds, list) and len(seeds) >= 100
    banned_tokens = ("Margrabe", "f_proxy", "m_proxy", "val_leg", "short_leg", "my_group", "rival_tender_shock", "group_sum(")
    for item in seeds:
        expr = str((item or {}).get("expression") or "")
        assert expr
        for tok in banned_tokens:
            assert tok not in expr, f"Banned token {tok!r} leaked into kb_runtime_seeds.json: {expr}"
        ok, reason = comp._is_clean_executable_formula(expr)
        assert ok, f"Compiled seed failed cleanliness check ({reason}): {expr}"

    ols_expr = build_gold_safe_ols_regression_neut("ebitda", "sales", group="sector")
    assert "group_sum" not in ols_expr
    assert ";" not in ols_expr
    assert lint_fastexpr(ols_expr, settings={"neutralization": "SECTOR"}, consultant_mode=True)["ok"] is True

