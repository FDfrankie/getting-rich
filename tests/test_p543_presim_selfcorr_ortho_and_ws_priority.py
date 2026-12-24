from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard, extract_core_fields


def test_p543_pre_sim_guard_allows_orthogonalized_self_corr_repair_with_penalty(tmp_path: Path) -> None:
    vault_p = tmp_path / "vault.json"
    vault_p.write_text(
        json.dumps(
            {
                "submitted": [
                    {
                        "expression": "rank(fnd6_ebitda)",
                        "settings": {"region": "USA", "delay": 1},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    fb_p = tmp_path / "fb.json"
    fb_p.write_text(
        json.dumps(
            {
                "recent_failures": [
                    {
                        "region": "IND",
                        "expression": "rank(mdl110_score)",
                        "settings": {"region": "IND", "delay": 1},
                        "failed_codes": ["SELF_CORRELATION"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    guard = PreSimSevenGateGuard(vault_path=vault_p, feedback_path=fb_p)

    bare = guard.evaluate("group_rank(fnd6_ebitda, industry)", {"region": "USA", "delay": 1, "decay": 4, "truncation": 0.05})
    assert bare["passed"] is False
    assert bare["blocked_gate"] == "SELF_CORRELATION"

    ortho_vault = guard.evaluate(
        "winsorize(zscore(vector_neut(rank(fnd6_ebitda), ts_zscore(returns, 20))), std=3.0)",
        {"region": "USA", "delay": 1, "decay": 6, "truncation": 0.03},
    )
    assert ortho_vault["passed"] is True
    assert ortho_vault["penalty"] == -3

    ortho_fb = guard.evaluate(
        "winsorize(zscore(regression_neut(rank(mdl110_score), rank(returns))), std=3.0)",
        {"region": "IND", "delay": 1, "decay": 6, "truncation": 0.03},
    )
    assert ortho_fb["passed"] is True
    assert ortho_fb["penalty"] == -3

    core = extract_core_fields("winsorize(rank(fnd6_ebitda, dense=true), std=3.0)")
    assert "fnd6_ebitda" in core
    assert "dense" not in core


def test_p543_continuous_feedback_runs_whitespace_before_post_mortem() -> None:
    src = Path("quant_core/continuous_feedback_engine.py").read_text(encoding="utf-8")
    ws_idx = src.index("run_whitespace_discovery(")
    pm_idx = src.index("run_post_mortem_auto_repair(")
    assert ws_idx < pm_idx
