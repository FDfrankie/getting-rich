from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.ai_tuned_pool_loader import _apply_turnover_floor_if_raw_pv
from worldquant_brain.alpha_miner import validate_candidate_expression


def test_p464_turnover_floor_applies_to_grouped_and_winsorized_raw_pv() -> None:
    expr = "group_neutralize(winsorize(rank(ts_delta(close, 3) / (adv20 + 1)), std=3.0), subindustry)"
    toks = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", expr)}
    sett = {"delay": 1, "decay": 0, "region": "USA"}
    _apply_turnover_floor_if_raw_pv(expr, sett, toks)
    assert sett["decay"] == 4

    fund_expr = "group_neutralize(rank(ts_delta(fnd6_ebit, 3)), subindustry)"
    fund_toks = {t.lower() for t in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", fund_expr)}
    fund_sett = {"delay": 1, "decay": 0, "region": "USA"}
    _apply_turnover_floor_if_raw_pv(fund_expr, fund_sett, fund_toks)
    assert fund_sett["decay"] == 0


def test_p464_alpha_miner_respects_effective_gold_operators_ssot(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_UNLOCK_EXPERT", "true")
    ok, reason = validate_candidate_expression(
        "group_neutralize(regression_neut(rank(close), rank(volume)), subindustry)"
    )
    assert ok is True, reason
