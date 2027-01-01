from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from crypto_trading.risk_manager import RiskManager
from notifications.line_v2.formatters import format_quota_summary
from worldquant_brain.ai_tuned_pool_loader import _candidate_hash
from worldquant_brain.dispatch_scheduler import compute_scope_dispatch_weights
from worldquant_brain.expr_kernel.parser import FastExprSyntaxError, parse_ast
from worldquant_brain.expr_kernel.validator import validate_syntax
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard
from worldquant_brain.surrogate.gates import check_slice_collapse


def test_p615_risk_manager_direction_aware_funding_and_maker_modes() -> None:
    short_ok = RiskManager.evaluate_kb_execution_cost(
        expected_edge=0.0010,
        entry_mode="LIMIT_MAKER",
        exit_mode="POST_ONLY",
        funding_rate_8h=0.0020,
        signal_dir=-1.0,
        slippage_bps=1.0,
    )
    assert short_ok["allowed"] is True
    long_bad = RiskManager.evaluate_kb_execution_cost(
        expected_edge=0.0010,
        entry_mode="GTX",
        exit_mode="maker",
        funding_rate_8h=0.0020,
        signal_dir=1.0,
        slippage_bps=1.0,
    )
    assert long_bad["allowed"] is False


def test_p615_parser_rejects_empty_args_kw_before_pos_and_trailing_assign() -> None:
    with pytest.raises(FastExprSyntaxError):
        parse_ast("rank()")
    with pytest.raises(FastExprSyntaxError):
        parse_ast("group_neutralize(driver='subindustry', close)")
    with pytest.raises(FastExprSyntaxError):
        parse_ast("a = rank(close)")
    assert validate_syntax("a = rank(close); ts_mean(a, 5)").ok is True


def test_p615_pre_sim_guard_group_scale_and_gbr_ts_delay() -> None:
    guard = PreSimSevenGateGuard()
    res = guard.evaluate("group_scale(ts_delay(close, 5), subindustry)", {"region": "GBR", "delay": 1, "truncation": 0.05})
    assert res["blocked_gate"] != "CONCENTRATED_WEIGHT_NAKED"
    assert res["blocked_gate"] != "GBR_SHORT_WINDOW"


def test_p615_dispatch_scheduler_dedups_scope_keys_and_handles_none_lock() -> None:
    prios = compute_scope_dispatch_weights(
        osmosis_gaps={"EUR|D1": 1, "EUR_D1": 2},
        pyramid_deficits={"USA_D0": 3},
        now_utc=datetime(2027, 1, 1, 0, 0, tzinfo=timezone.utc),
        osmosis_lock_utc=None,
    )
    eur_items = [p for p in prios if p.region == "EUR" and p.delay == 1]
    assert len(eur_items) == 1
    assert "GAP=2" in eur_items[0].reason or "GAP=1" in eur_items[0].reason


def test_p615_ai_tuned_candidate_hash_backward_compatible_and_delay_aware() -> None:
    h_legacy = _candidate_hash("USA", "rank(close)", 4, "SUBINDUSTRY", 0.08)
    h_d0 = _candidate_hash("USA", "rank(close)", 4, "SUBINDUSTRY", 0.08, delay=0, universe="TOP3000")
    h_d1 = _candidate_hash("USA", "rank(close)", 4, "SUBINDUSTRY", 0.08, delay=1, universe="TOP3000")
    assert h_legacy != h_d0
    assert h_d0 != h_d1


def test_p615_surrogate_slice_collapse_and_line_formatters() -> None:
    collapsed, reasons = check_slice_collapse(
        {
            "EUR|D1": {"n": 12, "pos_rate": 0.4, "auc": 0.70, "ece": 0.08},
            "USA|D1": {"n": 110, "pos_rate": 0.4, "auc": 0.85, "ece": 0.12},
        },
        {
            "EUR|D1": {"n": 12, "pos_rate": 0.4, "auc": 0.0185, "ece": 0.25},
            "TWN|D1": {"n": 5, "pos_rate": 0.8, "auc": 0.0, "ece": 0.67},
            "USA|D1": {"n": 110, "pos_rate": 0.4, "auc": 0.8457, "ece": 0.1702},
        },
    )
    assert collapsed is True
    assert any("EUR|D1" in r for r in reasons)
    summary = format_quota_summary({"regular_count": 0, "pp_count": 0, "sa_count": "bad"})
    assert "Regular 0/1" in summary and "PP 0/2" in summary and "SA 0/1" in summary
    assert math.isfinite(1.0)
