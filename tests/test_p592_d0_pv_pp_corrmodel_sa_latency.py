from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

from crypto_trading.bot_runner import CryptoTradingBot
from worldquant_brain.consultant_rules import count_expression_operators
from worldquant_brain.d0_and_ast_engine import (
    _extract_ops_and_fields,
    generate_usa_d0_pv_power_pool_batch,
    validate_usa_d0_expression,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_alpha_prescreener import (
    apply_region_delay_reliability_shrinkage,
    compute_weighted_within_region_metrics,
)
from worldquant_brain.miner_service import maybe_run_daily_super_alpha


def test_p592_usa_d0_pv_power_pool_pure_batch() -> None:
    batch = generate_usa_d0_pv_power_pool_batch(limit=40)
    assert len(batch) >= 24
    for item in batch:
        expr = item["expression"]
        sett = item["settings"]
        assert sett["region"] == "USA"
        assert sett["delay"] == 0
        assert 0 <= int(sett["decay"]) <= 3
        assert count_expression_operators(expr) <= 8
        _, flds = _extract_ops_and_fields(expr)
        assert 1 <= len({f.lower() for f in flds}) <= 3
        assert validate_usa_d0_expression(expr, sett)["ok"] is True
        assert lint_fastexpr(expr, sett, consultant_mode=True)["ok"] is True


def test_p592_corrmodel_reliability_shrinkage_and_within_region_metrics() -> None:
    p_asi, w_asi = apply_region_delay_reliability_shrinkage(0.85, {"n": 30, "auc": 0.3214, "pos_rate": 0.0667})
    assert w_asi == 0.0
    assert abs(p_asi - ((30.0 * 0.0667 + 20.0 * 0.25) / 50.0)) < 1e-4

    p_chn, w_chn = apply_region_delay_reliability_shrinkage(0.85, {"n": 34, "auc": 0.4688, "pos_rate": 0.0588})
    assert w_chn == 0.0
    assert abs(p_chn - 0.0588) < 1e-4

    p_eur, w_eur = apply_region_delay_reliability_shrinkage(0.80, {"n": 21, "auc": 0.5375, "pos_rate": 0.2381})
    assert 0.0 < w_eur < 0.5
    assert 0.2381 < p_eur < 0.80

    p_ind, w_ind = apply_region_delay_reliability_shrinkage(0.80, {"n": 149, "auc": 0.903, "pos_rate": 0.302})
    assert w_ind == 1.0
    assert abs(p_ind - 0.80) < 1e-6

    wr = compute_weighted_within_region_metrics({
        "ASI|D1": {"n": 30, "auc": 0.3214, "ece": 0.0483},
        "IND|D1": {"n": 149, "auc": 0.903, "ece": 0.05},
    })
    assert wr["within_region_corr_auc"] is not None
    assert 0.70 < wr["within_region_corr_auc"] < 0.90
    assert wr["within_region_corr_ece"] is not None


def test_p592_maybe_run_daily_super_alpha_uses_live_baskets_and_dedups(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_SUPERALPHA_ENABLED", "true")
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "false")

    db_p = tmp_path / "vault.db"
    con = sqlite3.connect(str(db_p))
    con.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT)")
    con.executemany("INSERT INTO brain_daily_submissions VALUES (?)", [(f"A{i}",) for i in range(12)])
    con.commit()
    con.close()

    sa_p = tmp_path / "sa_ready.json"
    sa_p.write_text(json.dumps({
        "ok": True,
        "live_submitted_baskets": [
            {
                "member_ids": ["A1", "A2", "A3", "A4"],
                "max_pairwise_corr": 0.22,
                "portfolio_turnover": 0.16,
                "consultant_payout_multiplier_lift": 1.60,
                "recommended_weighting": "risk_parity",
                "combo_expression": "scale(combo_a(alpha, nlength=255, mode='algo2'))",
                "unlock_requires_regular_alphas": [],
                "members": [{"alpha_id": "A1", "region": "USA"}],
            },
            {
                "member_ids": ["A5", "A6", "A7", "A8"],
                "max_pairwise_corr": 0.25,
                "portfolio_turnover": 0.18,
                "consultant_payout_multiplier_lift": 1.45,
                "recommended_weighting": "inverse_turnover",
                "combo_expression": "scale(combo_a(alpha, nlength=255, mode='algo1') / (turnover + 0.05))",
                "unlock_requires_regular_alphas": [],
                "members": [{"alpha_id": "A5", "region": "EUR"}],
            },
        ],
    }), encoding="utf-8")
    client = MagicMock()
    client.offline_mode = False
    client.simulate_super_alpha.return_value = {
        "success": True,
        "alpha_id": "SA_P592_1",
        "sharpe": 6.5,
        "fitness": 4.2,
        "turnover": 0.18,
    }
    res1 = maybe_run_daily_super_alpha(client, db_p, day_str="2026-12-28", max_daily_attempts=3, ready_baskets_path=sa_p)
    assert res1["ran"] is True
    assert res1["alpha_id"] == "SA_P592_1"
    assert res1.get("basket_hash")

    res2 = maybe_run_daily_super_alpha(client, db_p, day_str="2026-12-28", max_daily_attempts=3, ready_baskets_path=sa_p)
    assert res2["ran"] is True
    assert res2.get("basket_hash") != res1.get("basket_hash")


def test_p592_bot_runner_maker_vs_ioc_is_bps_accumulation() -> None:
    bot = object.__new__(CryptoTradingBot)
    bot._exec_quality_stats = {
        "maker_fills": 0,
        "taker_fills": 0,
        "ioc_fills": 0,
        "ioc_escalations": 0,
        "cancels": 0,
        "replaces": 0,
        "adverse_pauses": 0,
        "is_bps_sum": 0.0,
        "is_bps_count": 0,
        "maker_is_bps_sum": 0.0,
        "maker_is_bps_count": 0,
        "ioc_is_bps_sum": 0.0,
        "ioc_is_bps_count": 0,
    }
    bot._record_exec_quality_fill(is_maker=True, side="BUY", fill_price=1998.0, arrival_mid=2000.0)
    bot._record_exec_quality_fill(is_maker=False, side="BUY", fill_price=2001.0, arrival_mid=2000.0, is_ioc=True)
    st = bot._exec_quality_stats
    assert st["maker_fills"] == 1
    assert st["ioc_fills"] == 1
    assert st["maker_is_bps_count"] == 1
    assert abs(st["maker_is_bps_sum"] - (-10.0)) < 1e-4
    assert st["ioc_is_bps_count"] == 1
    assert abs(st["ioc_is_bps_sum"] - 5.0) < 1e-4
