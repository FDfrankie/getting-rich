from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from crypto_trading.maker_execution_engine import (
    MakerExecutionConfig,
    MakerFirstExecutionStateMachine,
)
from observability.pnl_attribution import compute_five_factor_pnl_attribution
from worldquant_brain.consultant_rules import get_delay_submission_thresholds
from worldquant_brain.superalpha_optimizer import assemble_and_precheck_superalpha_candidates


def test_p590_urgency_maker_to_ioc_escalation_and_guard() -> None:
    cfg = MakerExecutionConfig(
        enable_urgency_ioc=True,
        ioc_urgency_bps_threshold=8.0,
        ioc_fee_delta_bps=3.0,
        ioc_max_spread_bps=6.0,
        adverse_selection_bps=15.0,
        max_replaces=2,
        order_ttl_sec=60.0,
    )
    sm = MakerFirstExecutionStateMachine(cfg)
    st = sm.start_order("ETH/USDT", "BUY", 1.0, 2000.0, 2000.2, 10.0, 10.0, tick_size=0.1)
    dec_hi = sm.evaluate_reprice(st, 2003.5, 2003.7, 10.0, 10.0, tick_size=0.1, elapsed_sec=10.0, urgency_bps=12.0)
    assert dec_hi["action"] == "CROSS_IOC"
    assert dec_hi["reason"] == "ADVERSE_URGENCY_IOC"
    assert dec_hi["ioc_price"] == 2003.7
    assert sm.telemetry_snapshot()["ioc_escalations"] == 1

    st_low = sm.start_order("ETH/USDT", "BUY", 1.0, 2000.0, 2000.2, 10.0, 10.0, tick_size=0.1)
    dec_low = sm.evaluate_reprice(st_low, 2003.5, 2003.7, 10.0, 10.0, tick_size=0.1, elapsed_sec=10.0, urgency_bps=4.0)
    assert dec_low["action"] == "PAUSE_ADVERSE_SELECTION"

    st_wide = sm.start_order("ETH/USDT", "BUY", 1.0, 2000.0, 2000.2, 10.0, 10.0, tick_size=0.1)
    dec_wide = sm.evaluate_reprice(st_wide, 2003.5, 2005.5, 10.0, 10.0, tick_size=0.1, elapsed_sec=10.0, urgency_bps=12.0)
    assert dec_wide["action"] == "PAUSE_ADVERSE_SELECTION"

    sm_off = MakerFirstExecutionStateMachine(MakerExecutionConfig(enable_urgency_ioc=False, max_replaces=0, order_ttl_sec=10.0))
    st_off = sm_off.start_order("ETH/USDT", "SELL", 1.0, 2000.0, 2000.2, 10.0, 10.0, tick_size=0.1)
    dec_off = sm_off.evaluate_reprice(st_off, 2000.0, 2000.2, 10.0, 10.0, tick_size=0.1, elapsed_sec=20.0, urgency_bps=20.0)
    assert dec_off["action"] == "EXPIRE_CANCEL"


def test_p590_delay_submission_thresholds() -> None:
    assert get_delay_submission_thresholds("USA", 0) == (2.69, 1.50)
    assert get_delay_submission_thresholds("EUR", 0) == (2.69, 1.50)
    assert get_delay_submission_thresholds("CHN", 0) == (3.49, 1.50)
    assert get_delay_submission_thresholds("USA", 1) == (1.58, 1.00)
    assert get_delay_submission_thresholds("CHN", 1) == (2.08, 1.00)


def test_p590_superalpha_precheck_hard_corr_veto_and_weighting(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    con = sqlite3.connect(str(db_p))
    con.execute(
        "CREATE TABLE brain_candidate_pool (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, status TEXT)"
    )
    con.execute("CREATE TABLE qualified_alpha_archive (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, settings_json TEXT, source TEXT, submit_status TEXT)")
    con.execute("CREATE TABLE active_alpha_pnl_cache (alpha_id TEXT, pnl_diffs_json TEXT)")
    con.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT)")
    rows = [
        ("A1", "rank(close)", 2.5, 1.8, 0.08, "SUBMITTED"),
        ("A2", "rank(close)", 2.4, 1.7, 0.09, "SUBMITTED"),
        ("B1", "rank(volume)", 2.6, 1.9, 0.25, "SUBMITTED"),
        ("C1", "rank(sales)", 2.7, 2.0, 0.12, "SUBMITTED"),
        ("D1", "rank(assets)", 2.5, 1.8, 0.10, "SUBMITTED"),
        ("E1", "rank(debt)", 2.3, 1.6, 0.15, "SUBMITTED"),
    ]
    con.executemany("INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?)", rows)
    for aid, reg in (("A1", "USA"), ("A2", "USA"), ("B1", "EUR"), ("C1", "IND"), ("D1", "GBR"), ("E1", "JPN")):
        con.execute("INSERT INTO qualified_alpha_archive VALUES (?, 'rank(close)', 2.5, 1.8, 0.10, ?, 'pv1', 'SUBMITTED')", (aid, json.dumps({"region": reg, "delay": 1})))
    con.executemany("INSERT INTO active_alpha_pnl_cache VALUES (?, ?)", [
        ("A1", json.dumps([float(i % 7 - 3) for i in range(40)])),
        ("A2", json.dumps([float(i % 7 - 3) for i in range(40)])),
    ])
    con.commit()
    con.close()

    sim_report = {
        "ok": True,
        "account_correlation_matrix": {
            "top_correlated_pairs": [
                {"alpha_id_a": "A1", "alpha_id_b": "A2", "corr": 0.85, "method": "pnl_pearson"},
            ]
        },
        "superalpha_simulation": {
            "baskets": [
                {
                    "target_basket_size": 4,
                    "actual_basket_size": 4,
                    "effective_max_weight": 0.25,
                    "portfolio_turnover": 0.14,
                    "avg_pairwise_corr": 0.10,
                    "simulated_portfolio_sharpe": 4.2,
                    "consultant_payout_multiplier_lift": 1.6,
                    "members": [
                        {"alpha_id": "A1", "region": "USA", "delay": 1, "weight": 0.25, "sharpe": 2.5, "fitness": 1.8, "turnover": 0.08},
                        {"alpha_id": "B1", "region": "EUR", "delay": 1, "weight": 0.25, "sharpe": 2.6, "fitness": 1.9, "turnover": 0.25},
                        {"alpha_id": "C1", "region": "IND", "delay": 1, "weight": 0.25, "sharpe": 2.7, "fitness": 2.0, "turnover": 0.12},
                        {"alpha_id": "D1", "region": "GBR", "delay": 1, "weight": 0.25, "sharpe": 2.5, "fitness": 1.8, "turnover": 0.10},
                    ],
                },
                {
                    "target_basket_size": 4,
                    "actual_basket_size": 4,
                    "effective_max_weight": 0.25,
                    "portfolio_turnover": 0.12,
                    "avg_pairwise_corr": 0.30,
                    "simulated_portfolio_sharpe": 3.5,
                    "consultant_payout_multiplier_lift": 1.2,
                    "members": [
                        {"alpha_id": "A1", "region": "USA", "delay": 1, "weight": 0.25, "sharpe": 2.5, "fitness": 1.8, "turnover": 0.08},
                        {"alpha_id": "A2", "region": "USA", "delay": 1, "weight": 0.25, "sharpe": 2.4, "fitness": 1.7, "turnover": 0.09},
                        {"alpha_id": "C1", "region": "IND", "delay": 1, "weight": 0.25, "sharpe": 2.7, "fitness": 2.0, "turnover": 0.12},
                        {"alpha_id": "D1", "region": "GBR", "delay": 1, "weight": 0.25, "sharpe": 2.5, "fitness": 1.8, "turnover": 0.10},
                    ],
                },
            ]
        },
    }
    out_p = tmp_path / "ready.json"
    res = assemble_and_precheck_superalpha_candidates(
        vault_db_path=db_p,
        sim_report=sim_report,
        output_path=out_p,
    )
    assert res["ok"] is True
    assert res["shadow_potential_baskets_count"] == 1
    assert res["rejected_baskets_count"] == 1
    assert out_p.is_file()
    best = res["shadow_potential_baskets"][0]
    assert "A2" not in best["member_ids"]
    cmp_w = best["weighting_comparison"]
    assert cmp_w["inverse_turnover"]["portfolio_turnover"] <= cmp_w["equal_weight"]["portfolio_turnover"]


def test_p590_pnl_attribution_pos_anchored_and_arrival_mid(tmp_path: Path) -> None:
    db_p = tmp_path / "state.db"
    con = sqlite3.connect(str(db_p))
    now_dt = datetime.now(timezone.utc)
    t_ord = (now_dt - timedelta(hours=2)).isoformat()
    t_ms = int((now_dt - timedelta(hours=1)).timestamp() * 1000)
    con.execute("CREATE TABLE exchange_income_events (symbol TEXT, income_type TEXT, income REAL, event_time_ms INTEGER)")
    con.execute("CREATE TABLE orders (exchange_order_id TEXT, symbol TEXT, side TEXT, order_type TEXT, price REAL, amount REAL, cost REAL, fee REAL, status TEXT, timestamp TEXT)")
    con.execute("CREATE TABLE idempotent_orders (exchange_order_id TEXT, price REAL, arrival_mid REAL)")
    con.execute("CREATE TABLE positions (symbol TEXT, side TEXT, contracts REAL)")
    con.execute("INSERT INTO exchange_income_events VALUES ('ETHUSDT', 'REALIZED_PNL', -10.0, ?)", (t_ms,))
    con.execute("INSERT INTO exchange_income_events VALUES ('ETHUSDT', 'COMMISSION', -0.4, ?)", (t_ms,))
    con.execute("INSERT INTO exchange_income_events VALUES ('ETHUSDT', 'FUNDING_FEE', 0.2, ?)", (t_ms,))
    con.execute("INSERT INTO orders VALUES ('ex1', 'ETH/USDT', 'BUY', 'LIMIT', 1999.0, 1.0, 1999.0, 0.4, 'FILLED', ?)", (t_ord,))
    con.execute("INSERT INTO idempotent_orders VALUES ('ex1', 1998.0, 2000.0)")
    con.commit()
    con.close()

    res = compute_five_factor_pnl_attribution(db_p, cutoff_utc=now_dt - timedelta(days=2), now_utc=now_dt)
    assert res["ok"] is True
    cum = res["cumulative"]
    assert cum["additivity_error_usdt"] == 0.0
    assert abs(cum["factors"]["implementation_shortfall_pnl_usdt"] - 0.9995) < 1e-3
    assert "inventory_drift_adjusted" in cum
    assert "inventory_drift_symbols" in cum
