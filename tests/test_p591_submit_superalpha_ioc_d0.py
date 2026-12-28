from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from crypto_trading.digital_twin import load_live_telemetry
from crypto_trading.maker_execution_engine import compute_ex_ante_urgency_bps, is_urgency_ioc_enabled
from worldquant_brain.d0_and_ast_engine import generate_usa_d0_candidates, validate_usa_d0_expression
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.superalpha_optimizer import assemble_and_precheck_superalpha_candidates


def test_p591_fe22_blocks_all_fnd110_on_usa_d0() -> None:
    expr = "hump(quantile(group_rank(ts_backfill(vec_sum(fnd110_lrbx), 60), industry), driver=gaussian, sigma=1.0), hump=0.002)"
    res_d0 = lint_fastexpr(expr, {"region": "USA", "delay": 0, "neutralization": "FAST", "decay": 4, "truncation": 0.05}, consultant_mode=True)
    assert res_d0["ok"] is False
    assert "FE22" in res_d0.get("rules_triggered", [])

    res_d1 = lint_fastexpr(expr, {"region": "USA", "delay": 1, "neutralization": "FAST", "decay": 4, "truncation": 0.05}, consultant_mode=True)
    assert not any("fundamental110" in str(e) for e in (res_d1.get("errors") or []))


def test_p591_submit_api_backfill_uses_delay_thresholds_and_corr_cache() -> None:
    src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "P591_RESERVE_BACKFILL" in src
    assert "brain_alpha_corr_cache" in src
    assert "fnd110_%" in src
    assert "get_delay_submission_thresholds" in src


def test_p591_superalpha_dual_track_outputs_live_and_shadow(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    con = sqlite3.connect(str(db_p))
    con.execute("CREATE TABLE brain_candidate_pool (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, status TEXT)")
    con.execute("CREATE TABLE qualified_alpha_archive (alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, settings_json TEXT, source TEXT, submit_status TEXT)")
    con.execute("CREATE TABLE active_alpha_pnl_cache (alpha_id TEXT, pnl_diffs_json TEXT)")
    con.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT)")
    sub_rows = [
        ("S1", "rank(close)", 2.5, 1.8, 0.08, "SUBMITTED"),
        ("S2", "rank(volume)", 2.6, 1.9, 0.22, "SUBMITTED"),
        ("S3", "rank(sales)", 2.7, 2.0, 0.12, "SUBMITTED"),
        ("S4", "rank(assets)", 2.4, 1.7, 0.14, "SUBMITTED"),
        ("U1", "rank(ebitda)", 4.0, 3.0, 0.09, "THEME_STANDBY"),
    ]
    con.executemany("INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?)", sub_rows)
    for aid, reg, expr, st in (
        ("S1", "USA", "rank(close)", "SUBMITTED"),
        ("S2", "EUR", "rank(volume)", "SUBMITTED"),
        ("S3", "IND", "rank(sales)", "SUBMITTED"),
        ("S4", "JPN", "rank(assets)", "SUBMITTED"),
        ("U1", "CHN", "rank(ebitda)", "THEME_STANDBY"),
    ):
        con.execute("INSERT INTO qualified_alpha_archive VALUES (?, ?, 2.5, 1.8, 0.12, ?, 'pv1', ?)", (aid, expr, json.dumps({"region": reg, "delay": 1}), st))
    con.commit()
    con.close()

    out_p = tmp_path / "sa_v2.json"
    sim_report = {
        "ok": True,
        "account_correlation_matrix": {"top_correlated_pairs": []},
        "superalpha_simulation": {
            "baskets": [
                {
                    "target_basket_size": 4,
                    "actual_basket_size": 4,
                    "effective_max_weight": 0.25,
                    "portfolio_turnover": 0.14,
                    "avg_pairwise_corr": 0.12,
                    "simulated_portfolio_sharpe": 5.0,
                    "consultant_payout_multiplier_lift": 1.8,
                    "members": [
                        {"alpha_id": "S1", "region": "USA", "delay": 1, "weight": 0.25, "sharpe": 2.5, "fitness": 1.8, "turnover": 0.08},
                        {"alpha_id": "S2", "region": "EUR", "delay": 1, "weight": 0.25, "sharpe": 2.6, "fitness": 1.9, "turnover": 0.22},
                        {"alpha_id": "S3", "region": "IND", "delay": 1, "weight": 0.25, "sharpe": 2.7, "fitness": 2.0, "turnover": 0.12},
                        {"alpha_id": "U1", "region": "CHN", "delay": 1, "weight": 0.25, "sharpe": 4.0, "fitness": 3.0, "turnover": 0.09},
                    ],
                }
            ]
        },
    }
    res = assemble_and_precheck_superalpha_candidates(vault_db_path=db_p, sim_report=sim_report, output_path=out_p)
    assert res["ok"] is True
    assert res["live_submitted_baskets_count"] >= 1
    best_live = res["best_live_submitted_basket"]
    assert "U1" not in best_live["member_ids"]
    assert "combo_expression" in best_live and best_live["combo_expression"]
    assert set(best_live["weighting_comparison"].keys()) == {"equal_weight", "inverse_turnover", "risk_parity", "mult_tilted_rp", "low_to_rp_blend"}
    assert res["shadow_potential_baskets_count"] == 1
    assert res["shadow_potential_baskets"][0]["unlock_requires_regular_alphas"][0]["alpha_id"] == "U1"


def test_p591_ex_ante_urgency_ioc_gate_and_digital_twin_corrupt_close(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CRYPTO_VENUE", "BINANCE_TESTNET")
    monkeypatch.delenv("CRYPTO_URGENCY_IOC_ENABLED", raising=False)
    assert is_urgency_ioc_enabled(live_order_entry_approved=False) is True
    assert is_urgency_ioc_enabled(live_order_entry_approved=True) is False
    monkeypatch.setenv("CRYPTO_VENUE", "BITUNIX_LIVE")
    assert is_urgency_ioc_enabled(live_order_entry_approved=False) is False

    u_hi = compute_ex_ante_urgency_bps(0.20, 0.30, 1.5, 0.5)
    u_lo = compute_ex_ante_urgency_bps(0.01, 0.02, 5.0, -0.5)
    assert 0.0 <= u_lo < u_hi <= 40.0

    db_p = tmp_path / "state.db"
    hb_p = tmp_path / "hb.json"
    hb_p.write_text(json.dumps({"initial_equity_usdt": 5000.0, "total_equity_usdt": 4990.0}), encoding="utf-8")
    con = sqlite3.connect(str(db_p))
    con.execute("CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, symbol TEXT, action TEXT, side TEXT, price REAL, amount REAL, pnl REAL, pnl_pct REAL, reason TEXT, timestamp TEXT, exchange_order_id TEXT)")
    con.execute("INSERT INTO trade_logs VALUES (1, 'ETH/USDT', 'CLOSE', 'BUY', 1558.35, 0.63, -981.95, -99.9, 'CONTINUOUS_REBALANCE_CLOSE', '2026-12-26 10:00:00', 'x1')")
    con.execute("INSERT INTO trade_logs VALUES (2, 'LINK/USDT', 'CLOSE', 'BUY', 8.0, 10.0, 12.5, 15.0, 'CONTINUOUS_MAKER_REBALANCE', '2026-12-26 11:00:00', 'x2')")
    con.commit()
    con.close()
    tel = load_live_telemetry(db_path=db_p, heartbeat_path=hb_p, since_utc="2026-12-23T00:00:00Z")
    sm = tel["summary"]
    assert sm["corrupt_zero_entry_closes_count"] == 1
    assert abs(sm["corrupt_zero_entry_closes_pnl_usdt"] + 981.95) < 1e-2
    assert sm["live_exec_closes_count"] == 1
    assert abs(sm["live_exec_closes_pnl_usdt"] - 12.5) < 1e-2


def test_p591_new_usa_d0_templates_validate_and_lint_clean() -> None:
    cands = generate_usa_d0_candidates(limit=100)
    micro = [c for c in cands if c.get("dataset_id") in ("pv_d0_micro", "fnd_d0_p591")]
    assert len(micro) >= 8
    for c in micro:
        assert validate_usa_d0_expression(c["expression"], c["settings"])["ok"] is True
        assert lint_fastexpr(c["expression"], c["settings"], consultant_mode=True)["ok"] is True
