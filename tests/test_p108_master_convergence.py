"""P108 Master Convergence Offline Verification Suite."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest


def test_p108_risk_allocator_dust_filter():
    from portfolio.risk_allocator import apply_correlation_discount, DEFAULT_DUST_NOTIONAL_USDT

    # $0.01 ETH + $0.02 SOL dust MUST NOT trigger correlation haircut
    res = apply_correlation_discount(
        symbol="BTC/USDT",
        requested_notional=10000.0,
        active_positions={"ETH/USDT": -0.01, "SOL/USDT": -0.02},
        corr_matrix={"BTC/USDT": {"ETH/USDT": 0.90, "SOL/USDT": 0.85}},
        proposed_side="SHORT",
    )
    assert DEFAULT_DUST_NOTIONAL_USDT >= 5.0
    assert float(res["adjusted_notional"]) >= 9999.0


def test_p108_pyramider_pure_query_and_post_fill_commit():
    from crypto_trading.floating_profit_pyramider import (
        PyramiderConfig,
        PyramidState,
        commit_tiered_stop_fill,
        evaluate_tiered_stops,
    )

    cfg = PyramiderConfig()
    st = PyramidState(
        level=3,
        initial_equity=10000.0,
        last_trigger_px=43000.0,
        peak_favorable_px=42000.0,
        base_qty=0.25,
        addon_qty=0.50,
        latched_addon_sl=45000.0,
        latched_base_sl=58000.0,
    )
    dec = evaluate_tiered_stops(
        mark_px=45500.0,
        avg_entry_px=55000.0,
        total_qty=0.75,
        realized_balance=10000.0,
        atr=800.0,
        state=st,
        cfg=cfg,
    )
    assert dec["action"] == "STOP_ADDON_ONLY"
    assert dec["addon_sl"] == pytest.approx(45000.0)
    # Pure query: state MUST NOT be mutated before fill confirmation
    assert st.addon_qty == pytest.approx(0.50)
    assert st.level == 3
    # Post-fill commit mutates cleanly
    commit_tiered_stop_fill(st, action="STOP_ADDON_ONLY", filled_qty=dec["delta_qty"], mark_px=45500.0)
    assert st.addon_qty == 0.0
    assert st.level == 0


def test_p108_multi_region_ticker_pools_and_zero_neg_sharpe(tmp_path: Path):
    from worldquant_brain.local_cs_screener import REGION_TICKER_POOLS
    from worldquant_brain.local_alpha_prescreener import pop_prescreened_batch

    expected_10 = {"USA", "JPN", "GBR", "DEU", "EUR", "AMR", "ASI", "IND", "GLB", "CHN"}
    assert expected_10.issubset(set(REGION_TICKER_POOLS.keys()))
    for r in expected_10:
        assert len(REGION_TICKER_POOLS[r]) >= 30

    db = tmp_path / "prescreen.db"
    conn = sqlite3.connect(db)
    conn.execute(
        """CREATE TABLE local_prescreened_alphas (
            expr_hash TEXT PRIMARY KEY, expression TEXT, local_sharpe REAL,
            local_fitness REAL, status TEXT, dispatched_at TEXT, leased_until TEXT,
            region TEXT, delay INTEGER
        )"""
    )
    conn.executemany(
        "INSERT INTO local_prescreened_alphas VALUES (?, ?, ?, ?, 'PENDING_API_UNLOCK', NULL, NULL, ?, 1)",
        [
            ("h_neg", "rank(-close)", -0.85, 0.50, "USA"),
            ("h_usa", "rank(close/open)", 1.20, 1.10, "USA"),
            ("h_jpn", "rank(vwap/close)", 1.35, 1.25, "JPN"),
            ("h_eur", "ts_rank(volume, 20)", 1.40, 1.30, "EUR"),
        ],
    )
    conn.commit()
    conn.close()

    claimed = pop_prescreened_batch(str(db), batch_size=3)
    hashes = [c["expr_hash"] for c in claimed]
    regions = [c["settings"]["region"] for c in claimed]
    # Negative Sharpe MUST NEVER be dispatched
    assert "h_neg" not in hashes
    # Non-US regions MUST be interleaved ahead of USA
    assert regions[0] in ("JPN", "EUR")
    assert len(set(regions)) == 3


def test_p108_consultant_edv_and_governance_archived(tmp_path: Path):
    from worldquant_brain.consultant_rules import compute_consultant_edv_score
    from model_governance.governance import validate_model_manifest

    edv_reg = compute_consultant_edv_score(fitness=1.5, region="EUR", prod_correlation=0.30, pyramid_multiplier=1.5, is_power_pool_combined=False)
    edv_cmb = compute_consultant_edv_score(fitness=1.5, region="EUR", prod_correlation=0.30, pyramid_multiplier=1.5, is_power_pool_combined=True)
    assert edv_cmb > edv_reg

    mf = tmp_path / "m.json"
    mf.write_text('{"deployment_stage": "ARCHIVED", "approved_for_inference": true, "approved_for_order_entry": true}', encoding="utf-8")
    dec = validate_model_manifest(mf)
    assert not dec.allowed
