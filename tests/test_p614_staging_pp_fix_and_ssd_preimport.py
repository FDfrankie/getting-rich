from __future__ import annotations

import ast
import math
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from crypto_trading.bot_runner import should_skip_rebalance_no_trade_band
from crypto_trading.market_data_store import load_ohlcv_cached, save_ohlcv
from worldquant_brain.canonical_ast import _p122_strip_balanced_call
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.dispatch_scheduler import compute_scope_dispatch_weights
from worldquant_brain.submission_ledger import read_quota_snapshot, summarize_submission_breakdown
from worldquant_brain.submit_api import BrainSubmitAPIMixin


def test_active_sync_preserves_existing_regular_and_combined_types() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "vault.db"
        client = object.__new__(BrainSubmitAPIMixin)
        client._quota_db = lambda: str(db_path)
        client._today_taipei = lambda: "2026-12-31"

        client._record_daily_submission(
            "ALPHA_REG",
            day_str="2026-12-30",
            submission_type="REGULAR",
            region="USA",
            delay=1,
            pyramid_category="pv",
        )
        client._record_daily_submission(
            "ALPHA_COMB",
            day_str="2026-12-30",
            submission_type="POWER_POOL_COMBINED",
            region="EUR",
            delay=1,
            pyramid_category="fundamental",
        )
        client._record_daily_submission(
            "ALPHA_PURE",
            day_str="2026-12-30",
            submission_type="POWER_POOL_PURE",
            region="IND",
            delay=1,
            pyramid_category="",
        )

        client._record_daily_submission(
            "ALPHA_REG",
            day_str="2026-12-30",
            submission_type="POWER_POOL_PURE",
            region="USA",
            delay=1,
            pyramid_category="",
            preserve_existing_type=True,
        )
        client._record_daily_submission(
            "ALPHA_COMB",
            day_str="2026-12-30",
            submission_type="POWER_POOL_PURE",
            region="EUR",
            delay=1,
            pyramid_category="",
            preserve_existing_type=True,
        )
        client._record_daily_submission(
            "ALPHA_COMB",
            day_str="2026-12-30",
            submission_type="REGULAR",
            region="EUR",
            delay=1,
            pyramid_category="",
            preserve_existing_type=True,
        )

        conn = sqlite3.connect(str(db_path))
        try:
            rows = dict(
                conn.execute("SELECT alpha_id, submission_type FROM brain_daily_submissions").fetchall()
            )
            cats = dict(
                conn.execute("SELECT alpha_id, pyramid_category FROM brain_daily_submissions").fetchall()
            )
        finally:
            conn.close()

        assert rows["ALPHA_REG"] == "REGULAR"
        assert rows["ALPHA_COMB"] == "POWER_POOL_COMBINED"
        assert rows["ALPHA_PURE"] == "POWER_POOL_PURE"
        assert cats["ALPHA_REG"] == "pv"
        assert cats["ALPHA_COMB"] == "fundamental"

        snap = read_quota_snapshot(db_path, day_est="2026-12-30", regular_limit=1, power_pool_limit=2)
        assert snap.regular_submitted == 2
        assert snap.power_pool_submitted == 1


def test_submit_api_active_sync_uses_preserve_flag() -> None:
    src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "preserve_existing_type: bool = False" in src
    assert "preserve_existing_type=True" in src
    assert "_a_is_combined" in src


def test_canonical_ast_preserves_multi_arg_rank_sum() -> None:
    expr = "rank(rank(close) + rank(open))"
    out = _p122_strip_balanced_call(expr, "rank")
    assert "rank(close)" in out and "rank(open)" in out
    collapsed = _p122_strip_balanced_call("rank(rank(close))", "rank")
    assert collapsed == "rank(close)"


def test_market_data_store_defensive_copy_and_invalidation() -> None:
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "ETHUSDT_4h_7500.csv"
        df0 = pd.DataFrame(
            {
                "OpenTime": [1700000000000, 1700014400000],
                "Open": [100.0, 101.0],
                "High": [105.0, 104.0],
                "Low": [99.0, 100.0],
                "Close": [102.0, 103.0],
                "Volume": [10.0, 20.0],
                "CloseTime": [1700014399999, 1700028799999],
                "QuoteVol": [1000.0, 2000.0],
                "Trades": [5, 8],
                "TakerBuyBaseVol": [5.0, 10.0],
                "TakerBuyQuoteVol": [500.0, 1000.0],
                "Ignore": [0, 0],
            }
        )
        save_ohlcv(csv_p, df0)
        first = load_ohlcv_cached(csv_p, ttl_sec=60.0)
        first.iloc[0, first.columns.get_loc("Close")] = 99999.0
        second = load_ohlcv_cached(csv_p, ttl_sec=60.0)
        assert float(second.iloc[0]["Close"]) == 102.0

        df1 = df0.copy()
        df1.loc[0, "Close"] = 111.5
        save_ohlcv(csv_p, df1)
        third = load_ohlcv_cached(csv_p, ttl_sec=60.0)
        assert float(third.iloc[0]["Close"]) == 111.5


def test_bot_runner_4h_and_reversal_guards() -> None:
    src = Path("crypto_trading/bot_runner.py").read_text(encoding="utf-8")
    assert '{"1m", "3m", "5m", "15m", "1h", "4h", "1d"}' in src
    assert should_skip_rebalance_no_trade_band(current_qty=1.0, target_qty=-1.0, band_pct=0.20) is False
    assert should_skip_rebalance_no_trade_band(current_qty=-1.0, target_qty=1.0, band_pct=0.20) is False
    assert should_skip_rebalance_no_trade_band(current_qty=1.0, target_qty=1.05, band_pct=0.20) is True
    assert should_skip_rebalance_no_trade_band(current_qty=math.nan, target_qty=1.0, band_pct=0.20) is False


def test_crowded_factor_bank_precomputed_fields() -> None:
    bank = CrowdedFactorBank()
    assert len(bank._factors) > 0
    assert all(len(entry) == 5 for entry in bank._factors)


def test_dispatch_scheduler_and_submission_ledger_hardening() -> None:
    prios = compute_scope_dispatch_weights(
        osmosis_gaps={"EUR|D1": 2},
        pyramid_deficits={},
        now_utc=datetime(2026, 12, 31, 8, 0, tzinfo=timezone.utc),
        osmosis_lock_utc=datetime(2027, 1, 4, 4, 59),
    )
    assert any(p.scope in ("EUR|D1", "EUR_D1") for p in prios)
    bd = summarize_submission_breakdown({"regular_count": 1, "pp_count": 2, "sa_count": 0})
    assert bd["regular"] == 1 and bd["power_pool"] == 2 and bd["super_alpha"] == 0


def test_headless_crypto_bot_preimports_after_starting_hb() -> None:
    src = Path("scripts/headless_crypto_bot.py").read_text(encoding="utf-8")
    idx_hb = src.index('tag="status=STARTING"')
    idx_l3 = src.index("import crypto_trading.leg3_shadow_observer as _pre_l3")
    idx_rra = src.index("import portfolio.regime_risk_allocator as _pre_rra")
    idx_loop = src.index("while True:")
    assert idx_hb < idx_l3 < idx_loop
    assert idx_hb < idx_rra < idx_loop


def test_miner_service_fd_context_manager_and_delay0_gate() -> None:
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert 'with open(runtime_dir / "catalog_crawl.log"' in src
    assert "if _d_int != 0 and live_cat_path.exists():" in src


def test_multi_sim_client_local_vars_and_sci_conversion() -> None:
    import worldquant_brain.multi_sim_client as msc

    assert "lambda_min" in msc._POWER_POOL_KWARGS
    assert "target_tvr" in msc._POWER_POOL_KWARGS
    assert hasattr(msc, "_ASSIGN_LHS_RE")
    m = msc._SCI_EPS_RE.search("1.5e-4")
    assert m is not None
    assert msc._sci_to_decimal(m) == "0.00015"
    _ = (ast, MagicMock)
