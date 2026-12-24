from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import research_crypto_leg3_orthogonal as leg3

REPORT_PATH = ROOT / "data_persistence" / "CRYPTO_ORTHOGONAL_LEG3_RESEARCH.json"


def _make_synthetic_panel(n_bars: int = 240, seed: int = 42, timeframe: str = "4h") -> dict:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_bars, freq="4h", tz="UTC")
    cols = list(leg3.SYMBOLS)
    rets = rng.normal(0.0002, 0.015, size=(n_bars, len(cols)))
    closes = 100.0 * np.exp(np.cumsum(rets, axis=0))
    opens = np.vstack([closes[0:1], closes[:-1]])
    spreads = np.abs(rng.normal(0.0, 0.008, size=(n_bars, len(cols))))
    highs = np.maximum(opens, closes) * (1.0 + spreads)
    lows = np.minimum(opens, closes) * (1.0 - spreads)
    vols = rng.uniform(1000.0, 5000.0, size=(n_bars, len(cols)))
    tbvs = vols * rng.uniform(0.35, 0.65, size=(n_bars, len(cols)))
    fund_last = rng.normal(0.0001, 0.0003, size=(n_bars, len(cols)))
    fund_sum = np.where((np.arange(n_bars) % 2 == 0)[:, None], fund_last, 0.0)

    def _df(arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=idx, columns=cols)

    close_df = _df(closes)
    ret_df = close_df.pct_change().fillna(0.0)
    return {
        "timeframe": timeframe,
        "index": idx,
        "open": _df(opens),
        "high": _df(highs),
        "low": _df(lows),
        "close": close_df,
        "volume": _df(vols),
        "quote_vol": _df(vols * closes),
        "taker_buy_vol": _df(tbvs),
        "ret": ret_df,
        "funding_bar_sum": _df(fund_sum),
        "funding_last": _df(fund_last),
    }


def _mutate_future(panel: dict, cut: int) -> dict:
    out = dict(panel)
    for k in ("open", "high", "low", "close", "volume", "quote_vol", "taker_buy_vol", "funding_bar_sum", "funding_last"):
        df = panel[k].copy()
        df.iloc[cut + 1 :] = df.iloc[cut + 1 :] * 5.0 + 0.01
        out[k] = df
    out["ret"] = out["close"].pct_change().fillna(0.0)
    return out


@pytest.mark.parametrize(
    "fam_name,params",
    [
        ("A_funding_carry_contrarian", {"mode": "cs_carry_z", "fr_win": 30, "z_thr": 1.5, "k": 3, "rebal": 2, "deadband": 0.02}),
        ("B_cs_momentum_reversal", {"lookback": 10, "vol_win": 15, "k": 3, "direction": 1, "rebal": 2, "deadband": 0.02, "use_sharpe": True}),
        ("C_btc_resid_momentum", {"beta_win": 20, "mom_win": 10, "k": 3, "direction": 1, "beta_hedge": True, "rebal": 2, "deadband": 0.02}),
        ("D_yz_volcomp_vpd", {"yz_win": 10, "comp_lb": 30, "comp_pct": 0.45, "brk_win": 6, "vpd_mode": "confirm", "hold_bars": 8, "target_vol": 0.25}),
    ],
)
def test_causal_no_lookahead_all_families(fam_name: str, params: dict) -> None:
    base = _make_synthetic_panel(n_bars=260, seed=7, timeframe="1d")
    fut = _mutate_future(base, cut=180)
    builder = leg3.FAMILY_BUILDERS[fam_name]
    w_base, warm = builder(base, params)
    w_fut, _ = builder(fut, params)
    np.testing.assert_allclose(
        w_base.iloc[:181].to_numpy(dtype=float),
        w_fut.iloc[:181].to_numpy(dtype=float),
        atol=1e-12,
        rtol=0.0,
    )
    sim_base = leg3.simulate_portfolio_weights(base, w_base, fee_bps=4.0, slip_bps=1.0, warmup_bars=min(warm, 60))
    sim_fut = leg3.simulate_portfolio_weights(fut, w_fut, fee_bps=4.0, slip_bps=1.0, warmup_bars=min(warm, 60))
    np.testing.assert_allclose(
        sim_base["bar_ret_net"].loc[: base["index"][180]].to_numpy(dtype=float),
        sim_fut["bar_ret_net"].loc[: base["index"][180]].to_numpy(dtype=float),
        atol=1e-12,
        rtol=0.0,
    )


def test_exact_8h_funding_cashflow_sign_and_magnitude() -> None:
    n = 72
    idx = pd.date_range("2026-01-01", periods=n, freq="4h", tz="UTC")
    cols = list(leg3.SYMBOLS)
    ones = pd.DataFrame(100.0, index=idx, columns=cols)
    zeros = pd.DataFrame(0.0, index=idx, columns=cols)
    fund = zeros.copy()
    fund.iloc[10, 0] = 0.001
    panel = {
        "timeframe": "4h",
        "index": idx,
        "open": ones,
        "high": ones,
        "low": ones,
        "close": ones,
        "volume": ones,
        "quote_vol": ones,
        "taker_buy_vol": ones * 0.5,
        "ret": zeros,
        "funding_bar_sum": fund,
        "funding_last": fund,
    }
    w_long = zeros.copy()
    w_long.iloc[9, 0] = 0.5
    res_long = leg3.simulate_portfolio_weights(panel, w_long, fee_bps=0.0, slip_bps=0.0, warmup_bars=1)
    assert res_long["metrics"]["funding_pnl_sum_pct"] == pytest.approx(-0.05, abs=1e-6)
    assert res_long["metrics"]["net_return_pct"] == pytest.approx(-0.05, abs=1e-4)

    w_short = zeros.copy()
    w_short.iloc[9, 0] = -0.5
    res_short = leg3.simulate_portfolio_weights(panel, w_short, fee_bps=0.0, slip_bps=0.0, warmup_bars=1)
    assert res_short["metrics"]["funding_pnl_sum_pct"] == pytest.approx(0.05, abs=1e-6)
    assert res_short["metrics"]["net_return_pct"] == pytest.approx(0.05, abs=1e-4)


def test_cscv_pbo_and_perturbation_helpers() -> None:
    rng = np.random.default_rng(123)
    good = np.column_stack([
        rng.normal(0.005, 0.005, size=160),
        rng.normal(0.0001, 0.005, size=160),
        rng.normal(-0.001, 0.005, size=160),
    ])
    assert leg3.compute_cscv_pbo(good, n_blocks=8) < 0.15

    noise = rng.normal(0.0, 0.01, size=(160, 8))
    pbo_noise = leg3.compute_cscv_pbo(noise, n_blocks=8)
    assert 0.0 <= pbo_noise <= 1.0

    base_p = {"lookback": 20, "vol_win": 30, "z_thr": 1.5}
    nb = leg3._perturb_params(base_p)
    assert len(nb) == 6
    assert base_p["lookback"] == 20

    s1 = pd.Series(rng.normal(0.0, 0.01, size=200))
    s2 = pd.Series(rng.normal(0.0, 0.01, size=200))
    eb = leg3._effective_breadth(pd.DataFrame({"a": s1, "b": s2}), np.array([0.5, 0.5]))
    assert eb["herfindahl_eb"] == pytest.approx(2.0, abs=1e-3)
    assert eb["pca_effective_rank"] > 1.8


def test_research_report_schema_and_all_families_evaluated() -> None:
    assert REPORT_PATH.exists(), f"Missing report: {REPORT_PATH}"
    raw = REPORT_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw

    data = json.loads(raw.decode("utf-8"))
    assert data["live_order_entry_approved"] is False
    assert set(leg3.SYMBOLS) == set(data["universe"])
    assert data["timeframes_evaluated"] == ["1h", "4h", "1d"]

    expected_fams = {
        "A_funding_carry_contrarian",
        "B_cs_momentum_reversal",
        "C_btc_resid_momentum",
        "D_yz_volcomp_vpd",
    }
    assert set(data["families_evaluated"]) == expected_fams
    assert set(data["family_matrix"].keys()) == expected_fams
    assert set(data["best_or_nearmiss_per_family"].keys()) == expected_fams

    for sym in leg3.SYMBOLS:
        sc = data["cache_audit"]["symbols"][sym]
        for tf in ("1h", "4h", "1d"):
            assert sc[tf]["bars"] >= 1000
        assert sc["funding"]["rows"] >= 2000

    total_cfgs = 0
    for fam in expected_fams:
        f_data = data["family_matrix"][fam]
        assert set(f_data.keys()) == {"1h", "4h", "1d"}
        for tf in ("1h", "4h", "1d"):
            tf_data = f_data[tf]
            assert tf_data["grid_size"] == len(tf_data["configs"])
            assert tf_data["grid_size"] >= 8
            for cfg in tf_data["configs"]:
                total_cfgs += 1
                assert set(cfg["fees"].keys()) == {"M2", "M4", "T10_5"}
                assert "survived" in cfg["crash10"]
                assert "grid_cscv_pbo_m4_s8" in cfg
                assert "grid_cscv_pbo_t10_s8" in cfg
                assert "corr_vs_eth_vt_tsmom" in cfg
                assert "corr_vs_xrp_vsf" in cfg
                assert "verdict" in cfg
                assert "kill_reasons_t10" in cfg
                assert len(cfg["windows_m4"]) >= 2
                assert len(cfg["windows_t10"]) >= 2
        best_f = data["best_or_nearmiss_per_family"][fam]
        assert "neighborhood_stability" in best_f
        assert "marginal_contribution_t10" in best_f
        assert "marginal_contribution_m4" in best_f

    assert data["summary"]["total_configs_evaluated"] == total_cfgs


def test_real_cache_funding_alignment_nonzero() -> None:
    panel_4h = leg3.load_panel("4h", leg3.CACHE_DIR)
    nz_cells = int((panel_4h["funding_bar_sum"] != 0.0).to_numpy().sum())
    assert nz_cells > 30000
    assert abs(float(panel_4h["funding_last"].to_numpy().mean())) > 1e-6
