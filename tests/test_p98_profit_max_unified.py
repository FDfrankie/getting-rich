"""P98 Unified Profit-Max & 19:30 Live Status Remediation Verification Suite."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_p98_quick_simulate_hard_blocked_across_gates():
    from worldquant_brain.pre_submission_gate import (
        evaluate_atom_submission,
        evaluate_power_pool_submission,
        evaluate_pre_submission,
        evaluate_superalpha_submission,
        is_quick_simulation,
    )

    quick_rec = {
        "alpha_id": "Q123",
        "simulation_id": "S123",
        "metrics_source": "WORLDQUANT_BRAIN",
        "settings": {"region": "USA", "delay": 1, "simulationMode": "QUICK"},
        "sharpe": 2.8,
        "fitness": 1.9,
        "turnover": 0.12,
        "is_checks_passed": True,
    }
    assert is_quick_simulation(quick_rec) is True
    res = evaluate_pre_submission(quick_rec)
    assert res.eligible is False
    assert "BLOCKED_QUICK_SIM_ONLY" in res.reasons
    assert "BLOCKED_QUICK_SIM_ONLY" in evaluate_atom_submission(quick_rec)["reasons"]
    assert "BLOCKED_QUICK_SIM_ONLY" in evaluate_power_pool_submission(quick_rec)["reasons"]
    assert "BLOCKED_QUICK_SIM_ONLY" in evaluate_superalpha_submission(quick_rec)["reasons"]

    full_rec = dict(quick_rec, settings={"region": "USA", "delay": 1, "simulationMode": "FULL"})
    assert is_quick_simulation(full_rec) is False


def test_p98_miner_service_quick_promote_and_drive_sqlite_guard():
    src = (ROOT / "worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "STAGE2_FULL_PROMOTE" in src
    assert "BRAIN_MIRROR_SQLITE_TO_DRIVE" in src
    assert '"KOR", "TWN", "HKG"' in src
    assert '"AMR", "GBR"' in src

    sub_src = (ROOT / "worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "BLOCKED_QUICK_SIM_ONLY" in sub_src


def test_p98_turnover_kink_ips_and_osmosis_superalpha():
    from worldquant_brain.two_stage_funnel import compute_ips_reward, compute_turnover_kink_penalty
    from worldquant_brain.osmosis_and_superalpha_optimizer import (
        build_superalpha_basket,
        optimize_weekly_osmosis_allocation,
    )

    assert compute_turnover_kink_penalty(0.10) == 0.0
    assert compute_turnover_kink_penalty(0.25) > 0.0
    assert compute_turnover_kink_penalty(0.45) > compute_turnover_kink_penalty(0.25)
    assert compute_ips_reward(sharpe=2.0, fitness=1.5, turnover=0.10, is_power_pool=True) > compute_ips_reward(
        sharpe=2.0, fitness=1.5, turnover=0.45, is_power_pool=False
    )

    cands = [
        {
            "alpha_id": f"A{i}",
            "region": "USA",
            "sharpe": 1.8 + 0.05 * i,
            "fitness": 1.3 + 0.03 * i,
            "turnover": 0.12,
            "self_correlation": 0.25,
            "ops_count": 100,
            "skeleton": f"sk_{i}",
            "simulationMode": "FULL",
            "osmosis_cost_points": 8000,
            "power_pool_eligible": (i % 2 == 0),
        }
        for i in range(12)
    ]
    # Add a QUICK alpha that must be excluded
    cands.append({**cands[0], "alpha_id": "Q_BAD", "simulationMode": "QUICK", "sharpe": 9.9, "skeleton": "sk_q"})
    basket = build_superalpha_basket(cands)
    assert basket.ok is True
    assert "Q_BAD" not in basket.selected_ids
    assert basket.total_ops <= 8000

    osm = optimize_weekly_osmosis_allocation(cands, weekly_budget=100_000)
    assert osm["spent_points"] <= 100_000
    assert osm["selected_count"] == 12


def test_p98_crypto_profit_max_math_and_no_fake_liq_flush():
    from crypto_trading.derivatives_data_loader import enrich_ohlcv_with_derivatives
    from crypto_trading.paper_broker import passes_net_edge_hurdle
    from crypto_trading.risk_manager import (
        compute_cvar_position_cap,
        compute_hmm_posterior_throttle,
        compute_kl_shrunk_kelly_fraction,
    )
    from crypto_trading.multi_symbol_runner import resolve_approved_multi_family_profiles
    from portfolio.risk_allocator import compute_hrp_herc_weights, compute_wasserstein_cvar_cap

    # Missing/zero OI must NOT create fake LIQ_FLUSH
    base_ts = 1_700_000_000_000
    df = pd.DataFrame(
        {
            "OpenTime": [base_ts + i * 3600_000 for i in range(12)],
            "Open": [100.0 - i for i in range(12)],
            "High": [101.0 - i for i in range(12)],
            "Low": [99.0 - i for i in range(12)],
            "Close": [100.0 - i for i in range(12)],
            "Volume": [1000.0] * 12,
        }
    )
    oi_df = pd.DataFrame(
        {
            "OpenTime": [base_ts + i * 3600_000 for i in range(12)],
            "OPEN_INTEREST": [1_000_000.0] * 6 + [0.0] * 6,
        }
    )
    enriched = enrich_ohlcv_with_derivatives(df, oi_df=oi_df)
    assert (enriched["OI_QUADRANT"] == "LIQ_FLUSH").sum() == 0

    assert passes_net_edge_hurdle(25.0, 8.0, hurdle_mult=2.5) is True
    assert passes_net_edge_hurdle(15.0, 8.0, hurdle_mult=2.5) is False

    k = compute_kl_shrunk_kelly_fraction(win_prob=0.60, payoff_ratio=1.5, n_samples=50)
    assert 0.0 < k <= 0.25
    assert compute_hmm_posterior_throttle(0.0) == 1.0
    assert compute_hmm_posterior_throttle(1.0, min_scale=0.25) == 0.25
    assert compute_cvar_position_cap([-0.08, -0.06, -0.05] + [0.01] * 20, max_cvar_pct=0.03) < 1.0

    mf = resolve_approved_multi_family_profiles(
        [
            {"strategy": "cta_trend_4h", "symbol": "ETHUSDT", "timeframe": "4h", "verdict": "PROMOTE"},
            {"strategy": "cta_trend_4h", "symbol": "BTCUSDT", "timeframe": "4h", "verdict": "PAPER_ONLY"},
            {"strategy": "condprob_5m", "symbol": "SOLUSDT", "timeframe": "5m", "verdict": "PROMOTE"},
        ]
    )
    assert len(mf) == 3

    w = compute_hrp_herc_weights({"BTC": [0.01, -0.01, 0.02, -0.005, 0.015], "ETH": [0.02, -0.02, 0.03, -0.01, 0.02]})
    assert abs(sum(w.values()) - 1.0) < 1e-5
    assert w["BTC"] > w["ETH"]
    assert 0.20 <= compute_wasserstein_cvar_cap([-0.05] * 5 + [0.01] * 15) <= 1.0


def test_p98_manifest_and_watchdog_hygiene():
    mp = ROOT / "PROJECT_MANIFEST.json"
    assert mp.stat().st_size < 8192
    data = json.loads(mp.read_text(encoding="utf-8"))
    assert data["schema_version"] in ("p98", "p99", "p100", "p101")
    for k in ("active_tracks", "legacy_strategies", "active_kb_snapshots", "p98_profit_max"):
        assert k in data

    ps = (ROOT / "scripts/watchdog_check.ps1").read_text(encoding="utf-8")
    assert "P98 Heartbeat Freshness Monitor" in ps
    assert "CRYPTO_MULTI_FAMILY_ENABLED" in ps
    assert "kept oldest stable PID=" in ps
