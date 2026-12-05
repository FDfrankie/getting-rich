"""P99 Alpha Engine Overhaul, 10-Region/85-Op SSOT, QUICK->FULL Guard & Local Prescreener Suite."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_p99_10region_ssot_excludes_gm_locked():
    from worldquant_brain.consultant_rules import (
        GOLD_UNLOCKED_REGIONS_10,
        GRAND_MASTER_LOCKED_REGIONS,
        load_live_gold_catalog,
    )

    cat = load_live_gold_catalog()
    regs = set(cat["regions_unlocked"])
    assert set(GOLD_UNLOCKED_REGIONS_10).issubset(regs)
    assert regs.isdisjoint(GRAND_MASTER_LOCKED_REGIONS)
    for gm in ("KOR", "TWN", "HKG"):
        assert gm not in regs


def test_p99_four_track_generator_and_sim_hash_mode_separation():
    from worldquant_brain.two_stage_funnel import (
        POWER_POOL_CLEAN_PROBES,
        _sim_hash,
        build_four_track_candidates,
    )

    # Track A: ZERO ts_backfill / group_backfill
    for name, tmpl in POWER_POOL_CLEAN_PROBES:
        assert "ts_backfill" not in tmpl, f"{name} contains ts_backfill"
        assert "group_backfill" not in tmpl, f"{name} contains group_backfill"

    fields = [
        {"id": "fn_roe", "type": "MATRIX"},
        {"id": "cap", "type": "MATRIX"},
        {"id": "est_eps", "type": "MATRIX"},
        {"id": "opt_iv_skew", "type": "MATRIX"},
        {"id": "vec_news_sent", "type": "VECTOR"},
        {"id": "adv20", "type": "MATRIX"},
    ]
    near_miss = [
        {"expression": "group_rank(ts_zscore(fn_roe, 60), subindustry)", "turnover": 0.42},
        {"expression": "group_rank(ts_delta(est_eps, 20), industry)", "turnover": 0.18},
    ]
    cands = build_four_track_candidates(fields, region="JPN", dataset_id="fundamental6", near_miss_alphas=near_miss, limit=24)
    tracks = {c["track"] for c in cands}
    assert {"TRACK_A_PP_CLEAN", "TRACK_B_ECONOMIC_PAIR", "TRACK_C_GOLD_OPS", "TRACK_D_NEARMISS_SYNTH"}.issubset(tracks)

    # Verify Track A candidates have zero backfill
    for c in cands:
        if c["track"] == "TRACK_A_PP_CLEAN":
            assert "ts_backfill" not in c["expression"]
            assert "group_backfill" not in c["expression"]

    # Verify unused Gold ops & vector ops appear
    all_exprs = " ".join(c["expression"] for c in cands)
    assert "vec_" in all_exprs
    assert "vector_neut" in all_exprs or "regression_proj" in all_exprs
    assert "ts_target_tvr_decay" in all_exprs

    # _sim_hash MUST separate QUICK vs FULL so FULL re-runs are never dedup-skipped!
    h_quick = _sim_hash("rank(close)", {"region": "USA", "simulationMode": "QUICK"})
    h_full = _sim_hash("rank(close)", {"region": "USA", "simulationMode": "FULL"})
    assert h_quick != h_full


def test_p99_local_prescreener_all_math_fixes_and_delay1_causality():
    from worldquant_brain.local_alpha_prescreener import (
        _neutralize_and_truncate,
        backtest_local_alpha,
        evaluate_fastexpr,
        is_pure_pv_fastexpr,
        prescreen_candidates,
    )

    # (a) Strict AST whitelist: pure PV passes, non-PV bypasses to BRAIN
    assert is_pure_pv_fastexpr("group_rank(ts_delta(close, 5) / (ts_std_dev(close, 20) + 0.001), subindustry)") is True
    assert is_pure_pv_fastexpr("rank(est_eps / close)") is False
    assert is_pure_pv_fastexpr("rank(fn_tax_payable_a / cap)") is False

    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=120, freq="B")
    cols = [f"S{i}" for i in range(20)]
    rets = rng.normal(0.0005, 0.02, size=(120, 20))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    volume = pd.DataFrame(rng.uniform(1e5, 1e6, size=(120, 20)), index=dates, columns=cols)
    panel = {"close": close, "volume": volume, "returns": close.pct_change().fillna(0.0)}
    groups = pd.Series(["G1" if i < 10 else "G2" for i in range(20)], index=cols)

    # (b) ts_arg_max / ts_arg_min BRAIN days-ago convention (0 = today, d-1 = oldest)
    mono = pd.DataFrame(np.arange(120, dtype=float)[:, None] * np.ones((1, 20)), index=dates, columns=cols)
    am = evaluate_fastexpr("ts_arg_max(close, 10)", {"close": mono})
    an = evaluate_fastexpr("ts_arg_min(close, 10)", {"close": mono})
    assert float(am.iloc[-1, 0]) == 0.0
    assert float(an.iloc[-1, 0]) == 9.0

    # (c) True within-group group_rank (each group independently spans (0, 1])
    gr = evaluate_fastexpr("group_rank(close, subindustry)", panel, groups=groups)
    assert abs(float(gr.iloc[-1, :10].max()) - 1.0) < 1e-9
    assert abs(float(gr.iloc[-1, 10:].max()) - 1.0) < 1e-9

    # (d) 3-iteration _neutralize_and_truncate caps |w| <= 0.08 & net ~ 0
    raw_w = pd.DataFrame(rng.normal(0.0, 5.0, size=(30, 20)), index=dates[:30], columns=cols)
    raw_w.iloc[:, 0] = 1000.0  # extreme outlier
    nw = _neutralize_and_truncate(raw_w, truncation=0.08, iterations=3)
    assert float(nw.abs().max().max()) <= 0.0800001
    assert float(nw.sum(axis=1).abs().max()) < 1e-3

    # (e) True Delay-1 causality: mutating future close[90:] cannot alter returns on dates[:90]
    alpha_df = evaluate_fastexpr("rank(-ts_delta(close, 5))", panel, groups=groups)
    ret1, stats1 = backtest_local_alpha(alpha_df, close)
    assert "margin" in stats1

    close2 = close.copy()
    close2.iloc[90:] = close2.iloc[90:] * 3.0
    alpha_df2 = evaluate_fastexpr("rank(-ts_delta(close, 5))", {"close": close2}, groups=groups)
    ret2, _ = backtest_local_alpha(alpha_df2, close2)
    assert np.allclose(ret1.loc[: dates[89]].to_numpy(), ret2.loc[: dates[89]].to_numpy(), atol=1e-12)

    # (f) Non-PV bypasses cleanly without ERROR
    ps = prescreen_candidates(["rank(est_eps / close)"], panel, groups=groups, bypass_non_pv=True)
    assert len(ps) == 1 and ps[0].passed is True and ps[0].bypassed_non_pv is True


def test_p99_submit_api_needs_full_simulate_and_manifest():
    sub_src = (ROOT / "worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "NEEDS_FULL_SIMULATE" in sub_src
    assert "needs_full_simulate" in sub_src

    ms_src = (ROOT / "worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "region_fields_cache.json" in ms_src
    assert "prescreen_pure_pv_batch_if_ready" in ms_src

    mp = ROOT / "PROJECT_MANIFEST.json"
    assert mp.stat().st_size < 8192
    data = json.loads(mp.read_text(encoding="utf-8"))
    assert data["schema_version"] in ("p99", "p100", "p101")
    assert "p99_alpha_engine_overhaul" in data


def test_p99_reserve_retest_engine_persistent_and_live_wiring(tmp_path: Path):
    from worldquant_brain.consultant_rules import _infer_pyramid_category
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    db = tmp_path / "vault.db"
    eng = ReserveRetestEngine(db)
    reserves = [
        {"alpha_id": f"R{i}", "expression": f"group_rank(ts_backfill(fn_roe_{i}, 20), subindustry)", "sharpe": 1.8 + 0.05 * i, "fitness": 1.4, "turnover": 0.35 if i == 0 else 0.15, "region": "USA"}
        for i in range(15)
    ]
    n_seeded = eng.seed_jobs(reserves)
    # No 10-job cap! 15 full retest + 15*9=135 10-region ports + ortho pairs > 150
    assert n_seeded > 150
    assert eng.pending_count() == n_seeded

    batch = eng.pop_next_batch(batch_size=4)
    assert len(batch) == 4
    assert eng.pending_count() == n_seeded - 4
    # First claimed highest-priority jobs are RESERVE_FULL_RETEST in FULL mode with ts_backfill stripped
    for item in batch:
        assert item["settings"]["simulationMode"] == "FULL"
        assert "ts_backfill" not in item["expression"]
        assert item["settings"]["region"] not in ("KOR", "TWN", "HKG")

    # Fundamental field must NOT be misclassified as pv
    assert _infer_pyramid_category({"expression": "rank(allowance_for_doubtful_accounts_a / cap)"}) == "fundamental"

    # Verify live main-loop wiring of BOTH local_alpha_prescreener and ReserveRetestEngine in miner_service.py
    ms_src = (ROOT / "worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "P99_LOCAL_PRESCREEN" in ms_src
    assert "reserve_retest_engine.pop_next_batch" in ms_src


def test_p99_six_latent_fixes_end_to_end(tmp_path: Path, monkeypatch):
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine
    from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel

    # Fix #1: next_batch() actively dispatches P99 4-track candidates (zero ts_backfill on Track A)
    funnel = TwoStageAlphaFunnel(db_path=str(tmp_path / "funnel.db"))
    batch = funnel.next_batch({"fundamental6": ["fn_roe", "cap", "est_eps", "adv20"]}, batch_size=6)
    assert len(batch) >= 4
    tracks_seen = {str(b.get("field") or "") for b in batch}
    assert any(t.startswith("TRACK_") for t in tracks_seen), f"Expected 4-track items in next_batch, got {tracks_seen}"

    # Fix #3: crash-orphan DISPATCHED recovery + mark_job_done
    db = tmp_path / "rre.db"
    eng = ReserveRetestEngine(db)
    eng.seed_jobs([{"alpha_id": "A1", "expression": "rank(close)", "sharpe": 2.0, "fitness": 1.5, "region": "USA"}])
    claimed = eng.pop_next_batch(batch_size=1)
    assert len(claimed) == 1
    eng.mark_job_done(claimed[0]["job_id"], status="COMPLETED")
    # Force a second job into stale DISPATCHED timestamp and verify recovery
    claimed2 = eng.pop_next_batch(batch_size=1)
    from quant_core.db import managed_connection
    with managed_connection(str(db), immediate_write=True) as conn:
        conn.execute("UPDATE reserve_retest_queue SET updated_at = '2020-01-01T00:00:00+00:00' WHERE job_id = ?", (claimed2[0]["job_id"],))
        conn.commit()
    recovered = eng.recover_stale_dispatched(stale_minutes=30)
    assert recovered == 1

    # Fix #2, #4, #6 in miner_service.py source wiring
    ms_src = (ROOT / "worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "load_or_fetch_panel(allow_download=False)" in ms_src
    assert 'startswith(("port_", "reserve_"))' in ms_src
    assert "reserve_retest_engine.mark_job_done(" in ms_src
    assert "run_offline_prescreen_during_cooldown" in ms_src
