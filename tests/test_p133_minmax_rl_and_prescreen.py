"""P133 offline verification suite: calibrated prescreening, Min-Max push-pull, negative -1 sign-flip rescue, contextual RL, and v229-v241 regional specialization."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from worldquant_brain.consultant_rules import get_region_profile
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_alpha_prescreener import (
    backtest_local_alpha,
    enqueue_prescreened_candidates,
    has_unnegated_chn_momentum_trap,
    pop_prescreened_batch,
    prescreen_candidates,
)
from worldquant_brain.local_cs_screener import LocalCrossSectionalScreener, evaluate_fastexpr_panel
from worldquant_brain.near_miss_rescuer import (
    build_near_miss_rescue_mutations,
    load_near_miss_rescue_batch,
)
from worldquant_brain.two_stage_funnel import (
    TwoStageAlphaFunnel,
    build_four_track_candidates,
    classify_verdict,
)


def _synth_panel(n_days: int = 160, n_stocks: int = 24, *, mom_coef: float = -0.30) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(77)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="B")
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    rets = rng.normal(0.0, 0.012, size=(n_days, n_stocks))
    for t in range(1, n_days):
        rets[t] = mom_coef * rets[t - 1] + rng.normal(0.0, 0.008, size=n_stocks)
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=dates, columns=cols)
    open_ = close.shift(1).bfill()
    high = np.maximum(close, open_) * 1.005
    low = np.minimum(close, open_) * 0.995
    volume = pd.DataFrame(1e6, index=dates, columns=cols)
    groups = {
        "sector": pd.Series([f"SEC_{i % 3}" for i in range(n_stocks)], index=cols),
        "industry": pd.Series([f"IND_{i % 6}" for i in range(n_stocks)], index=cols),
        "subindustry": pd.Series([f"SUB_{i % 6}" for i in range(n_stocks)], index=cols),
    }
    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "_groups": groups,
    }


def test_prescreener_uses_real_groups_blocks_chn_mom_trap_and_flips_strong_negative() -> None:
    panel = _synth_panel(mom_coef=-0.32)
    # group_zscore + group_neutralize work cleanly via unified AST evaluator
    df_eval = evaluate_fastexpr_panel("group_zscore(rank(-returns), industry)", panel)
    assert df_eval.shape == panel["close"].shape
    assert int(df_eval.notna().sum().sum()) > 0

    assert has_unnegated_chn_momentum_trap("ts_sum(returns, 21)") is True
    assert has_unnegated_chn_momentum_trap("-ts_sum(returns, 21)") is False

    # Strong negative PV edge (+momentum on mean-reverting series) auto-flips to -(...) instead of emitting negative Sharpe
    res = prescreen_candidates(
        ["ts_decay_linear(group_rank(returns, industry), 4)"],
        panel,
        min_sharpe=0.75,
        min_fitness=0.45,
        min_turnover=0.02,
        max_turnover=0.65,
        cost_bps=0.5,
        region="USA",
        auto_flip_strong_negative=True,
    )
    assert len(res) == 1
    assert res[0].passed is True
    assert res[0].reason == "PASS_AUTO_SIGN_FLIP"
    assert res[0].expression.startswith("-(")
    assert res[0].local_sharpe > 0.75

    # Unified LocalCrossSectionalScreener uses tightened defaults
    scr = LocalCrossSectionalScreener(panel=panel)
    assert scr.min_local_sharpe >= 0.80


def test_pop_prescreened_batch_sanitizes_kor_twn_hkg(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    panel = _synth_panel(mom_coef=-0.30)
    res = prescreen_candidates(
        ["ts_decay_linear(-group_rank(returns, industry), 4)"],
        panel,
        min_sharpe=0.70,
        min_fitness=0.40,
        max_turnover=0.65,
        cost_bps=0.0,
        region="KOR",
    )
    assert enqueue_prescreened_candidates(db_p, res, region="KOR", delay=1) == 1
    popped = pop_prescreened_batch(db_p, batch_size=5)
    assert len(popped) == 1
    assert popped[0]["settings"]["region"] == "KOR"
    assert popped[0]["settings"]["universe"] == "TOP600"
    assert popped[0]["settings"]["maxTrade"] == "ON"


def test_classify_verdict_and_near_miss_rescuer_flip_strong_negatives(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "1")
    v_chn, r_chn = classify_verdict(
        {
            "sharpe": -3.06,
            "fitness": -2.43,
            "turnover": 0.16,
            "margin": -0.0012,
            "checks_passed": False,
            "failed_checks": ["LOW_SHARPE", "LOW_FITNESS", "LOW_RETURNS", "LOW_SUB_UNIVERSE_SHARPE", "LOW_2Y_SHARPE"],
            "settings": {"region": "CHN", "delay": 1},
        }
    )
    assert v_chn == "NEAR_MISS"
    assert "SIGN_FLIP_CANDIDATE" in r_chn

    muts = build_near_miss_rescue_mutations(
        "group_zscore(ts_delta(close, 5)/close, sector)",
        sharpe=-3.98,
        fitness=-4.35,
        turnover=0.40,
        region="CHN",
    )
    strategies = {m["strategy"] for m in muts}
    assert "neg_sign_flip" in strategies
    assert "chn_robust_sign_flip" in strategies

    # Load retroactive strong negatives from funnel_reference_db
    db_p = tmp_path / "vault.db"
    conn = sqlite3.connect(db_p)
    conn.execute(
        "CREATE TABLE funnel_reference_db (sim_hash TEXT PRIMARY KEY, expression TEXT, skeleton TEXT, settings_json TEXT, dataset_id TEXT, probe TEXT, stage TEXT, alpha_id TEXT, outcome TEXT, reason TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, updated_at TEXT)"
    )
    conn.execute(
        "INSERT INTO funnel_reference_db VALUES ('h1', 'rank(close/open)', 'rank(close/open)', ?, 'pv1', 'p1', 'STAGE1', 'A1', 'REJECTED', 'LOW_SHARPE', -3.10, -2.20, 0.25, -0.001, '2026-12-08T00:00:00Z')",
        (json.dumps({"region": "CHN", "universe": "TOP2000U", "delay": 1}),),
    )
    conn.commit()
    conn.close()
    jobs = load_near_miss_rescue_batch(db_p, limit=5)
    assert any(j["expression"].startswith("-(") and j["region"] == "CHN" for j in jobs)


def test_minmax_push_pull_and_regional_contextual_rl(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "1")
    funnel = TwoStageAlphaFunnel(
        db_path=tmp_path / "funnel.db",
        base_settings={"region": "CHN", "universe": "TOP2000U", "delay": 1, "neutralization": "SECTOR"},
    )
    with funnel._connect() as conn:
        # Insert bad anchor and good anchor in CHN
        conn.execute(
            "INSERT INTO funnel_reference_db VALUES ('bad1', 'group_zscore(ts_regression(ts_backfill(mdl37_news, 5), returns, 60), subindustry)', 'skel_bad', ?, 'model37', 'reg_arm', 'STAGE1', 'B1', 'REJECTED', 'LOW_SHARPE', -2.80, -2.10, 0.15, -0.001, '2026-12-08T00:00:00Z')",
            (json.dumps({"region": "CHN"}),),
        )
        conn.execute(
            "INSERT INTO funnel_reference_db VALUES ('good1', 'if_else(abs(returns) < 0.095, ts_decay_linear(group_rank(ts_rank(fnd_roe, 126), sector), 8), nan)', 'skel_good', ?, 'fundamental6', 'good_arm', 'STAGE1', 'G1', 'PASSED', 'QUALIFIED', 2.40, 1.80, 0.12, 0.002, '2026-12-08T00:00:00Z')",
            (json.dumps({"region": "CHN"}),),
        )
        skels, ftoks = funnel._load_reference_guards(conn)
        assert funnel._is_repelled_by_reference(
            "group_zscore(ts_regression(ts_backfill(mdl37_legal, 5), returns, 60), subindustry)",
            skels,
            ftoks,
            region="CHN",
        ) is True

    bad_score, _ = funnel.compute_minmax_push_pull_score(
        "group_zscore(ts_regression(ts_backfill(mdl37_legal, 5), returns, 60), subindustry)",
        region="CHN",
    )
    good_score, _ = funnel.compute_minmax_push_pull_score(
        "if_else(abs(returns) < 0.095, ts_decay_linear(group_rank(ts_rank(fnd_roa, 126), sector), 8), nan)",
        region="CHN",
    )
    assert good_score > bad_score

    # Verify contextual region RL + inverse polarity hint learning
    funnel.ingest_results([
        {
            "success": True,
            "expression": "rank(mdl37_x)",
            "dataset_id": "model37",
            "probe": "rank_raw",
            "stage": "STAGE1",
            "settings": {"region": "CHN", "universe": "TOP2000U", "delay": 1, "neutralization": "SECTOR"},
            "sharpe": -1.30,
            "fitness": -0.60,
            "turnover": 0.15,
            "checks_passed": False,
            "failed_checks": ["LOW_SHARPE"],
        },
        {
            "success": True,
            "expression": "rank(mdl37_y)",
            "dataset_id": "model37",
            "probe": "rank_raw",
            "stage": "STAGE1",
            "settings": {"region": "CHN", "universe": "TOP2000U", "delay": 1, "neutralization": "SECTOR"},
            "sharpe": -1.32,
            "fitness": -0.62,
            "turnover": 0.15,
            "checks_passed": False,
            "failed_checks": ["LOW_SHARPE"],
        },
    ])
    assert funnel._inverse_polarity_hints.get(("CHN", "model37", "rank_raw"), 0) >= 2


def test_surveyed_v229_v241_region_specialization_and_linter_lookback() -> None:
    assert get_region_profile("CHN").preferred_neutralizations[0] in {"SECTOR", "MARKET"}
    assert get_region_profile("HKG").default_universe == "TOP800"
    assert get_region_profile("TWN").max_turnover == 0.20
    assert "CROWDING" in get_region_profile("ASI").preferred_neutralizations
    assert "FAST" in get_region_profile("GLB").preferred_neutralizations
    assert get_region_profile("GBR").preferred_neutralizations[0] == "STATISTICAL"

    for reg in ("CHN", "KOR", "TWN", "HKG", "ASI", "GLB"):
        cands = build_four_track_candidates(["fnd_roe", "anl_rev"], region=reg, dataset_id="fundamental6", limit=18)
        for c in cands:
            assert lint_fastexpr(c["expression"], {"region": reg, "delay": 1}, consultant_mode=True).get("ok") is True

    bad_lb = lint_fastexpr("ts_backfill(close, lookback=0.5)", {"region": "USA", "delay": 1}, consultant_mode=True)
    assert bad_lb["ok"] is False
    assert "FE10" in bad_lb["rules_triggered"]
