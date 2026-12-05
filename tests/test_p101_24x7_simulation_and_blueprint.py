"""P101 24/7 Non-Stop Simulation & Master Blueprint Behavioral Verification Suite."""
from __future__ import annotations

from pathlib import Path


def test_p101_vec_prefix_stripped_and_tvr_decay_named_arg():
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.two_stage_funnel import (
        build_four_track_candidates,
        contains_locked_above_gold_operator,
    )

    cands = build_four_track_candidates(
        [{"id": "VEC:nws18_sent", "type": "VECTOR"}, {"id": "fn_roe", "type": "MATRIX"}],
        region="USA",
        dataset_id="news18",
        limit=12,
    )
    for c in cands:
        expr = c["expression"]
        assert "VEC:" not in expr, f"Raw VEC: leaked into {expr}"
        if "ts_target_tvr_decay(" in expr:
            assert "target_tvr=" in expr, f"Positional arg bug in {expr}"

    bad_lint = lint_fastexpr("ts_zscore(VEC:nws18_sent, 60)")
    assert bad_lint["ok"] is False
    assert contains_locked_above_gold_operator("regression_neut(rank(close), rank(volume))") is True
    assert contains_locked_above_gold_operator("vector_neut(rank(close), rank(volume))") is False


def test_p101_local_prescreener_queue_consumer_and_half_turnover(tmp_path: Path):
    import numpy as np
    import pandas as pd
    from worldquant_brain.local_alpha_prescreener import (
        LocalPreScreenResult,
        backtest_local_alpha,
        enqueue_prescreened_candidates,
        pop_prescreened_batch,
    )

    db = tmp_path / "vault.db"
    res = [
        LocalPreScreenResult(
            expression="rank(-returns)", expr_hash="h1", valid=True,
            local_sharpe=2.1, local_fitness=1.6, local_turnover=0.15, local_max_dd=0.05,
            half1_sharpe=1.9, half2_sharpe=2.2, max_vault_corr=0.20, passed=True, reason="PASS",
        )
    ]
    assert enqueue_prescreened_candidates(db, res) == 1
    popped = pop_prescreened_batch(db, batch_size=5)
    assert len(popped) == 1 and popped[0]["expression"] == "rank(-returns)"
    assert pop_prescreened_batch(db, batch_size=5) == []

    # Verify one-way turnover is <= 1.0 even on 100% daily sign flip (0.5 * sum(|dw|))
    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    cols = [f"S{i}" for i in range(20)]
    flip = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(60)])[:, None] * np.array([1.0 if j < 10 else -1.0 for j in range(20)])[None, :]
    alpha = pd.DataFrame(flip, index=dates, columns=cols)
    close = pd.DataFrame(np.full((60, 20), 100.0), index=dates, columns=cols)
    _, stats = backtest_local_alpha(alpha, close, decay=1)
    assert stats["turnover"] <= 1.01


def test_p101_miner_main_at_bottom_and_8x10_defaults():
    root = Path(__file__).resolve().parents[1]
    ms = (root / "worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert ms.rstrip().splitlines()[-2].startswith('if __name__ == "__main__":')
    assert "ReserveRetestEngine(vault.db_path)" in ms
    assert "AUTH_STANDBY_HOT_WAKEUP" in ms
    assert '"8" if is_consultant_mode()' in ms
    assert '"10" if is_consultant_mode()' in ms


def test_p101_auth_hard_daily_signin_cap_and_no_fallthrough():
    root = Path(__file__).resolve().parents[1]
    auth_src = (root / "worldquant_brain/auth_session.py").read_text(encoding="utf-8")
    assert "_consume_local_signin_budget" in auth_src
    assert "BRAIN_MAX_DAILY_SIGNINS" in auth_src
    assert "BRAIN_MIN_SIGNIN_GAP_SEC" in auth_src
    assert "PREFLIGHT_TRANSIENT_" in auth_src
    om_src = (root / "crypto_trading/order_manager.py").read_text(encoding="utf-8")
    assert "def has_unknown_orders(" in om_src
