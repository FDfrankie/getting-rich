from __future__ import annotations

import inspect
import json
import sqlite3
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    compute_rebalance_order,
)
from crypto_trading.maker_execution_engine import (
    MakerFirstExecutionStateMachine,
    MakerOrderState,
)
from notifications import line_bot_handler
from quant_core import continuous_feedback_engine as cfe
from worldquant_brain.ai_tuned_triage_index import pop_triage_turbo_candidates
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
from worldquant_brain.local_alpha_prescreener import extract_alpha_surrogate_features
from worldquant_brain.post_mortem_repair import run_post_mortem_auto_repair


def test_continuous_rebalance_soft_unwind_requires_same_side_position() -> None:
    cfg = ContinuousRebalanceConfig(
        emergency_atr_mult=4.0,
        soft_unwind_atr_mult=2.0,
        soft_unwind_cut_fraction=0.5,
        min_rebalance_notional_usdt=10.0,
    )
    dec_flat_tgt = compute_rebalance_order(
        current_weight=0.30,
        target_weight=0.0,
        equity_usdt=10000.0,
        mark_price=2925.0,
        atr_pct=0.01,
        unrealized_loss_pct=0.025,
        soft_unwind_latched=False,
        config=cfg,
    )
    assert dec_flat_tgt["action"] != "SOFT_UNWIND"

    dec_opp_tgt = compute_rebalance_order(
        current_weight=0.30,
        target_weight=-0.25,
        equity_usdt=10000.0,
        mark_price=2925.0,
        atr_pct=0.01,
        unrealized_loss_pct=0.025,
        soft_unwind_latched=False,
        config=cfg,
    )
    assert dec_opp_tgt["action"] != "SOFT_UNWIND"

    dec_same_side = compute_rebalance_order(
        current_weight=0.30,
        target_weight=0.30,
        equity_usdt=10000.0,
        mark_price=2925.0,
        atr_pct=0.01,
        unrealized_loss_pct=0.025,
        soft_unwind_latched=False,
        config=cfg,
    )
    assert dec_same_side["action"] == "SOFT_UNWIND"


def test_maker_order_state_preserves_zero_remaining_and_bounded_deque() -> None:
    st = MakerOrderState.from_dict(
        {
            "symbol": "ETH/USDT",
            "side": "BUY",
            "target_qty": 1.0,
            "filled_qty": 1.0,
            "remaining_qty": 0.0,
            "amount": 1.0,
            "limit_price": 3000.0,
        }
    )
    assert st.remaining_qty == 0.0

    sm = MakerFirstExecutionStateMachine()
    assert isinstance(sm.is_bps_samples, deque)
    assert sm.is_bps_samples.maxlen == 1000
    for i in range(1200):
        sm.is_bps_samples.append(float(i))
    assert len(sm.is_bps_samples) == 1000


def test_crowded_factor_bank_avoids_duplicate_nested_wrapping() -> None:
    bank = CrowdedFactorBank(crowding_threshold=0.5)
    e1 = "winsorize(zscore(vector_neut(ts_rank(close, 10), ts_zscore(returns, 20))), std=3.0)"
    r1 = bank.auto_orthogonalize(e1)
    assert "winsorize(zscore(winsorize(zscore(" not in r1.lower()
    assert r1.lower().startswith("group_neutralize(")

    e2 = "group_neutralize(winsorize(zscore(vector_neut(ts_rank(close, 10), ts_zscore(returns, 20))), std=3.0), subindustry)"
    r2 = bank.auto_orthogonalize(e2)
    assert r2.lower().startswith("quantile(")
    assert "winsorize(zscore(winsorize" not in r2.lower()

    e3 = "quantile(vector_neut(ts_rank(close, 10), ts_zscore(returns, 20)), driver=gaussian, sigma=1.0)"
    r3 = bank.auto_orthogonalize(e3)
    assert "winsorize(zscore(quantile(" not in r3.lower()
    assert r3.lower().startswith("group_neutralize(")

    e4 = "winsorize(zscore(fnd28_pe), std=3.0)"
    r4 = bank.auto_orthogonalize(e4)
    assert "vector_neut(" in r4.lower()
    assert not r4.lower().startswith("winsorize(zscore(")


def test_surrogate_exact_op_count_no_substring_double_count() -> None:
    feats = extract_alpha_surrogate_features(
        "ts_rank(close, 10) + group_rank(volume, industry) + group_zscore(returns, subindustry)",
        region="USA",
        dataset_id="pv1",
        delay=1,
    )
    assert feats["op_rank"] == 0.0
    assert feats["op_ts_rank"] == 1.0
    assert feats["op_group_rank"] == 1.0
    assert feats["op_group_zscore"] == 1.0


def test_triage_turbo_paginates_past_limit_800(tmp_path: Path) -> None:
    idx_db = tmp_path / "triage.sqlite"
    conn = sqlite3.connect(str(idx_db))
    conn.execute(
        """
        CREATE TABLE ai_tuned_triage (
            candidate_hash TEXT,
            tier TEXT,
            region TEXT,
            delay INTEGER,
            dataset_id TEXT,
            ev_score REAL,
            corr_risk REAL,
            pass_prob REAL,
            batch_file TEXT,
            expression TEXT,
            decay INTEGER,
            neutralization TEXT,
            truncation REAL
        )
        """
    )
    seen: set[str] = set()
    rows: list[tuple[Any, ...]] = []
    for i in range(820):
        ch = f"h_{i:04d}"
        expr = f"rank(ts_delta(fnd28_val_{i}, 5))"
        rows.append((ch, "A", "EUR", 1, "fundamental28", 1.0 - i * 0.0001, 0.2, 0.5, "b.json", expr, 4, "SUBINDUSTRY", 0.05))
        if i < 805:
            seen.add(ch)
    conn.executemany(
        "INSERT INTO ai_tuned_triage VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()

    picked = pop_triage_turbo_candidates(
        idx_db,
        seen,
        limit=5,
        exclude_regions=("USA", "ASI", "GLB", "JPN", "IND", "GBR", "CHN", "DEU", "AMR"),
    )
    assert len(picked) >= 4
    assert all(p["ai_tuned_hash"] not in seen for p in picked)
    assert any(p["ai_tuned_hash"] == "h_0805" for p in picked)


def test_post_mortem_hard_corr_80_subtracts_base_pv_fields_and_preserves_ds(tmp_path: Path) -> None:
    vdb = tmp_path / "alpha_vault.db"
    qdb = tmp_path / "evq.db"
    rep_p = tmp_path / "pm_report.json"
    vault_p = tmp_path / "vault.json"
    vault_p.write_text("{}", encoding="utf-8")

    conn = sqlite3.connect(str(vdb))
    conn.execute(
        """
        CREATE TABLE brain_candidate_pool (
            alpha_id TEXT,
            expression TEXT,
            settings_json TEXT,
            status TEXT,
            sharpe REAL,
            turnover REAL,
            dataset_id TEXT,
            region TEXT,
            delay INTEGER,
            prod_corr REAL,
            self_corr REAL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE brain_rejected_alphas (
            alpha_id TEXT,
            reason TEXT,
            prod_corr REAL,
            self_corr REAL
        )
        """
    )
    sett = json.dumps({"region": "EUR", "delay": 1, "universe": "TOP2500", "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.05})
    conn.execute(
        "INSERT INTO brain_candidate_pool VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("A_PV80", "rank(fnd28_pe / close)", sett, "NEEDS_REPAIR", 1.8, 0.25, "fundamental28", "EUR", 1, 0.85, 0.20),
    )
    conn.execute(
        "INSERT INTO brain_rejected_alphas VALUES (?,?,?,?)",
        ("A_PV80", "PROD_CORRELATION=0.85", 0.85, 0.20),
    )
    conn.commit()
    conn.close()

    fake_muts = [
        ("SWAP_PV_ONLY", "rank(fnd28_pe / vwap)", json.loads(sett)),
        ("SWAP_NON_PV", "rank(anl4_eps / close)", json.loads(sett)),
    ]
    with patch("worldquant_brain.post_mortem_repair.build_failure_repair_mutations", return_value=fake_muts), \
         patch("worldquant_brain.post_mortem_repair.lint_fastexpr", return_value={"ok": True}), \
         patch("worldquant_brain.post_mortem_repair.score_alpha_with_surrogate", return_value={"pass_prob": 0.4, "corr_risk_prob": 0.2}), \
         patch("worldquant_brain.post_mortem_repair.PreSimSevenGateGuard") as mock_guard, \
         patch("worldquant_brain.post_mortem_repair.CrowdedFactorBank") as mock_bank:
        mock_bank.return_value.factor_count = 0
        mock_guard.return_value.evaluate.return_value = {"passed": True}
        res = run_post_mortem_auto_repair(
            db_path=vdb,
            feedback_path=tmp_path / "missing_fb.json",
            queue_db_path=qdb,
            vault_path=vault_p,
            out_report_path=rep_p,
            max_repairs=10,
        )
    assert res["reject_counts"].get("HARD_CORR_80_NO_DS_SWAP", 0) >= 1
    qconn = sqlite3.connect(str(qdb))
    qrows = qconn.execute("SELECT expression, dataset_id FROM ev_priority_queue").fetchall()
    qconn.close()
    assert len(qrows) == 1
    assert "anl4_eps" in qrows[0][0]
    assert qrows[0][1] == "fundamental28"


def test_feedback_engine_corr_degraded_cooldown_and_updated_at(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st_dir = tmp_path / "state"
    root = tmp_path / "repo"
    (root / "data_persistence").mkdir(parents=True)
    models_dir = st_dir / "models"
    models_dir.mkdir(parents=True)
    db_p = st_dir / "alpha_vault.db"
    db_p.write_bytes(b"")
    (models_dir / "brain_surrogate_prescreener.pkl").write_bytes(b"x")
    recent_iso = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
    meta = {
        "train_rows": 100,
        "val_rows": 20,
        "corr_auc": 0.60,
        "corr_ece": 0.20,
        "last_retrain_attempt_total_rows": 120,
        "last_retrain_attempt_utc": recent_iso,
    }
    (models_dir / "brain_surrogate_prescreener.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setenv("BRAIN_CORR_DEGRADED_RETRAIN_COOLDOWN_SEC", "1800")

    with patch.object(cfe, "_count_funnel_rows", return_value=125), \
         patch("worldquant_brain.local_alpha_prescreener.train_brain_surrogate_models") as mock_train, \
         patch("worldquant_brain.local_alpha_prescreener.refresh_corr_prior_shift_buffer", return_value={"refreshed": False}), \
         patch("worldquant_brain.alpha_factory_v2.compute_adaptive_region_dataset_weights", return_value={"ranked_regions": [], "cooled_regions": [], "deficit_by_region": {}}):
        out = cfe.run_brain_feedback_cycle(root, st_dir, force_retrain=False, min_new_rows=50)
    assert out["should_retrain"] is False
    assert "updated_at_utc" in out and out["updated_at_utc"]
    mock_train.assert_not_called()


def test_bot_runner_and_remote_ops_and_line_handler_hardening() -> None:
    import crypto_trading.bot_runner as br
    import crypto_trading.multi_symbol_runner as msr
    import notifications.line_remote_ops as lro

    br_src = inspect.getsource(br)
    assert 'getattr(_spec_obj, "min_quantity", None)' in br_src
    assert '_c_res = adapter.cancel_order(ex_oid or cid, self.symbol)' in br_src
    assert 'getattr(self, "exec_timeframe", None) or getattr(self, "timeframe", "4h")' in br_src

    msr_src = inspect.getsource(msr)
    assert "_bt_fut.result(timeout=10.0)" in msr_src
    assert "_bt_fut.cancel()" in msr_src

    lro_src = inspect.getsource(lro)
    assert 'test_summary = f"pytest_err:{texc}"' in lro_src
    assert 'ok = False' in lro_src.split('test_summary = f"pytest_err:{texc}"', 1)[1][:80]

    lbh_src = inspect.getsource(line_bot_handler)
    assert "from typing import Any, Mapping" in lbh_src
    assert "_eq_hb: dict[str, Any] = {}" in lbh_src
    assert lbh_src.count("_lv2_resolve_regular_count(") >= 3


def test_p607_p608_worldquant_brain_pre_edits_wiring() -> None:
    import worldquant_brain.ai_tuned_pool_loader as apl
    import worldquant_brain.multi_sim_client as msc
    import worldquant_brain.submit_api as sa
    import worldquant_brain.whitespace_discovery as wd

    apl_src = inspect.getsource(apl)
    assert "len(_ed_item) >= 3" in apl_src

    msc_src = inspect.getsource(msc)
    assert "POLL_HTTP_{p_code}" in msc_src
    assert "_LAST_AUTH_FAIL_WALL_TS = 0.0" in msc_src

    sa_src = inspect.getsource(sa)
    assert '"order": "-dateSubmitted"' in sa_src
    assert "_record_daily_submission(" in sa_src
    assert "if is_corr and (not _quota_or_bio) and skel:" in sa_src

    wd_src = inspect.getsource(wd)
    assert "osmosis_allocation_plan.json" in wd_src
    assert '"maxTrade": sett.get("maxTrade", "OFF")' in wd_src
