from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from crypto_trading.order_execution_service import OrderExecutionService, OrderIntent
from quant_core import continuous_feedback_engine as cfe
from worldquant_brain import ai_tuned_triage_index as ti
from worldquant_brain import consultant_rules as cr
from worldquant_brain import local_alpha_prescreener as lap
from worldquant_brain import multi_sim_client as msc
from worldquant_brain import post_mortem_repair as pmr
from worldquant_brain import pre_sim_guard as psg
from worldquant_brain.account_telemetry import compute_telemetry_submission_bonus
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.submit_api import BrainSubmitAPIMixin


def test_p602_triage_quality_first_and_eur_tilt(tmp_path: Path) -> None:
    assert ti._TURBO_REGION_ROTATION.count(("EUR", 1)) >= 3
    idx_db = tmp_path / "triage.sqlite"
    with closing(sqlite3.connect(str(idx_db))) as conn:
        conn.execute(
            """
            CREATE TABLE ai_tuned_triage (
                candidate_hash TEXT PRIMARY KEY,
                tier TEXT NOT NULL,
                reason TEXT NOT NULL,
                region TEXT NOT NULL,
                delay INTEGER NOT NULL,
                dataset_id TEXT NOT NULL,
                ev_score REAL NOT NULL,
                corr_risk REAL NOT NULL,
                pass_prob REAL NOT NULL,
                batch_file TEXT NOT NULL,
                indexed_at_utc TEXT NOT NULL,
                canon_norm TEXT,
                expression TEXT,
                last_eval_at_utc TEXT
            )
            """
        )
        conn.execute("CREATE TABLE triage_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO triage_meta VALUES ('indexed_at_utc', '2099-01-01T00:00:00+00:00')")
        rows = []
        for i in range(6):
            short_expr = f"rank(close + {i})"
            rows.append((
                f"s_{i}", "A", "A:SHORT", "EUR", 1, "pv1",
                0.20, 0.80, 0.20, "b.json", "2099-01-01T00:00:00+00:00",
                short_expr.replace(" ", ""), short_expr, None,
            ))
        for i in range(10):
            long_expr = f"group_rank(winsorize(zscore(ts_decay_linear(ts_rank(fnd6_ebitda_{i}, {20 + i}), 8)), std=3.0), subindustry)"
            rows.append((
                f"l_{i}", "A", "A:QUAL", "EUR", 1, "fnd6",
                0.85 - i * 0.001, 0.15, 0.60, "b.json", "2099-01-01T00:00:00+00:00",
                long_expr.replace(" ", ""), long_expr, None,
            ))
        conn.executemany("INSERT INTO ai_tuned_triage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    ti._TURBO_RR_STATE["idx"] = 0
    picked = ti.pop_triage_turbo_candidates(idx_db, set(), limit=10)
    assert len(picked) == 10
    assert {p["dataset_id"] for p in picked} == {"fnd6"}
    assert all(p["ev_score"] > 0.80 for p in picked)


def test_p602_multi_sim_client_isolates_get_429_from_token_bucket(monkeypatch) -> None:
    calls = {"r429": 0, "ok": 0}
    monkeypatch.setattr(msc._SIM_TOKEN_BUCKET, "record_429", lambda _ra=None: calls.__setitem__("r429", calls["r429"] + 1))
    monkeypatch.setattr(msc._SIM_TOKEN_BUCKET, "record_success", lambda: calls.__setitem__("ok", calls["ok"] + 1))
    monkeypatch.setattr(msc.time, "sleep", lambda _s: None)

    resp_429 = SimpleNamespace(status_code=429, headers={"Retry-After": "1"}, text="rate limited")
    resp_200 = SimpleNamespace(status_code=200, headers={}, text="{}")
    fake_session = SimpleNamespace(request=MagicMock(side_effect=[resp_429, resp_200]))
    fake_client = SimpleNamespace(session=fake_session, timeout=5.0)

    out = msc._request_with_retry(fake_client, "GET", "https://api.worldquantbrain.com/alphas/abc123", max_retries=1)
    assert out.status_code == 200
    assert calls["r429"] == 0
    assert calls["ok"] == 0

    fake_session_post = SimpleNamespace(request=MagicMock(side_effect=[resp_429, resp_200]))
    fake_client_post = SimpleNamespace(session=fake_session_post, timeout=5.0)
    out2 = msc._request_with_retry(fake_client_post, "POST", "https://api.worldquantbrain.com/simulations", max_retries=1)
    assert out2.status_code == 200
    assert calls["r429"] == 1
    assert calls["ok"] == 1


def test_p602_dsa_reserves_eur_d1_and_usa_d0() -> None:
    alloc = cr.compute_dynamic_slot_allocation(
        submitted_records=[{"region": "CHN", "delay": 1, "category": "pv"}] * 3,
        unlocked_regions=("USA", "CHN", "EUR", "GLB", "IND"),
        total_slots=8,
    )
    slots = alloc.get("exploration_slots") or []
    usa_d0 = [s for s in slots if s.get("region") == "USA" and int(s.get("delay", 1)) == 0]
    eur_d1 = [s for s in slots if s.get("region") == "EUR" and int(s.get("delay", 1)) == 1]
    assert len(usa_d0) >= 2
    assert len(eur_d1) >= 1


def test_p602_account_telemetry_normalizes_parenthetical_theme() -> None:
    res = compute_telemetry_submission_bonus(
        region="USA",
        delay=0,
        category="fundamental",
        telemetry={"pyramid_missing_themes": ["USA D0 pv/USA D0 fundamental(1/3,pp=1)"]},
    )
    assert res["pyramid_gap_hit"] is True
    assert res["shortlist_bonus"] >= 1.20


def test_p602_pre_sim_guard_pure_pv_and_outer_ortho() -> None:
    assert "close" in psg.extract_core_fields("group_rank(ts_rank(close, 20), subindustry)")
    assert "vwap" in psg.extract_core_fields("rank(vwap)")
    g = psg.PreSimSevenGateGuard(vault_path=None, feedback_path=None)
    g.self_corr_fields = {("USA", 1): {"fnd6_ebitda"}}
    buried = g.evaluate("group_rank(vector_neut(fnd6_ebitda, rank(cap)) + fnd6_ebitda, subindustry)", {"region": "USA", "delay": 1, "truncation": 0.05})
    assert buried["passed"] is False
    assert buried["blocked_gate"] == "SELF_CORRELATION"


def test_p602_post_mortem_d0_subuniv_branch_reachable() -> None:
    from worldquant_brain.crowded_factor_bank import CrowdedFactorBank
    muts = pmr.build_failure_repair_mutations(
        "group_rank(fnd6_ebitda, subindustry)",
        {"region": "USA", "delay": 0, "neutralization": "CROWDING", "truncation": 0.05, "decay": 2},
        ["LOW_SUB_UNIVERSE_SHARPE"],
        CrowdedFactorBank(),
    )
    tags = [m[0] for m in muts]
    assert "FIX_D0_SUBUNIV_ROBUST" in tags
    assert any(m[2].get("neutralization") != "CROWDING" for m in muts if m[0] == "FIX_ROBUST_UNIV_GROUP_NEUT")


def test_p602_evq_recompute_pending_ev_scores(tmp_path: Path) -> None:
    evq = SQLiteEVPriorityQueue(tmp_path / "evq.db")
    try:
        evq.enqueue_batch([
            {"expression": "rank(close)", "region": "EUR", "delay": 1, "pass_prob": 0.4, "corr_risk_prob": 0.2, "estimated_sec": 10.0},
            {"expression": "rank(vwap)", "region": "IND", "delay": 1, "pass_prob": 0.4, "corr_risk_prob": 0.2, "estimated_sec": 10.0},
        ])
        updated = evq.recompute_pending_ev_scores()
        assert updated == 2
        rows = {r["region"]: float(r["ev_per_sec"]) for r in evq._conn.execute("SELECT region, ev_per_sec FROM ev_priority_queue").fetchall()}
        assert rows["EUR"] > rows["IND"]
    finally:
        evq.close()


def test_p602_submit_api_preserves_sub_universe_sharpe(tmp_path: Path) -> None:
    db_p = tmp_path / "vault.db"
    dummy = BrainSubmitAPIMixin()
    dummy._quota_db = lambda: str(db_p)
    dummy._is_consultant_reserve = lambda _s, _f: False
    dummy.archive_qualified_alpha("a1", "rank(close)", 2.1, 1.3, 0.2, sub_universe_sharpe=0.88, submit_status="ARCHIVED")
    dummy.archive_qualified_alpha("a1", "rank(close)", 2.1, 1.3, 0.2, sub_universe_sharpe=None, submit_status="PRE_SUBMIT")
    with closing(sqlite3.connect(str(db_p))) as conn:
        val = conn.execute("SELECT sub_universe_sharpe FROM qualified_alpha_archive WHERE alpha_id='a1'").fetchone()[0]
    assert val == 0.88


def test_p602_smooth_eb_low_sample_shrinkage() -> None:
    p_hi = lap.apply_causal_prior_shift(0.20, 0.25, [1, 0, 1, 0], region_labels=[1, 1, 1], smooth_eb=True)
    p_lo = lap.apply_causal_prior_shift(0.20, 0.25, [1, 0, 1, 0], region_labels=[0, 0, 0], smooth_eb=True)
    assert abs(p_hi - p_lo) < 0.10


def test_p602_order_execution_service_passes_ioc() -> None:
    om = MagicMock()
    om.execute_with_idempotency.return_value = {"success": True}
    rm = MagicMock()
    rm.evaluate_order.return_value = SimpleNamespace(allowed=True, action=SimpleNamespace(value="ALLOW"), reasons=[])
    svc = OrderExecutionService(risk_manager=rm, order_manager=om)
    intent = OrderIntent(
        symbol="BTC/USDT",
        side="BUY",
        order_type="LIMIT",
        quantity=0.01,
        price=50000.0,
        reduce_only=False,
        is_ioc=True,
    )
    res = svc.submit(intent, client=object(), mark_price=50000.0)
    assert res["success"] is True
    kw = om.execute_with_idempotency.call_args.kwargs
    assert kw["time_in_force"] == "IOC"
    assert kw["post_only"] is False


def test_p602_corrupt_close_filtered_before_dedup(tmp_path: Path) -> None:
    db_p = tmp_path / "system_state.db"
    with closing(sqlite3.connect(str(db_p))) as conn:
        conn.execute(
            "CREATE TABLE trade_logs (symbol TEXT, pnl REAL, action TEXT, exchange_order_id TEXT, price REAL, amount REAL, reason TEXT)"
        )
        conn.executemany(
            "INSERT INTO trade_logs VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("ETHUSDT", -992.34, "CLOSE", "ord1", 3000.0, 0.33, "REAL"),
                ("ETHUSDT", 12.50, "CLOSE", "ord1", 3000.0, 0.33, "REAL"),
            ],
        )
        conn.commit()
    _db, stats, filtered, deduped = cfe._read_crypto_live_stats_with_hygiene(tmp_path)
    assert filtered == 1
    assert deduped == 0
    assert stats["ETH/USDT"]["net_pnl_usdt"] == 12.5


def test_p602_miner_service_and_ops_static_contracts() -> None:
    root = Path(__file__).resolve().parents[1]
    ms = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_ai_cooled_regs: set[str] = set()" in ms
    assert "_ai_cooled_rd: set[tuple[str, int]] = set()" in ms
    assert "_msc_hw._LAST_AUTH_FAIL_TS = 0.0" in ms
    assert "if _af_p392_b:" in ms and "batch = _af_p392_b" not in ms

    lro = (root / "notifications" / "line_remote_ops.py").read_text(encoding="utf-8")
    assert 'return {"ok": False, "action": "PYTEST_AND_PUSH_FAILED"' in lro

    loc = (root / "scripts" / "line_ops_cli.py").read_text(encoding="utf-8")
    assert "age_s >= 150.0" in loc

    ocr = (root / "scripts" / "labs_ocr_bridge.py").read_text(encoding="utf-8")
    assert "Path(lp_name).unlink" not in ocr

    br = (root / "crypto_trading" / "bot_runner.py").read_text(encoding="utf-8")
    assert "def _apply_protected_stop_loss(" in br
    assert "if _su_ok:" in br
