from __future__ import annotations

import json
import sqlite3
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.multi_symbol_runner import TREND_SLEEVE_SYMBOLS
from crypto_trading.order_execution_service import OrderExecutionService, OrderIntent, build_binance_futures_order_params
from scripts import labs_ocr_bridge as ocr_mod
from worldquant_brain import ai_tuned_triage_index as triage_mod
from worldquant_brain import multi_sim_client as msc_mod
from worldquant_brain.consultant_rules import compute_dynamic_slot_allocation
from worldquant_brain.d0_and_ast_engine import SQLiteEVPriorityQueue
from worldquant_brain.post_mortem_repair import build_failure_repair_mutations
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard
from worldquant_brain.submit_api import BrainSubmitAPIMixin
from worldquant_brain.two_stage_funnel import classify_verdict


def test_p603_pp_quota_exhausted_migration_and_independence(tmp_path: Path) -> None:
    db_file = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        "CREATE TABLE brain_daily_quota_state ("
        "quota_day TEXT PRIMARY KEY, "
        "exhausted_regular INTEGER NOT NULL DEFAULT 0, "
        "updated_at TEXT NOT NULL)"
    )
    conn.commit()
    conn.close()

    client = BrainSubmitAPIMixin()
    client._quota_db = lambda: str(db_file)
    client._today_taipei = lambda: "2026-12-30"

    assert client._is_server_pp_quota_exhausted("2026-12-30") is False
    client._record_server_pp_quota_exhausted("2026-12-30")
    assert client._is_server_pp_quota_exhausted("2026-12-30") is True
    assert client._is_server_quota_exhausted("2026-12-30") is False

    client._record_server_quota_exhausted("2026-12-30")
    assert client._is_server_quota_exhausted("2026-12-30") is True
    assert client._is_server_pp_quota_exhausted("2026-12-30") is True


def test_p603_submit_api_needs_repair_preserves_archive_and_invalidates_lsc(tmp_path: Path) -> None:
    db_file = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, score REAL, candidate_date TEXT, status TEXT, created_at TEXT)")
    conn.execute("INSERT INTO brain_candidate_pool VALUES ('A1','rank(close)',1.8,1.1,0.1,0.001,1.0,'2026-12-30','PENDING','2026-12-30T00:00:00Z')")
    conn.execute("CREATE TABLE alphas (id INTEGER PRIMARY KEY, brain_alpha_id TEXT, name TEXT)")
    conn.execute("INSERT INTO alphas (brain_alpha_id, name) VALUES ('A1','BRAIN_A1')")
    conn.execute("CREATE TABLE brain_alpha_corr_cache (alpha_id TEXT PRIMARY KEY, region TEXT, delay INTEGER, local_self_corr REAL)")
    conn.execute("INSERT INTO brain_alpha_corr_cache VALUES ('X1','EUR',1,0.0)")
    conn.execute("INSERT INTO brain_alpha_corr_cache VALUES ('X2','USA',1,0.22)")
    conn.commit()
    conn.close()

    client = BrainSubmitAPIMixin()
    client._quota_db = lambda: str(db_file)
    client._today_taipei = lambda: "2026-12-30"
    client._record_submit_rejection_and_prune("A1", "FAILED_CHECKS", "LOW_SUB_UNIVERSE_SHARPE=FAIL")

    conn = sqlite3.connect(str(db_file))
    pool_st = conn.execute("SELECT status FROM brain_candidate_pool WHERE alpha_id='A1'").fetchone()[0]
    q_st = conn.execute("SELECT submit_status FROM qualified_alpha_archive WHERE alpha_id='A1'").fetchone()
    alpha_row = conn.execute("SELECT brain_alpha_id FROM alphas WHERE brain_alpha_id='A1'").fetchone()
    conn.close()
    assert pool_st == "NEEDS_REPAIR"
    assert alpha_row is not None
    assert q_st is None or q_st[0] == "NEEDS_REPAIR"

    client._record_daily_submission("S1", "2026-12-30", submission_type="REGULAR", region="EUR", delay=1, pyramid_category="analyst")
    conn = sqlite3.connect(str(db_file))
    x1 = conn.execute("SELECT local_self_corr FROM brain_alpha_corr_cache WHERE alpha_id='X1'").fetchone()[0]
    x2 = conn.execute("SELECT local_self_corr FROM brain_alpha_corr_cache WHERE alpha_id='X2'").fetchone()[0]
    conn.close()
    assert x1 is None
    assert x2 == pytest.approx(0.22)


def test_p603_submit_api_slot2_after_track_and_pp_wires() -> None:
    src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "_server_pp_exhausted = self._is_server_pp_quota_exhausted(day)" in src
    assert "self._record_server_pp_quota_exhausted(day)" in src
    assert src.index("classify_alpha_submission_track(") < src.index('SLOT2_QUALITY_GATE')
    assert "_p210_pp_slot2_ok" not in src
    assert "is_power_pool: bool | None = None" in src


def test_p603_request_with_retry_refreshes_401_when_max_retries_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    def fake_req(method, url, json=None, params=None, timeout=None):
        calls["n"] += 1
        code = 401 if calls["n"] == 1 else 200
        return SimpleNamespace(status_code=code, text="ok", headers={})

    fake_client = SimpleNamespace(
        session=SimpleNamespace(request=fake_req),
        is_authenticated=True,
        _multi_sim_last_auth_fail_ts=0.0,
    )
    monkeypatch.setattr(msc_mod, "_ensure_authenticated", lambda c, force_refresh=False: True)
    resp = msc_mod._request_with_retry(fake_client, "POST", "https://api.example/simulations", max_retries=0, retry_on_429=False)
    assert resp.status_code == 200
    assert calls["n"] == 2


def test_p603_triage_classify_dead_usa_d0_and_schema_columns(tmp_path: Path) -> None:
    dead_ds = next(iter(triage_mod._USA_D0_DEAD_DATASETS))
    tier, reason = triage_mod._classify_triage_tier(
        reg_u="USA",
        dly=0,
        ds_id=dead_ds,
        expr="rank(close)",
        p_corr=0.05,
        p_pass=0.90,
        ev_score=0.90,
        thr=0.70,
        fc_jacc=0.0,
        has_surrogate=True,
    )
    assert tier == "C"
    assert reason == "C:USA_D0_DEAD_DATASET"

    q_tier, q_reason = triage_mod._classify_triage_tier(
        reg_u="EUR",
        dly=1,
        ds_id="bad_ds",
        expr="rank(close)",
        p_corr=0.10,
        p_pass=0.50,
        ev_score=0.50,
        thr=0.70,
        fc_jacc=0.0,
        quarantined_datasets={("EUR", "bad_ds")},
    )
    assert q_tier == "C"
    assert q_reason == "C:QUARANTINED_DATASET"

    db_file = tmp_path / "triage.sqlite"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        "CREATE TABLE ai_tuned_triage ("
        "candidate_hash TEXT PRIMARY KEY, tier TEXT, reason TEXT, region TEXT, delay INTEGER, "
        "dataset_id TEXT, ev_score REAL, corr_risk REAL, pass_prob REAL, batch_file TEXT, "
        "indexed_at_utc TEXT, canon_norm TEXT, expression TEXT, decay INTEGER, neutralization TEXT, truncation REAL)"
    )
    conn.execute(
        "INSERT INTO ai_tuned_triage VALUES ('h1','A','A:TEST','EUR',1,'analyst4',0.5,0.2,0.4,'b.json','2026-12-30T00:00:00Z','rank(anl4_eps)','rank(anl4_eps)',8,'SECTOR',0.02)"
    )
    conn.commit()
    conn.close()

    items = triage_mod.pop_triage_turbo_candidates(db_file, set(), limit=1, exclude_regions=("USA", "CHN", "ASI", "JPN", "GLB", "IND", "GBR", "DEU", "AMR"))
    assert len(items) == 1
    assert items[0]["settings"]["decay"] == 8
    assert items[0]["settings"]["neutralization"] == "SECTOR"
    assert items[0]["settings"]["truncation"] == pytest.approx(0.02)


def test_p603_evq_respects_exclude_regions_and_mean_ev(tmp_path: Path) -> None:
    db_file = tmp_path / "evq.db"
    evq = SQLiteEVPriorityQueue(db_file)
    try:
        evq.enqueue_batch([
            {
                "queue_id": "usa_d0_1",
                "expression": "rank(close)",
                "region": "USA",
                "delay": 0,
                "universe": "TOP3000",
                "dataset_id": "pv1",
                "neutralization": "FAST",
                "decay": 2,
                "truncation": 0.03,
                "ev_per_sec": 0.9,
                "pass_prob": 0.5,
                "corr_risk_prob": 0.1,
                "estimated_sec": 10.0,
                "source": "TEST",
                "skeleton_hash": "sk1",
                "payload_json": "{}",
            },
            {
                "queue_id": "eur_d1_1",
                "expression": "rank(vwap)",
                "region": "EUR",
                "delay": 1,
                "universe": "TOP2500",
                "dataset_id": "analyst4",
                "neutralization": "SECTOR",
                "decay": 4,
                "truncation": 0.05,
                "ev_per_sec": 0.4,
                "pass_prob": 0.3,
                "corr_risk_prob": 0.1,
                "estimated_sec": 12.0,
                "source": "TEST",
                "skeleton_hash": "sk2",
                "payload_json": "{}",
            },
        ])
        popped = evq.pop_top_slots(5, homogeneous_region=True, exclude_regions=["USA"])
        assert len(popped) == 1
        assert popped[0]["region"] == "EUR"
    finally:
        evq.close()


def test_p603_pre_sim_guard_ignores_pure_base_pv_blacklist(tmp_path: Path) -> None:
    fb_file = tmp_path / "fb.json"
    fb_file.write_text(json.dumps({
        "recent_failures": [
            {"expression": "rank(close / returns)", "region": "USA", "settings": {"region": "USA", "delay": 1}, "failed_codes": ["SELF_CORRELATION"]},
        ]
    }), encoding="utf-8")
    guard = PreSimSevenGateGuard(vault_path=None, feedback_path=fb_file)
    assert ("USA", 1) not in guard.self_corr_fields or "close" not in guard.self_corr_fields[("USA", 1)]


def test_p603_consultant_rules_chn_respects_explore_cnt() -> None:
    dsa = compute_dynamic_slot_allocation(
        submitted_records=[{"region": "EUR", "delay": 1, "category": "pv"}] * 10,
        unlocked_regions=["USA", "EUR", "CHN", "IND", "ASI", "GLB"],
        total_slots=8,
    )
    assert len(dsa.get("exploration_slots") or []) <= int(dsa.get("exploration_count") or 5)


def test_p603_post_mortem_skips_noop_fix_corr() -> None:
    class FakeBank:
        def evaluate_crowding(self, expr: str, region: str = "USA") -> dict:
            return {"is_crowded": False, "matched_expression": "returns", "auto_orthogonalized_expr": expr}
        def auto_orthogonalize(self, expr: str, ref: str) -> str:
            return expr

    muts = build_failure_repair_mutations(
        "a=rank(close); b=a",
        {"region": "USA", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "truncation": 0.05},
        ["PROD_CORRELATION"],
        FakeBank(),
    )
    assert all(tag != "FIX_CORR_ORTHO_CROWDING" for tag, _e, _s in muts)


def test_p603_two_stage_funnel_d0_uses_delay_thresholds() -> None:
    status, _reason = classify_verdict(
        {
            "expression": "rank(close)",
            "sharpe": 2.1,
            "fitness": 1.2,
            "turnover": 0.15,
            "margin": 0.001,
            "checks_passed": True,
            "settings": {"region": "USA", "delay": 0},
        },
        min_sharpe=1.58,
        min_fitness=1.0,
    )
    assert status != "PASSED"


def test_p603_crypto_core5_ioc_params_and_stale_override() -> None:
    assert set(TREND_SLEEVE_SYMBOLS) == {"ETH/USDT", "BNB/USDT", "LINK/USDT", "SUI/USDT", "BTC/USDT"}
    _ep, params = build_binance_futures_order_params(
        symbol="BTC/USDT",
        side="BUY",
        order_type="LIMIT",
        quantity=0.01,
        price=90000.0,
        time_in_force="IOC",
    )
    assert params["timeInForce"] == "IOC"

    om = MagicMock()
    om.execute_with_idempotency.side_effect = TypeError("unexpected kwarg time_in_force")
    svc = OrderExecutionService(om)
    intent = OrderIntent(
        symbol="BTC/USDT",
        side="BUY",
        order_type="LIMIT",
        quantity=0.01,
        price=90000.0,
        client_tag="test_ioc",
        time_in_force="IOC",
    )
    with pytest.raises(TypeError):
        svc.submit(MagicMock(), intent)

    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.symbol = "BTC/USDT"
    bot.trading_mode = "BINANCE_TESTNET"
    bot._cycle_ticker_override = {"last": 12345.0, "_ts_mono": time.monotonic() - 30.0}
    bot.exchange_adapter = None
    assert bot._fetch_live_mark_price(90000.0) == pytest.approx(90000.0)

    bot.position_side = "LONG"
    bot.active_stop_loss = 0.0
    sl1 = bot._apply_protected_stop_loss(100.0, 0.08, 110.0, 0.02)
    assert sl1 > 100.0
    sl2 = bot._apply_protected_stop_loss(102.0, 0.08, 105.0, 0.02)
    assert sl2 >= sl1


def test_p603_ocr_bridge_retries_and_spools_http_503(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spool = tmp_path / "spool.jsonl"
    attempts = {"n": 0}

    def fake_post(url, recipes, timeout_sec=10.0):
        attempts["n"] += 1
        raise urllib.error.HTTPError(url, 503, "Service Unavailable", hdrs=None, fp=None)

    monkeypatch.setattr(ocr_mod, "_post_json_once", fake_post)
    res = ocr_mod.post_recipes_to_ingest(
        [{"expression": "rank(close)"}],
        ingest_url="http://127.0.0.1:8788/ingest",
        spool_path=spool,
        retries=2,
        backoff_sec=0.0,
        replay_spool=False,
    )
    assert res["ok"] is False
    assert res["spooled"] is True
    assert attempts["n"] == 3
    assert spool.is_file()


def test_p603_watchdog_ps1_zero_parse_errors() -> None:
    import subprocess
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "$errs=$null; [void][System.Management.Automation.Language.Parser]::ParseFile('C:\\quant\\炒幣\\scripts\\watchdog_check.ps1',[ref]$null,[ref]$errs); Write-Output $errs.Count",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "0"
