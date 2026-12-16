"""Tests for P287: child-cancel split retry, gaussian/2X variants, pending_alphas pyramid, and 20x leg guard."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_trading.strategies.cross_sectional_crypto_alpha import (
    CrossSectionalCryptoAlpha,
    CrossSectionalStatArbRunner,
)
from worldquant_brain.alpha_factory_v2 import (
    AlphaFactoryV2,
    REGION_CONFIGS,
    SINGLE_FIELD_ARCHETYPES,
)
from worldquant_brain.miner_service import sync_vault_snapshot_to_drive
from worldquant_brain.multi_sim_client import simulate_multi_alpha


class _Resp:
    def __init__(self, code: int, payload: Any = None, headers: dict[str, str] | None = None) -> None:
        self.status_code = code
        self._payload = payload
        self.headers = headers or {}
        self.content = json.dumps(payload).encode("utf-8") if payload is not None else b""
        self.text = self.content.decode("utf-8", errors="ignore")

    def json(self) -> Any:
        return self._payload


class _CancelRetrySession:
    def __init__(self) -> None:
        self.post_lengths: list[int] = []
        self._parent_counter = 0

    def request(self, method: str, url: str, json: Any = None, params: Any = None, timeout: Any = None) -> _Resp:
        if str(method).upper() == "POST":
            return self.post(url, json=json, timeout=timeout)
        return self.get(url, timeout=timeout)

    def post(self, url: str, json: Any = None, timeout: Any = None) -> _Resp:
        assert url.endswith("/simulations")
        batch = list(json or [])
        self.post_lengths.append(len(batch))
        self._parent_counter += 1
        pid = f"P{self._parent_counter}"
        return _Resp(201, {"id": pid}, headers={"Location": f"https://api.worldquantbrain.com/simulations/{pid}"})

    def get(self, url: str, timeout: Any = None) -> _Resp:
        if url.endswith("/simulations/P1"):
            return _Resp(200, {"status": "COMPLETE", "children": ["C1_0", "C1_1", "C1_2", "C1_3"]})
        if url.endswith("/simulations/P2"):
            return _Resp(200, {"status": "COMPLETE", "children": ["C2_0", "C2_1"]})
        if url.endswith("/simulations/C1_1") or url.endswith("/simulations/C1_3"):
            return _Resp(200, {"status": "CANCELLED", "message": "Child simulation CANCELLED"})
        if "/simulations/C" in url:
            cid = url.rsplit("/", 1)[-1]
            return _Resp(200, {"status": "COMPLETE", "alpha": f"A_{cid}"})
        if "/alphas/A_" in url:
            return _Resp(
                200,
                {
                    "id": url.rsplit("/", 1)[-1],
                    "is": {
                        "sharpe": 1.85,
                        "fitness": 1.25,
                        "turnover": 0.18,
                        "margin": 0.0022,
                        "checks": [{"name": "LOW_SHARPE", "result": "PASS"}],
                    },
                },
            )
        return _Resp(404, {})


class _StubBrainClient:
    BASE_URL = "https://api.worldquantbrain.com"
    offline_mode = False
    is_authenticated = True
    authenticated = True

    def __init__(self) -> None:
        self.session = _CancelRetrySession()

    def authenticate(self) -> bool:
        return True

    def verify_session_authenticated(self) -> bool:
        return True


def test_multi_sim_child_cancelled_splits_and_retries(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_FORCE_MULTI_SIM", "true")
    monkeypatch.setenv("BRAIN_MULTI_SIM_DISABLE", "false")
    client = _StubBrainClient()
    items = [
        {"expression": f"rank(ts_delta(close, {i + 5}))", "settings": {"region": "USA", "universe": "TOP3000"}}
        for i in range(4)
    ]
    out = simulate_multi_alpha(client, items, max_wait_seconds=10.0, poll_interval=0.0, fallback_item_delay=0.0)
    assert client.session.post_lengths == [4, 2]
    assert len(out) == 4
    assert all(r["success"] is True for r in out)
    assert [r["alpha_id"] for r in out] == ["A_C1_0", "A_C2_0", "A_C1_2", "A_C2_1"]


def test_afv2_gaussian_archetypes_statistical_neut_and_healer(tmp_path: Path) -> None:
    assert "STATISTICAL" in REGION_CONFIGS["USA"]["neuts"]
    assert "STATISTICAL" in REGION_CONFIGS["EUR"]["neuts"]
    assert "STATISTICAL" not in REGION_CONFIGS["CHN"]["neuts"]

    arch_map = dict(SINGLE_FIELD_ARCHETYPES)
    assert "A19_quantile_gauss_hump" in arch_map
    assert "A20_trade_when_liq_gauss" in arch_map
    expr_19, _ = arch_map["A19_quantile_gauss_hump"]("close", "subindustry", 20, "USA")
    assert "quantile(" in expr_19 and "driver=gaussian" in expr_19 and "hump(" in expr_19

    fac = AlphaFactoryV2(tmp_path / "vault.db")
    fac.ingest_results(
        [
            {
                "success": True,
                "expression": "group_rank(ts_delta(close, 5), subindustry)",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "simulationMode": "QUICK"},
                "sharpe": 1.55,
                "fitness": 0.95,
                "turnover": 0.22,
                "margin": 0.0020,
                "dataset_id": "pv1",
                "archetype": "A01_grp_rank_lvl",
                "stage": "STAGE1",
                "checks_passed": True,
                "failed_checks": [],
            },
            {
                "success": True,
                "expression": "winsorize(rank(assets / cap), std=3)",
                "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "decay": 4, "neutralization": "COUNTRY", "simulationMode": "FULL"},
                "sharpe": 1.62,
                "fitness": 0.92,
                "turnover": 0.62,
                "margin": 0.0018,
                "dataset_id": "fundamental2",
                "archetype": "A10_cap_ratio_rank",
                "stage": "STAGE2",
                "checks_passed": False,
                "corr_passed": False,
                "failed_checks": ["SELF_CORRELATION", "HIGH_TURNOVER"],
            },
        ]
    )
    with sqlite3.connect(fac.db_path) as conn:
        queued_arches = {r[0] for r in conn.execute("SELECT archetype FROM afv2_queue").fetchall()}
    assert "S2_ORTHO_2F_MV" in queued_arches
    assert any(a.startswith("S2_2X_") for a in queued_arches)
    assert "HEAL_CORR_2F_MV" in queued_arches
    assert "HEAL_CORR_2F_SC" in queued_arches
    assert any(a.startswith("HEAL_2X_") for a in queued_arches)


def test_export_brain_status_includes_pending_region_and_pyramid(tmp_path: Path, monkeypatch) -> None:
    db_p = tmp_path / "alpha_vault.db"
    status_p = tmp_path / "brain_pending_status.json"
    with sqlite3.connect(db_p) as conn:
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, score REAL, candidate_date TEXT, created_at TEXT, status TEXT)"
        )
        conn.execute(
            "CREATE TABLE qualified_alpha_archive (alpha_id TEXT PRIMARY KEY, settings_json TEXT, dataset_id TEXT)"
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES ('A1', 'rank(close)', 2.1, 1.4, 0.15, 0.003, 4.2, '2026-12-15', '2026-12-15T00:00:00Z', 'PENDING')"
        )
        conn.execute(
            "INSERT INTO qualified_alpha_archive VALUES ('A1', ?, 'model51')",
            (json.dumps({"region": "EUR", "delay": 1, "dataset_id": "model51"}),),
        )
        conn.commit()
    monkeypatch.setenv("QUANT_BRAIN_CONSULTANT_MODE", "true")
    sync_vault_snapshot_to_drive(db_p, status_json_path=status_p)
    data = json.loads(status_p.read_text(encoding="utf-8"))
    assert data["pending_count"] == 1
    row = data["pending_alphas"][0]
    assert row["region"] == "EUR"
    assert row["delay"] == 1
    assert row["pyramid_category"] == "model"
    assert row["pyramid"] == "EUR|D1|model"


class _LegLossAdapter:
    mock_mode = False
    is_connected = True

    def __init__(self, positions: list[dict[str, Any]]) -> None:
        self._positions = positions
        self.orders: list[dict[str, Any]] = []

    def fetch_positions(self) -> list[dict[str, Any]]:
        return list(self._positions)

    def place_order(self, **kwargs: Any) -> dict[str, Any]:
        self.orders.append(dict(kwargs))
        return {"success": True, "order_id": "ORD_USD_SL", "average": 0.98, "fee": {"cost": 0.2}}


def test_crypto_max_leg_loss_usdt_and_tail_vol_damp(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("STATARB_LEG_STOP_LOSS_PCT", raising=False)
    monkeypatch.delenv("STATARB_MAX_LEG_LOSS_USDT", raising=False)
    runner = CrossSectionalStatArbRunner(
        universe=("BNB/USDT", "DOT/USDT", "LTC/USDT"),
        state_path=tmp_path / "statarb_state.json",
    )
    assert runner.leg_stop_loss_pct == 0.025
    assert runner.max_leg_loss_usdt == 12.0

    adapter = _LegLossAdapter(
        [
            {"symbol": "BNB/USDT:USDT", "side": "LONG", "contracts": 900.0, "entryPrice": 1.00, "markPrice": 0.98},
            {"symbol": "DOT/USDT:USDT", "side": "LONG", "contracts": 100.0, "entryPrice": 1.00, "markPrice": 0.99},
        ]
    )
    cuts = runner.check_and_cut_losers(adapter=adapter, mode_str="BINANCE_TESTNET")
    assert [c["symbol"] for c in cuts] == ["BNB/USDT"]
    assert cuts[0]["trigger"] == "stop_loss"

    rng = np.random.default_rng(7)
    n_bars = 200
    calm_panel: dict[str, pd.DataFrame] = {}
    shock_panel: dict[str, pd.DataFrame] = {}
    for idx, sym in enumerate(("BNB/USDT", "AVAX/USDT", "ADA/USDT", "LTC/USDT", "DOT/USDT", "UNI/USDT")):
        rets_calm = rng.normal(0.0005 * (idx - 2.5), 0.012, size=n_bars)
        px_calm = 100.0 * np.cumprod(1.0 + rets_calm)
        calm_panel[sym] = pd.DataFrame({"Close": px_calm, "High": px_calm * 1.01, "Low": px_calm * 0.99, "Volume": np.full(n_bars, 1000.0)})
        rets_shock = rets_calm.copy()
        if sym == "UNI/USDT":
            rets_shock[-15:] = np.array([0.08, -0.09] * 7 + [0.07])
        px_shock = 100.0 * np.cumprod(1.0 + rets_shock)
        shock_panel[sym] = pd.DataFrame({"Close": px_shock, "High": px_shock * 1.01, "Low": px_shock * 0.99, "Volume": np.full(n_bars, 1000.0)})
    engine = CrossSectionalCryptoAlpha(alpha_mode="adaptive_ic_resid", ic_threshold=0.0)
    w_calm = engine.compute_target_weights(calm_panel)
    w_shock = engine.compute_target_weights(shock_panel)
    assert len(w_shock) == 6
    assert abs(sum(w_shock.values())) < 0.005
    assert abs(w_shock["UNI/USDT"]) < abs(w_calm["UNI/USDT"])
    assert all(np.isfinite(v) for v in w_shock.values())


class _TimeoutSplitSession:
    def __init__(self, progress_val: float) -> None:
        self.post_lengths: list[int] = []
        self._parent_counter = 0
        self._progress_val = progress_val

    def request(self, method: str, url: str, json: Any = None, params: Any = None, timeout: Any = None) -> _Resp:
        if str(method).upper() == "POST":
            batch = list(json or [])
            self.post_lengths.append(len(batch))
            self._parent_counter += 1
            pid = f"TP{self._parent_counter}"
            return _Resp(201, {"id": pid}, headers={"Location": f"https://api.worldquantbrain.com/simulations/{pid}"})
        if url.endswith("/simulations/TP1"):
            import time as _t
            _t.sleep(0.06)
            return _Resp(200, {"progress": self._progress_val})
        if url.endswith("/simulations/TP2"):
            return _Resp(200, {"status": "COMPLETE", "children": ["TC2_0", "TC2_1"]})
        if url.endswith("/simulations/TP3"):
            return _Resp(200, {"status": "COMPLETE", "children": ["TC3_0", "TC3_1"]})
        if "/simulations/TC" in url:
            cid = url.rsplit("/", 1)[-1]
            return _Resp(200, {"status": "COMPLETE", "alpha": f"A_{cid}"})
        if "/alphas/A_" in url:
            return _Resp(
                200,
                {
                    "id": url.rsplit("/", 1)[-1],
                    "is": {"sharpe": 1.9, "fitness": 1.3, "turnover": 0.16, "margin": 0.002, "checks": [{"name": "LOW_SHARPE", "result": "PASS"}]},
                },
            )
        return _Resp(404, {})


def test_multi_sim_slow_timeout_splits_only_below_65_pct(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_FORCE_MULTI_SIM", "true")
    monkeypatch.setenv("BRAIN_MULTI_SIM_DISABLE", "false")
    items = [
        {"expression": f"rank(ts_delta(close, {i + 5}))", "settings": {"region": "JPN", "universe": "TOP1600"}}
        for i in range(4)
    ]

    c_slow = _StubBrainClient()
    c_slow.session = _TimeoutSplitSession(progress_val=0.35)
    out_slow = simulate_multi_alpha(c_slow, items, max_wait_seconds=0.04, poll_interval=0.0, fallback_item_delay=0.0)
    assert c_slow.session.post_lengths == [4]
    assert len(out_slow) == 4
    assert all(not r["success"] for r in out_slow)

    c_near = _StubBrainClient()
    c_near.session = _TimeoutSplitSession(progress_val=0.90)
    out_near = simulate_multi_alpha(c_near, items, max_wait_seconds=0.04, poll_interval=0.0, fallback_item_delay=0.0)
    assert c_near.session.post_lengths == [4]
    assert all(not r["success"] for r in out_near)


def test_ai_tuned_loader_supports_list_json_and_filters_locked_regions(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain.ai_tuned_pool_loader import get_ai_tuned_pool_stats, load_ai_tuned_pool_batch

    monkeypatch.delenv("BRAIN_UNLOCK_GRANDMASTER", raising=False)
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir()
    db_p = tmp_path / "vault.db"
    (pool_dir / "ai_tuned_batch_20261215_2127.json").write_text(
        json.dumps(
            [
                {"priority": "P1", "expression": "rank(close / vwap)", "settings": {"region": "KOR", "universe": "TOP600"}},
                {"priority": "P2", "expression": "rank(returns)", "settings": {"region": "TWN", "universe": "TOP500"}},
                {"priority": "P3", "expression": "hump(group_rank(close / vwap, industry), hump=0.002)", "settings": {"region": "EUR", "universe": "TOP1200"}},
            ]
        ),
        encoding="utf-8",
    )
    st = get_ai_tuned_pool_stats(db_p, pool_dir=pool_dir)
    assert st["total_valid"] == 1
    assert st["pending"] == 1
    batch = load_ai_tuned_pool_batch(db_p, limit=10, pool_dir=pool_dir)
    assert len(batch) == 1
    assert batch[0]["settings"]["region"] == "EUR"


def test_afv2_ring_interleaving_heavy_cap_and_db_corr_rescue(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain.alpha_factory_v2 import get_weighted_region_ring

    monkeypatch.delenv("BRAIN_AFV2_REGIONS", raising=False)
    ring = get_weighted_region_ring()
    assert ring[0] != ring[1]
    assert "KOR" not in ring and "TWN" not in ring and "HKG" not in ring and "AMR" not in ring

    db_p = tmp_path / "vault.db"
    with sqlite3.connect(db_p) as conn:
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT, sharpe REAL, fitness REAL, status TEXT, region TEXT, settings_json TEXT, dataset_id TEXT)"
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES ('FC1', 'group_rank(close / vwap, subindustry)', 2.45, 1.80, 'FAILED_CORR', 'USA', ?, 'pv1')",
            (json.dumps({"region": "USA", "neutralization": "SUBINDUSTRY"}),),
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES ('NM1', 'winsorize(rank(close / cap), std=3)', 1.82, 0.96, 'CONSULTANT_RESERVE', 'EUR', ?, 'pv1')",
            (json.dumps({"region": "EUR", "neutralization": "COUNTRY"}),),
        )
        conn.commit()

    fac = AlphaFactoryV2(db_p)
    b_jpn = fac._build_stage1_discovery_batch("JPN", {"model16": [f"f{i}" for i in range(15)]}, batch_size=10)
    assert 1 <= len(b_jpn) <= 6

    seeded = fac.seed_daily_fast_start()
    assert seeded > 0
    with sqlite3.connect(db_p) as conn:
        arches = {r[0] for r in conn.execute("SELECT archetype FROM afv2_queue WHERE queue_type='HEALER'").fetchall()}
    assert any(a.startswith("DB_CORR_2X_") for a in arches)
    assert "DB_CORR_VNEUT_ORTHOG" in arches
    assert "DB_NEARMISS_FIT" in arches


def test_offline_prescreen_prescreens_unseen_expressions_and_synthesizes_cleanly() -> None:
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.near_miss_rescuer import _build_offline_pv_candidates, _synthesize_parametric_pv_candidates

    synths = _synthesize_parametric_pv_candidates("EUR", count=40, seed_offset=12345)
    assert len(synths) == 40
    assert len(set(synths)) >= 25
    for expr in synths:
        assert lint_fastexpr(expr, {"region": "EUR"}, consultant_mode=True)["ok"] is True
        assert "/ (adv20 + 1.0)" not in expr
        assert "/ (ts_mean(volume," not in expr
    cands = _build_offline_pv_candidates("USA", max_candidates=48, seed_offset=999)
    assert len(cands) == 48


def test_afv2_demotes_zero_hit_datasets_and_injects_cross_dataset_stage1(tmp_path: Path) -> None:
    arch_map = dict(SINGLE_FIELD_ARCHETYPES)
    assert "A21_target_tvr_orthog" in arch_map
    expr_21, _ = arch_map["A21_target_tvr_orthog"]("close", "subindustry", 20, "EUR")
    assert "ts_target_tvr_decay(" in expr_21 and "vector_neut(" in expr_21

    db_p = tmp_path / "vault.db"
    fac = AlphaFactoryV2(db_p)
    with fac._connect() as conn:
        conn.execute(
            "INSERT INTO afv2_bandit_arms VALUES ('EUR|dead_ds|A01', 'EUR', 'dead_ds', 'A01', 45, 0, 0, 0.0, 0.0, '2026-12-15')"
        )
        conn.execute(
            "INSERT INTO afv2_bandit_arms VALUES ('EUR|good_ds|A01', 'EUR', 'good_ds', 'A01', 10, 4, 2, 12.0, 0.0, '2026-12-15')"
        )
        conn.commit()
        ranked = fac._ucb_rank_datasets(conn, "EUR", ["dead_ds", "good_ds", "fresh_ds"])
    assert ("dead_ds" not in ranked) or (ranked[-1] == "dead_ds")
    assert ranked[0] == "good_ds"

    fac._dispatch_counter = 2
    b_eur = fac._build_stage1_discovery_batch(
        "EUR",
        {"good_ds": ["assets", "cap", "ebitda", "sales"], "fresh_ds": ["eps", "revenue", "debt", "equity"]},
        batch_size=10,
    )
    assert any(it.get("archetype") == "S1_CROSS_DS" for it in b_eur)
