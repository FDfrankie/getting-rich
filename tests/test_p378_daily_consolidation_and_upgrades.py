from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

from crypto_trading.execution_cost_filter import (
    evaluate_usdt_cost_barrier,
    recommend_execution_mode,
)
from crypto_trading.order_execution_service import OrderExecutionService, OrderIntent
from crypto_trading.risk_manager import (
    RiskManager,
    compute_ewma_garch_vol_scale,
    compute_funding_oi_crowding_scale,
)
from scripts import quant_ops_cli
from worldquant_brain.alpha_factory_v2 import (
    SCARCE_DATASET_TEMPLATES,
    AlphaFactoryV2,
    REGION_CONFIGS,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.multi_sim_client import CURATED_DATASET_FIELDS
from worldquant_brain.shared_constants import (
    GOLD_UNLOCKED_OPERATORS,
    get_effective_gold_operators,
    get_orthogonal_operator,
    meets_regular_metric_floor,
    passes_archive_backfill_row,
)
from worldquant_brain.throughput_and_prescreen import PreFlightAlphaScreener


def test_p378_quant_ops_cli_and_shared_constants(tmp_path: Path, monkeypatch) -> None:
    root = Path(__file__).resolve().parents[1]
    assert quant_ops_cli.verify_readiness(root)["status"] == "READY"
    assert quant_ops_cli.run_manifest(["--check"]) == 0
    assert quant_ops_cli.verify_readiness(tmp_path)["status"] == "BLOCKED"

    monkeypatch.setenv("BRAIN_UNLOCK_EXPERT", "false")
    assert get_orthogonal_operator() == "vector_neut"
    monkeypatch.setenv("BRAIN_UNLOCK_EXPERT", "true")
    assert get_orthogonal_operator() == "regression_neut"
    assert len(GOLD_UNLOCKED_OPERATORS) == 85
    monkeypatch.setenv("BRAIN_UNLOCK_TAIL", "false")
    assert "tail" not in get_effective_gold_operators()
    monkeypatch.setenv("BRAIN_UNLOCK_TAIL", "true")
    assert "tail" in get_effective_gold_operators()

    ok_d1, reg_d1, _ = passes_archive_backfill_row(1.65, 1.15, 0.25, '{"region": "EUR", "delay": 1, "simulationMode": "FULL"}')
    assert ok_d1 is True and reg_d1 == "EUR"
    ok_q, _, _ = passes_archive_backfill_row(2.50, 1.50, 0.20, '{"region": "USA", "delay": 1, "simulationMode": "QUICK"}')
    assert ok_q is False
    assert meets_regular_metric_floor(2.75, 1.60, 0.20, region="USA", delay=0) is True
    assert meets_regular_metric_floor(2.00, 1.20, 0.20, region="USA", delay=0) is False

    tail_expr = "group_rank(vector_neut(tail(rank(ts_backfill(anl4_eps, 60)), lower=0.35, upper=0.65, newval=0), returns), subindustry)"
    assert lint_fastexpr(tail_expr, {"region": "USA", "neutralization": "CROWDING"}, consultant_mode=True)["ok"] is True
    pp_ok, _, pp_meta = PreFlightAlphaScreener.check_expression(tail_expr, require_power_pool=True)
    assert pp_ok is True, pp_meta
    assert pp_meta["fields"] <= 3


def test_p378_afv2_tail_scarce_datasets_and_usa_d0_lane(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_UNLOCK_EXPERT", "false")
    monkeypatch.setenv("BRAIN_FORCE_USA_D0", "1")
    factory = AlphaFactoryV2(tmp_path / "vault.db", batch_size=10)

    d0_batch = factory.build_usa_d0_batch(
        {
            "pv1": ["close", "open", "high", "low", "volume", "vwap", "returns", "cap", "adv20"],
            "fundamental6": ["fnd6_ci", "fnd6_ceqt", "fnd6_csho", "fnd6_che", "fnd6_dlc", "fnd6_ceq", "fnd6_cogs", "fnd6_capxv"],
        },
        batch_size=8,
    )
    assert len(d0_batch) >= 5
    for item in d0_batch:
        assert item["settings"]["region"] == "USA"
        assert item["settings"]["universe"] == "TOP3000"
        assert item["settings"]["delay"] == 0
        assert lint_fastexpr(item["expression"], item["settings"], consultant_mode=True)["ok"] is True

    scarce_ds = (
        "option8", "option9", "news12", "news18", "socialmedia12",
        "shortinterest2", "shortinterest3", "model51", "model77", "model110", "other455",
    )
    for ds_name in scarce_ds:
        assert ds_name in SCARCE_DATASET_TEMPLATES
        assert ds_name in CURATED_DATASET_FIELDS
        single_map = {ds_name: list(CURATED_DATASET_FIELDS[ds_name])}
        b = factory._build_stage1_discovery_batch("USA", single_map, batch_size=6, forced_delay=1, forced_nan="ON")
        assert len(b) >= 2, f"Expected candidates for scarce dataset {ds_name}"
        for it in b:
            assert lint_fastexpr(it["expression"], it["settings"], consultant_mode=True)["ok"] is True

    assert "REVERSION_AND_MOMENTUM" in REGION_CONFIGS["USA"]["neuts"]
    assert "SLOW_AND_FAST" in REGION_CONFIGS["EUR"]["neuts"]


def test_p378_crypto_maker_post_only_and_garch_oi_risk() -> None:
    assert recommend_execution_mode(is_urgent_exit=False, is_stop_loss=False) == ("LIMIT", True, "GTX")
    assert recommend_execution_mode(is_urgent_exit=False, is_stop_loss=True) == ("MARKET", False, "IOC")

    taker_thin = evaluate_usdt_cost_barrier(
        expected_return=0.0028,
        entry_mode="taker",
        exit_mode="taker",
        spread_cost=0.00005,
        slippage=0.00005,
        funding=0.0,
        uncertainty_buffer=0.0,
        max_fee_to_gross_ratio=0.35,
    )
    assert taker_thin.trade_allowed is False
    assert "FEE_TO_GROSS" in taker_thin.reason

    maker_thin = evaluate_usdt_cost_barrier(
        expected_return=0.0028,
        entry_mode="maker",
        exit_mode="maker",
        spread_cost=0.00005,
        slippage=0.00005,
        funding=0.0,
        uncertainty_buffer=0.0,
        max_fee_to_gross_ratio=0.35,
    )
    assert maker_thin.trade_allowed is True

    mock_rm = MagicMock()
    mock_rm.evaluate_order.return_value = MagicMock(allowed=True)
    mock_om = MagicMock()
    mock_om.execute_with_idempotency.return_value = {"success": True, "exchange_order_id": "ex1"}
    svc = OrderExecutionService(risk_manager=mock_rm, order_manager=mock_om)
    res = svc.submit(
        OrderIntent(symbol="BTC/USDT", side="BUY", order_type="LIMIT", quantity=0.01, price=50000.0, caller="API"),
        client=MagicMock(),
        mark_price=50000.0,
    )
    assert res["success"] is True
    call_kw = mock_om.execute_with_idempotency.call_args.kwargs
    assert call_kw["post_only"] is True
    assert call_kw["time_in_force"] == "GTX"

    calm = [0.002, -0.002] * 20
    spike = [0.002, -0.002] * 15 + [0.06, -0.055, 0.05, -0.045, 0.05]
    v_calm = compute_ewma_garch_vol_scale(calm, target_vol_annual=0.45)
    v_spike = compute_ewma_garch_vol_scale(spike, target_vol_annual=0.45)
    assert v_spike["forecast_vol_ann"] > v_calm["forecast_vol_ann"]
    assert v_spike["vol_scale"] < v_calm["vol_scale"]
    assert compute_ewma_garch_vol_scale([math.nan] * 20)["vol_scale"] == 1.0

    ok_c, sc_c, rsn_c = compute_funding_oi_crowding_scale(1, 0.00015, oi_change_pct=0.15)
    assert ok_c is True and sc_c == 0.50 and "DELEVERAGE" in rsn_c

    rm = RiskManager(initial_capital=10000.0)
    rm.max_exposure_pct = 2.0
    rm.max_leverage = 5
    dec = rm.evaluate_order(
        symbol="BTC/USDT",
        side="BUY",
        order_type="LIMIT",
        amount=0.05,
        price=50000.0,
        context={
            "exchange_connected": True,
            "data_source": "BINANCE_TESTNET",
            "data_quality_passed": True,
            "reconciliation_fresh": True,
            "has_unknown_orders": False,
            "step_size": 0.001,
            "tick_size": 0.1,
            "min_notional": 5.0,
            "funding_rate_8h": 0.00015,
            "oi_change_pct": 0.15,
            "returns_window": spike,
        },
    )
    assert dec.allowed is True
    assert dec.details["funding_crowd_scale"] == 0.50
    assert dec.details["vol_target_scale"] < 1.0
    assert dec.max_allowed_amount < 0.05


def test_p378_elite_yield_boost_guards(tmp_path: Path, monkeypatch) -> None:
    import json
    from unittest.mock import MagicMock
    from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
    from worldquant_brain.multi_sim_client import simulate_multi_alpha

    pool_dir = tmp_path / "ai_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    (pool_dir / "ai_tuned_batch_20261217_0100.json").write_text(
        json.dumps([
            {
                "expression": "rank(close * top200)",
                "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 6, "truncation": 0.05},
                "priority": 120,
            },
            {
                "expression": "group_rank(ts_zscore(close / vwap, 20), industry)",
                "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 6, "truncation": 0.05},
                "priority": 90,
            },
        ]),
        encoding="utf-8",
    )
    db_p = tmp_path / "elite_test.db"
    fac = AlphaFactoryV2(db_p)
    with fac._connect() as conn:
        fac._quarantine_dataset(conn, "IND", "ai_tuned_pool", hours=6.0)
        conn.commit()
    assert fac._is_dataset_quarantined("IND", "ai_tuned_pool") is False

    ing = fac.ingest_results([
        {
            "success": True,
            "expression": "group_rank(ts_rank(close / vwap, 63), industry)",
            "settings": {"region": "IND", "universe": "TOP500", "delay": 1, "neutralization": "SUBINDUSTRY", "decay": 4, "simulationMode": "QUICK", "nanHandling": "ON"},
            "stage": "STAGE1",
            "dataset_id": "pv1",
            "sharpe": 1.60,
            "fitness": 0.98,
            "turnover": 0.22,
            "margin": 0.0020,
            "checks_passed": True,
            "failed_checks": [],
            "_primary_field": "close",
        }
    ])
    assert ing["promoted_full"] >= 2

    loaded = load_ai_tuned_pool_batch(db_p, pool_dir=pool_dir, limit=6)
    assert len(loaded) == 1
    assert "top200" not in loaded[0]["expression"]

    alpha_calls = {"n": 0}

    class _FakeResp:
        def __init__(self, code, payload=None, headers=None):
            self.status_code = code
            self._p = payload
            self.content = b"{}" if payload is not None else b""
            self.headers = headers or {}
            self.text = json.dumps(payload or {})

        def json(self):
            return self._p

    class _FakeSess:
        def request(self, method, url, json=None, params=None, timeout=30.0):
            if method == "POST" and url.endswith("/simulations"):
                return _FakeResp(201, None, {"Location": "/simulations/p1"})
            if url.endswith("/simulations/p1"):
                return _FakeResp(200, {"status": "COMPLETE", "children": ["c1", "c2"]})
            if "/simulations/c" in url:
                cid = url.rsplit("/", 1)[-1]
                return _FakeResp(200, {"status": "COMPLETE", "alpha": f"A_{cid}"})
            if "/alphas/" in url:
                alpha_calls["n"] += 1
                if alpha_calls["n"] == 1:
                    return _FakeResp(200, {"id": "A_c1", "is": {"sharpe": None, "fitness": None}})
                return _FakeResp(200, {"id": "A_c1", "is": {"sharpe": 1.72, "fitness": 1.15, "turnover": 0.14, "checks": [{"name": "LOW_SHARPE", "result": "PASS"}]}})
            return _FakeResp(404, {})

    c = MagicMock()
    c.BASE_URL = "https://api.worldquantbrain.com"
    c.offline_mode = False
    c.is_authenticated = True
    c.authenticated = True
    c.timeout = 30.0
    c._multi_sim_forbidden = False
    c.session = _FakeSess()
    monkeypatch.setenv("BRAIN_FORCE_MULTI_SIM", "true")
    monkeypatch.setattr("time.sleep", lambda _s: None)
    res = simulate_multi_alpha(
        c,
        [
            {"expression": "rank(close)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "simulationMode": "FULL"}},
            {"expression": "rank(open)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "simulationMode": "FULL"}},
        ],
        poll_interval=0.25,
    )
    assert all(r["success"] is True and r["sharpe"] == 1.72 for r in res)


def test_corr_immune_blocks_uncached_volatility_and_universe_unit_field(tmp_path: Path) -> None:
    from worldquant_brain.corr_immune import is_expression_region_compatible, load_region_field_index
    from worldquant_brain.fastexpr_linter import lint_fastexpr

    fc = tmp_path / "region_fields_cache.json"
    fc.write_text(
        json.dumps(
            {
                "regions": {
                    "GBR": {
                        "pv1": ["close", "vwap", "returns"],
                        "analyst1": ["anl_est"],
                        "model1": ["m1_sig"],
                        "fundamental1": ["eps"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    fidx = load_region_field_index(cache_path=fc)
    ok_hv, rsn_hv = is_expression_region_compatible("GBR", "rank(historical_volatility_180 / close)", fidx)
    assert ok_hv is False and "SPARSE_REGION_FIELD_MISSING:GBR:historical_volatility_180" in rsn_hv

    l_bad = lint_fastexpr("rank(top200)", {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"}, consultant_mode=True)
    assert l_bad["ok"] is False and "FE21" in l_bad["rules_triggered"]

    l_tw = lint_fastexpr("trade_when(top500 > 0, rank(close), -1)", {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"}, consultant_mode=True)
    assert "FE21" not in l_tw["rules_triggered"]


def test_reserve_retest_infers_chn_and_skips_cross_region_usa_leaks(tmp_path: Path, monkeypatch) -> None:
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    fc = tmp_path / "empty_fc.json"
    fc.write_text(json.dumps({"regions": {}}), encoding="utf-8")
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))

    db_p = tmp_path / "vault.db"
    eng = ReserveRetestEngine(db_p)
    eng.enqueue_job(
        expression="if_else(abs(returns) < 0.095, rank(close / vwap), 0)",
        settings={"region": "USA", "universe": "TOP3000", "delay": 1, "simulationMode": "FULL"},
        job_type="RESERVE_FULL_RETEST",
        priority=99.0,
        source_alpha_id="CHN_LEAK",
    )
    eng.enqueue_job(
        expression="rank(close / vwap)",
        settings={"region": "USA", "universe": "TOP3000", "delay": 1, "simulationMode": "FULL"},
        job_type="RESERVE_FULL_RETEST",
        priority=50.0,
        source_alpha_id="CLEAN_USA",
    )
    popped = eng.pop_next_batch(batch_size=5, job_types=("RESERVE_FULL_RETEST",))
    assert len(popped) == 1
    assert popped[0]["source_alpha_id"] == "CLEAN_USA"

    inserted = eng.seed_jobs(
        [
            {"alpha_id": "CHN_NOLBL", "expression": "if_else(abs(returns) < 0.095, rank(close), 0)", "sharpe": 2.0, "fitness": 1.5, "turnover": 0.1},
        ],
        unlocked_regions=("USA", "CHN"),
        max_port_sources=0,
        max_ortho_pairs=0,
    )
    assert inserted >= 1
    popped_chn = eng.pop_next_batch(batch_size=5, job_types=("RESERVE_FULL_RETEST",))
    assert any(p["settings"]["region"] == "CHN" and p["source_alpha_id"] == "CHN_NOLBL" for p in popped_chn)


def test_corr_immune_blocks_pending_elite_clones_and_reserve_preserves_sparse_backfill(tmp_path: Path) -> None:
    import sqlite3
    from worldquant_brain.corr_immune import CorrImmuneTracker
    from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    db_p = tmp_path / "vault.db"
    with sqlite3.connect(db_p) as conn:
        conn.execute(
            """CREATE TABLE brain_candidate_pool (
                alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL,
                fitness REAL NOT NULL, turnover REAL NOT NULL, status TEXT NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE qualified_alpha_archive (
                alpha_id TEXT PRIMARY KEY, expression TEXT, settings_json TEXT,
                sharpe REAL, fitness REAL, turnover REAL, margin REAL, submit_status TEXT
            )"""
        )
        conn.execute(
            """CREATE TABLE funnel_reference_db (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                expression TEXT, sharpe REAL, fitness REAL, turnover REAL,
                settings_json TEXT, outcome TEXT, created_at TEXT
            )"""
        )
        core = "group_rank(ts_zscore(fnd14_cmp_off_bnk_1y, 20), subindustry)"
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES ('PE1', ?, 2.08, 2.33, 0.09, 'PENDING')",
            (f"winsorize({core}, std=3)",),
        )
        conn.execute(
            "INSERT INTO qualified_alpha_archive VALUES ('PE1', ?, ?, 2.08, 2.33, 0.09, 0.002, 'PENDING')",
            (f"winsorize({core}, std=3)", json.dumps({"region": "USA", "universe": "TOP3000", "delay": 1})),
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES ('FC1', 'rank(ts_delta(close, 4))', 2.2, 1.4, 0.35, 'FAILED_CHECKS')"
        )
        conn.execute(
            "INSERT INTO funnel_reference_db (expression, sharpe, fitness, turnover, settings_json, outcome, created_at) VALUES (?, 2.2, 1.4, 0.35, ?, 'REJECTED', datetime('now'))",
            ("rank(ts_delta(close, 4))", json.dumps({"region": "USA", "universe": "TOP3000", "delay": 1})),
        )
        conn.commit()

    tracker = CorrImmuneTracker(db_p)
    blk_cosm, rsn_cosm = tracker.should_block_candidate("USA", f"hump({core}, hump=0.002)", is_rescue=True)
    blk_orth, _ = tracker.should_block_candidate("USA", f"vector_neut({core}, rank(returns))", is_rescue=True)
    assert blk_cosm is True and "CORE_PENDING_ELITE_EXISTS" in rsn_cosm
    assert blk_orth is False

    eng = ReserveRetestEngine(db_p)
    eng.seed_jobs(
        [
            {"alpha_id": "PE_DUP", "expression": f"winsorize({core}, std=3)", "sharpe": 2.08, "fitness": 2.33, "turnover": 0.09, "region": "USA"},
            {"alpha_id": "CLEAN_R2", "expression": "group_rank(ts_zscore(close / vwap, 20), subindustry)", "sharpe": 1.9, "fitness": 1.3, "turnover": 0.1, "region": "USA"},
        ],
        unlocked_regions=("USA",),
        max_port_sources=0,
        max_ortho_pairs=0,
    )
    popped = eng.pop_next_batch(batch_size=4, job_types=("RESERVE_FULL_RETEST",))
    assert popped and all(p["source_alpha_id"] == "CLEAN_R2" for p in popped)

    nm_jobs = load_near_miss_rescue_batch(db_p, limit=6, min_sharpe=1.30, min_fitness=0.70, homogeneous_region=True)
    assert nm_jobs
    sigs = {
        (
            j["settings"]["region"],
            j["settings"]["universe"],
            j["settings"]["delay"],
            j["settings"].get("neutralization"),
            j["settings"].get("decay", 4),
            j["settings"]["simulationMode"],
        )
        for j in nm_jobs
    }
    assert len(sigs) == 1


def test_over_correlated_field_and_high_fit_turnover_rescue_and_cat_field_guard(tmp_path: Path, monkeypatch) -> None:
    import sqlite3
    from worldquant_brain.alpha_factory_v2 import is_usable_numeric_field
    from worldquant_brain.corr_immune import CorrImmuneTracker
    from worldquant_brain.near_miss_rescuer import load_near_miss_rescue_batch

    assert is_usable_numeric_field("mdl313_sector") is False
    assert is_usable_numeric_field("pv109_min_increment") is False
    assert is_usable_numeric_field("mdl176_energy_efficiency") is True

    db_p = tmp_path / "vault.db"
    with sqlite3.connect(db_p) as conn:
        conn.execute(
            """CREATE TABLE brain_candidate_pool (
                alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL,
                fitness REAL NOT NULL, turnover REAL NOT NULL, status TEXT NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE funnel_reference_db (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alpha_id TEXT, expression TEXT, sharpe REAL, fitness REAL, turnover REAL,
                settings_json TEXT, outcome TEXT, reason TEXT, updated_at TEXT, created_at TEXT
            )"""
        )
        for idx in range(4):
            conn.execute(
                "INSERT INTO funnel_reference_db (alpha_id, expression, sharpe, fitness, turnover, settings_json, outcome, reason, updated_at, created_at) "
                "VALUES (?, ?, 2.0, 1.4, 0.10, ?, 'FAILED_CORR', 'PROD_CORRELATION', datetime('now'), datetime('now'))",
                (f"FC_{idx}", f"group_rank(ts_scale(pv13_revere_key_sector_total, {10 + idx}), industry)", json.dumps({"region": "USA"})),
            )
        conn.execute(
            "INSERT INTO funnel_reference_db (alpha_id, expression, sharpe, fitness, turnover, settings_json, outcome, reason, updated_at, created_at) "
            "VALUES ('HF_TO', 'rank(ts_delta(close, 3))', 2.29, 2.59, 0.45, ?, 'REJECTED', 'TURNOVER_ABOVE_VALUE_FACTOR(0.446>0.35)', datetime('now'), datetime('now'))",
            (json.dumps({"region": "CHN", "universe": "TOP2000U", "delay": 1}),),
        )
        conn.commit()

    tracker = CorrImmuneTracker(db_p)
    blk_f, rsn_f = tracker.should_block_candidate("USA", "0.5 * group_rank(ts_zscore(pv13_revere_key_sector_total, 20), subindustry)", is_rescue=True)
    blk_v, _ = tracker.should_block_candidate("USA", "vector_neut(group_rank(ts_zscore(pv13_revere_key_sector_total, 20), subindustry), rank(returns))", is_rescue=True, neutralization="CROWDING")
    assert blk_f is True and "OVER_CORRELATED_FIELD" in rsn_f
    assert blk_v is False

    jobs = load_near_miss_rescue_batch(db_p, limit=6, min_sharpe=1.30, min_fitness=0.70, homogeneous_region=False)
    assert any(j["region"] == "CHN" and "ts_decay_linear" in j["expression"] for j in jobs)

    from worldquant_brain.alpha_factory_v2 import _arch_tail_gauss_neut, _pp_tail_vneut
    from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations
    assert "tail(" not in _arch_tail_gauss_neut("anl4_eps", "subindustry", 20, "ASI")[0]
    assert "tail(" not in _pp_tail_vneut("anl4_eps", "subindustry", 20, "ASI")[0]
    monkeypatch.setenv("BRAIN_UNLOCK_TAIL", "false")
    assert "tail(" not in _pp_tail_vneut("anl4_eps", "subindustry", 20, "USA")[0]
    monkeypatch.setenv("BRAIN_UNLOCK_TAIL", "true")
    assert "tail(" in _pp_tail_vneut("anl4_eps", "subindustry", 20, "USA")[0]
    asi_muts = build_near_miss_rescue_mutations("rank(close)", region="ASI", fail_reason="CONCENTRATED_WEIGHT")
    assert all("tail(" not in m["expression"] for m in asi_muts)
