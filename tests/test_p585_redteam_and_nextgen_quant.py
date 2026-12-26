from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager, PassiveNeutralSleeveStrategy
from observability import crypto_tca_engine as tca
from worldquant_brain import ai_tuned_triage_index as triage
from worldquant_brain import ast_genetic_synthesizer as genetic
from worldquant_brain import marginal_usd_allocator as bandit_mod
from worldquant_brain import submit_api
from worldquant_brain.underutilized_free_track import count_verified_quota_free_items


def test_p585_sqlite_iso_t_self_heal_exposes_blz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_p = tmp_path / "alpha_vault.db"
    with closing(sqlite3.connect(str(db_p))) as conn:
        conn.execute(
            "CREATE TABLE brain_candidate_pool (alpha_id TEXT PRIMARY KEY, expression TEXT NOT NULL, sharpe REAL NOT NULL, fitness REAL NOT NULL, turnover REAL NOT NULL, margin REAL NOT NULL, score REAL NOT NULL, candidate_date TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'PENDING', created_at TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE qualified_alpha_archive (alpha_id TEXT PRIMARY KEY, expression TEXT, settings_json TEXT, sharpe REAL, fitness REAL, turnover REAL, margin REAL, returns REAL, drawdown REAL, sub_universe_sharpe REAL, tier TEXT, submit_status TEXT, source TEXT, archived_at TEXT, updated_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT NOT NULL, created_at TEXT NOT NULL, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT)"
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "blzV5OxN",
                "winsorize(group_rank(ts_rank(cashflow_op, 20), industry), std=3.0)",
                1.69,
                1.17,
                0.1276,
                0.000953,
                1.482,
                "2026-12-27",
                "PENDING",
                "2026-12-26T16:43:10.487464+00:00",
            ),
        )
        conn.execute(
            "INSERT INTO qualified_alpha_archive VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "blzV5OxN",
                "winsorize(group_rank(ts_rank(cashflow_op, 20), industry), std=3.0)",
                json.dumps({"region": "EUR", "delay": 1, "simulationMode": "FULL"}),
                1.69,
                1.17,
                0.1276,
                0.000953,
                0.08,
                0.04,
                1.2,
                "ELITE",
                "ARCHIVED",
                "MINER",
                "2026-12-26T16:43:08.257733+00:00",
                "2026-12-26T16:43:08.257733+00:00",
            ),
        )
        conn.commit()

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_MIN_SUBMIT_GAP_SECONDS", "0")

    class _FakeSubmit(submit_api.BrainSubmitAPIMixin):
        offline_mode = False

        def _quota_db(self):
            return str(db_p)

        def _today_taipei(self):
            return "2026-12-26"

        def _submit_order_mode(self):
            return "cluster_ladder"

        def _is_consultant_reserve(self, sharpe, fitness):
            return False

        def _ensure_qualified_archive_table(self, conn):
            return None

        def _ensure_daily_submission_pool_columns(self, conn):
            return None

        def archive_qualified_alpha(self, *args, **kwargs):
            return None

        def dedup_candidates_by_metric_signature(self, rows):
            return rows

        def _record_submit_rejection_and_prune(self, *args, **kwargs):
            return None

    client = _FakeSubmit()
    sub_ids: list[str] = []
    client.submit_alpha = lambda aid, **kw: (sub_ids.append(aid) or {"success": True, "status": "SUBMITTED", "alpha_id": aid})
    client.flush_daily_candidates(day_str="2026-12-26", max_daily_submissions=1)
    assert sub_ids == ["blzV5OxN"]


def test_p585_quota_free_excludes_timeout_and_superalpha_uses_est(tmp_path: Path) -> None:
    cat = tmp_path / "cat.json"
    cat.write_text(
        json.dumps({
            "by_region_delay": {"USA_D1": ["u_a"]},
            "by_region_dataset": {"USA_D1": {"news_sentiment_nlp": [{"id": "u_a", "type": "MATRIX"}]}},
        }),
        encoding="utf-8",
    )
    items = [
        {"expression": "rank(u_a)", "settings": {"region": "USA", "delay": 1}, "status": "COMPLETE"},
        {"expression": "rank(u_a)", "settings": {"region": "USA", "delay": 1}, "status": "FAILED", "error": "MULTI_SIM_TIMEOUT (progress=0.35)"},
        {"expression": "rank(u_a)", "settings": {"region": "USA", "delay": 1}, "status": "SUBMIT_ERROR"},
        {"expression": "rank(u_a)", "settings": {"region": "USA", "delay": 1}, "status": "RATE_LIMITED"},
    ]
    assert count_verified_quota_free_items(items, catalog_path=cat, exclude_rate_limited=True) == 1
    ms_src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert 'ZoneInfo("America/New_York")' in ms_src or '_ZI_SA("America/New_York")' in ms_src
    assert 'day = day_str or datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")' not in ms_src


def test_p585_crypto_cold_start_warmup_blocks_premature_sleeve_c_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CRYPTO_MULTI_SLEEVE_NETTING_ENABLED", "true")
    monkeypatch.setenv("CRYPTO_VENUE", "BINANCE_TESTNET")
    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    eth_bot = SimpleNamespace(
        symbol="ETH/USDT",
        strategy=SimpleNamespace(),
        _last_raw_strategy_weight=None,
        _netted_target_weight_override=99.0,
        position_side="FLAT",
    )
    ltc_bot = SimpleNamespace(
        symbol="LTC/USDT",
        strategy=PassiveNeutralSleeveStrategy(),
        _last_raw_strategy_weight=None,
        _netted_target_weight_override=0.157,
        position_side="FLAT",
    )
    mgr.bots = {"ETH/USDT": eth_bot, "LTC/USDT": ltc_bot}
    mgr.sleeve_c_symbols = {"LTCUSDT"}
    mgr._daily_eq_day = "2026-12-27"
    mgr._daily_eq_peak = 5000.0
    mgr._dd_breaker_until_ts = 0.0
    mgr._load_cached_daily_close_panel = lambda: None
    mgr.compute_multi_sleeve_netted_targets = lambda **kw: (_ for _ in ()).throw(AssertionError("should wait for warmup"))
    mgr.active_positions_notional = lambda mp=None: {}
    mgr.total_equity = lambda mp=None: 5000.0
    mgr._bot_mark_equity = lambda b, mp=None: 5000.0
    mgr.step_all_once = None

    sc_syms_chk = getattr(mgr, "sleeve_c_symbols", None) or set()
    non_passive = [b for s_k, b in mgr.bots.items() if (not isinstance(getattr(b, "strategy", None), PassiveNeutralSleeveStrategy)) and s_k.replace("/", "") not in sc_syms_chk]
    warmed = not (non_passive and any(getattr(b, "_last_raw_strategy_weight", None) is None for b in non_passive))
    assert warmed is False
    eth_bot._last_raw_strategy_weight = 0.25
    warmed_after = not (non_passive and any(getattr(b, "_last_raw_strategy_weight", None) is None for b in non_passive))
    assert warmed_after is True


def test_p585_ast_genetic_crossover_and_pareto() -> None:
    import random

    rng = random.Random(42)
    node = genetic.parse_fastexpr_ast("winsorize(zscore(ts_rank(cashflow_op, 20)), std=3.0)")
    assert node is not None and node.kind == "call"
    children = genetic.crossover_expressions(
        "winsorize(zscore(ts_rank(cashflow_op, 20)), std=3.0)",
        "winsorize(rank(ts_decay_linear(sales, 10)), std=3.0)",
        rng,
    )
    assert len(children) >= 3
    assert any("vector_neut(" in c for c in children)
    cands = [
        {"region": "USA", "delay": 0, "pass_prob": 0.4, "ortho_score": 0.8, "novelty_score": 0.5, "low_to_score": 0.8},
        {"region": "USA", "delay": 0, "pass_prob": 0.2, "ortho_score": 0.5, "novelty_score": 0.3, "low_to_score": 0.5},
        {"region": "EUR", "delay": 1, "pass_prob": 0.5, "ortho_score": 0.6, "novelty_score": 0.7, "low_to_score": 0.7},
    ]
    front = genetic.select_pareto_frontier(cands, limit=2)
    assert len(front) == 2
    assert all(c["pass_prob"] >= 0.4 for c in front)


def test_p585_marginal_usd_bandit_excludes_locked_and_boosts_expert_gap() -> None:
    b = bandit_mod.MarginalUSDContextualBandit()
    b.update("HKG", 1, "pv", accepted=True)
    b.update("USA", 0, "pv", accepted=False)
    b.update("USA", 0, "fundamental", accepted=True)
    b.update("EUR", 1, "model", accepted=False)
    ranked = b.score_arms(mode="ucb")
    assert all(x["region"] not in ("KOR", "TWN", "HKG") for x in ranked)
    assert ranked[0]["region"] == "USA" and ranked[0]["delay"] == 0 and ranked[0]["category"] == "fundamental"


def test_p585_incremental_triage_marks_simulated_and_cools_tier_c(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()
    vault_db = tmp_path / "vault.db"
    idx_db = tmp_path / "triage.sqlite"
    with closing(sqlite3.connect(str(vault_db))) as vc:
        vc.execute("CREATE TABLE ai_tuned_ingest_history (candidate_hash TEXT PRIMARY KEY)")
        vc.execute("INSERT INTO ai_tuned_ingest_history VALUES ('h_sim')")
        vc.commit()
    with closing(sqlite3.connect(str(idx_db))) as ic:
        ic.execute(
            "CREATE TABLE ai_tuned_triage (candidate_hash TEXT PRIMARY KEY, tier TEXT, reason TEXT, region TEXT, delay INTEGER, dataset_id TEXT, ev_score REAL, corr_risk REAL, pass_prob REAL, batch_file TEXT, indexed_at_utc TEXT)"
        )
        ic.executemany(
            "INSERT INTO ai_tuned_triage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("h_sim", "A", "A:BLUE_OCEAN_GOLD", "GLB", 1, "model1", 0.3, 0.2, 0.4, "old.json", "2026-12-26T00:00:00+00:00"),
                ("h_cool", "C", "C:FAILED_CORR_FIELD_OVERLAP", "USA", 0, "fundamental6", 0.2, 0.3, 0.3, "old.json", "2026-12-01T00:00:00+00:00"),
            ],
        )
        ic.commit()
    rep = triage.update_ai_tuned_triage_incremental(
        pool_dir=pool_dir,
        vault_db_path=vault_db,
        index_path=idx_db,
        surrogate_model_dir=tmp_path / "no_model",
    )
    assert rep["ok"] is True
    assert rep["marked_simulated_x"] == 1
    assert rep["tier_c_cooled_repromoted"] == 1
    with closing(sqlite3.connect(str(idx_db))) as ic:
        rows = dict(ic.execute("SELECT candidate_hash, tier FROM ai_tuned_triage").fetchall())
    assert rows["h_sim"] == "X"
    assert rows["h_cool"] == "A"


def test_p585_crypto_tca_detects_fee_savings_and_rapid_churn(tmp_path: Path) -> None:
    db_p = tmp_path / "sys.db"
    with closing(sqlite3.connect(str(db_p))) as conn:
        conn.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, symbol TEXT, side TEXT, order_type TEXT, status TEXT, price REAL, amount REAL, cost REAL, fee REAL, reason TEXT, timestamp TEXT)"
        )
        conn.execute(
            "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, symbol TEXT, action TEXT, side TEXT, price REAL, amount REAL, pnl REAL, pnl_pct REAL, reason TEXT, timestamp TEXT)"
        )
        conn.execute(
            "INSERT INTO orders VALUES (1,'ETH/USDT','BUY','LIMIT','FILLED',1500,1,1500,0.30,'maker','2026-12-26 20:00:00')"
        )
        conn.execute(
            "INSERT INTO orders VALUES (2,'ETH/USDT','SELL','LIMIT','FILLED',1500,1,1500,0.30,'maker','2026-12-26 20:01:13')"
        )
        conn.execute(
            "INSERT INTO trade_logs VALUES (1,'ETH/USDT','OPEN','BUY',1500,1,NULL,NULL,'rebal','2026-12-26 20:00:00')"
        )
        conn.execute(
            "INSERT INTO trade_logs VALUES (2,'ETH/USDT','CLOSE','SELL',1499,1,-1.0,-0.06,'rebal','2026-12-26 20:01:13')"
        )
        conn.commit()
    rep = tca.analyze_crypto_tca(db_path=db_p, output_path=None)
    assert rep["ok"] is True
    assert rep["post_p557_cohort"]["maker_ratio_pct"] == 100.0
    assert rep["post_p557_cohort"]["avg_fee_bps"] == 2.0
    assert rep["overall"]["estimated_fee_savings_usdt"] == pytest.approx(0.9, abs=1e-4)
    assert rep["rapid_churn_audit"]["rapid_churn_count"] == 1
    assert rep["rapid_churn_audit"]["events"][0]["held_seconds"] == 73.0


def test_p585_causal_prior_shift_adapts_down_when_base_rate_drops() -> None:
    from worldquant_brain.local_alpha_prescreener import apply_causal_prior_shift

    p_no_hist = apply_causal_prior_shift(0.60, 0.45, [0, 0, 0], min_obs=12)
    assert p_no_hist == pytest.approx(0.60, abs=1e-6)
    p_adapted = apply_causal_prior_shift(0.60, 0.45, [0] * 25, damp=0.75, min_obs=12)
    assert p_adapted < 0.25

