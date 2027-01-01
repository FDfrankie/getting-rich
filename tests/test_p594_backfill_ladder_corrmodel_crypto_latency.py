from __future__ import annotations

import json
import pickle
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from crypto_trading import data_loader as dl
from crypto_trading import multi_symbol_runner as msr
from worldquant_brain import account_telemetry as at
from worldquant_brain import ai_tuned_pool_loader as apl
from worldquant_brain import ai_tuned_triage_index as ati
from worldquant_brain import local_alpha_prescreener as lap
from worldquant_brain import superalpha_optimizer as so


def test_load_and_save_daily_risk_state_change_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "crypto_daily_risk_state.json"
    monkeypatch.setenv("CRYPTO_DAILY_RISK_STATE_PATH", str(p))
    msr._LAST_SAVED_DAILY_RISK_KEY = None
    assert msr._load_daily_risk_state() == {}
    state = {"daily_eq_day": "2026-12-28", "daily_eq_peak": 1234.5, "dd_breaker_until_ts": 0.0}
    msr._save_daily_risk_state(state)
    assert p.is_file()
    assert msr._load_daily_risk_state()["daily_eq_peak"] == 1234.5
    mtime_1 = p.stat().st_mtime_ns
    msr._save_daily_risk_state(dict(state))
    assert p.stat().st_mtime_ns == mtime_1


def test_passive_neutral_strategy_bypasses_external_regime_filter() -> None:
    strat = msr.PassiveNeutralSleeveStrategy()
    assert getattr(strat, "bypass_external_regime_filter", False) is True


def test_data_loader_thread_local_session_reused() -> None:
    s1 = dl._get_shared_http_session()
    s2 = dl._get_shared_http_session()
    assert s1 is s2
    assert "https://" in s1.adapters
    assert s1.adapters["https://"]._pool_maxsize == 16


def test_bot_runner_p594_guards_present() -> None:
    src = Path("crypto_trading/bot_runner.py").read_text(encoding="utf-8")
    assert "_cycle_ticker_override" in src
    assert "_was_paused = str(pend.get(\"status\") or \"\").upper() == \"PAUSED_ADVERSE_SELECTION\"" in src
    assert "if bool(getattr(self, \"_skip_orders_for_warmup\", False)):" in src
    assert "logging.getLogger(\"HeadlessCryptoBot\").info(\"%s\", _mrp_msg)" in src


def test_account_telemetry_suppresses_missing_themes_when_all_goals_met() -> None:
    goal = at._compute_next_goal(
        level="GOLD",
        alpha_count=50,
        pyramid_filled=30,
        pyramid_total=30,
        osmosis_regions=10,
        missing_themes=["USA D0 fundamental(1/3,PP=1)"],
        spc_segments_count=5,
    )
    assert "缺主題:" not in str(goal.get("summary") or "")
    assert "缺主題:" not in json.dumps(goal, ensure_ascii=False)


def test_ai_tuned_pool_loader_uppercase_blended_tilt() -> None:
    bmap = {"EUR|D1|FUNDAMENTAL": 1.22}
    assert apl._infer_blended_arm_tilt("eur", 1, "fundamental6", "rank(sales)", bmap) == pytest.approx(1.22, abs=1e-4)
    assert apl._infer_blended_arm_tilt("usa", 0, "fundamental6", "rank(sales)", {"USA|D0|FUNDAMENTAL": 1.22}) == 1.0


def test_ai_tuned_triage_index_deficit_regions_updated() -> None:
    assert "CHN" in ati._DEFICIT_REGIONS
    assert "DEU" in ati._DEFICIT_REGIONS
    assert "IND" not in ati._DEFICIT_REGIONS
    src = Path("worldquant_brain/ai_tuned_triage_index.py").read_text(encoding="utf-8")
    assert "safe_p_pass >= 0.08 or safe_ev >= 0.12" in src


def test_corrmodel_v52_smooth_eb_adaptive_mr_and_refresh_buffer(tmp_path: Path) -> None:
    low_pos = lap.apply_causal_prior_shift(
        0.40,
        0.25,
        [0] * 20,
        damp=0.75,
        min_obs=12,
        window=35,
        region_labels=[0] * 20,
        smooth_eb=True,
        m_glob=10.0,
        m_reg=6.0,
    )
    high_pos = lap.apply_causal_prior_shift(
        0.40,
        0.25,
        [0] * 10 + [1] * 10,
        damp=0.75,
        min_obs=12,
        window=35,
        region_labels=[1] * 20,
        smooth_eb=True,
        m_glob=10.0,
        m_reg=6.0,
    )
    assert 0.0 < float(low_pos) < float(high_pos) < 1.0

    db_p = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE funnel_reference_db (alpha_id TEXT, expression TEXT, settings_json TEXT, outcome TEXT, reason TEXT, updated_at TEXT)")
    conn.executemany(
        "INSERT INTO funnel_reference_db VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                f"A{i}",
                f"rank(close) + {i}",
                '{"region": "USA"}',
                "REJECTED" if i % 2 == 0 else "PASSED",
                "PROD_CORR=0.80" if i % 2 == 0 else "PROD_CORR=0.20",
                f"2026-12-28T00:00:{i:02d}Z",
            )
            for i in range(15)
        ],
    )
    conn.commit()
    conn.close()

    model_dir = tmp_path / "models"
    model_dir.mkdir()
    mp = model_dir / "brain_surrogate_prescreener.pkl"
    art = {
        "estimator_kind": "xgb_lr_smooth_eb",
        "corr_prior_shift": {
            "enabled": True,
            "estimator_kind": "xgb_lr_smooth_eb",
            "smooth_eb": True,
            "alpha_struct": 0.6,
            "m_glob": 10.0,
            "m_reg": 6.0,
            "train_prior": 0.25,
            "window": 35,
            "min_obs": 12,
            "damp": 0.75,
        },
    }
    mp.write_bytes(pickle.dumps(art))
    res = lap.refresh_corr_prior_shift_buffer(db_p, model_dir)
    assert res.get("ok") is True and res.get("refreshed") is True
    loaded = pickle.loads(mp.read_bytes())
    cps = loaded["corr_prior_shift"]
    assert cps["smooth_eb"] is True
    assert cps["estimator_kind"] == "xgb_lr_smooth_eb"
    assert cps["m_glob"] == 10.0 and cps["m_reg"] == 6.0


def test_superalpha_mult_tilted_rp_and_ind_cap() -> None:
    rng = np.random.default_rng(594)
    members = [
        {"alpha_id": "A1", "sharpe": 2.0, "fitness": 1.2, "turnover": 0.15, "volatility": 0.2, "pyramid_multiplier": 2.0, "osmosis_diversity_bonus": 1.1, "usa_d0_e2m_priority": 1.0},
        {"alpha_id": "A2", "sharpe": 2.0, "fitness": 1.2, "turnover": 0.15, "volatility": 0.2, "pyramid_multiplier": 1.0, "osmosis_diversity_bonus": 1.0, "usa_d0_e2m_priority": 0.5},
    ]
    pnl_cache = {
        "A1": rng.normal(0.001, 0.01, size=60),
        "A2": rng.normal(0.001, 0.01, size=60),
    }
    cmp = so._compute_weighting_comparison(members, pnl_cache=pnl_cache, max_weight=0.75)
    assert "mult_tilted_rp" in cmp
    assert "low_to_rp_blend" in cmp
    assert cmp["mult_tilted_rp"]["mult_lift"] > cmp["equal_weight"]["mult_lift"]


def test_submit_api_and_miner_auth_split_wiring() -> None:
    sub_src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert "def _run_reserve_backfill_p594(" in sub_src
    assert "_bf_direct = _run_reserve_backfill_p594()" in sub_src
    assert "_bf_inmem = _run_reserve_backfill_p594()" in sub_src
    assert "NEEDS_REPAIR" in sub_src
    ms_src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert '"auth_failed": 0' in ms_src
    assert "AUTH_STANDBY" in ms_src
    assert "failed_checks=_rec_failed_checks" in ms_src
    msc_src = Path("worldquant_brain/multi_sim_client.py").read_text(encoding="utf-8")
    assert "PERSONA_BIOMETRICS_REQUIRED / AUTH_STANDBY" in msc_src
    as_src = Path("worldquant_brain/auth_session.py").read_text(encoding="utf-8")
    assert "PERSONA_BIOMETRICS_REQUIRED" in as_src


def test_line_bot_handler_atomic_flag_and_no_self_assign() -> None:
    src = Path("notifications/line_bot_handler.py").read_text(encoding="utf-8")
    assert "_is_bit = _is_bit" not in src
    assert "atomic_replace_with_retry(_flag_tmp, _flag_p)" in src
