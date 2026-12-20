from __future__ import annotations

import hashlib
import hmac
import json
import math
from pathlib import Path
from unittest.mock import patch

from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    compute_rebalance_order,
)
from notifications.line_bot_handler import (
    handle_line_text_command,
    process_line_webhook_payload,
)
from quant_core import continuous_feedback_engine as cfe
from worldquant_brain.crowded_factor_bank import CrowdedFactorBank, _extract_fields
from worldquant_brain.d0_and_ast_engine import (
    SQLiteEVPriorityQueue,
    generate_usa_d0_candidates,
)
from worldquant_brain.post_mortem_repair import (
    _replace_short_window,
    build_failure_repair_mutations,
)


def test_p509_continuous_rebalance_nan_fail_closed() -> None:
    cfg = ContinuousRebalanceConfig()
    res_nan_tgt = compute_rebalance_order(0.5, float("nan"), 5000.0, 2000.0, config=cfg)
    assert res_nan_tgt["action"] == "HOLD"
    assert res_nan_tgt["reason"] == "NON_FINITE_INPUT"
    assert res_nan_tgt["target_weight"] == 0.5

    res_nan_atr = compute_rebalance_order(
        0.5, 0.5, 5000.0, 2000.0, atr_pct=float("nan"), unrealized_loss_pct=0.05, config=cfg
    )
    assert res_nan_atr["action"] == "HOLD"
    assert math.isclose(res_nan_atr["emergency_stop_pct"], 0.09, rel_tol=1e-4)

    res_nan_dd = compute_rebalance_order(
        0.2, 0.8, 5000.0, 2000.0, daily_dd_pct=float("nan"), config=cfg
    )
    assert res_nan_dd["action"] == "DD_HALT"
    assert res_nan_dd["reason"] == "NON_FINITE_RISK_METRIC"


def test_p509_crowded_factor_bank_token_and_subset_math() -> None:
    flds = _extract_fields("rank(ts_backfill(vec_avg(my_custom_signal), 60))")
    assert flds == frozenset({"my_custom_signal"})

    bank = CrowdedFactorBank(vault_path=None, crowding_threshold=0.65)
    ev = bank.evaluate_crowding("winsorize(zscore(high), std=3.0)", region="USA")
    assert ev["max_crowding_score"] < 0.65
    assert ev["is_crowded"] is False


def test_p509_post_mortem_repair_window_tvr_and_new_rules() -> None:
    expr = "ts_decay_linear(ts_backfill(ts_delta(close, 3), 2), 6)"
    repaired = _replace_short_window(expr, min_win=20)
    assert "ts_delta(close, 20)" in repaired
    assert "ts_backfill(ts_delta(close, 20), 2)" in repaired
    assert "ts_decay_linear(" in repaired and ", 6)" in repaired

    bank = CrowdedFactorBank(vault_path=None)
    tvr_muts = build_failure_repair_mutations(
        "ts_target_tvr_decay(ts_delta(close, 3), lambda_min=0.0, lambda_max=1.0, target_tvr=0.1)",
        {"region": "KOR", "delay": 1},
        ["HIGH_TURNOVER"],
        bank,
    )
    assert tvr_muts
    assert "hump(" not in tvr_muts[0][1]
    assert tvr_muts[0][2]["maxTrade"] == "ON"

    dur_muts = build_failure_repair_mutations(
        "rank(cashflow_op / assets)",
        {"region": "USA", "delay": 1},
        ["LOW_DURATION"],
        bank,
    )
    assert any(tag == "FIX_LOW_DURATION_BACKFILL12" for tag, _, _ in dur_muts)

    old_muts = build_failure_repair_mutations(
        "rank(close)",
        {"region": "USA", "delay": 1},
        ["OLD_SIMULATION"],
        bank,
    )
    assert any(tag == "FIX_OLD_SIM_REFRESH" for tag, _, _ in old_muts)

    old_corr_muts = build_failure_repair_mutations(
        "rank(close)",
        {"region": "USA", "delay": 1},
        ["OLD_SIMULATION", "PROD_CORRELATION"],
        bank,
    )
    assert not any(tag == "FIX_OLD_SIM_REFRESH" for tag, _, _ in old_corr_muts)


def test_p509_evq_enqueue_delta_and_d0_backfill(tmp_path: Path) -> None:
    cands = generate_usa_d0_candidates(limit=18)
    fnd_opt = [c for c in cands if c.get("theme") in ("fundamental", "option")]
    assert len(fnd_opt) == 12
    assert all("ts_backfill(" in str(c["expression"]) for c in fnd_opt)

    q = SQLiteEVPriorityQueue(tmp_path / "evq.db")
    try:
        items = [{"expression": "rank(close)", "region": "USA", "delay": 0}]
        first = q.enqueue_batch(items)
        second = q.enqueue_batch(items)
        assert first == 1
        assert second == 0
    finally:
        q.close()


def test_p509_feedback_mult_cache_no_empty_poisoning(tmp_path: Path) -> None:
    st_file = tmp_path / "fb.json"
    st_file.write_text("{bad json", encoding="utf-8")
    assert cfe.load_symbol_feedback_multiplier("ETH/USDT", state_path=st_file) == 1.0
    st_file.write_text(
        json.dumps({"crypto": {"symbol_risk_multipliers": {"ETH/USDT": 0.8}, "vol_regime_scale": 1.0}}),
        encoding="utf-8",
    )
    assert math.isclose(cfe.load_symbol_feedback_multiplier("ETH/USDT", state_path=st_file), 0.8, rel_tol=1e-6)


def test_p509_line_auth_fail_closed_and_payload_validation() -> None:
    with patch.dict("os.environ", {"LINE_USER_ID": "U_OWNER_123"}):
        res = handle_line_text_command("狀態", user_id="")
        assert res["ok"] is False
        assert res["reason"] == "UNAUTHORIZED_LINE_USER"

    secret = "test_secret"
    body = b"[]"
    sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()
    import base64
    sig_b64 = base64.b64encode(sig).decode("ascii")
    status, payload = process_line_webhook_payload(body, sig_b64, channel_secret=secret)
    assert status == 400
    assert payload["error"] == "INVALID_JSON"
