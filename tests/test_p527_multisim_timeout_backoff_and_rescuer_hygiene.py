from pathlib import Path

from worldquant_brain.multi_sim_client import _has_full_item, _resolve_default_batch_timeout
from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations


def test_p527_resolve_default_batch_timeout_scales_large_quick_and_heavy_regions(monkeypatch):
    monkeypatch.delenv("BRAIN_QUICK_SIM_TIMEOUT_SEC", raising=False)
    small_usa_quick = [
        {"expression": f"rank(close) + {i}", "stage": "STAGE1", "settings": {"region": "USA", "simulationMode": "QUICK", "testPeriod": "P1Y"}}
        for i in range(5)
    ]
    assert not _has_full_item(small_usa_quick)
    assert _resolve_default_batch_timeout(small_usa_quick) == 180.0

    large_usa_quick = [
        {"expression": f"rank(close) + {i}", "stage": "STAGE1", "settings": {"region": "USA", "simulationMode": "QUICK", "testPeriod": "P1Y"}}
        for i in range(10)
    ]
    assert _resolve_default_batch_timeout(large_usa_quick) == 240.0

    heavy_glb_quick = [
        {"expression": "rank(close)", "stage": "STAGE1", "settings": {"region": "GLB", "simulationMode": "QUICK", "testPeriod": "P1Y"}}
    ]
    assert _resolve_default_batch_timeout(heavy_glb_quick) == 300.0

    full_batch = [
        {"expression": "rank(close)", "stage": "STAGE2_FULL_PROMOTE", "settings": {"region": "USA", "simulationMode": "FULL", "testPeriod": "P0Y0M"}}
    ]
    assert _resolve_default_batch_timeout(full_batch) == 360.0

    monkeypatch.setenv("BRAIN_QUICK_SIM_TIMEOUT_SEC", "210")
    assert _resolve_default_batch_timeout(large_usa_quick) == 210.0


def test_p527_miner_service_timeout_backoff_and_overflow_queue_wired():
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert '_timeout_backoff: dict[str, int] = {"remaining": 0, "cap": max(4, min(6, eff_batch))}' in src
    assert "_overflow_batches: list[list[dict[str, Any]]] = []" in src
    assert '"MULTI_SIM_TIMEOUT" in str(r.get("error") or r.get("status") or "").upper()' in src
    assert '_timeout_backoff["remaining"] = 4' in src
    assert "batch: list[dict[str, Any]] = _overflow_batches.pop(0) if _overflow_batches else []" in src
    assert 'if _timeout_backoff["remaining"] > 0 and len(batch) > _timeout_backoff["cap"]:' in src
    assert "_overflow_batches.append(_rem_ov)" in src


def test_p527_near_miss_rescuer_guards_fe20_tvr_wrappers_and_corr_target():
    wrapped_expr = "ts_target_tvr_decay(rank(close / adv20), lambda_min=0, lambda_max=1, target_tvr=0.15)"
    muts = build_near_miss_rescue_mutations(
        wrapped_expr,
        sharpe=1.65,
        fitness=1.05,
        turnover=0.20,
        fail_reason="OLD_SIMULATION,PROD_CORRELATION,CLUSTER_TEST,LOW_DURATION,IS_LADDER_SHARPE",
        region="USA",
        current_neutralization="SUBINDUSTRY",
    )
    by_strat = {m["strategy"]: m for m in muts}
    assert "old_sim_fresh_decorr_resim" in by_strat
    assert not by_strat["old_sim_fresh_decorr_resim"]["expression"].startswith("ts_decay_linear(")
    assert "corr_cluster_stat_decay8" in by_strat
    assert not by_strat["corr_cluster_stat_decay8"]["expression"].startswith("ts_decay_linear(")
    assert "corr_tsreg_5d_decay6" not in by_strat
    assert "low_duration_decay12" in by_strat
    assert not by_strat["low_duration_decay12"]["expression"].startswith("ts_decay_linear(")
    assert "is_ladder_stabilize_decay10" in by_strat
    assert "ts_decay_linear(" not in by_strat["is_ladder_stabilize_decay10"]["expression"]

    ret_expr = "ts_zscore(rank(returns) - rank(vwap / close), 20)"
    muts_ret = build_near_miss_rescue_mutations(
        ret_expr,
        sharpe=1.70,
        fitness=1.10,
        turnover=0.18,
        fail_reason="PROD_CORRELATION",
        region="USA",
        current_neutralization="SUBINDUSTRY",
    )
    cb = next(m for m in muts_ret if m["strategy"] == "corr_breaker_vneut")
    assert "rank(ts_mean(returns, 20))" in cb["expression"]
