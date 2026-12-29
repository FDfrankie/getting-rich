from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.multi_sim_client import simulate_multi_alpha


def _load_update_aimd_concurrency():
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "update_aimd_concurrency"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict = {}
    exec(compile(mod, "<miner_service_ast>", "exec"), ns)
    return ns["update_aimd_concurrency"]


def test_p339_aimd_concurrency_recovers_fast_and_steps_down_gently() -> None:
    update_aimd_concurrency = _load_update_aimd_concurrency()
    cap, streak = update_aimd_concurrency(6, 0, hit_rate_limit=True, max_cap=10)
    assert cap == 5
    assert streak == 0

    cap, streak = update_aimd_concurrency(cap, streak, hit_rate_limit=False, max_cap=10)
    assert cap == 5 and streak == 1
    cap, streak = update_aimd_concurrency(cap, streak, hit_rate_limit=False, max_cap=10)
    assert cap == 6 and streak == 0

    cap, streak = update_aimd_concurrency(9, 1, hit_rate_limit=False, max_cap=10)
    assert cap == 10 and streak == 0


def test_p339_miner_guards_full_inflight_and_boosts_ai_tuned_cadence() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert (
        "_max_full_inflight = max(2, (dispatch_cap + 1) // 2) if dispatch_cap >= 3 else 1" in src
        or "_max_full_inflight = max(3, (dispatch_cap * 3) // 4) if dispatch_cap >= 4 else max(2, dispatch_cap - 1)" in src
        or "_max_full_inflight = max(2, min(3, dispatch_cap // 3)) if dispatch_cap >= 4 else max(1, dispatch_cap - 1)" in src
    )
    assert (
        '(_producer_rr["ai_streak"] < 2)' in src
        or '(_producer_rr["ai_streak"] < 3)' in src
        or '(_producer_rr["ai_streak"] < _p420_ai_streak_cap)' in src
    )
    assert "(_dispatched_turn % 2 == 0)" in src
    assert ("and (not _has_pending_full_promo)" in src) or ("((not _has_pending_full_promo)" in src)
    assert src.count("(_active_full_count < _max_full_inflight)") >= 4


def test_p339_multi_sim_client_has_tighter_default_poll_and_timeouts() -> None:
    sig = inspect.signature(simulate_multi_alpha)
    poll_default = sig.parameters["poll_interval"].default
    assert poll_default <= 1.5

    src = (ROOT / "worldquant_brain" / "multi_sim_client.py").read_text(encoding="utf-8")
    assert "BRAIN_QUICK_SIM_TIMEOUT_SEC" in src and "_has_full_item" in src


def test_full_promote_outranks_healer_and_survives_modulo_four_turn(tmp_path: Path) -> None:
    from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2, _sanitize_settings

    eng = AlphaFactoryV2(str(tmp_path / "vault.db"), batch_size=6)
    eng._dispatch_counter = 3
    with eng._connect() as conn:
        s_full = _sanitize_settings("IND", universe="TOP500", neut="STATISTICAL", decay=10, quick_mode=False, dataset_id="fundamental90")
        eng._enqueue_item(conn, queue_type="HEALER", expr="rank(close)", settings=s_full, priority=145.0, dataset_id="corr_rescue", source_alpha_id="H1")
        eng._enqueue_item(conn, queue_type="FULL_PROMOTE", expr="rank(-returns)", settings=s_full, priority=202.88, dataset_id="fundamental90", source_alpha_id="LLmaeY06")

    assert eng.has_pending_full_promote() is True
    cat = {"IND": {"fundamental90": ["returns", "close", "open", "high", "low", "volume"]}}
    batch = eng.next_batch(cat, batch_size=6, flush_partial_full=False, allow_full=True)
    assert batch
    assert batch[0]["_afv2_queue_type"] == "FULL_PROMOTE"
    assert batch[0]["expression"] == "rank(-returns)"
