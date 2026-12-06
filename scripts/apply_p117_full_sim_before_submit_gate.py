#!/usr/bin/env python3
"""
P117 Full-Sim-Before-Submit Gate (Drain reserve_retest_queue First)
===================================================================
Ensures that whenever recovered Quick-Sim alphas are waiting in
`reserve_retest_queue` for FULL 10Y re-simulation:
  1. `worldquant_brain/miner_service.py` prioritizes draining ALL pending
     `reserve_retest_engine` jobs first (bypassing the per-cycle `_port_budget`
     cap while `pending_count() > 0`).
  2. `flush_daily_candidates()` is automatically deferred until
     `reserve_retest_engine.pending_count() == 0`, guaranteeing that ALL
     recovered alphas finish FULL 10Y simulation under the exact same P115/P116
     5-track rules BEFORE today's daily submission slots are spent.

Idempotent. Never modifies .env or backups.
"""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _patch_miner_service(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    orig = src

    if "P117_DEFER_FLUSH_UNTIL_FULL_SIM_DONE" not in src:
        old_flush = "        flushed = client.flush_daily_candidates(max_daily_submissions=max_daily)"
        new_flush = (
            "        # P117_DEFER_FLUSH_UNTIL_FULL_SIM_DONE: Finish ALL pending FULL 10Y retests before spending daily submit quota\n"
            "        _pending_full_retests = (\n"
            "            reserve_retest_engine.pending_count()\n"
            "            if (reserve_retest_engine is not None and hasattr(reserve_retest_engine, \"pending_count\"))\n"
            "            else 0\n"
            "        )\n"
            "        if _pending_full_retests > 0:\n"
            "            print(\n"
            "                f\"[FLUSH_DEFERRED_FOR_FULL_SIM] Holding daily submit until {_pending_full_retests} pending FULL 10Y retest job(s) complete.\",\n"
            "                flush=True,\n"
            "            )\n"
            "            flushed = []\n"
            "        else:\n"
            "            flushed = client.flush_daily_candidates(max_daily_submissions=max_daily)"
        )
        if old_flush not in src:
            raise RuntimeError("Could not locate flush_daily_candidates call in miner_service.py")
        src = src.replace(old_flush, new_flush, 1)

    if "P117_PRIORITY_DRAIN_FULL_SIM" not in src:
        old_pop = "                        if not batch and reserve_retest_engine is not None and _port_dispatched_cycle < _port_budget and reserve_retest_engine.pending_count() > 0:"
        new_pop = (
            "                        # P117_PRIORITY_DRAIN_FULL_SIM: Drain all pending FULL 10Y retests immediately without _port_budget throttle\n"
            "                        if not batch and reserve_retest_engine is not None and reserve_retest_engine.pending_count() > 0:"
        )
        if old_pop not in src:
            raise RuntimeError("Could not locate reserve_retest_engine.pop_next_batch condition in miner_service.py")
        src = src.replace(old_pop, new_pop, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def main() -> int:
    changed = _patch_miner_service(ROOT / "worldquant_brain" / "miner_service.py")
    print(f"[P117] OK: miner_service_changed={changed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
