"""Unit tests for 24/7 infinite miner continuity and fast funnel discovery."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from pathlib import Path

from worldquant_brain.canonical_ast import parse_fastexpr
from worldquant_brain.reserve_retest_engine import ReserveRetestEngine
from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel, load_compiled_kb_runtime_seeds


def test_parse_fastexpr_cached_and_consistent() -> None:
    expr = "group_rank(ts_zscore(close / vwap, 20), subindustry)"
    r1 = parse_fastexpr(expr)
    r2 = parse_fastexpr(expr)
    assert r1 is r2
    assert r1.parse_ok is True


def test_next_batch_exhausted_arms_skip_and_combinatorial_fallback_are_fast(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    funnel = TwoStageAlphaFunnel(db)
    ds_fields = {
        "fundamental6": ["fnd6_ebitda", "fnd6_sales", "fnd6_roa"],
        "pv1": ["close", "vwap", "returns"],
    }
    b1 = funnel.next_batch(ds_fields, batch_size=6)
    assert len(b1) == 6
    t0 = time.monotonic()
    b2 = funnel.next_batch(ds_fields, batch_size=6)
    elapsed = time.monotonic() - t0
    assert len(b2) == 6
    assert elapsed < 2.0


def test_load_compiled_kb_runtime_seeds_offset_reaches_beyond_24() -> None:
    all_head = load_compiled_kb_runtime_seeds(max_seeds=30, offset=0, power_pool_only=True)
    tail_slice = load_compiled_kb_runtime_seeds(max_seeds=10, offset=24, power_pool_only=True)
    if len(all_head) >= 25:
        assert tail_slice
        assert tail_slice[0] == all_head[24]


def test_reserve_retest_pop_preserves_delay_zero(tmp_path: Path) -> None:
    db = tmp_path / "vault.db"
    eng = ReserveRetestEngine(db)
    jid = eng.enqueue_job(
        expression="group_rank(ts_zscore(close, 20), industry)",
        settings={"region": "CHN", "universe": "TOP2000U", "delay": 0, "simulationMode": "FULL"},
        job_type="STAGE2_FULL_PROMOTE",
        source_alpha_id="chn_d0_test",
    )
    assert jid
    claimed = eng.pop_next_batch(batch_size=2)
    assert len(claimed) == 1
    assert claimed[0]["settings"]["delay"] == 0


def test_infinite_miner_guards_present_in_source() -> None:
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "_rotate_infinite_exploration_space" in src
    assert "_empty_dispatch_streak" in src
    assert "if not infinite:" in src
