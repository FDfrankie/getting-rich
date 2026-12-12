import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quant_core.turnover_control import (
    emit_brain_cusum_trade_when,
    hump_deadband,
    trade_when_mask,
    turnover_kink_penalty,
)
from quant_core.regime_overlay import causal_mtf_align, vol_regime_damper, vol_scaled_decay
from quant_core.pre_screen import regime_split_sharpe_gate, triple_barrier_outcomes
import verify_bundle_and_readiness as vbr


def test_p127_quant_core_cross_market_primitives():
    idx = pd.date_range("2026-01-01", periods=60, freq="4h")
    w = pd.Series([0.0, 0.03, 0.04, 0.12, 0.14, 0.0] + [0.15] * 54, index=idx)
    hw = hump_deadband(w, hump=0.05)
    assert hw.iloc[1] == 0.0 and hw.iloc[2] == 0.0
    assert hw.iloc[3] == 0.12 and hw.iloc[4] == 0.12 and hw.iloc[5] == 0.0

    # 2D BRAIN panel compatibility
    df = pd.DataFrame({"A": w, "B": -w}, index=idx)
    hdf = hump_deadband(df, hump=0.05)
    assert hdf.shape == df.shape and hdf.iloc[3]["B"] == -0.12

    assert turnover_kink_penalty(0.10) == 0.0
    assert turnover_kink_penalty(0.25) > 0.0
    assert "trade_when(abs(ts_zscore(returns, 20))" in emit_brain_cusum_trade_when("rank(close)")

    rng = np.random.default_rng(7)
    ret = pd.Series(rng.normal(0.001, 0.01, size=60), index=idx)
    sig = pd.Series(rng.normal(0.0, 1.0, size=60), index=idx)
    dec = vol_scaled_decay(sig, ret, decay_window=5, vol_window=10)
    assert len(dec) == 60 and np.isfinite(dec).all()

    damper = vol_regime_damper(ret, vol_window=10, rank_window=30, floor=0.25)
    assert (damper >= 0.25).all() and (damper <= 1.0).all()

    htf = pd.DataFrame({"trend": [1.0, -1.0, 1.0]}, index=pd.date_range("2026-01-01", periods=3, freq="1D"))
    aligned = causal_mtf_align(idx[:12], htf, shift_bars=1)
    assert pd.isna(aligned["trend"].iloc[0])

    close = pd.Series(100.0 * np.exp(ret.cumsum()), index=idx)
    vol = pd.Series(0.01, index=idx)
    tb = triple_barrier_outcomes(close, idx[5:15], vol=vol, max_horizon=5)
    assert set(tb.unique()).issubset({-1, 0, 1})

    gate = regime_split_sharpe_gate(ret, ret.rolling(5).std().bfill(), min_regime_sharpe=-10.0)
    assert gate["passed"] is True


def test_p127_unified_local_state_dir_and_readiness_gate(tmp_path: Path):
    import index_all_project_data as idxer
    import query_kb_index as qkb

    # Verify both modules share identical local state directory logic
    p1 = idxer.get_local_state_dir()
    p2 = qkb.get_local_index_path().parent
    assert p1 == p2, f"Split-brain state dir: {p1} != {p2}"

    # Verify readiness gate passes on valid structure
    for rel in (
        "AGENTS.md", "CLAUDE.md", "GEMINI.md", "docs/AI_QUANT_HOT_INDEX.md",
        "docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md",
        "docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md",
        "docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md",
        "data_persistence/kb_runtime_seeds.json", "data_persistence/crypto_kb_runtime_rules.json",
        "scripts/compile_kb_for_ai_and_runtime.py", "scripts/index_all_project_data.py", "scripts/query_kb_index.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ok\n", encoding="utf-8")
    for jrel in ("PATCH_REGISTRY.json", "PROJECT_MANIFEST.json", "data_persistence/kb_catalog_summary.json"):
        p = tmp_path / jrel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"ok": True}) + "\n", encoding="utf-8")
    res = vbr.verify_readiness(tmp_path)
    assert res["status"] == "READY", res
