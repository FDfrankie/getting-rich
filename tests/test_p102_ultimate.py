"""P102 Ultimate Convergence regression tests (100% offline)."""
from __future__ import annotations

import numpy as np
import pytest

from data_persistence.state_paths import is_cloud_synced_path
from portfolio.multi_engine_allocator import optimize_multi_engine_portfolio
from worldquant_brain.consultant_rules import MASTER_30_PYRAMID_BLUEPRINT, count_expression_operators
from worldquant_brain.reserve_retest_engine import UNIVERSAL_CROSS_REGION_FIELDS, _strip_ts_backfill_balanced


def test_pyramid_blueprint_requires_official_three_alphas() -> None:
    assert MASTER_30_PYRAMID_BLUEPRINT
    assert all(v >= 3 for v in MASTER_30_PYRAMID_BLUEPRINT.values())


def test_operator_count_includes_infix_arithmetic() -> None:
    assert count_expression_operators("rank(close) + rank(volume)") >= 3


def test_strip_ts_backfill_balanced_nested_parens() -> None:
    expr = "rank(ts_backfill(ts_delta(close, 5), 20)) + close"
    assert _strip_ts_backfill_balanced(expr) == "rank(ts_delta(close, 5)) + close"
    assert "close" in UNIVERSAL_CROSS_REGION_FIELDS


def test_multi_engine_allocator_respects_low_cap_and_negative_returns() -> None:
    neg = {"a": np.full(100, -0.002), "b": np.full(100, -0.001)}
    st = optimize_multi_engine_portfolio(neg, max_gross_leverage=0.05)
    assert st.gross_leverage == 0.0


def test_cloud_synced_path_detection() -> None:
    assert is_cloud_synced_path(r"G:\My Drive\quant\alpha.db") is True
    assert is_cloud_synced_path(r"C:\quant_envs\state\alpha_vault.db") is False
