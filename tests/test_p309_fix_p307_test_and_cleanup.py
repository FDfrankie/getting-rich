#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from worldquant_brain.daily_candidate_selector import _is_pool_safe_for_reserve


def test_p307_test_file_uses_simplenamespace_and_no_stale_staging() -> None:
    root = Path(__file__).resolve().parent.parent
    p307_test = root / "tests" / "test_p307_selector_and_order_param_hardening.py"
    assert p307_test.is_file()
    src = p307_test.read_text(encoding="utf-8")
    assert "SimpleNamespace(submission_utility=1.5)" in src
    assert not (root / "_staging" / "install_p307_selector_and_order_param_hardening.py").exists()


def test_pool_safe_for_reserve_guards_nan_bool_and_valid() -> None:
    util = SimpleNamespace(submission_utility=1.5)
    assert _is_pool_safe_for_reserve({"self_correlation": float("nan")}, util) is False
    assert _is_pool_safe_for_reserve({"self_correlation": True}, util) is False
    assert _is_pool_safe_for_reserve({"self_correlation": 0.35}, util) is True
