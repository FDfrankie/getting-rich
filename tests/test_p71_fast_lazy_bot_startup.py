"""P71 tests: lazy-loading ML/RL strategies keeps headless_crypto_bot startup fast and dependency-light."""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_strategies_lazy_exports_preserve_backwards_compatibility():
    from crypto_trading.strategies import BaseStrategy, MomentumBreakoutStrategy

    assert BaseStrategy is not None
    assert MomentumBreakoutStrategy is not None


def test_headless_crypto_bot_import_skips_torch_and_lightgbm():
    code = (
        "import sys, scripts.headless_crypto_bot; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'lightgbm' not in sys.modules, 'lightgbm eagerly imported'; "
        "print('OK')"
    )
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"stderr={res.stderr}"
    assert "OK" in res.stdout
