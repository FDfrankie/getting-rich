from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

from crypto_trading.position_lifecycle import PositionLifecycleMixin
from notifications import line_remote_ops


class _DummyRiskManager:
    def calculate_position_size(self, price: float, atr: float) -> dict[str, float]:
        dist = max(atr * 1.5, price * 0.01)
        return {
            "stop_loss_long": price - dist,
            "take_profit_long": price + dist * 2.0,
            "stop_loss_short": price + dist,
            "take_profit_short": max(price * 0.01, price - dist * 2.0),
        }


class _DummyBot(PositionLifecycleMixin):
    def __init__(self, side: str, entry_price: float) -> None:
        self.position = 10.0
        self.position_side = side
        self.entry_price = entry_price
        self.active_stop_loss = None
        self.active_take_profit = None
        self.partial_tp_taken = False
        self.pyramided = False
        self.pyramid_managed_stop = False
        self.pyramid_level = 0
        self._peak_favorable_px = 0.0
        self.exchange_adapter = None
        self.risk_manager = _DummyRiskManager()
        self.strategy = SimpleNamespace(
            max_stop_loss_pct=0.015,
            sl_atr_mult=1.5,
            tp_atr_mult=0.0,
            trail_atr_mult=2.0,
        )
        self.closed = False

    def _close_position(self, *args, **kwargs) -> bool:
        self.closed = True
        return True


def test_position_lifecycle_recovers_from_none_stop_loss_and_take_profit() -> None:
    bot_long = _DummyBot("LONG", 7.552)
    closed_long = bot_long._manage_open_position(
        side="LONG",
        current_price=7.64,
        bar_high=7.68,
        bar_low=7.56,
        atr=0.08,
        min_qty=0.1,
        partial_tp_mult=0.0,
        use_intrabar=True,
    )
    assert closed_long is False
    assert isinstance(bot_long.active_stop_loss, float)
    assert bot_long.active_stop_loss > 0.0
    assert bot_long.active_stop_loss < 7.552
    assert isinstance(bot_long.active_take_profit, float)
    assert bot_long._peak_favorable_px >= 7.552

    bot_short = _DummyBot("SHORT", 100.0)
    bot_short._init_or_ratchet_stops("SHORT", 100.0, 1.0)
    assert isinstance(bot_short.active_stop_loss, float)
    assert bot_short.active_stop_loss > 100.0


def test_headless_crypto_bot_flat_reset_uses_float_zero() -> None:
    src = Path("scripts/headless_crypto_bot.py").read_text(encoding="utf-8")
    assert "b.active_stop_loss = None" not in src
    assert "b.active_take_profit = None" not in src
    assert "b.active_stop_loss = 0.0" in src
    assert "b.active_take_profit = 0.0" in src


def test_line_remote_ops_collect_safe_stage_paths_filters_caches_and_tmps(tmp_path: Path) -> None:
    porcelain = "\n".join(
        [
            " M scripts/headless_crypto_bot.py",
            "?? .pytest_cache/v/cache/nodeids",
            "?? notifications/__pycache__/line_remote_ops.cpython-311.pyc",
            "?? data_persistence/status.tmp",
            "?? data_persistence/status.json.tmp.1234",
            "?? _staging/install_p418_test.py",
            " M .env",
            " M state.sqlite3",
            " M crypto_trading/position_lifecycle.py",
        ]
    )
    safe = line_remote_ops._collect_safe_stage_paths(tmp_path, porcelain)
    assert safe == [
        "scripts/headless_crypto_bot.py",
        "crypto_trading/position_lifecycle.py",
    ]


def test_line_remote_ops_auto_git_commit_chunks_large_path_lists(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / ".git").mkdir()
    porcelain_lines = [f" M dir_{i:03d}/sub_module_long_filename_{i:03d}_payload.py" for i in range(120)]
    add_calls: list[list[str]] = []

    def _fake_run(cmd, cwd=None, capture_output=True, text=True, timeout=None):
        sub = cmd[1] if len(cmd) > 1 else ""
        if sub == "status":
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(porcelain_lines) + "\n", stderr="")
        if sub == "add":
            paths = list(cmd[3:])
            add_calls.append(paths)
            assert len(paths) <= 40
            assert sum(len(p) + 3 for p in paths) <= 4200
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if sub == "diff":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
        if sub == "commit":
            return subprocess.CompletedProcess(cmd, 0, stdout="[main abc1234] ok", stderr="")
        if sub == "push":
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if sub == "rev-parse":
            return subprocess.CompletedProcess(cmd, 0, stdout="abc1234\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(line_remote_ops.subprocess, "run", _fake_run)
    res = line_remote_ops.auto_git_commit_and_push(tmp_path, "install_p418_test.py")
    assert res["ok"] is True
    assert len(add_calls) >= 3
    assert sum(len(c) for c in add_calls) == 120


def test_line_remote_ops_pytest_prefers_exact_patch_test_file(tmp_path: Path) -> None:
    staging = tmp_path / "_staging"
    tests_dir = tmp_path / "tests"
    staging.mkdir(parents=True)
    tests_dir.mkdir(parents=True)

    installer = staging / "install_p999_beta.py"
    installer.write_text("import sys\nprint('ok')\n", encoding="utf-8", newline="\n")
    (tests_dir / "test_p999_alpha.py").write_text("def test_fail():\n    assert False\n", encoding="utf-8", newline="\n")
    (tests_dir / "test_p999_beta.py").write_text("def test_pass():\n    assert True\n", encoding="utf-8", newline="\n")

    res = line_remote_ops.run_whitelisted_installer(tmp_path, installer)
    assert res["ok"] is True
    assert "1 passed" in str(res.get("test_summary") or "")
