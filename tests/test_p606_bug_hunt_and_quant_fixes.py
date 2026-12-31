from __future__ import annotations

import ast
import io
import json
import sqlite3
import threading
import tokenize
from pathlib import Path
from unittest.mock import MagicMock

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.testnet_client import BinanceTestnetClient
from notifications import line_bot_handler
from observability.pnl_attribution import compute_five_factor_pnl_attribution
from worldquant_brain import alpha_vault, consultant_rules, multi_sim_client
from worldquant_brain.brain_client import BrainClient


def test_p606_p0_imports_and_symbols() -> None:
    assert hasattr(alpha_vault, "is_transient_sqlite_error")
    assert hasattr(alpha_vault, "_logger")
    assert hasattr(multi_sim_client, "Path")
    assert hasattr(consultant_rules, "timedelta")

    lap_src = Path("worldquant_brain/local_alpha_prescreener.py").read_text(encoding="utf-8")
    assert "X_raw[cut:]" not in lap_src
    assert "for r in rows[cut:]" in lap_src

    loader_src = Path("worldquant_brain/ai_tuned_pool_loader.py").read_text(encoding="utf-8")
    assert "from worldquant_brain.underutilized_free_track import _load_empirical_dead_datasets" in loader_src
    assert "from worldquant_brain.alpha_factory_v2 import _load_empirical_dead_datasets" not in loader_src

    tr_src = Path("web_ui/telemetry_reader.py").read_text(encoding="utf-8")
    assert "MASTER_30_PYRAMID_BLUEPRINT" in tr_src
    assert "from worldquant_brain.consultant_rules import MASTER_PYRAMID_BLUEPRINT" not in tr_src

    pm_src = Path("worldquant_brain/post_mortem_repair.py").read_text(encoding="utf-8")
    assert '" _pm_ecf_m"' not in pm_src
    assert "from worldquant_brain.alpha_miner import extract_expression_skeleton" in pm_src


def test_p606_multi_symbol_seed_external_positions_accepts_mapping() -> None:
    mgr = MultiSymbolBotManager.__new__(MultiSymbolBotManager)
    mgr.bots = {}
    mgr.external_positions_notional = {}
    out = mgr.seed_external_positions_from_remote(
        [{"symbol": "SOL/USDT:USDT", "side": "LONG", "contracts": 2.0, "markPrice": 150.0}]
    )
    assert out
    assert any("SOL" in k for k in out)


def test_p606_line_bot_handler_keys_and_regular_count(tmp_path: Path) -> None:
    lines = line_bot_handler._format_today_submissions_lines(
        {"items": [], "daily_cap": 1, "count": 2, "regular_count": 0, "quota_exhausted": False}
    )
    assert lines
    assert "剩餘配額 1 支" in lines[0]

    src = Path("notifications/line_bot_handler.py").read_text(encoding="utf-8")
    assert '_ed_is_sub.get("mean_bps")' in src
    assert '_l3_strats = l3_sh.get("strategies")' in src


def test_p606_submit_api_corr_word_match_and_already_submitted_and_sc_cache() -> None:
    sa_src = Path("worldquant_brain/submit_api.py").read_text(encoding="utf-8")
    assert '("CORR" in err_txt)' not in sa_src
    assert '("PROD_CORR" in err_txt)' in sa_src
    assert 'str(data.get("status") or "").strip().upper() in ("ACTIVE", "SUBMITTED")' in sa_src
    assert "_cached_local_sc: dict[tuple[str, int, float], dict[str, Any]] = {}" in sa_src

    c = BrainClient(email="t@e.com", password="s")
    c.authenticated = True
    c.authenticate = lambda *a, **kw: True
    c.session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {"id": "A_SUB_1", "status": "ACTIVE", "is": {"sharpe": 1.0}}
    c.session.get.return_value = resp
    out = c.verify_alpha_for_submission("A_SUB_1")
    assert out["passed"] is False
    assert any("ALREADY_SUBMITTED" in r for r in (out.get("reasons") or []))


def test_p606_testnet_client_timeout_and_lock() -> None:
    cli = BinanceTestnetClient(api_key="", api_secret="")
    assert isinstance(getattr(cli, "_exchange_lock", None), (type(threading.Lock()), type(threading.RLock())))
    src = Path("crypto_trading/testnet_client.py").read_text(encoding="utf-8")
    assert '"timeout": int(os.getenv("BINANCE_TESTNET_TIMEOUT_MS", "8000") or 8000)' in src
    assert "with self._exchange_lock:" in src


def test_p606_pnl_attribution_exposes_raw_beta_and_capped_flag(tmp_path: Path) -> None:
    db_p = tmp_path / "sys.db"
    with sqlite3.connect(db_p) as conn:
        conn.execute(
            "CREATE TABLE trade_logs (id INTEGER PRIMARY KEY, timestamp TEXT, symbol TEXT, side TEXT, "
            "action TEXT, price REAL, amount REAL, pnl REAL, fee REAL, strategy TEXT, reason TEXT)"
        )
        conn.execute(
            "INSERT INTO trade_logs (timestamp, symbol, side, action, price, amount, pnl, fee, strategy, reason) "
            "VALUES ('2026-12-29T10:00:00Z', 'ETH/USDT', 'SHORT', 'CLOSE', 3000.0, 1.0, 20.0, 0.5, 'vt', 'CLOSE')"
        )
        conn.commit()
    res = compute_five_factor_pnl_attribution(db_p)
    cum = res.get("cumulative") or {}
    assert "directional_beta_raw_usdt" in cum
    assert "beta_capped" in cum
    assert cum["additivity_error_usdt"] == 0.0


def test_p606_modified_python_hygiene() -> None:
    rels = (
        "worldquant_brain/alpha_vault.py",
        "worldquant_brain/multi_sim_client.py",
        "crypto_trading/multi_symbol_runner.py",
        "worldquant_brain/consultant_rules.py",
        "worldquant_brain/local_alpha_prescreener.py",
        "worldquant_brain/ai_tuned_pool_loader.py",
        "worldquant_brain/post_mortem_repair.py",
        "worldquant_brain/submit_api.py",
        "notifications/line_bot_handler.py",
        "crypto_trading/testnet_client.py",
        "quant_core/continuous_feedback_engine.py",
        "worldquant_brain/ai_tuned_triage_index.py",
        "web_ui/telemetry_reader.py",
        "observability/pnl_attribution.py",
    )
    for rel in rels:
        raw = Path(rel).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}"
        assert b"\r\n" not in raw, f"CRLF in {rel}"
        txt = raw.decode("utf-8")
        cmts = [
            tok.start[0]
            for tok in tokenize.generate_tokens(io.StringIO(txt).readline)
            if tok.type == tokenize.COMMENT and not (tok.start[0] == 1 and tok.string.startswith("#!"))
        ]
        assert not cmts, f"Comments in {rel}: {cmts[:5]}"
        bare = [n.lineno for n in ast.walk(ast.parse(txt)) if isinstance(n, ast.ExceptHandler) and n.type is None]
        assert not bare, f"Bare except in {rel}: {bare[:5]}"
