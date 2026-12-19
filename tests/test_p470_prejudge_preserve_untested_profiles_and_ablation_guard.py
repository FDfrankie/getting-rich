from __future__ import annotations

import json
from pathlib import Path

from crypto_trading.prejudge_gate import PreJudgeReport, write_prejudge_report


def _sample_report(symbol: str, strategy: str, verdict: str) -> PreJudgeReport:
    return PreJudgeReport(
        strategy_name=strategy,
        symbol=symbol,
        timeframe="15m",
        execution_mode="MAKER_ENTRY_TAKER_SL",
        full_trades=25,
        full_win_rate_pct=60.0,
        full_net_return_pct=10.5,
        full_profit_factor=2.0,
        full_sharpe=5.2,
        full_max_drawdown_pct=5.0,
        full_buy_hold_pct=-10.0,
        full_gate_passed=(verdict == "PROMOTE"),
        folds_positive=3,
        folds_total=3,
        fold_consistency=1.0,
        crypto_fitness=9.5,
        verdict=verdict,
        reasons=[],
        folds=[],
    )


def test_write_prejudge_report_preserves_untested_symbols_by_default(tmp_path: Path) -> None:
    approved = tmp_path / "approved_crypto_profiles.json"
    approved.write_text(
        json.dumps(
            {
                "profiles": [
                    {"symbol": "LINKUSDT", "strategy_name": "condprob_15m", "verdict": "PROMOTE"},
                    {"symbol": "ETHUSDT", "strategy_name": "cta_trend_4h", "verdict": "PROMOTE"},
                ]
            }
        ),
        encoding="utf-8",
    )
    write_prejudge_report(
        [
            _sample_report("SOLUSDT", "fib_condprob_15m", "PROMOTE"),
            _sample_report("ETHUSDT", "cta_trend_4h", "REJECT"),
        ],
        tmp_path,
    )
    out = json.loads(approved.read_text(encoding="utf-8"))
    syms = {p["symbol"] for p in out["profiles"]}
    assert syms == {"SOLUSDT", "LINKUSDT"}


def test_write_prejudge_report_no_write_approved_leaves_live_profiles_untouched(tmp_path: Path) -> None:
    approved = tmp_path / "approved_crypto_profiles.json"
    original = {"profiles": [{"symbol": "BTCUSDT", "strategy_name": "cta_trend_4h", "verdict": "PROMOTE"}]}
    approved.write_text(json.dumps(original), encoding="utf-8")
    write_prejudge_report(
        [_sample_report("SOLUSDT", "fib_condprob_15m", "PROMOTE")],
        tmp_path,
        write_approved_profiles=False,
    )
    assert json.loads(approved.read_text(encoding="utf-8")) == original
