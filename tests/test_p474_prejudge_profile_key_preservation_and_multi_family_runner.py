"""Unit tests for P474 PreJudge (symbol, strategy, timeframe) preservation and multi-family runner."""
from __future__ import annotations

import json
from pathlib import Path

from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.prejudge_gate import PreJudgeReport, write_prejudge_report
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy


def _make_report(symbol: str, strategy: str, timeframe: str, verdict: str, fitness: float = 3.0) -> PreJudgeReport:
    return PreJudgeReport(
        strategy_name=strategy,
        symbol=symbol,
        timeframe=timeframe,
        execution_mode="MAKER_ENTRY_TAKER_SL",
        full_trades=40,
        full_win_rate_pct=58.0,
        full_net_return_pct=15.0,
        full_profit_factor=1.7,
        full_sharpe=2.1,
        full_max_drawdown_pct=6.0,
        full_buy_hold_pct=-5.0,
        full_gate_passed=(verdict == "PROMOTE"),
        folds_positive=3,
        folds_total=3,
        fold_consistency=1.0,
        crypto_fitness=fitness,
        verdict=verdict,
        reasons=[],
        folds=[],
    )


def test_p474_prejudge_preserves_other_strategy_family_on_same_symbol(tmp_path: Path) -> None:
    approved = tmp_path / "approved_crypto_profiles.json"
    approved.write_text(
        json.dumps(
            {
                "profiles": [
                    {
                        "symbol": "SOLUSDT",
                        "strategy_name": "fib_condprob_15m",
                        "timeframe": "15m",
                        "verdict": "PROMOTE",
                        "crypto_fitness": 11.982,
                        "full_sharpe": 6.756,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    write_prejudge_report(
        [
            _make_report("SOLUSDT", "vol_squeeze_funding_4h", "4h", "REJECT", fitness=-0.5),
            _make_report("XRPUSDT", "vol_squeeze_funding_4h", "4h", "PROMOTE", fitness=2.98),
        ],
        tmp_path,
    )
    out = json.loads(approved.read_text(encoding="utf-8"))
    keys = [(p["symbol"], p["strategy_name"], p["timeframe"]) for p in out["profiles"]]
    assert ("SOLUSDT", "fib_condprob_15m", "15m") in keys
    assert ("XRPUSDT", "vol_squeeze_funding_4h", "4h") in keys
    assert out["profiles"][0]["symbol"] == "SOLUSDT"


def test_p474_multi_symbol_runner_instantiates_vol_squeeze_secondary_profile() -> None:
    mgr = MultiSymbolBotManager(
        symbols=["SOL/USDT"],
        secondary_profiles=[
            {"strategy": "vol_squeeze_funding_4h", "symbol": "XRPUSDT", "timeframe": "4h"}
        ],
    )
    slot_key = "XRP/USDT@4h:vol_squeeze_funding_4h"
    assert slot_key in mgr.bots
    assert isinstance(mgr.bots[slot_key].strategy, VolSqueezeFundingStrategy)
