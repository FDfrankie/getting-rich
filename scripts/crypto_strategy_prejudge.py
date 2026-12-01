"""CLI for BRAIN-style Historical Multi-Fold Pre-Judgment of Crypto Strategies (P66)."""

from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.prejudge_gate import (
    PreJudgeReport,
    build_strategy_for_profile,
    prejudge_strategy,
    write_prejudge_report,
)
from scripts.backtest_crypto_usdt_walkforward import (
    enrich_ohlcv_with_derivatives,
    fetch_binance_usdt_klines,
    fetch_funding_rate_history,
    fetch_open_interest_history,
    fetch_top_trader_ls_ratio,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="P66 Crypto Strategy Multi-Fold Pre-Judgment Gate")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--timeframes", nargs="+", default=["3m", "5m"])
    parser.add_argument("--profiles", nargs="+", default=["fib_condprob", "condprob", "institutional_router"])
    parser.add_argument("--bars-3m", type=int, default=10000)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--out-dir", default=str(ROOT / "data_persistence"))
    args = parser.parse_args()

    cache_dir = ROOT / "data_persistence" / "market_cache"
    reports: list[PreJudgeReport] = []

    btc_cache: dict[str, object] = {}
    for tf in args.timeframes:
        bars_tf = args.bars_3m if tf in ("1m", "3m") else max(2000, args.bars_3m // 2)
        btc_cache[tf] = fetch_binance_usdt_klines("BTCUSDT", tf, bars_tf, cache_dir=cache_dir)

    for sym in args.symbols:
        f_df = fetch_funding_rate_history(sym, 500, cache_dir=cache_dir)
        oi_df = fetch_open_interest_history(sym, "5m", 500, cache_dir=cache_dir)
        ls_df = fetch_top_trader_ls_ratio(sym, "15m", 500, cache_dir=cache_dir)
        for tf in args.timeframes:
            bars_tf = args.bars_3m if tf in ("1m", "3m") else max(2000, args.bars_3m // 2)
            raw_df = btc_cache[tf] if sym.upper() == "BTCUSDT" else fetch_binance_usdt_klines(sym, tf, bars_tf, cache_dir=cache_dir)
            df = enrich_ohlcv_with_derivatives(raw_df, f_df, oi_df, ls_df)
            btc_df = None if sym.upper() == "BTCUSDT" else btc_cache[tf]
            for profile in args.profiles:
                if profile == "institutional_router" and tf != "3m":
                    continue
                _, fee, slip, exec_mode = build_strategy_for_profile(profile, timeframe=tf)
                factory = lambda _p=profile, _t=tf: build_strategy_for_profile(_p, timeframe=_t)[0]
                label = f"{profile}_{tf}"
                rep = prejudge_strategy(
                    df,
                    factory,
                    strategy_name=label,
                    symbol=sym,
                    timeframe=tf,
                    fee_one_way=fee,
                    slippage_one_way=slip,
                    execution_mode=exec_mode,
                    n_folds=args.folds,
                    btc_df=btc_df,
                )
                reports.append(rep)
                print(
                    f"[PREJUDGE] {rep.symbol} {rep.timeframe} {rep.strategy_name}: "
                    f"Verdict={rep.verdict} Fitness={rep.crypto_fitness:.2f} "
                    f"Net={rep.full_net_return_pct:+.2f}% Sharpe={rep.full_sharpe:.2f} "
                    f"PF={rep.full_profit_factor:.2f} MaxDD={rep.full_max_drawdown_pct:.2f}% "
                    f"Folds+={rep.folds_positive}/{rep.folds_total}"
                )

    json_p, md_p = write_prejudge_report(reports, pathlib.Path(args.out_dir))
    print(f"[PREJUDGE] Reports written: {md_p} | {json_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
