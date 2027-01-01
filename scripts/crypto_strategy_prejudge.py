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
    resolve_market_cache_dir,
)


def main(argv: list[str] | None = None) -> int:
    _guard_tag = "P657_PREJUDGE_CLI_GUARD"
    parser = argparse.ArgumentParser(description="P66 Crypto Strategy Multi-Fold Pre-Judgment Gate")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    parser.add_argument("--timeframes", nargs="+", default=["3m", "5m", "4h"])
    parser.add_argument("--profiles", nargs="+", default=["fib_condprob", "condprob", "institutional_router", "cta_trend_4h", "regime_adaptive", "vol_squeeze_funding"])
    parser.add_argument("--bars-3m", type=int, default=10000)
    parser.add_argument("--bars-4h", type=int, default=4400)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--out-dir", default=str(ROOT / "data_persistence"))
    parser.add_argument("--no-write-approved", action="store_true", help="Write report only without modifying approved_crypto_profiles.json")
    parser.add_argument("--replace-all-profiles", action="store_true", help="Overwrite approved_crypto_profiles.json instead of preserving untested symbols")
    args = parser.parse_args(argv)

    bars_3m = max(200, int(args.bars_3m))
    bars_4h = max(200, int(args.bars_4h))
    n_folds = max(1, int(args.folds))

    cache_dir = resolve_market_cache_dir(ROOT)
    from crypto_trading.market_data_store import validate_cache_dir as _mds_validate_cache_dir
    _cache_check = _mds_validate_cache_dir(cache_dir)
    if not _cache_check.get("ok", True):
        print(f"[MarketDataStore] Warning: cache issues={len(_cache_check.get('issues') or [])}")
    reports: list[PreJudgeReport] = []

    def _bars_for_tf(tf_val: str) -> int:
        tf_norm = str(tf_val or "").strip().lower()
        if tf_norm == "4h":
            return bars_4h
        if tf_norm in ("1m", "3m"):
            return bars_3m
        return max(2000, bars_3m // 2)

    def _is_empty_df(frame: object) -> bool:
        if frame is None:
            return True
        if hasattr(frame, "empty"):
            try:
                return bool(frame.empty)
            except Exception:
                return True
        try:
            return len(frame) == 0
        except Exception:
            return False

    btc_cache: dict[str, object] = {}
    for tf in args.timeframes:
        tf_clean = str(tf or "").strip()
        if not tf_clean:
            continue
        bars_tf = _bars_for_tf(tf_clean)
        try:
            btc_cache[tf_clean] = fetch_binance_usdt_klines("BTCUSDT", tf_clean, bars_tf, cache_dir=cache_dir)
        except Exception as exc:
            print(f"[PREJUDGE] Warning ({_guard_tag}): BTCUSDT {tf_clean} klines fetch failed: {exc}")
            btc_cache[tf_clean] = None

    for sym_raw in args.symbols:
        sym = str(sym_raw or "").strip().upper()
        if not sym:
            continue
        try:
            f_df = fetch_funding_rate_history(sym, 500, cache_dir=cache_dir)
        except Exception as exc:
            print(f"[PREJUDGE] Warning: funding history fetch failed for {sym}: {exc}")
            f_df = None
        try:
            oi_df = fetch_open_interest_history(sym, "5m", 500, cache_dir=cache_dir)
        except Exception as exc:
            print(f"[PREJUDGE] Warning: OI history fetch failed for {sym}: {exc}")
            oi_df = None
        try:
            ls_df = fetch_top_trader_ls_ratio(sym, "15m", 500, cache_dir=cache_dir)
        except Exception as exc:
            print(f"[PREJUDGE] Warning: LS ratio fetch failed for {sym}: {exc}")
            ls_df = None
        for tf_raw in args.timeframes:
            tf = str(tf_raw or "").strip()
            tf_low = tf.lower()
            if not tf:
                continue
            bars_tf = _bars_for_tf(tf)
            if sym == "BTCUSDT":
                raw_df = btc_cache.get(tf)
            else:
                try:
                    raw_df = fetch_binance_usdt_klines(sym, tf, bars_tf, cache_dir=cache_dir)
                except Exception as exc:
                    print(f"[PREJUDGE] Skip {sym} {tf}: klines fetch failed: {exc}")
                    continue
            if _is_empty_df(raw_df):
                print(f"[PREJUDGE] Skip {sym} {tf}: empty klines dataframe")
                continue
            try:
                df = enrich_ohlcv_with_derivatives(raw_df, f_df, oi_df, ls_df)
            except Exception as exc:
                print(f"[PREJUDGE] Warning: derivative enrichment failed for {sym} {tf}: {exc}")
                df = raw_df
            btc_df = None if sym == "BTCUSDT" else btc_cache.get(tf)
            if _is_empty_df(btc_df):
                btc_df = None
            for profile in args.profiles:
                p_low = str(profile or "").strip().lower()
                if not p_low:
                    continue
                if p_low == "institutional_router" and tf_low != "3m":
                    continue
                if p_low in ("cta_trend_4h", "cta_trend", "donchian_4h", "regime_adaptive", "regime_adaptive_router") and tf_low != "4h":
                    continue
                if tf_low == "4h" and p_low not in ("cta_trend_4h", "cta_trend", "donchian_4h", "regime_adaptive", "regime_adaptive_router", "vol_squeeze_funding", "vol_squeeze"):
                    continue
                try:
                    _, fee, slip, exec_mode = build_strategy_for_profile(profile, timeframe=tf)
                    factory = lambda _p=profile, _t=tf: build_strategy_for_profile(_p, timeframe=_t)[0]
                    label = f"{profile}_{tf}" if not profile.endswith(f"_{tf}") else profile
                    rep = prejudge_strategy(
                        df,
                        factory,
                        strategy_name=label,
                        symbol=sym,
                        timeframe=tf,
                        fee_one_way=fee,
                        slippage_one_way=slip,
                        execution_mode=exec_mode,
                        n_folds=n_folds,
                        btc_df=btc_df,
                    )
                except Exception as exc:
                    print(f"[PREJUDGE] Skip {sym} {tf} {profile}: evaluation failed: {exc}")
                    continue
                reports.append(rep)
                print(
                    f"[PREJUDGE] {rep.symbol} {rep.timeframe} {rep.strategy_name}: "
                    f"Verdict={rep.verdict} Fitness={rep.crypto_fitness:.2f} "
                    f"Net={rep.full_net_return_pct:+.2f}% Sharpe={rep.full_sharpe:.2f} "
                    f"PF={rep.full_profit_factor:.2f} MaxDD={rep.full_max_drawdown_pct:.2f}% "
                    f"Folds+={rep.folds_positive}/{rep.folds_total}"
                )

    json_p, md_p = write_prejudge_report(
        reports,
        pathlib.Path(args.out_dir),
        write_approved_profiles=not bool(args.no_write_approved),
        preserve_untested_symbols=not bool(args.replace_all_profiles),
    )
    print(f"[PREJUDGE] Reports written: {md_p} | {json_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
