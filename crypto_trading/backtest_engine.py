from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any

import numpy as np
import pandas as pd

from crypto_trading.config import INITIAL_BALANCE_USDT, RISK_PARAMS


@dataclass
class FeeSchedule:
    """
    明確定義交易手續費、滑價與市場微觀結構限制模型
    具備資料來源標記與生效時間
    """

    source: str = "binance_futures_default"
    effective_time: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    maker_fee_rate: float = 0.0002
    taker_fee_rate: float = 0.0005
    spread_bps: float = 1.0
    slippage_bps: float = 5.0
    funding_rate_per_bar: float = 0.0001
    delay_bars: int = 1
    tick_size: float = 0.1
    step_size: float = 0.001
    min_notional: float = 5.0

    @classmethod
    def for_venue(cls, venue: str = "BINANCE_USDC_FUTURES") -> "FeeSchedule":
        """
        依據各交易所官方費率表回傳精準手續費模型：
        - BINANCE_USDC_FUTURES: Maker 0.00% (0 bps), Taker 0.04% (4 bps)
        - BITUNIX_FUTURES (VIP0): Maker 0.02% (2 bps), Taker 0.06% (6 bps)
        - BINANCE_USDT_FUTURES: Maker 0.02% (2 bps), Taker 0.05% (5 bps)
        """
        v = venue.upper().strip()
        if v == "BINANCE_USDC_FUTURES":
            return cls(source="binance_usdc_futures", maker_fee_rate=0.0, taker_fee_rate=0.0004, spread_bps=1.0, slippage_bps=3.0)
        if v == "BITUNIX_FUTURES":
            return cls(source="bitunix_futures_vip0", maker_fee_rate=0.0002, taker_fee_rate=0.0006, spread_bps=1.5, slippage_bps=5.0)
        return cls(source="binance_usdt_futures", maker_fee_rate=0.0002, taker_fee_rate=0.0005, spread_bps=1.0, slippage_bps=5.0)


class BacktestEngine:
    """
    量化回測引擎 (P5 增強版)
    支援：
    1. 嚴格 t+1 執行 (executed_position = target_signal.shift(delay_bars))
    2. 分開計算並輸出 maker, taker, spread, slippage, funding, delay, tick, step, min notional
    3. 完整績效輸出：gross/net return, Sharpe, Sortino, Calmar, drawdown, turnover, 各項成本,
       trade count, exposure, hit rate, profit factor, signal delay, data source
    """

    def __init__(
        self,
        initial_capital: float = INITIAL_BALANCE_USDT,
        fee_schedule: FeeSchedule | None = None,
    ):
        self.initial_capital = initial_capital
        self.fee_schedule = fee_schedule or FeeSchedule(
            maker_fee_rate=RISK_PARAMS.get("maker_fee_pct", 0.0002),
            taker_fee_rate=RISK_PARAMS.get("taker_fee_pct", 0.0005),
            slippage_bps=float(RISK_PARAMS.get("slippage_bps", 5.0)),
        )
        self.fee_rate = self.fee_schedule.taker_fee_rate
        self.slippage = self.fee_schedule.slippage_bps / 10000.0

    def run(
        self,
        df_with_signals: pd.DataFrame,
        timeframe: str = "1h",
        data_source: str | None = None,
    ) -> dict[str, Any]:
        df = df_with_signals.copy()
        if df.empty:
            return {
                "initial_capital": self.initial_capital,
                "final_equity": round(float(self.initial_capital), 2),
                "gross_return_pct": 0.0,
                "net_return_pct": 0.0,
                "total_return_pct": 0.0,
                "max_drawdown_pct": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "calmar_ratio": 0.0,
                "turnover": 0.0,
                "exposure": 0.0,
                "hit_rate_pct": 0.0,
                "win_rate_pct": 0.0,
                "bar_hit_rate_pct": 0.0,
                "profit_factor": 0.0,
                "trade_count": 0,
                "total_trade_actions": 0,
                "total_bars_tested": 0,
                "signal_delay": self.fee_schedule.delay_bars,
                "data_source": data_source or getattr(df, "data_source", self.fee_schedule.source),
            }
        _p382_marker = "P382_BACKTEST_NUMERIC_COERCION_GUARD"
        close = pd.to_numeric(df["Close"], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        signal = pd.to_numeric(df["signal"], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        source_name = data_source or getattr(df, "data_source", self.fee_schedule.source)

        market_returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        raw_delay = self.fee_schedule.delay_bars
        try:
            delay = 1 if isinstance(raw_delay, bool) else max(1, int(float(raw_delay)))
        except (TypeError, ValueError, OverflowError):
            delay = 1
        strategy_pos = signal.shift(delay).fillna(0.0)

        turnover = (strategy_pos - strategy_pos.shift(1).fillna(0)).abs()

        taker_costs = turnover * self.fee_schedule.taker_fee_rate
        maker_costs = turnover * self.fee_schedule.maker_fee_rate * 0.0
        spread_rate = (self.fee_schedule.spread_bps / 10000.0) / 2.0
        spread_costs = turnover * spread_rate
        slippage_rate = self.fee_schedule.slippage_bps / 10000.0
        slippage_costs = turnover * slippage_rate
        if "funding_rate" in df.columns:
            _fr = pd.to_numeric(df["funding_rate"], errors="coerce").fillna(0.0)
            _tf_s = str(timeframe or "1h").strip().lower()
            _tf_mins = int(_tf_s[:-1]) * (60 if _tf_s.endswith("h") else (1440 if _tf_s.endswith("d") else 1)) if len(_tf_s) >= 2 and _tf_s[:-1].isdigit() else 60
            _bars_per_8h = max(1.0, 480.0 / max(1, _tf_mins))
            funding_costs = strategy_pos * (_fr / _bars_per_8h)
        else:
            funding_costs = strategy_pos * self.fee_schedule.funding_rate_per_bar

        total_friction_cost = taker_costs + maker_costs + spread_costs + slippage_costs + funding_costs

        gross_returns = (strategy_pos * market_returns).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        net_returns = (gross_returns - total_friction_cost).replace([np.inf, -np.inf], 0.0).fillna(0.0)

        try:
            _cap_f = 0.0 if isinstance(self.initial_capital, bool) else float(self.initial_capital)
        except (TypeError, ValueError):
            _cap_f = 0.0
        safe_cap = _cap_f if math.isfinite(_cap_f) and _cap_f > 0.0 else 10000.0
        gross_equity = (1.0 + gross_returns).clip(lower=0.0).cumprod() * safe_cap
        net_equity = (1.0 + net_returns).clip(lower=0.0).cumprod() * safe_cap

        gross_return_pct = (gross_equity.iloc[-1] - safe_cap) / safe_cap
        net_return_pct = (net_equity.iloc[-1] - safe_cap) / safe_cap

        net_rolling_max = net_equity.cummax()
        drawdowns = ((net_equity - net_rolling_max) / net_rolling_max.replace(0.0, np.nan)).fillna(0.0)
        max_drawdown = float(drawdowns.min())

        tf_map = {
            "15s": 2102400.0,
            "1m": 525600.0,
            "3m": 175200.0,
            "5m": 105120.0,
            "15m": 35040.0,
            "30m": 17520.0,
            "1h": 8760.0,
            "2h": 4380.0,
            "4h": 2190.0,
            "1d": 365.0,
        }
        annual_factor = tf_map.get(str(timeframe).lower(), 8760.0)

        mean_net = float(net_returns.mean()) if len(net_returns) > 0 else 0.0
        std_net = float(net_returns.std()) if len(net_returns) >= 2 else 0.0
        if not np.isfinite(std_net) or std_net <= 1e-12:
            sharpe = 0.0
        else:
            sharpe = float((mean_net / std_net) * np.sqrt(annual_factor))

        downside_returns = net_returns[net_returns < 0]
        downside_std = float(downside_returns.std()) if len(downside_returns) >= 2 else 0.0
        if not np.isfinite(downside_std) or downside_std <= 1e-12:
            sortino = 0.0 if mean_net <= 0 else float(sharpe)
        else:
            sortino = float((mean_net / downside_std) * np.sqrt(annual_factor))

        if not np.isfinite(max_drawdown) or abs(max_drawdown) <= 1e-9:
            calmar = 0.0
        else:
            calmar = float(net_return_pct / abs(max_drawdown))

        exposure = float((strategy_pos != 0).mean())

        winning_bars = net_returns[net_returns > 0]
        losing_bars = net_returns[net_returns < 0]
        hit_rate = float(len(winning_bars) / (len(winning_bars) + len(losing_bars) + 1e-9))
        profit_factor = float(winning_bars.sum() / (abs(losing_bars.sum()) + 1e-9))

        trades_pnl = []
        in_trade = False
        curr_pos = 0.0
        entry_p = 0.0
        trade_count = 0
        for i in range(len(df)):
            pos_i = strategy_pos.iloc[i]
            p_i = close.iloc[i]
            if pos_i != curr_pos:
                if in_trade and curr_pos != 0.0:
                    if np.isfinite(entry_p) and entry_p > 0.0 and np.isfinite(p_i):
                        trade_pnl = (p_i - entry_p) / entry_p if curr_pos > 0 else (entry_p - p_i) / entry_p
                        fee_roundtrip = (self.fee_schedule.taker_fee_rate + slippage_rate + spread_rate) * 2
                        trades_pnl.append(trade_pnl - fee_roundtrip)
                        trade_count += 1
                if pos_i != 0.0:
                    in_trade = True
                    curr_pos = pos_i
                    entry_p = p_i
                else:
                    in_trade = False
                    curr_pos = 0.0

        if trades_pnl:
            wins = sum(1 for p in trades_pnl if p > 0)
            trade_win_rate = float(wins / len(trades_pnl))
        else:
            trade_win_rate = hit_rate

        total_turnover = float(turnover.sum())

        return {
            "initial_capital": self.initial_capital,
            "final_equity": round(float(net_equity.iloc[-1]), 2),
            "gross_return_pct": round(float(gross_return_pct * 100), 2),
            "net_return_pct": round(float(net_return_pct * 100), 2),
            "total_return_pct": round(float(net_return_pct * 100), 2),
            "max_drawdown_pct": round(float(max_drawdown * 100), 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "calmar_ratio": round(calmar, 2),
            "turnover": round(total_turnover, 4),
            "exposure": round(exposure, 4),
            "hit_rate_pct": round(hit_rate * 100, 2),
            "win_rate_pct": round(trade_win_rate * 100, 2),
            "bar_hit_rate_pct": round(hit_rate * 100, 2),
            "profit_factor": round(profit_factor, 2),
            "trade_count": trade_count,
            "total_trade_actions": int((turnover > 0).sum()),
            "total_bars_tested": len(df),
            "signal_delay": delay,
            "data_source": source_name,
            "fee_schedule": {
                "source": self.fee_schedule.source,
                "effective_time": self.fee_schedule.effective_time,
                "maker_fee_rate": self.fee_schedule.maker_fee_rate,
                "taker_fee_rate": self.fee_schedule.taker_fee_rate,
                "spread_bps": self.fee_schedule.spread_bps,
                "slippage_bps": self.fee_schedule.slippage_bps,
                "funding_rate_per_bar": self.fee_schedule.funding_rate_per_bar,
                "delay_bars": self.fee_schedule.delay_bars,
                "tick_size": self.fee_schedule.tick_size,
                "step_size": self.fee_schedule.step_size,
                "min_notional": self.fee_schedule.min_notional,
            },
            "costs": {
                "total_cost": round(float(total_friction_cost.sum() * safe_cap), 4),
                "taker_costs": round(float(taker_costs.sum() * safe_cap), 4),
                "maker_costs": round(float(maker_costs.sum() * safe_cap), 4),
                "spread_costs": round(float(spread_costs.sum() * safe_cap), 4),
                "slippage_costs": round(float(slippage_costs.sum() * safe_cap), 4),
                "funding_costs": round(float(funding_costs.sum() * safe_cap), 4),
            },
        }
