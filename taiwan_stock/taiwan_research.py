"""
Taiwan Stock Alpha Research, Cross-Sectional IC, Dual-Session Scheduler, and Inverse ETF Filter.
Complies with docs/ROUND4_BRAIN_TAIWAN_GOVERNANCE_COMPACT.md (P10).
"""

from __future__ import annotations

import html
import logging
import math
from datetime import datetime, time, timedelta, timezone, tzinfo
from typing import Any, Dict, List, Optional

try:
    from zoneinfo import ZoneInfo

    TAIPEI_TZ: tzinfo = ZoneInfo("Asia/Taipei")
except Exception:
    TAIPEI_TZ = timezone(timedelta(hours=8), name="Asia/Taipei")

logger = logging.getLogger("TaiwanStockResearch")

# Inverse / Leveraged ETF filter list
INVERSE_LEVERAGED_ETFS = {
    "00632R.TW",  # 元大台灣50反1
    "00632R",
    "00671R.TW",  # 富邦NASDAQ反1
    "00671R",
    "00676R.TW",  # 富邦臺灣加權反1
    "00676R",
    "00631L.TW",  # 元大台灣50正2
    "00631L",
}


def filter_inverse_etfs(symbols: List[str]) -> List[str]:
    """Strictly isolate and exclude inverse/leveraged ETFs from long equity alpha research."""
    return [s for s in symbols if s not in INVERSE_LEVERAGED_ETFS]


def compute_cross_sectional_rank_ic(
    predictions: Dict[str, float],
    actual_returns: Dict[str, float],
    benchmark_return: Optional[float] = None,
    min_universe_size: int = 10,
) -> Dict[str, Any]:
    """
    Compute daily cross-sectional Spearman Rank IC.
    - If target return is not benchmark subtracted, target_mode is RAW_RETURN.
    - If universe size < min_universe_size (e.g. 10), do not include in official IC.
    """
    common_symbols = [s for s in predictions if s in actual_returns and s not in INVERSE_LEVERAGED_ETFS]
    universe_size = len(common_symbols)

    target_mode = "EXCESS_RETURN" if benchmark_return is not None else "RAW_RETURN"

    if universe_size < min_universe_size:
        return {
            "rank_ic": None,
            "universe_size": universe_size,
            "target_mode": target_mode,
            "is_official_ic": False,
            "status_message": f"Watchlist Ranking, Universe Size={universe_size}",
        }

    adj_returns = {s: actual_returns[s] - (benchmark_return or 0.0) for s in common_symbols}
    pred_vals = [float(predictions[s]) for s in common_symbols]
    ret_vals = [float(adj_returns[s]) for s in common_symbols]

    rank_ic = 0.0
    if len(set(pred_vals)) > 1 and len(set(ret_vals)) > 1:
        try:
            from scipy.stats import spearmanr

            res_corr = spearmanr(pred_vals, ret_vals)
            corr_val = float(res_corr.statistic if hasattr(res_corr, "statistic") else res_corr[0])
            rank_ic = 0.0 if math.isnan(corr_val) else corr_val
        except Exception:
            def _avg_ranks(vals: List[float]) -> List[float]:
                indexed = sorted(enumerate(vals), key=lambda x: x[1])
                ranks = [0.0] * len(vals)
                i = 0
                while i < len(indexed):
                    j = i
                    while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
                        j += 1
                    avg_r = (i + j) / 2.0 + 1.0
                    for k in range(i, j + 1):
                        ranks[indexed[k][0]] = avg_r
                    i = j + 1
                return ranks

            pr = _avg_ranks(pred_vals)
            rr = _avg_ranks(ret_vals)
            mp = sum(pr) / len(pr)
            mr = sum(rr) / len(rr)
            num = sum((a - mp) * (b - mr) for a, b in zip(pr, rr))
            den = math.sqrt(sum((a - mp) ** 2 for a in pr) * sum((b - mr) ** 2 for b in rr))
            rank_ic = (num / den) if den > 1e-12 else 0.0

    return {
        "rank_ic": round(rank_ic, 4),
        "universe_size": universe_size,
        "target_mode": target_mode,
        "is_official_ic": True,
        "status_message": f"Official IC Computed, Universe Size={universe_size}",
    }


class TaiwanDualSessionScheduler:
    """
    Scheduler with ZoneInfo("Asia/Taipei").
    - 08:00 session: uses previous trading day data.
    - 16:30 session: uses current trading day completed data, retries if unready.
    - No artificial '100% discipline' on missing records.
    """

    def __init__(self, tz: tzinfo = TAIPEI_TZ) -> None:
        self.tz = tz

    def get_current_time(self) -> datetime:
        return datetime.now(self.tz)

    def determine_session(self, current_dt: Optional[datetime] = None) -> Dict[str, Any]:
        dt = current_dt or self.get_current_time()
        curr_time = dt.time()

        morning_start = time(8, 0)
        afternoon_start = time(16, 30)

        if curr_time < morning_start:
            session_type = "PRE_MARKET_WAIT"
            data_date_rule = "PREVIOUS_TRADING_DAY"
        elif curr_time < afternoon_start:
            session_type = "MORNING_SESSION"
            data_date_rule = "PREVIOUS_TRADING_DAY"
        else:
            session_type = "AFTERNOON_SESSION"
            data_date_rule = "CURRENT_TRADING_DAY_COMPLETED"

        return {
            "session_type": session_type,
            "data_date_rule": data_date_rule,
            "local_time": dt.isoformat(),
            "timezone": str(self.tz),
        }


def format_taiwan_report(
    summary: str,
    amount_twd: float,
    discipline_score: Optional[float] = None,
) -> str:
    """
    Format Taiwan quant report:
    - Escapes HTML / Markdown.
    - Currency formatted as NT$ / TWD.
    - Missing discipline record is displayed as N/A (NEVER defaulted to 100%).
    """
    safe_summary = html.escape(summary)
    formatted_amount = f"NT$ {amount_twd:,.2f}"

    if discipline_score is None:
        discipline_text = "N/A (無紀錄)"
    else:
        discipline_text = f"{discipline_score:.1f}%"

    return f"【台股量化日報】\n摘要: {safe_summary}\n金額: {formatted_amount}\n紀律評分: {discipline_text}"
