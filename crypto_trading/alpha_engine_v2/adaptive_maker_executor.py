from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

ACTION_POST_ONLY_BBO = "POST_ONLY_BBO"
ACTION_REPEG = "REPEG_CHASE"
ACTION_IOC_LIMIT = "IOC_LIMIT"
ACTION_HOLD = "HOLD"
ACTION_CANCEL = "CANCEL"


def _finite(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def _safe_int(val: Any, default: int = 0) -> int:
    fv = _finite(val, float(default))
    return max(0, int(fv)) if math.isfinite(fv) else max(0, int(default))


@dataclass(frozen=True)
class AdaptiveMakerConfig:
    repeg_spread_mult: float = 0.35
    repeg_min_bps: float = 3.0
    max_repegs: int = 2
    ioc_max_slippage_bps: float = 6.0
    high_conviction_signal_min: float = 0.65
    order_ttl_sec: float = 90.0
    enable_ioc_fallback: bool = True
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0


@dataclass(frozen=True)
class AdaptiveMakerDecision:
    stage: int
    action: str
    limit_price: float
    post_only: bool
    time_in_force: str
    drift_bps: float
    repeg_threshold_bps: float
    slippage_bps_vs_arrival: float
    reason: str


class AdaptiveMakerExecutor:
    def __init__(self, config: AdaptiveMakerConfig | None = None) -> None:
        self.config = config or AdaptiveMakerConfig()

    def evaluate_order_stage(
        self,
        order_state: Mapping[str, Any] | None,
        *,
        bid: float,
        ask: float,
        signal_strength: float = 0.0,
        elapsed_sec: float = 0.0,
        reduce_only: bool = False,
        is_stop_loss: bool = False,
        live_order_entry_approved: bool = False,
        venue: str = "BINANCE_TESTNET",
    ) -> AdaptiveMakerDecision:
        b = _finite(bid, 0.0)
        a = _finite(ask, 0.0)
        if b <= 0.0 or a <= 0.0 or a < b:
            return AdaptiveMakerDecision(0, ACTION_CANCEL, 0.0, False, "GTX", 0.0, 0.0, 0.0, "INVALID_BOOK")
        mid = 0.5 * (b + a)
        spread_bps = ((a - b) / mid) * 10000.0
        repeg_thr_bps = max(self.config.repeg_min_bps, self.config.repeg_spread_mult * spread_bps)

        st = order_state if isinstance(order_state, Mapping) else {}
        side = str(st.get("side") or "BUY").strip().upper()
        if side not in ("BUY", "SELL"):
            return AdaptiveMakerDecision(0, ACTION_CANCEL, 0.0, False, "GTX", 0.0, round(repeg_thr_bps, 4), 0.0, "INVALID_SIDE")

        bbo_px = b if side == "BUY" else a
        working_px = _finite(st.get("limit_price"), 0.0)
        arrival_mid = _finite(st.get("arrival_mid"), 0.0)
        if arrival_mid <= 0.0:
            arrival_mid = mid
        repegs = _safe_int(st.get("replaces_count"), 0)
        sig = _finite(signal_strength, 0.0)
        elapsed = max(0.0, _finite(elapsed_sec, 0.0))

        if working_px <= 0.0 or str(st.get("status") or "INIT").upper() == "INIT":
            slip_bps = ((bbo_px - arrival_mid) / arrival_mid * 10000.0) * (1.0 if side == "BUY" else -1.0)
            return AdaptiveMakerDecision(
                1,
                ACTION_POST_ONLY_BBO,
                round(bbo_px, 8),
                True,
                "GTX",
                0.0,
                round(repeg_thr_bps, 4),
                round(slip_bps, 4),
                "STAGE1_INITIAL_BBO",
            )

        if side == "BUY":
            drift_bps = ((bbo_px - working_px) / max(working_px, 1e-12)) * 10000.0
            cross_px = a
            ioc_cap_px = arrival_mid * (1.0 + self.config.ioc_max_slippage_bps / 10000.0)
            cross_slip_bps = ((cross_px - arrival_mid) / arrival_mid) * 10000.0
        else:
            drift_bps = ((working_px - bbo_px) / max(working_px, 1e-12)) * 10000.0
            cross_px = b
            ioc_cap_px = arrival_mid * (1.0 - self.config.ioc_max_slippage_bps / 10000.0)
            cross_slip_bps = ((arrival_mid - cross_px) / arrival_mid) * 10000.0

        sig_aligned = (side == "BUY" and sig >= 0.0) or (side == "SELL" and sig <= 0.0)
        if drift_bps > repeg_thr_bps and repegs < self.config.max_repegs and (sig_aligned or reduce_only or is_stop_loss):
            repeg_slip = ((bbo_px - arrival_mid) / arrival_mid * 10000.0) * (1.0 if side == "BUY" else -1.0)
            return AdaptiveMakerDecision(
                2,
                ACTION_REPEG,
                round(bbo_px, 8),
                True,
                "GTX",
                round(drift_bps, 4),
                round(repeg_thr_bps, 4),
                round(repeg_slip, 4),
                f"STAGE2_REPEG_{repegs + 1}",
            )

        stage2_exhausted = (repegs >= self.config.max_repegs and drift_bps > repeg_thr_bps) or (elapsed >= self.config.order_ttl_sec)
        urgent = bool(reduce_only or is_stop_loss or abs(sig) >= self.config.high_conviction_signal_min)
        venue_u = str(venue or "BINANCE_TESTNET").strip().upper()
        ioc_permitted = (
            self.config.enable_ioc_fallback
            and (not live_order_entry_approved)
            and venue_u != "BITUNIX_LIVE"
        )
        if stage2_exhausted and urgent and ioc_permitted:
            if cross_slip_bps <= self.config.ioc_max_slippage_bps:
                exec_px = min(cross_px, ioc_cap_px) if side == "BUY" else max(cross_px, ioc_cap_px)
                return AdaptiveMakerDecision(
                    3,
                    ACTION_IOC_LIMIT,
                    round(exec_px, 8),
                    False,
                    "IOC",
                    round(drift_bps, 4),
                    round(repeg_thr_bps, 4),
                    round(cross_slip_bps, 4),
                    "STAGE3_CONTROLLED_IOC_LIMIT",
                )
            return AdaptiveMakerDecision(
                3,
                ACTION_CANCEL,
                0.0,
                False,
                "IOC",
                round(drift_bps, 4),
                round(repeg_thr_bps, 4),
                round(cross_slip_bps, 4),
                "STAGE3_IOC_SLIPPAGE_CAP_EXCEEDED",
            )

        if elapsed >= self.config.order_ttl_sec:
            return AdaptiveMakerDecision(
                2,
                ACTION_CANCEL,
                0.0,
                True,
                "GTX",
                round(drift_bps, 4),
                round(repeg_thr_bps, 4),
                0.0,
                "TTL_EXPIRED_CANCEL",
            )

        return AdaptiveMakerDecision(
            1,
            ACTION_HOLD,
            round(working_px, 8),
            True,
            "GTX",
            round(drift_bps, 4),
            round(repeg_thr_bps, 4),
            0.0,
            "PASSIVE_HOLD",
        )


def simulate_adaptive_vs_deadhang(
    price_paths_bps: Sequence[Sequence[float]],
    *,
    spread_bps: float = 2.0,
    signal_strengths: Sequence[float] | None = None,
    config: AdaptiveMakerConfig | None = None,
) -> dict[str, Any]:
    cfg = config or AdaptiveMakerConfig()
    exe = AdaptiveMakerExecutor(cfg)
    n = len(price_paths_bps)
    if n == 0:
        return {"ok": False, "error": "empty_paths"}

    def _run(mode: str) -> dict[str, Any]:
        fills = 0
        maker_fills = 0
        ioc_fills = 0
        is_bps_list: list[float] = []
        missed_cost_bps = 0.0
        for idx, path in enumerate(price_paths_bps):
            if not path:
                continue
            arr_mid = 100.0
            half_sp = (spread_bps / 10000.0) * 0.5 * arr_mid
            working_px = arr_mid - half_sp
            repegs = 0
            filled = False
            is_maker = True
            fill_px = working_px
            sig = float(signal_strengths[idx]) if (signal_strengths is not None and idx < len(signal_strengths)) else 0.70
            for step, move_bps in enumerate(path):
                mid = arr_mid * (1.0 + _finite(move_bps, 0.0) / 10000.0)
                bid = mid - half_sp
                ask = mid + half_sp
                if ask <= working_px or mid < working_px:
                    filled = True
                    fill_px = working_px
                    is_maker = True
                    break
                if mode == "adaptive":
                    dec = exe.evaluate_order_stage(
                        {
                            "side": "BUY",
                            "status": "WORKING",
                            "limit_price": working_px,
                            "arrival_mid": arr_mid,
                            "replaces_count": repegs,
                        },
                        bid=bid,
                        ask=ask,
                        signal_strength=sig,
                        elapsed_sec=(step + 1) * 30.0,
                        live_order_entry_approved=False,
                        venue="BINANCE_TESTNET",
                    )
                    if dec.action == ACTION_REPEG:
                        working_px = dec.limit_price
                        repegs += 1
                    elif dec.action == ACTION_IOC_LIMIT:
                        filled = True
                        fill_px = dec.limit_price
                        is_maker = False
                        break
                    elif dec.action == ACTION_CANCEL:
                        break
            if filled:
                fills += 1
                fee_bps = cfg.maker_fee_bps if is_maker else cfg.taker_fee_bps
                if is_maker:
                    maker_fills += 1
                else:
                    ioc_fills += 1
                is_bps = ((fill_px - arr_mid) / arr_mid) * 10000.0 + fee_bps
                is_bps_list.append(is_bps)
            else:
                missed_cost_bps += max(0.0, _finite(path[-1], 0.0))
        fill_rate = fills / float(n)
        maker_ratio = (maker_fills / float(fills)) if fills > 0 else 0.0
        mean_is = (sum(is_bps_list) / float(len(is_bps_list))) if is_bps_list else 0.0
        return {
            "orders": n,
            "fills": fills,
            "fill_rate_pct": round(fill_rate * 100.0, 2),
            "maker_fills": maker_fills,
            "ioc_fills": ioc_fills,
            "maker_ratio_pct": round(maker_ratio * 100.0, 2),
            "mean_is_bps": round(mean_is, 3),
            "total_missed_alpha_bps": round(missed_cost_bps, 2),
            "avg_missed_alpha_bps": round(missed_cost_bps / float(n), 3),
        }

    return {
        "ok": True,
        "deadhang_post_only": _run("deadhang"),
        "adaptive_3stage": _run("adaptive"),
    }
