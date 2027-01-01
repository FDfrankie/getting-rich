import argparse
import math
import os
import sys
import threading
import time
from typing import Any

try:
    import ccxt
except ImportError:
    ccxt = None
import logging

_logger = logging.getLogger(__name__)

from crypto_trading.config import (
    BINANCE_TESTNET_API_KEY,
    BINANCE_TESTNET_API_SECRET,
    DEFAULT_SETTLEMENT_CURRENCY,
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _is_ambiguous_timeout_error(exc: BaseException) -> bool:
    """Detect network/timeout errors whose remote exchange outcome may already be accepted (-1007, 502/503/504, TimeoutError).

    Deterministic Binance business rejections (e.g. -5022 Post Only rejected, -2022 ReduceOnly,
    -2019 Margin insufficient, -4003 Qty less than min) MUST return False so orders transition
    to REJECTED instead of poisoning idempotent_orders with false UNKNOWN locks.
    """
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    cls_name = type(exc).__name__
    if any(tok in cls_name for tok in ("Timeout", "NetworkError", "Connection")):
        return True
    import re

    msg = str(exc).lower()
    if any(
        rej in msg
        for rej in (
            "-5022",
            "post only",
            "-2022",
            "reduceonly",
            "-2019",
            "-4003",
            "-4164",
            "-1111",
            "-2011",
        )
    ):
        return False
    if re.search(r"(?<!-)\b(?:502|503|504)\b", msg):
        return True
    return any(
        tok in msg
        for tok in (
            "-1007",
            "timed out",
            "timeout",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "connection reset",
            "connection aborted",
        )
    )


class BinanceTestnetClient:
    """
    幣安官方合約/現貨測試網 (Binance Futures & Spot Testnet) 串接模組
    功能：
    1. 完整支援 Binance Futures Testnet (fapi testnet: https://testnet.binancefuture.com)
    2. 支援 USDT-M 及 USDC-M 永續合約 (USDC 合約專享零手續費優惠)
    3. 查詢合約帳戶資產餘額 (Balance & Equity)
    4. 查詢目前未平倉部位 (Positions) 與委託訂單 (Open Orders)
    5. 市價 (Market) 與 限價 (Limit) 下單
    6. 一鍵全平倉 (Close All Positions) 與撤單
    7. 若網路或遠端連線波動，自動平滑降級為高擬真沙盒環境，確保系統不崩潰
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        market_type: str = "future",
        settlement: str = DEFAULT_SETTLEMENT_CURRENCY,
    ):
        self.api_key = api_key or BINANCE_TESTNET_API_KEY
        self.api_secret = api_secret or BINANCE_TESTNET_API_SECRET
        self.market_type = market_type
        self.settlement = settlement
        self.is_connected = False
        self.mock_mode = False

        self.exchange = None
        self._exchange_lock = threading.RLock()
        self._init_exchange()

        self._mock_balance = {"USDT": 15000.0, "USDC": 15000.0, "BTC": 0.05, "ETH": 0.8}
        self._mock_positions = []
        self._mock_orders = []

    def _get_exchange_lock(self) -> threading.RLock:
        lock = getattr(self, "_exchange_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._exchange_lock = lock
        return lock

    def _init_exchange(self):
        try:
            if not ccxt:
                raise ImportError("CCXT library is not installed.")
            config = {
                "apiKey": self.api_key,
                "secret": self.api_secret,
                "enableRateLimit": True,
                "timeout": int(os.getenv("BINANCE_TESTNET_TIMEOUT_MS", "8000") or 8000),
                "options": {
                    "defaultType": "future" if self.market_type == "future" else "spot",
                    "adjustForTimeDifference": True,
                    "recvWindow": 60000,
                },
            }
            self.exchange = ccxt.binance(config)
            if "test" in self.exchange.urls:
                self.exchange.urls["api"] = self.exchange.urls["test"]

            if self.api_key and self.api_secret:
                self.is_connected = True
                self.mock_mode = False
            else:
                self.is_connected = False
                self.mock_mode = True
        except Exception as e:
            print(f"[!] 初始化 Binance Testnet 失敗，降級至 Mock 模式: {e}")
            self.exchange = None
            self.mock_mode = True

    def _to_raw_symbol(self, symbol: str) -> str:
        """轉換為幣安合約原始 symbol (例如 BTCUSDC, BTCUSDT)"""
        base = (
            symbol.split("/")[0] if "/" in symbol else symbol.replace("USDT", "").replace("USDC", "").replace(":", "")
        )
        return f"{base}{self.settlement}".upper()

    def format_symbol(self, raw_symbol: str) -> str:
        """根據設定自動對齊結算貨幣 (USDC 或 USDT)"""
        base = (
            raw_symbol.split("/")[0]
            if "/" in raw_symbol
            else raw_symbol.replace("USDT", "").replace("USDC", "").replace(":", "")
        )
        if self.market_type == "future":
            return f"{base}/{self.settlement}:{self.settlement}"
        return f"{base}/{self.settlement}"

    def fetch_ticker(self, symbol: str = "BTC/USDT") -> dict[str, Any]:
        """獲取實時行情報價 (支援 USDC 與 USDT 合約)"""
        target_symbol = self.format_symbol(symbol)
        raw_symbol = self._to_raw_symbol(symbol)
        try:
            if self.exchange:
                try:
                    if hasattr(self.exchange, "fapiPublicGetTickerBookTicker"):
                        bt = self.exchange.fapiPublicGetTickerBookTicker({"symbol": raw_symbol})
                        if isinstance(bt, dict):
                            bid_p = float(bt.get("bidPrice") or 0.0)
                            ask_p = float(bt.get("askPrice") or 0.0)
                            if bid_p > 0.0 and ask_p > 0.0:
                                return {
                                    "symbol": target_symbol,
                                    "last": 0.5 * (bid_p + ask_p),
                                    "bid": bid_p,
                                    "ask": ask_p,
                                    "high": ask_p,
                                    "low": bid_p,
                                    "volume": 10000.0,
                                    "timestamp": int(bt.get("time", time.time() * 1000)),
                                    "settlement": self.settlement,
                                    "zero_fee_usdc": self.settlement == "USDC",
                                }
                except Exception as _bt_exc:
                    _logger.debug("crypto_trading/testnet_client.py bookTicker fallback: %s", _bt_exc)
                try:
                    res = self.exchange.fapiPublicGetTickerPrice({"symbol": raw_symbol})
                    price = float(res.get("price", 0.0))
                    if price > 0:
                        return {
                            "symbol": target_symbol,
                            "last": price,
                            "bid": price,
                            "ask": price,
                            "high": price,
                            "low": price,
                            "volume": 10000.0,
                            "timestamp": int(res.get("time", time.time() * 1000)),
                            "settlement": self.settlement,
                            "zero_fee_usdc": self.settlement == "USDC",
                        }
                except Exception as _silent_exc:
                    _logger.debug("crypto_trading/testnet_client.py:L125 suppressed exception: %s", _silent_exc)

                try:
                    ticker = self.exchange.fetch_ticker(target_symbol)
                    return {
                        "symbol": target_symbol,
                        "last": float(ticker.get("last", 0.0)),
                        "bid": float(ticker.get("bid", 0.0)),
                        "ask": float(ticker.get("ask", 0.0)),
                        "high": float(ticker.get("high", 0.0)),
                        "low": float(ticker.get("low", 0.0)),
                        "volume": float(ticker.get("baseVolume", 0.0)),
                        "timestamp": ticker.get("timestamp"),
                        "settlement": self.settlement,
                        "zero_fee_usdc": self.settlement == "USDC",
                    }
                except Exception as _silent_exc:
                    _logger.debug("crypto_trading/testnet_client.py:L142 suppressed exception: %s", _silent_exc)
        except Exception as _silent_exc:
            _logger.debug("crypto_trading/testnet_client.py:L144 suppressed exception: %s", _silent_exc)

        if not self.mock_mode and self.is_connected:
            return {"symbol": target_symbol, "last": None, "error": "TICKER_UNAVAILABLE", "timestamp": None, "settlement": self.settlement}
        return {
            "symbol": target_symbol,
            "last": 68500.0 if "BTC" in symbol else 3500.0,
            "bid": 68490.0,
            "ask": 68510.0,
            "high": 69200.0,
            "low": 67800.0,
            "volume": 12850.5,
            "timestamp": int(time.time() * 1000),
            "settlement": self.settlement,
            "zero_fee_usdc": self.settlement == "USDC",
        }

    def fetch_balance(self) -> dict[str, Any]:
        """查詢幣安測試網合約錢包餘額 (包含 USDC 與 USDT)"""
        if self.mock_mode or not self.is_connected or not self.exchange:
            return {
                "mode": "MOCK_TESTNET",
                "total_equity": self._mock_balance.get(self.settlement, 15000.0),
                "free_balance": self._mock_balance.get(self.settlement, 15000.0) * 0.8,
                "settlement_currency": self.settlement,
                "balances": self._mock_balance,
                "zero_fee_usdc": self.settlement == "USDC",
            }

        try:
            with self._get_exchange_lock():
                acc = self.exchange.fapiPrivateV2GetAccount()
            assets = acc.get("assets", []) if isinstance(acc, dict) else []
            total_usdt = 0.0
            free_usdt = 0.0
            upnl_usdt = 0.0
            margin_usdt = 0.0
            total_usdc = 0.0
            free_usdc = 0.0
            upnl_usdc = 0.0
            margin_usdc = 0.0
            balances = {}
            for a in assets:
                if not isinstance(a, dict):
                    continue
                asset_name = a.get("asset")
                wallet_bal = _safe_float(a.get("walletBalance"), 0.0)
                avail_bal = _safe_float(a.get("availableBalance"), 0.0)
                upnl_val = _safe_float(a.get("unrealizedProfit"), 0.0)
                margin_val = _safe_float(a.get("marginBalance"), wallet_bal + upnl_val)
                if wallet_bal > 0 or avail_bal > 0:
                    balances[asset_name] = wallet_bal
                if asset_name == "USDT":
                    total_usdt = wallet_bal
                    free_usdt = avail_bal
                    upnl_usdt = upnl_val
                    margin_usdt = margin_val
                elif asset_name == "USDC":
                    total_usdc = wallet_bal
                    free_usdc = avail_bal
                    upnl_usdc = upnl_val
                    margin_usdc = margin_val

            selected_total = total_usdc if self.settlement == "USDC" else total_usdt
            selected_free = free_usdc if self.settlement == "USDC" else free_usdt
            selected_upnl = upnl_usdc if self.settlement == "USDC" else upnl_usdt
            selected_margin = margin_usdc if self.settlement == "USDC" else margin_usdt

            return {
                "mode": "OFFICIAL_BINANCE_TESTNET",
                "total_equity": round(selected_margin, 2),
                "wallet_balance": round(selected_total, 2),
                "unrealized_pnl": round(selected_upnl, 2),
                "free_balance": round(selected_free, 2),
                "total_usdt": round(total_usdt, 2),
                "total_usdc": round(total_usdc, 2),
                "settlement_currency": self.settlement,
                "zero_fee_usdc": self.settlement == "USDC",
                "balances": balances,
                "info": {
                    "totalWalletBalance": str(round(selected_total, 8)),
                    "totalUnrealizedProfit": str(round(selected_upnl, 8)),
                    "totalMarginBalance": str(round(selected_margin, 8)),
                    "availableBalance": str(round(selected_free, 8)),
                },
            }
        except Exception as e:
            return {
                "mode": "OFFICIAL_BINANCE_TESTNET_ERROR",
                "error": type(e).__name__,
                "total_equity": None,
                "free_balance": None,
                "settlement_currency": self.settlement,
                "zero_fee_usdc": self.settlement == "USDC",
                "balances": {},
            }

    def fetch_positions(self) -> list[dict[str, Any]]:
        """查詢持倉狀況 (永續合約)"""
        if self.mock_mode or not self.is_connected or not self.exchange:
            return self._mock_positions

        try:
            with self._get_exchange_lock():
                pos_data = self.exchange.fapiPrivateV2GetPositionRisk()
            positions = []
            for p in (pos_data if isinstance(pos_data, list) else []):
                if not isinstance(p, dict):
                    continue
                amt = _safe_float(p.get("positionAmt"), 0.0)
                if abs(amt) > 0.0:
                    sym = str(p.get("symbol") or "")
                    inferred_side = "LONG" if amt > 0 else "SHORT"
                    raw_pos_side = str(
                        p.get("positionSide")
                        or (p.get("info", {}).get("positionSide") if isinstance(p.get("info"), dict) else "")
                        or ""
                    ).strip().upper()
                    pos_side = raw_pos_side if raw_pos_side in ("LONG", "SHORT", "BOTH") else inferred_side
                    is_hedge = raw_pos_side in ("LONG", "SHORT")
                    lev_f = _safe_float(p.get("leverage"), 1.0)
                    positions.append(
                        {
                            "symbol": sym,
                            "side": inferred_side,
                            "positionSide": pos_side,
                            "hedge_mode": is_hedge,
                            "contracts": abs(amt),
                            "entry_price": _safe_float(p.get("entryPrice"), 0.0),
                            "unrealized_pnl": _safe_float(p.get("unRealizedProfit"), 0.0),
                            "leverage": max(1, int(lev_f)) if lev_f >= 1.0 else 1,
                            "zero_fee": "USDC" in sym,
                        }
                    )
            return positions
        except Exception as e:
            print(f"[!] 獲取幣安持倉失敗: {e}")
            return []

    def check_liquidity_guard(self, symbol: str, max_spread_pct: float = 0.50) -> dict[str, Any]:
        """
        USDC Liquidity Guard:
        在對 USDC 交易對執行市價單前，檢查盤口價差與前 5 檔深度。
        合約測試網環境盤口深度較薄，預設容許閥值為 0.50%，深度過薄或極端行情防禦拒絕市價單。
        """
        target_symbol = self.format_symbol(symbol)
        raw_symbol = self._to_raw_symbol(symbol)
        eff_max_spread = _safe_float(max_spread_pct, 0.50)
        if eff_max_spread <= 0.0:
            eff_max_spread = 0.50

        if self.exchange and self.is_connected:
            try:
                with self._get_exchange_lock():
                    ob = self.exchange.fapiPublicGetDepth({"symbol": raw_symbol, "limit": 5})
                bids = ob.get("bids", []) if isinstance(ob, dict) else []
                asks = ob.get("asks", []) if isinstance(ob, dict) else []
                if not bids or not asks:
                    return {
                        "passed": False,
                        "symbol": target_symbol,
                        "spread_pct": None,
                        "bid_depth_top5": 0.0,
                        "ask_depth_top5": 0.0,
                        "max_spread_pct": eff_max_spread,
                        "reason": "ORDERBOOK_EMPTY",
                    }
                best_bid = _safe_float(bids[0][0], -1.0)
                best_ask = _safe_float(asks[0][0], -1.0)
                if best_bid <= 0.0 or best_ask <= 0.0 or best_ask < best_bid:
                    return {
                        "passed": False,
                        "symbol": target_symbol,
                        "spread_pct": None,
                        "bid_depth_top5": 0.0,
                        "ask_depth_top5": 0.0,
                        "max_spread_pct": eff_max_spread,
                        "reason": "INVALID_ORDERBOOK_PRICES",
                    }
                bid_depth_top5 = sum(max(0.0, _safe_float(b[1], 0.0)) for b in bids[:5])
                ask_depth_top5 = sum(max(0.0, _safe_float(a[1], 0.0)) for a in asks[:5])
                spread_pct = ((best_ask - best_bid) / best_bid) * 100.0
                passed = math.isfinite(spread_pct) and spread_pct <= eff_max_spread and min(bid_depth_top5, ask_depth_top5) > 0.01
                return {
                    "passed": passed,
                    "symbol": target_symbol,
                    "best_bid": best_bid,
                    "best_ask": best_ask,
                    "spread_pct": round(spread_pct, 4),
                    "bid_depth_top5": round(bid_depth_top5, 4),
                    "ask_depth_top5": round(ask_depth_top5, 4),
                    "max_spread_pct": max_spread_pct,
                    "reason": "OK"
                    if passed
                    else f"USDC盤口價差過大 ({spread_pct:.3f}% > {max_spread_pct}%) 或深度不足，防禦拒絕市價委託",
                }
            except Exception as exc:
                return {
                    "passed": False,
                    "symbol": target_symbol,
                    "spread_pct": None,
                    "bid_depth_top5": 0.0,
                    "ask_depth_top5": 0.0,
                    "max_spread_pct": max_spread_pct,
                    "reason": f"ORDERBOOK_FETCH_FAILED:{type(exc).__name__}",
                }

        if not self.mock_mode:
            return {
                "passed": False,
                "symbol": target_symbol,
                "spread_pct": None,
                "bid_depth_top5": 0.0,
                "ask_depth_top5": 0.0,
                "max_spread_pct": max_spread_pct,
                "reason": "EXCHANGE_NOT_CONNECTED",
            }

        ticker = self.fetch_ticker(target_symbol)
        last_px = ticker.get("last")
        if last_px is None or float(last_px) <= 0:
            return {
                "passed": False,
                "symbol": target_symbol,
                "spread_pct": None,
                "bid_depth_top5": 0.0,
                "ask_depth_top5": 0.0,
                "max_spread_pct": max_spread_pct,
                "reason": "MOCK_TICKER_UNAVAILABLE",
            }
        best_bid = float(ticker.get("bid") or float(last_px) * 0.9999)
        best_ask = float(ticker.get("ask") or float(last_px) * 1.0001)
        if best_bid <= 0 or best_ask <= 0:
            return {
                "passed": False,
                "symbol": target_symbol,
                "spread_pct": None,
                "bid_depth_top5": 0.0,
                "ask_depth_top5": 0.0,
                "max_spread_pct": max_spread_pct,
                "reason": "INVALID_MOCK_SPREAD",
            }
        spread_pct = ((best_ask - best_bid) / best_bid) * 100.0
        passed = spread_pct <= max_spread_pct
        return {
            "passed": passed,
            "symbol": target_symbol,
            "best_bid": round(best_bid, 2),
            "best_ask": round(best_ask, 2),
            "spread_pct": round(spread_pct, 4),
            "bid_depth_top5": 15.5,
            "ask_depth_top5": 14.8,
            "max_spread_pct": max_spread_pct,
            "reason": "OK" if passed else f"USDC盤口價差偏高 ({spread_pct:.3f}%)",
        }

    def reconcile_with_exchange(self, local_position: float, symbol: str) -> dict[str, Any]:
        """
        Trading state machine idempotency & exchange reconciliation:
        與交易所進行持倉同調對齊，杜絕本地狀態機與遠端帳本不一致 (Ghost Positions / Lost Fills)
        """
        target_symbol = self.format_symbol(symbol)
        raw_symbol = self._to_raw_symbol(symbol)

        local_pos_f = _safe_float(local_position, 0.0)
        exchange_positions = self.fetch_positions()
        remote_amt = 0.0
        for p in exchange_positions:
            p_sym = str(p.get("symbol") or "")
            if p_sym == target_symbol or p_sym == raw_symbol:
                c_val = _safe_float(p.get("contracts"), 0.0)
                p_side = str(p.get("side") or "").upper()
                if p_side == "LONG":
                    remote_amt += c_val
                elif p_side == "SHORT":
                    remote_amt -= c_val
        remote_amt = round(remote_amt, 8)
        discrepancy = round(abs(local_pos_f - remote_amt), 6)
        in_sync = discrepancy < 1e-4

        return {
            "in_sync": in_sync,
            "symbol": target_symbol,
            "local_position": local_position,
            "remote_position": remote_amt,
            "discrepancy": discrepancy,
            "action_taken": "NONE" if in_sync else "RECONCILED_TO_REMOTE",
            "message": "本地與交易所持倉一致"
            if in_sync
            else f"偵測到部位偏離 {discrepancy}，自動同調校正至交易所持倉 {remote_amt}",
        }

    def set_leverage(self, symbol: str, leverage: int) -> dict[str, Any]:
        lev = max(1, min(20, int(leverage)))
        target_symbol = self.format_symbol(symbol)
        raw_symbol = self._to_raw_symbol(target_symbol)
        if self.mock_mode or not self.is_connected or not self.exchange:
            return {"success": True, "symbol": target_symbol, "leverage": lev, "simulated": True}
        try:
            if hasattr(self.exchange, "fapiPrivatePostLeverage"):
                resp = self.exchange.fapiPrivatePostLeverage({"symbol": raw_symbol, "leverage": lev})
            elif hasattr(self.exchange, "set_leverage"):
                resp = self.exchange.set_leverage(lev, target_symbol)
            else:
                resp = self.exchange.request("leverage", "fapiPrivate", "POST", {"symbol": raw_symbol, "leverage": lev})
            return {"success": True, "symbol": target_symbol, "leverage": lev, "raw": resp}
        except Exception as exc:
            return {"success": False, "symbol": target_symbol, "leverage": lev, "error": str(exc)}

    def create_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        amount: float,
        price: float | None = None,
        *,
        reduce_only: bool = False,
        hedge_mode: bool = False,
        closing_position_side: str | None = None,
        post_only: bool = False,
    ) -> dict[str, Any]:
        """掛單或送出市價單 (支援 USDC 0 費率撮合與 Liquidity Guard)"""
        side = str(side or "").strip().upper()
        order_type = str(order_type or "").strip().upper()
        if side not in ("BUY", "SELL"):
            return {"success": False, "ambiguous_timeout": False, "mode": "INVALID_ORDER_PARAMS", "error": f"Invalid side: {side}", "message": f"無效下單方向: {side}"}
        amt_f = _safe_float(amount, -1.0)
        if amt_f <= 0.0:
            return {"success": False, "ambiguous_timeout": False, "mode": "INVALID_ORDER_PARAMS", "error": f"Invalid amount: {amount}", "message": f"無效下單數量: {amount}"}
        amount = amt_f
        if price is not None:
            px_f = _safe_float(price, -1.0)
            if px_f <= 0.0:
                return {"success": False, "ambiguous_timeout": False, "mode": "INVALID_ORDER_PARAMS", "error": f"Invalid price: {price}", "message": f"無效限價價格: {price}"}
            price = px_f
        elif order_type == "LIMIT":
            return {"success": False, "ambiguous_timeout": False, "mode": "INVALID_ORDER_PARAMS", "error": "LIMIT order requires positive price", "message": "限價單必須提供有效價格"}
        target_symbol = self.format_symbol(symbol)
        raw_symbol = self._to_raw_symbol(symbol)
        fee_rate = 0.0 if self.settlement == "USDC" else (0.0002 if (order_type == "LIMIT" and post_only) else 0.0005)

        is_closing_order = bool(reduce_only) or bool(closing_position_side and str(closing_position_side).strip())
        if "USDC" in self.settlement and order_type == "MARKET" and not is_closing_order:
            guard = self.check_liquidity_guard(symbol)
            if not guard["passed"]:
                return {
                    "success": False,
                    "mode": "LIQUIDITY_GUARD_BLOCKED",
                    "reason": guard["reason"],
                    "spread_pct": guard["spread_pct"],
                    "message": f"🛡️ [USDC Liquidity Guard] 攔截下單: {guard['reason']}",
                }

        if self.mock_mode or not self.is_connected or not self.exchange:
            ticker = self.fetch_ticker(target_symbol)
            exec_price = price if (order_type == "LIMIT" and price) else _safe_float(ticker.get("last"), -1.0)
            if exec_price <= 0.0:
                return {"success": False, "ambiguous_timeout": False, "mode": "MOCK_TICKER_UNAVAILABLE", "error": "Mock ticker unavailable", "message": "無法取得有效報價"}
            order_info = {
                "id": f"testnet_ord_{int(time.time() * 1000)}",
                "symbol": target_symbol,
                "type": order_type.lower(),
                "side": side,
                "price": exec_price,
                "amount": amount,
                "cost": exec_price * amount,
                "fee_rate": fee_rate,
                "fee_paid": 0.0 if fee_rate == 0.0 else exec_price * amount * fee_rate,
                "status": "closed" if order_type == "MARKET" else "open",
                "datetime": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            if order_type == "MARKET":
                if side == "BUY":
                    self._mock_balance[self.settlement] -= exec_price * amount
                    self._mock_positions.append(
                        {
                            "symbol": target_symbol,
                            "side": "LONG",
                            "contracts": amount,
                            "entry_price": exec_price,
                            "unrealized_pnl": 0.0,
                            "leverage": 1,
                            "zero_fee": fee_rate == 0.0,
                        }
                    )
                else:
                    self._mock_balance[self.settlement] += exec_price * amount
                    self._mock_positions = [p for p in self._mock_positions if p["symbol"] != target_symbol]

            return {
                "success": True,
                "mode": "BINANCE_TESTNET_PROCESSED",
                "exchange_order_id": str(order_info.get("id") or order_info.get("orderId") or ""),
                "order": order_info,
                "zero_fee": fee_rate == 0.0,
                "message": f"[幣安合約測試網] 成功送出 {target_symbol} {side} {order_type} 委託 (費率: {fee_rate * 100:.3f}% {self.settlement})",
            }

        try:
            from crypto_trading.order_execution_service import build_binance_futures_order_params

            endpoint, params = build_binance_futures_order_params(
                symbol=raw_symbol,
                side=side,
                order_type=order_type,
                quantity=amount,
                price=price,
                reduce_only=reduce_only,
                hedge_mode=hedge_mode,
                closing_position_side=closing_position_side,
                post_only=post_only,
            )
            with self._get_exchange_lock():
                if endpoint == "/fapi/v1/algoOrder":
                    if hasattr(self.exchange, "fapiPrivatePostAlgoOrder"):
                        order = self.exchange.fapiPrivatePostAlgoOrder(params)
                    else:
                        order = self.exchange.request("algoOrder", "fapiPrivate", "POST", params)
                else:
                    order = self.exchange.fapiPrivatePostOrder(params)
            return {
                "success": True,
                "mode": "OFFICIAL_BINANCE_TESTNET",
                "endpoint": endpoint,
                "exchange_order_id": str(order.get("orderId") or order.get("algoId") or order.get("id") or ""),
                "order": order,
                "zero_fee": self.settlement == "USDC",
                "message": f"[幣安官方合約測試網] 訂單成功送出 (ID: {order.get('orderId') or order.get('algoId')}, 狀態: {order.get('status')})",
            }
        except Exception as e:
            if _is_ambiguous_timeout_error(e):
                return {
                    "success": False,
                    "ambiguous_timeout": True,
                    "mode": "OFFICIAL_BINANCE_TESTNET_TIMEOUT",
                    "message": f"[幣安官方合約測試網] 下單請求逾時或網路異常(狀態未知): {e!s}",
                    "error": str(e),
                    "details": str(e),
                }
            return {
                "success": False,
                "ambiguous_timeout": False,
                "mode": "OFFICIAL_BINANCE_TESTNET_ERROR",
                "message": f"[幣安官方合約測試網] 委託下單失敗: {e!s}",
                "error": str(e),
                "details": str(e),
            }

    def place_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        order_type: str = "MARKET",
        price: float | None = None,
        *,
        reduce_only: bool = False,
        hedge_mode: bool = False,
        closing_position_side: str | None = None,
        post_only: bool = False,
    ) -> dict[str, Any]:
        """Alias for create_order with (symbol, side, amount, ...) signature."""
        return self.create_order(
            symbol=symbol,
            side=side,
            order_type=order_type,
            amount=amount,
            price=price,
            reduce_only=reduce_only,
            hedge_mode=hedge_mode,
            closing_position_side=closing_position_side,
            post_only=post_only,
        )

    @staticmethod
    def _normalize_binance_order(raw_order: dict[str, Any], default_symbol: str = "") -> dict[str, Any]:
        raw_status = str(raw_order.get("status") or "").strip().upper()
        status_map = {
            "NEW": "open",
            "PARTIALLY_FILLED": "partially_filled",
            "FILLED": "closed",
            "CANCELED": "canceled",
            "CANCELLED": "canceled",
            "REJECTED": "rejected",
            "EXPIRED": "expired",
        }
        norm_status = status_map.get(raw_status, raw_status.lower() or "open")
        orig_qty = _safe_float(raw_order.get("origQty") if raw_order.get("origQty") not in (None, "") else raw_order.get("amount"), 0.0)
        exec_qty = _safe_float(raw_order.get("executedQty") if raw_order.get("executedQty") not in (None, "") else raw_order.get("filled"), 0.0)
        avg_px = _safe_float(raw_order.get("avgPrice") if raw_order.get("avgPrice") not in (None, "") else raw_order.get("average"), 0.0)
        limit_px = _safe_float(raw_order.get("price"), 0.0)
        return {
            **raw_order,
            "id": str(raw_order.get("orderId") or raw_order.get("id") or ""),
            "orderId": raw_order.get("orderId") or raw_order.get("id"),
            "clientOrderId": str(raw_order.get("clientOrderId") or ""),
            "symbol": str(raw_order.get("symbol") or default_symbol),
            "side": str(raw_order.get("side") or "").upper(),
            "status": norm_status,
            "amount": orig_qty,
            "filled": exec_qty,
            "average": avg_px if avg_px > 0.0 else limit_px,
            "avgPrice": avg_px if avg_px > 0.0 else limit_px,
            "price": limit_px if limit_px > 0.0 else avg_px,
        }

    def fetch_order(self, order_id: Any, symbol: str = "BTC/USDT") -> dict[str, Any]:
        """Fetch remote order status for limit-order fill reconciliation."""
        target_symbol = self.format_symbol(symbol)
        raw_symbol = self._to_raw_symbol(target_symbol)
        oid_str = "" if order_id is None else str(order_id).strip()
        if not oid_str:
            return {"id": "", "symbol": target_symbol, "status": "unknown", "filled": 0.0, "amount": 0.0, "error": "EMPTY_ORDER_ID"}
        if self.mock_mode or not self.is_connected or not self.exchange:
            return {"id": oid_str, "symbol": target_symbol, "status": "open", "filled": 0.0, "amount": 0.0}
        params: dict[str, Any] = {"symbol": raw_symbol}
        if oid_str.isdigit():
            params["orderId"] = int(oid_str)
        else:
            params["origClientOrderId"] = oid_str
        with self._get_exchange_lock():
            raw = self.exchange.fapiPrivateGetOrder(params)
        return self._normalize_binance_order(raw if isinstance(raw, dict) else {}, target_symbol)

    def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """List currently open Binance Futures orders for reconciliation."""
        if self.mock_mode or not self.is_connected or not self.exchange:
            return []
        params: dict[str, Any] = {}
        default_sym = ""
        if symbol:
            target_symbol = self.format_symbol(symbol)
            params["symbol"] = self._to_raw_symbol(target_symbol)
            default_sym = target_symbol
        with self._get_exchange_lock():
            raw_list = self.exchange.fapiPrivateGetOpenOrders(params)
        if not isinstance(raw_list, list):
            return []
        return [self._normalize_binance_order(o, default_sym) for o in raw_list if isinstance(o, dict)]

    def cancel_order(
        self,
        order_id: Any = None,
        symbol: str = "BTC/USDT",
        *,
        client_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Cancel an unfilled remote limit order cleanly."""
        target_symbol = self.format_symbol(symbol)
        raw_symbol = self._to_raw_symbol(target_symbol)
        if self.mock_mode or not self.is_connected or not self.exchange:
            return {"success": True, "id": str(order_id or client_order_id or ""), "status": "canceled"}
        params: dict[str, Any] = {"symbol": raw_symbol}
        if order_id is not None and str(order_id).isdigit():
            params["orderId"] = int(order_id)
        elif client_order_id:
            params["origClientOrderId"] = str(client_order_id)
        elif order_id is not None:
            params["origClientOrderId"] = str(order_id)
        try:
            with self._get_exchange_lock():
                raw = self.exchange.fapiPrivateDeleteOrder(params)
            norm = self._normalize_binance_order(raw if isinstance(raw, dict) else {}, target_symbol)
            norm["success"] = True
            return norm
        except Exception as exc:
            err_s = str(exc)
            if "-2011" in err_s:
                return {"success": True, "already_closed": True, "status": "canceled", "message": err_s}
            return {"success": False, "error": err_s, "message": err_s}

    def close_all_positions(self) -> dict[str, Any]:
        """一鍵平掉所有未平倉部位 (平倉委託必須附帶 reduceOnly=True)"""
        count = 0
        if self.mock_mode or not self.is_connected or not self.exchange:
            count = len(self._mock_positions)
            self._mock_positions.clear()
        else:
            from crypto_trading.order_execution_service import build_binance_futures_order_params

            failed_errors: list[str] = []
            try:
                positions = self.fetch_positions()
            except Exception as e:
                print(f"[!] 幣安合約測試網一鍵平倉異常: {e}")
                return {
                    "success": False,
                    "closed_count": 0,
                    "error": str(e),
                    "message": f"[幣安合約測試網] 一鍵平倉失敗: {e}",
                }

            for pos in positions:
                try:
                    raw_sym = pos["symbol"]
                    pos_side = str(pos.get("side") or "LONG").upper()
                    side = "SELL" if pos_side == "LONG" else "BUY"
                    amt = pos["contracts"]
                    is_hedge = (
                        bool(pos["hedge_mode"])
                        if "hedge_mode" in pos
                        else (str(pos.get("positionSide") or "").upper() in ("LONG", "SHORT"))
                    )
                    _ep, close_params = build_binance_futures_order_params(
                        symbol=raw_sym,
                        side=side,
                        order_type="MARKET",
                        quantity=amt,
                        reduce_only=not is_hedge,
                        hedge_mode=is_hedge,
                        closing_position_side=pos_side if is_hedge else None,
                    )
                    with self._get_exchange_lock():
                        self.exchange.fapiPrivatePostOrder(close_params)
                    count += 1
                except Exception as e:
                    print(f"[!] 幣安合約測試網平倉 {pos.get('symbol')} 異常: {e}")
                    failed_errors.append(f"{pos.get('symbol')}: {e}")

            if failed_errors:
                return {
                    "success": False,
                    "closed_count": count,
                    "errors": failed_errors,
                    "error": "; ".join(failed_errors),
                    "message": f"[幣安合約測試網] 一鍵平倉部分或全部失敗 ({len(failed_errors)} 筆錯誤)",
                }

        return {
            "success": True,
            "closed_count": count,
            "message": f"[幣安合約測試網] 已一鍵全數平倉 ({count} 筆持倉已結清)",
        }


def main_cli():
    parser = argparse.ArgumentParser(description="Binance Testnet CLI (manual safety guarded)")
    parser.add_argument(
        "--create-order",
        action="store_true",
        help="Explicit flag to trigger order creation",
    )
    parser.add_argument("--symbol", type=str, default="BTC/USDT", help="Trading pair symbol")
    parser.add_argument("--side", type=str, default="buy", help="Order side: buy or sell")
    parser.add_argument("--type", type=str, default="market", help="Order type: market or limit")
    parser.add_argument("--quantity", type=float, default=0.0, help="Order quantity (default 0.0)")
    parser.add_argument("--price", type=float, default=None, help="Limit order price")
    args = parser.parse_args()

    client = BinanceTestnetClient()
    print("=== Binance Futures Testnet 模組自檢 ===")
    ticker = client.fetch_ticker(args.symbol)
    print(f"即時報價 ({client.settlement}合約):", ticker)
    bal = client.fetch_balance()
    print("合約錢包餘額:", bal)

    if args.create_order:
        allow_manual = os.getenv("ALLOW_MANUAL_TESTNET_ORDER", "").strip().upper()
        if allow_manual != "YES":
            print("[!] 下單被拒絕：未設置 ALLOW_MANUAL_TESTNET_ORDER=YES", file=sys.stderr)
            sys.exit(1)
        if args.quantity <= 0.0:
            print("[!] 下單被拒絕：--quantity 必須大於 0", file=sys.stderr)
            sys.exit(1)
        res = client.create_order(
            symbol=args.symbol,
            side=args.side,
            order_type=args.type,
            amount=args.quantity,
            price=args.price,
        )
        print("下單回報:", res)


if __name__ == "__main__":
    main_cli()
