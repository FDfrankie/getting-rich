"""
Bitunix 實盤交易撮合對接客戶端 (Bitunix Live Trading REST API Client)
支援：
1. Bitunix V1/V2 規範之 HMAC-SHA256 安全簽名機制
2. 查詢帳戶合約與現貨資產餘額 (Account Balance & Margin)
3. 查詢目前持倉 (Positions) 與訂單狀態 (Orders)
4. 市價單與限價單撮合 (Market & Limit Orders)
5. 一鍵清倉與撤單
6. 與幣安模擬/測試網接口標準統一，支援「幣安跑模擬，最終實盤用 Bitunix」的無縫架構
"""

import hashlib
import hmac
import json
import math
import os
import time
from typing import Any

from crypto_trading.settings import Settings, TradingMode, get_settings


def _format_bitunix_symbol(symbol: str) -> str:
    """Normalize symbol for Bitunix REST API (e.g. 'ETH/USDT:USDT' -> 'ETHUSDT')."""
    s = str(symbol or "").strip().upper()
    if ":" in s:
        s = s.split(":", 1)[0]
    return s.replace("/", "").replace("-", "").replace("_", "")


_P694_BITUNIX_CLIENT_FINITE_AND_TIMEOUT_GUARD = True


def _safe_finite_float_or_none(raw_val: Any) -> float | None:
    if raw_val is None or raw_val == "" or isinstance(raw_val, bool):
        return None
    try:
        fv = float(raw_val)
    except (TypeError, ValueError, OverflowError):
        return None
    return fv if math.isfinite(fv) else None


def _normalize_bitunix_hold_side(raw_side: Any) -> str | None:
    """Normalize Bitunix holdSide ('1'/'LONG'/'BUY' -> 'LONG', '2'/'SHORT'/'SELL' -> 'SHORT')."""
    tok = str(raw_side or "").strip().upper()
    if tok in ("1", "LONG", "BUY"):
        return "LONG"
    if tok in ("2", "SHORT", "SELL"):
        return "SHORT"
    return None


class BitunixClient:
    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        base_url: str = "https://fapi.bitunix.com",
        settings: Settings | None = None,
    ):
        self._settings = settings or get_settings()
        self.api_key = api_key if api_key is not None else self._settings.bitunix_api_key
        self.api_secret = api_secret if api_secret is not None else self._settings.bitunix_api_secret
        self.base_url = base_url.rstrip("/")
        self.is_live = self._settings.trading_mode == TradingMode.BITUNIX_LIVE

        self._simulated_balance = {"USDT": 20000.0, "BTC": 0.0, "ETH": 0.0}
        self._simulated_positions = []
        self._simulated_orders = []

    def _generate_signature(self, nonce: str, timestamp: str, query_params: str = "", body: str = "") -> str:
        """Bitunix Futures OpenAPI official Double-SHA256 signature.

        digest = SHA256(nonce + timestamp + api-key + queryParams + body)
        sign   = SHA256(digest + secretKey)
        """
        digest_input = f"{nonce}{timestamp}{self.api_key}{query_params}{body}"
        first_hash = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()
        return hashlib.sha256(f"{first_hash}{self.api_secret}".encode("utf-8")).hexdigest()

    def _get_headers(self, query_params: str = "", body: str = "") -> dict[str, str]:
        """Generate official Bitunix Futures OpenAPI authentication headers."""
        timestamp = str(int(time.time() * 1000))
        nonce = os.urandom(16).hex()
        sign = self._generate_signature(nonce, timestamp, query_params, body)
        return {
            "Content-Type": "application/json",
            "language": "en-US",
            "api-key": self.api_key,
            "nonce": nonce,
            "timestamp": timestamp,
            "sign": sign,
        }

    def fetch_ticker(self, symbol: str = "BTC/USDT") -> dict[str, Any]:
        """Return a stable, fail-closed ticker schema.

        Public market data is queried only in BITUNIX_LIVE mode. In every
        non-live mode the method returns an explicit OFFLINE result instead of
        synthesizing a tradable price.
        """
        clean_symbol = _format_bitunix_symbol(symbol)

        def offline(reason: str) -> dict[str, Any]:
            return {
                "exchange": "bitunix",
                "symbol": symbol,
                "price": None,
                "last": None,
                "bid": None,
                "ask": None,
                "high24h": None,
                "low24h": None,
                "volume24h": None,
                "timestamp": None,
                "status": "OFFLINE",
                "success": False,
                "error": "TICKER_UNAVAILABLE",
                "detail": reason,
            }

        if not self.is_live:
            return offline("Bitunix market data is disabled outside BITUNIX_LIVE mode")

        try:
            import requests

            url = f"{self.base_url}/api/v1/futures/market/ticker?symbol={clean_symbol}"
            resp = requests.get(url, timeout=3)
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict) or (payload.get("code") not in (None, 0)):
                return offline(f"Bitunix ticker API error code={payload.get('code') if isinstance(payload, dict) else 'INVALID'}")
            data = payload.get("data")
            if not isinstance(data, dict):
                return offline("Bitunix ticker payload missing data object")
            last = _safe_finite_float_or_none(data.get("lastPrice"))
            if last is None or last <= 0.0:
                return offline(f"Bitunix ticker non-positive or non-finite lastPrice: {data.get('lastPrice')}")
            return {
                "exchange": "bitunix",
                "symbol": symbol,
                "price": last,
                "last": last,
                "bid": _safe_finite_float_or_none(data.get("bidPrice")),
                "ask": _safe_finite_float_or_none(data.get("askPrice")),
                "high24h": _safe_finite_float_or_none(data.get("highPrice")),
                "low24h": _safe_finite_float_or_none(data.get("lowPrice")),
                "volume24h": _safe_finite_float_or_none(data.get("volume")),
                "timestamp": int(time.time() * 1000),
                "status": "LIVE",
                "success": True,
                "error": None,
            }
        except Exception as exc:
            return offline(f"Bitunix ticker unavailable: {type(exc).__name__}")

    def fetch_balance(self) -> dict[str, Any]:
        """獲取 Bitunix 帳戶資產與可用保證金"""
        if not self.is_live:
            return {
                "mode": "BITUNIX_STANDBY_MODE (未配置實盤 API Key)",
                "exchange": "bitunix",
                "total_equity": None,
                "free_balance": None,
                "balances": {},
                "error": "BITUNIX_STANDBY_MODE",
                "notice": "請在系統環境變數或 config.py 中配置 BITUNIX_API_KEY 與 BITUNIX_API_SECRET 以啟動真金白銀實盤撮合。",
            }

        try:
            import requests

            params = {"marginCoin": "USDT"}
            sorted_items = sorted(params.items())
            qs = "&".join(f"{k}={v}" for k, v in sorted_items)
            q_digest = "".join(f"{k}{v}" for k, v in sorted_items)
            url = f"{self.base_url}/api/v1/futures/account?{qs}"
            headers = self._get_headers(query_params=q_digest)
            resp = requests.get(url, headers=headers, timeout=5)
            if resp.status_code == 200:
                payload = resp.json()
                if not isinstance(payload, dict) or payload.get("code") != 0:
                    err_code = payload.get("code") if isinstance(payload, dict) else None
                    err_msg = payload.get("msg") if isinstance(payload, dict) else "Invalid JSON payload"
                    return {
                        "mode": "BITUNIX_ERROR",
                        "exchange": "bitunix",
                        "code": err_code,
                        "error": f"API code {err_code}: {err_msg}",
                        "total_equity": None,
                        "free_balance": None,
                    }
                raw_data = payload.get("data")
                d: dict[str, Any] | None = None
                if isinstance(raw_data, list):
                    for item in raw_data:
                        if isinstance(item, dict) and str(item.get("marginCoin") or "").strip().upper() == "USDT":
                            d = item
                            break
                    if d is None and len(raw_data) == 1 and isinstance(raw_data[0], dict) and not raw_data[0].get("marginCoin"):
                        d = raw_data[0]
                elif isinstance(raw_data, dict):
                    mc = str(raw_data.get("marginCoin") or "").strip().upper()
                    if not mc or mc == "USDT":
                        d = raw_data
                if not isinstance(d, dict):
                    return {
                        "mode": "BITUNIX_ERROR",
                        "exchange": "bitunix",
                        "error": "BITUNIX_USDT_ACCOUNT_NOT_FOUND",
                        "total_equity": None,
                        "free_balance": None,
                    }
                raw_equity = d.get("totalMargin")
                if raw_equity is None:
                    raw_equity = d.get("margin", d.get("balance", 0.0))
                raw_free = d.get("availableMargin")
                if raw_free is None:
                    raw_free = d.get("available", 0.0)
                equity = _safe_finite_float_or_none(raw_equity)
                free = _safe_finite_float_or_none(raw_free)
                if equity is None or free is None:
                    return {
                        "mode": "BITUNIX_ERROR",
                        "exchange": "bitunix",
                        "error": "BITUNIX_NON_FINITE_BALANCE",
                        "total_equity": None,
                        "free_balance": None,
                    }
                return {
                    "mode": "BITUNIX_LIVE_CONNECTED",
                    "exchange": "bitunix",
                    "total_equity": round(equity, 2),
                    "free_balance": round(free, 2),
                    "margin_coin": str(d.get("marginCoin") or "USDT").strip().upper(),
                    "data": d,
                }
            return {
                "mode": "BITUNIX_ERROR",
                "exchange": "bitunix",
                "error": f"HTTP {resp.status_code}",
                "total_equity": None,
                "free_balance": None,
            }
        except Exception as e:
            return {
                "mode": "BITUNIX_ERROR",
                "exchange": "bitunix",
                "error": str(e),
                "total_equity": None,
                "free_balance": None,
            }

    def fetch_positions(self) -> list[dict[str, Any]]:
        """獲取 Bitunix 當前合約持倉 (Fail-Closed: 實盤 API 異常或 code!=0 一律拋出例外，嚴禁靜默回傳 [])"""
        if not self.is_live:
            return self._simulated_positions

        import requests

        url = f"{self.base_url}/api/v1/futures/position/get_pending_positions"
        headers = self._get_headers()
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code != 200:
            raise RuntimeError(f"Bitunix fetch_positions HTTP {resp.status_code}")
        payload = resp.json()
        if not isinstance(payload, dict):
            raise RuntimeError("Bitunix fetch_positions invalid JSON payload")
        if "code" in payload and payload.get("code") != 0:
            raise RuntimeError(f"Bitunix fetch_positions API error code={payload.get('code')}: {payload.get('msg')}")
        raw_positions = payload.get("data", []) or []
        results = []
        for p in raw_positions:
            if not isinstance(p, dict):
                continue
            contracts = _safe_finite_float_or_none(p.get("total", p.get("qty")))
            if contracts is not None and contracts > 0.0:
                norm_side = _normalize_bitunix_hold_side(
                    p.get("holdSide") or p.get("positionSide") or p.get("side")
                )
                if norm_side is None:
                    continue
                entry_px = _safe_finite_float_or_none(p.get("openPrice")) or 0.0
                liq_px = _safe_finite_float_or_none(p.get("liqPrice", p.get("liquidationPrice"))) or 0.0
                upnl_f = _safe_finite_float_or_none(p.get("unrealizedPnl")) or 0.0
                lev_f = _safe_finite_float_or_none(p.get("leverage"))
                lev_i = max(1, int(lev_f)) if (lev_f is not None and lev_f >= 1.0) else 1
                results.append(
                    {
                        "symbol": p.get("symbol"),
                        "side": norm_side,
                        "contracts": contracts,
                        "entry_price": entry_px,
                        "liquidation_price": liq_px,
                        "unrealized_pnl": upnl_f,
                        "leverage": lev_i,
                        "exchange": "bitunix",
                    }
                )
        return results

    def create_order(
        self,
        symbol: str = "BTC/USDT",
        side: str = "buy",
        order_type: str = "market",
        amount: float = 0.01,
        price: float | None = None,
        reduce_only: bool = False,
        client_order_id: str | None = None,
        post_only: bool = False,
        time_in_force: str | None = None,
    ) -> dict[str, Any]:
        """
        向 Bitunix 下達實時合約訂單
        支援市價 (MARKET) 與限價 (LIMIT)、client_order_id、post_only、time_in_force、reduce_only 與精度檢查
        """
        import math
        from crypto_trading.instruments import get_instrument_spec

        side = str(side or "").strip().upper()
        if side not in ("BUY", "SELL"):
            return {
                "success": False,
                "mode": "BITUNIX_VALIDATION_REJECTED",
                "error": "INVALID_SIDE",
                "message": f"Bitunix 下單方向無效: {side}",
            }
        order_type = str(order_type or "").strip().upper()
        if order_type not in ("MARKET", "LIMIT"):
            return {
                "success": False,
                "mode": "BITUNIX_VALIDATION_REJECTED",
                "error": "INVALID_ORDER_TYPE",
                "message": f"Bitunix 委託類型無效: {order_type}",
            }
        clean_symbol = _format_bitunix_symbol(symbol)
        eff_tif = str(time_in_force or "").strip().upper() or None
        if order_type == "MARKET" or eff_tif in ("IOC", "FOK"):
            post_only = False

        if isinstance(amount, bool):
            amt_f = float("nan")
        else:
            try:
                amt_f = float(amount)
            except (TypeError, ValueError, OverflowError):
                amt_f = float("nan")
        if not math.isfinite(amt_f) or amt_f <= 0.0:
            return {
                "success": False,
                "mode": "BITUNIX_VALIDATION_REJECTED",
                "error": "INVALID_QUANTITY",
                "message": f"Bitunix 下單數量無效: {amount}",
            }

        spec = get_instrument_spec(symbol)
        try:
            norm_amount = float(spec.normalize_quantity(amt_f))
        except ValueError as exc:
            return {
                "success": False,
                "mode": "BITUNIX_VALIDATION_REJECTED",
                "error": "PRECISION_CHECK_FAILED",
                "message": f"Bitunix 數量精度檢查失敗: {exc}",
            }
        if norm_amount <= 0.0 or norm_amount < float(spec.min_quantity):
            return {
                "success": False,
                "mode": "BITUNIX_VALIDATION_REJECTED",
                "error": "BELOW_MIN_QUANTITY",
                "message": f"Bitunix 數量 {norm_amount} 低於最小下單量 {spec.min_quantity}",
            }

        norm_price: float | None = None
        if order_type == "LIMIT":
            if isinstance(price, bool):
                prc_f = float("nan")
            else:
                try:
                    prc_f = float(price) if price is not None else float("nan")
                except (TypeError, ValueError, OverflowError):
                    prc_f = float("nan")
            if not math.isfinite(prc_f) or prc_f <= 0.0:
                return {
                    "success": False,
                    "mode": "BITUNIX_VALIDATION_REJECTED",
                    "error": "INVALID_PRICE",
                    "message": f"Bitunix LIMIT 委託價格無效: {price}",
                }
            try:
                norm_price = float(spec.normalize_price(prc_f))
            except ValueError as exc:
                return {
                    "success": False,
                    "mode": "BITUNIX_VALIDATION_REJECTED",
                    "error": "PRICE_PRECISION_CHECK_FAILED",
                    "message": f"Bitunix 價格精度檢查失敗: {exc}",
                }
            if norm_amount * norm_price < float(spec.min_notional):
                return {
                    "success": False,
                    "mode": "BITUNIX_VALIDATION_REJECTED",
                    "error": "BELOW_MIN_NOTIONAL",
                    "message": f"Bitunix 名義金額 {norm_amount * norm_price:.4f} 低於最小限額 {spec.min_notional}",
                }

        if not self.is_live:
            ticker = self.fetch_ticker(symbol)
            exec_price = norm_price if (order_type == "LIMIT" and norm_price is not None) else ticker.get("last")
            if exec_price is None:
                return {
                    "success": False,
                    "mode": "BITUNIX_STANDBY_TICKER_UNAVAILABLE",
                    "error": "TICKER_UNAVAILABLE",
                    "message": "Bitunix 行情不可用，拒絕以假價格模擬成交",
                }
            order_info = {
                "id": f"bitunix_sim_{int(time.time() * 1000)}",
                "client_order_id": client_order_id,
                "exchange": "bitunix",
                "symbol": symbol,
                "type": order_type,
                "side": side,
                "price": exec_price,
                "amount": norm_amount,
                "reduceOnly": bool(reduce_only),
                "postOnly": bool(post_only),
                "timeInForce": eff_tif or ("POST_ONLY" if post_only and order_type == "LIMIT" else None),
                "status": "closed" if order_type == "MARKET" else "open",
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            if side == "BUY":
                self._simulated_balance["USDT"] -= exec_price * norm_amount
                self._simulated_positions.append(
                    {
                        "symbol": symbol,
                        "side": "LONG",
                        "contracts": norm_amount,
                        "entry_price": exec_price,
                        "unrealized_pnl": 0.0,
                        "leverage": 1,
                        "exchange": "bitunix",
                    }
                )
            else:
                self._simulated_balance["USDT"] += exec_price * norm_amount
                self._simulated_positions = [p for p in self._simulated_positions if p["symbol"] != symbol]

            return {
                "success": True,
                "mode": "BITUNIX_SIMULATED",
                "order": order_info,
                "message": f"[Bitunix 預備撮合] {order_type} {side} {norm_amount} {symbol} @ {exec_price:.2f} (實盤備便待命)",
            }

        try:
            import requests

            url = f"{self.base_url}/api/v1/futures/trade/place_order"
            payload: dict[str, Any] = {
                "symbol": clean_symbol,
                "side": "BUY" if side == "BUY" else "SELL",
                "orderType": "LIMIT" if order_type == "LIMIT" else "MARKET",
                "tradeSide": "CLOSE" if reduce_only else "OPEN",
                "qty": str(norm_amount),
                "reduceOnly": bool(reduce_only),
            }
            if client_order_id:
                payload["clientId"] = str(client_order_id)
            if order_type == "LIMIT" and norm_price is not None:
                payload["price"] = str(norm_price)
                if post_only or eff_tif in ("GTX", "POST_ONLY"):
                    payload["effect"] = "POST_ONLY"
                elif eff_tif in ("IOC", "FOK", "GTC"):
                    payload["effect"] = eff_tif
            elif order_type.upper() != "MARKET" and eff_tif in ("IOC", "FOK"):
                payload["effect"] = eff_tif

            body_str = json.dumps(payload, separators=(",", ":"), sort_keys=True)
            headers = self._get_headers(body=body_str)

            resp = requests.post(url, headers=headers, data=body_str, timeout=5)
            if resp.status_code >= 500:
                return {"success": False, "status": "AMBIGUOUS_TIMEOUT", "ambiguous_timeout": True, "http_status": resp.status_code, "client_order_id": client_order_id}
            res_data = resp.json()
            if not isinstance(res_data, dict):
                return {"success": False, "mode": "BITUNIX_LIVE_ERROR", "error": "INVALID_JSON_PAYLOAD", "message": "Bitunix 回傳非 JSON 物件"}
            if resp.status_code == 200 and res_data.get("code") == 0:
                return {
                    "success": True,
                    "mode": "BITUNIX_LIVE_EXECUTED",
                    "order_id": res_data.get("data", {}).get("orderId"),
                    "client_order_id": client_order_id,
                    "raw": res_data,
                    "message": f"[Bitunix 實盤] 成功下單 {order_type} {side} {norm_amount} {clean_symbol}",
                }
            else:
                return {
                    "success": False,
                    "mode": "BITUNIX_LIVE_REJECTED",
                    "code": res_data.get("code"),
                    "message": f"Bitunix 拒絕委託: {res_data.get('msg')}",
                }
        except requests.Timeout as e:
            return {
                "success": False,
                "mode": "BITUNIX_LIVE_TIMEOUT",
                "ambiguous_timeout": True,
                "client_order_id": client_order_id,
                "error": str(e),
                "message": f"Bitunix 下單逾時(狀態未明，禁止直接重送，請查詢 clientId={client_order_id}): {e!s}",
            }
        except Exception as e:
            return {
                "success": False,
                "mode": "BITUNIX_LIVE_ERROR",
                "error": str(e),
                "message": f"Bitunix 下單請求異常: {e!s}",
            }

    def close_all_positions(self) -> dict[str, Any]:
        """Bitunix 一鍵平倉所有持倉 (平倉委託必須附帶 reduceOnly=True 防反向開倉)"""
        count = 0
        if not self.is_live:
            count = len(self._simulated_positions)
            self._simulated_positions.clear()
        else:
            failed_errors: list[str] = []
            try:
                positions = self.fetch_positions()
                for p in positions:
                    side = "sell" if p["side"] == "LONG" else "buy"
                    res = self.create_order(
                        p["symbol"],
                        side=side,
                        order_type="market",
                        amount=p["contracts"],
                        reduce_only=True,
                    )
                    if res.get("success"):
                        count += 1
                    else:
                        failed_errors.append(f"{p.get('symbol')}: {res.get('error') or res.get('message') or 'FAILED'}")
            except Exception as exc:
                failed_errors.append(str(exc))

            if failed_errors:
                return {
                    "success": False,
                    "exchange": "bitunix",
                    "closed_count": count,
                    "errors": failed_errors,
                    "message": f"[Bitunix 實盤] 平倉部分或全部失敗 ({len(failed_errors)} 筆錯誤)",
                }

        return {
            "success": True,
            "exchange": "bitunix",
            "closed_count": count,
            "message": f"[Bitunix 實盤] 已結清所有部位 ({count} 筆持倉已處理)",
        }

    def _signed_get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.is_live:
            return {"code": 0, "data": [], "simulated": True}
        import requests

        clean_params = {str(k): str(v) for k, v in (params or {}).items() if v is not None}
        sorted_items = sorted(clean_params.items())
        query_str = "&".join(f"{k}={v}" for k, v in sorted_items)
        query_digest = "".join(f"{k}{v}" for k, v in sorted_items)
        headers = self._get_headers(query_params=query_digest, body="")
        url = f"{self.base_url}{path}" + (f"?{query_str}" if query_str else "")
        resp = requests.get(url, headers=headers, timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        return payload if isinstance(payload, dict) else {"data": payload}

    def _signed_post(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.is_live:
            return {"code": 0, "success": True, "simulated": True}
        import json as _json
        import requests

        body_str = _json.dumps(body or {}, separators=(",", ":"), sort_keys=True)
        headers = self._get_headers(query_params="", body=body_str)
        url = f"{self.base_url}{path}"
        resp = requests.post(url, headers=headers, data=body_str, timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict):
            if "success" not in payload and "code" in payload:
                payload["success"] = payload.get("code") == 0
            return payload
        return {"success": True, "data": payload}

    def fetch_order(self, order_id: str, symbol: str) -> dict[str, Any]:
        norm_sym = _format_bitunix_symbol(symbol)
        if not self.is_live:
            return {"orderId": str(order_id), "symbol": norm_sym, "status": "open", "simulated": True}
        res = self._signed_get("/api/v1/futures/trade/get_order_detail", {"symbol": norm_sym, "orderId": str(order_id)})
        data = res.get("data") if isinstance(res, dict) else {}
        return data if isinstance(data, dict) else {}

    def set_leverage(self, symbol: str, leverage: int) -> dict[str, Any]:
        lev_f = _safe_finite_float_or_none(leverage)
        if lev_f is None or lev_f < 1.0:
            return {"success": False, "error": "INVALID_LEVERAGE", "message": f"Invalid leverage: {leverage}"}
        lev = max(1, min(20, int(lev_f)))
        norm_sym = _format_bitunix_symbol(symbol)
        if not self.is_live:
            return {"success": True, "symbol": norm_sym, "leverage": lev, "simulated": True}
        return self._signed_post("/api/v1/futures/account/change_leverage", {"symbol": norm_sym, "marginCoin": "USDT", "leverage": lev})

    def set_margin_mode(self, symbol: str, margin_mode: str = "CROSS") -> dict[str, Any]:
        mode = str(margin_mode or "CROSS").upper()
        norm_sym = _format_bitunix_symbol(symbol)
        if not self.is_live:
            return {"success": True, "symbol": norm_sym, "marginMode": mode, "simulated": True}
        return self._signed_post("/api/v1/futures/account/change_margin_mode", {"symbol": norm_sym, "marginCoin": "USDT", "marginMode": mode})

    def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        if not self.is_live:
            return []
        params = {"symbol": _format_bitunix_symbol(symbol)} if symbol else {}
        res = self._signed_get("/api/v1/futures/trade/get_pending_orders", params)
        data = res.get("data") if isinstance(res, dict) else []
        if isinstance(data, dict):
            data = data.get("orderList") or data.get("list") or []
        return list(data) if isinstance(data, list) else []

    def cancel_order(self, symbol: str, order_id: str) -> dict[str, Any]:
        norm_sym = _format_bitunix_symbol(symbol)
        if not self.is_live:
            return {"success": True, "symbol": norm_sym, "orderId": str(order_id), "simulated": True}
        return self._signed_post("/api/v1/futures/trade/cancel_orders", {"symbol": norm_sym, "orderList": [{"orderId": str(order_id)}]})

    def partial_close(self, symbol: str, pct: float = 0.5) -> dict[str, Any]:
        if isinstance(pct, bool):
            return {"success": False, "error": "INVALID_PCT", "message": f"Invalid partial_close pct: {pct}"}
        try:
            pct_f = float(pct)
        except (TypeError, ValueError, OverflowError):
            pct_f = float("nan")
        if not math.isfinite(pct_f) or pct_f <= 0.0:
            return {"success": False, "error": "INVALID_PCT", "message": f"Invalid partial_close pct: {pct}"}
        frac = max(0.01, min(1.0, pct_f))
        norm_sym = _format_bitunix_symbol(symbol)
        positions = self.fetch_positions() or []
        for pos in positions:
            psym = _format_bitunix_symbol(str(pos.get("symbol") or ""))
            if psym != norm_sym:
                continue
            qty = abs(float(pos.get("contracts") or pos.get("qty") or pos.get("positionAmt") or 0.0))
            if qty <= 0:
                continue
            close_qty = round(qty * frac, 4)
            if close_qty <= 0:
                continue
            side = str(pos.get("side") or "LONG").upper()
            close_side = "SELL" if side == "LONG" else "BUY"
            return self.create_order(symbol=symbol, side=close_side, order_type="market", amount=close_qty, reduce_only=True)
        return {"success": False, "message": f"No open position found for {symbol}"}


if __name__ == "__main__":
    client = BitunixClient()
    print("=== Bitunix 實盤客戶端模組檢測 ===")
    print("Ticker:", client.fetch_ticker("BTC/USDT"))
    print("Balance:", client.fetch_balance())
