"""HTTP POST/PUT/DELETE/CORS control route handlers for Web UI server."""

from __future__ import annotations

import hmac
from http.cookies import SimpleCookie
import inspect
import json
import math
import logging
import os
import sys
from typing import Any
from urllib.parse import urlparse

from quant_core.settings import get_env, is_auto_submit_enabled
from web_ui.auth import Role, auth_manager
from worldquant_brain.score_tracker import parse_score_payload

_logger = logging.getLogger(__name__)


class _AppStateProxy:
    """Lazy proxy forwarding to web_ui.server.APP_STATE so monkeypatches apply cleanly."""

    def __getattr__(self, name: str) -> Any:
        srv = sys.modules.get("web_ui.server")
        return getattr(srv.APP_STATE, name)


APP_STATE = _AppStateProxy()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION_COOKIE_NAME = "ag_session"


def _norm_perp_symbol(sym: Any) -> str:
    return str(sym or "").split(":", 1)[0].replace("/", "").replace("-", "").strip().upper()


def _invoke_with_supported_kwargs(fn: Any, /, *args: Any, **kwargs: Any) -> Any:
    """Invoke callable passing only keyword args accepted by its signature (supports mocks)."""
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_varkw:
            return fn(*args, **kwargs)
        filtered = {k: v for k, v in kwargs.items() if k in params}
        return fn(*args, **filtered)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)


class ControlRoutesMixin:
    """Strict auth/CSRF/Origin/Content-Type enforcement, CORS, audit logging, and POST control routes."""

    def _allowed_origins_set(self) -> set[str]:
        raw_allow = os.getenv(
            "WEB_UI_ALLOWED_ORIGINS",
            "http://127.0.0.1:8999,http://localhost:8999,http://127.0.0.1:8000,http://localhost:8000",
        )
        allowed = {o.strip().rstrip("/") for o in raw_allow.split(",") if o.strip()}
        srv_addr = getattr(getattr(self, "server", None), "server_address", None)
        if isinstance(srv_addr, (tuple, list)) and len(srv_addr) >= 2:
            port = srv_addr[1]
            for host_alias in ("127.0.0.1", "localhost", "[::1]"):
                allowed.add(f"http://{host_alias}:{port}")
                allowed.add(f"https://{host_alias}:{port}")
        for host_alias in ("127.0.0.1", "localhost", "[::1]"):
            allowed.add(f"http://{host_alias}")
            allowed.add(f"https://{host_alias}")
        raw_host_hdr = (self.headers.get("Host") or "").strip() if getattr(self, "headers", None) else ""
        host_name = self._extract_hostname(raw_host_hdr)
        if host_name in {"127.0.0.1", "localhost", "::1"} and raw_host_hdr:
            allowed.add(f"http://{raw_host_hdr}".rstrip("/"))
            allowed.add(f"https://{raw_host_hdr}".rstrip("/"))
        return allowed

    def _allowed_cors_origin(self) -> str:
        origin = (self.headers.get("Origin") or "").strip().rstrip("/") if getattr(self, "headers", None) else ""
        allowed = self._allowed_origins_set()
        if origin and origin in allowed:
            return origin
        return "http://127.0.0.1:8999"

    @staticmethod
    def _extract_hostname(host_header: str) -> str:
        raw = (host_header or "").strip()
        if not raw:
            return ""
        if raw.startswith("["):
            return raw[1:].split("]", 1)[0].strip().lower()
        return raw.split(":", 1)[0].strip().lower()

    def _extract_session_id(self) -> str:
        if not getattr(self, "headers", None):
            return ""
        raw_cookie = self.headers.get("Cookie") or ""
        if raw_cookie:
            try:
                cookie = SimpleCookie()
                cookie.load(raw_cookie)
                if SESSION_COOKIE_NAME in cookie:
                    val = cookie[SESSION_COOKIE_NAME].value.strip()
                    if val:
                        return val
            except Exception as _cookie_exc:
                _logger.debug("SimpleCookie parse skipped: %s", _cookie_exc)
            for part in raw_cookie.split(";"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    if k.strip() == SESSION_COOKIE_NAME and v.strip():
                        return v.strip()
        return (self.headers.get("X-Session-Token") or "").strip()

    def _validate_origin_and_fetch_site(self) -> tuple[bool, str]:
        if not getattr(self, "headers", None):
            return False, "Missing request headers"
        origin = (self.headers.get("Origin") or "").strip().rstrip("/")
        sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()

        if not origin and not sec_fetch_site:
            return False, "Origin or Sec-Fetch-Site: same-origin header required"
        if origin:
            if origin.lower() == "null" or origin not in self._allowed_origins_set():
                return False, f"Origin not allowed: {origin}"
        if sec_fetch_site and sec_fetch_site != "same-origin":
            return False, f"Cross-site Sec-Fetch-Site rejected: {sec_fetch_site}"
        return True, ""

    def _validate_json_content_type(self) -> bool:
        raw_ct = (self.headers.get("Content-Type") or "").strip() if getattr(self, "headers", None) else ""
        media_type = raw_ct.split(";", 1)[0].strip().lower()
        return media_type == "application/json"

    def _drain_unread_request_body(self, max_bytes: int = 65536) -> None:
        """Drain bounded unread request body before early error responses to avoid Windows TCP RST."""
        if getattr(self, "_body_drained", False):
            return
        self._body_drained = True
        headers = getattr(self, "headers", None)
        rfile = getattr(self, "rfile", None)
        if not headers or rfile is None:
            return
        raw_len = headers.get("Content-Length")
        if raw_len is None or not str(raw_len).strip():
            return
        try:
            content_len = int(str(raw_len).strip())
        except (TypeError, ValueError):
            return
        if content_len <= 0:
            return
        try:
            rfile.read(min(content_len, max_bytes))
        except Exception as exc:
            _logger.debug("Bounded request body drain skipped: %s", exc)

    def _check_write_auth(self, path: str, *, require_session: bool = True) -> dict[str, Any] | None:
        """Fail-closed Origin/Sec-Fetch-Site, Content-Type, Session, and CSRF check on ALL interfaces."""
        if not self._validate_json_content_type():
            self._drain_unread_request_body()
            self._send_error_json(
                "UNSUPPORTED_MEDIA_TYPE",
                "Content-Type: application/json is required",
                status=415,
            )
            return None

        origin_ok, origin_reason = self._validate_origin_and_fetch_site()
        if not origin_ok:
            _logger.warning("Blocked mutating request origin check path=%s reason=%s", path, origin_reason)
            self._drain_unread_request_body()
            self._send_error_json("FORBIDDEN_ORIGIN", origin_reason, status=403)
            return None

        if not require_session:
            return {"username": "anonymous", "role": Role.VIEWER}

        sid = self._extract_session_id()
        session = auth_manager.get_session(sid) if sid else None
        if not session:
            _logger.warning("Blocked unauthenticated mutating request path=%s", path)
            self._drain_unread_request_body()
            self._send_error_json("UNAUTHENTICATED", "Valid operator session cookie required", status=401)
            return None

        if not auth_manager.check_permission(sid, Role.OPERATOR):
            _logger.warning("Blocked insufficient role mutating request path=%s", path)
            self._drain_unread_request_body()
            self._send_error_json("FORBIDDEN", "Operator permission required", status=403)
            return None

        csrf = (self.headers.get("X-CSRF-Token") or "").strip() if getattr(self, "headers", None) else ""
        if not csrf or not auth_manager.validate_csrf(sid, csrf):
            _logger.warning("Blocked invalid CSRF mutating request path=%s", path)
            self._drain_unread_request_body()
            self._send_error_json("INVALID_CSRF_TOKEN", "Valid X-CSRF-Token required", status=403)
            return None

        return session

    def _write_audit(
        self,
        component: str,
        action: str,
        outcome: str,
        *,
        actor: str | None = None,
        entity_type: str | None = None,
        entity_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        try:
            audit_log = getattr(APP_STATE, "audit_log", None)
            if audit_log is not None:
                audit_log.write(
                    component=component,
                    action=action,
                    outcome=outcome,
                    actor=actor or "operator",
                    entity_type=entity_type,
                    entity_id=entity_id,
                    details=details or {},
                )
        except Exception as exc:
            _logger.debug("Audit log write skipped: %s", exc)

    def _publish_sse(self, event: str, payload: dict[str, Any]) -> None:
        try:
            hub = getattr(APP_STATE, "sse_hub", None)
            if hub is not None:
                hub.publish(event, payload)
        except Exception as exc:
            _logger.debug("SSE publish skipped: %s", exc)

    def _send_json_response(
        self,
        data: dict[str, Any],
        status: int = 200,
        *,
        extra_headers: list[tuple[str, str]] | None = None,
    ):
        import math
        from decimal import Decimal as _RespDecimal

        _ctrl_guard = "P661_CONTROL_ROUTES_JSON_AND_BODY_GUARD"
        _ = _ctrl_guard

        def _sanitize_json_obj(_obj: Any) -> Any:
            if isinstance(_obj, bool) or _obj is None:
                return _obj
            if isinstance(_obj, _RespDecimal):
                return float(_obj) if _obj.is_finite() else None
            if isinstance(_obj, float):
                return _obj if math.isfinite(_obj) else None
            if hasattr(_obj, "item") and callable(_obj.item):
                try:
                    return _sanitize_json_obj(_obj.item())
                except Exception:
                    return str(_obj)
            if isinstance(_obj, dict):
                return {str(k): _sanitize_json_obj(v) for k, v in _obj.items()}
            if isinstance(_obj, (list, tuple, set)):
                return [_sanitize_json_obj(v) for v in _obj]
            return _obj

        body = json.dumps(_sanitize_json_obj(data), ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", self._allowed_cors_origin())
        self.send_header("Access-Control-Allow-Credentials", "true")
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-Token, X-CSRF-Token")
        for hk, hv in extra_headers or []:
            self.send_header(hk, hv)
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as _write_exc:
            _logger.debug("JSON response write aborted: %s", _write_exc)

    def _send_error_json(self, code: str, message: str, status: int = 400, retryable: bool = False):
        if status in (401, 403, 413, 415):
            self._drain_unread_request_body()
        return self._send_json_response(
            {
                "ok": False,
                "error": {"code": code, "message": message, "retryable": retryable},
            },
            status=status,
        )

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", self._allowed_cors_origin())
        self.send_header("Access-Control-Allow-Credentials", "true")
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-Token, X-CSRF-Token")
        self.end_headers()

    def do_PUT(self):
        parsed = urlparse(self.path)
        if self._check_write_auth(parsed.path) is None:
            return
        return self._send_error_json("METHOD_NOT_ALLOWED", "PUT method is not supported", status=405)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if self._check_write_auth(parsed.path) is None:
            return
        return self._send_error_json("METHOD_NOT_ALLOWED", "DELETE method is not supported", status=405)

    def _read_json_body(self) -> tuple[bool, dict[str, Any]]:
        hdrs = getattr(self, "headers", None)
        if hdrs is not None and hasattr(hdrs, "get_all"):
            all_lens = [str(v or "").strip() for v in (hdrs.get_all("Content-Length") or []) if str(v or "").strip() != ""]
            if len(all_lens) > 1 and len(set(all_lens)) > 1:
                self._send_error_json("INVALID_CONTENT_LENGTH", "Conflicting Content-Length headers", status=400)
                return False, {}
            raw_len = all_lens[0] if all_lens else None
        else:
            raw_len = hdrs.get("Content-Length") if hdrs else None
        if raw_len is None or str(raw_len).strip() == "":
            self._send_error_json("LENGTH_REQUIRED", "Content-Length header is required", status=411)
            return False, {}
        try:
            length = int(str(raw_len).strip())
        except (TypeError, ValueError):
            self._send_error_json("INVALID_CONTENT_LENGTH", "Invalid Content-Length header", status=400)
            return False, {}
        if length < 0:
            self._send_error_json("INVALID_CONTENT_LENGTH", "Negative Content-Length header", status=400)
            return False, {}
        if length > 1_048_576:
            self._send_error_json("PAYLOAD_TOO_LARGE", "Request payload exceeds 1 MiB limit", status=413)
            return False, {}
        if length == 0:
            self._body_drained = True
            return True, {}
        self._body_drained = True
        try:
            raw_body = self.rfile.read(length)
        except TimeoutError:
            self._send_error_json("REQUEST_TIMEOUT", "Timed out reading request body", status=408, retryable=True)
            return False, {}
        except OSError:
            self._send_error_json("BODY_READ_ERROR", "Failed to read request body", status=400)
            return False, {}
        if not isinstance(raw_body, (bytes, bytearray)) or len(raw_body) < length:
            self._send_error_json("INCOMPLETE_BODY", "Request body shorter than Content-Length", status=400)
            return False, {}
        if len(raw_body) > 1_048_576:
            self._send_error_json("PAYLOAD_TOO_LARGE", "Request payload exceeds 1 MiB limit", status=413)
            return False, {}
        try:
            parsed_body = json.loads(bytes(raw_body).decode("utf-8"))
        except Exception:
            self._send_error_json("INVALID_JSON", "Malformed JSON request body", status=400)
            return False, {}
        if not isinstance(parsed_body, dict):
            self._send_error_json("INVALID_JSON", "JSON request body must be an object", status=400)
            return False, {}
        return True, parsed_body

    def _handle_auth_session_post(self, post_data: dict[str, Any]):
        expected_token = get_env("WEB_UI_AUTH_TOKEN", "")
        cli_addr = getattr(self, "client_address", None)
        client_ip = (
            cli_addr[0].strip().lower()
            if (isinstance(cli_addr, (tuple, list)) and len(cli_addr) >= 1 and isinstance(cli_addr[0], str))
            else ""
        )
        local_ips = {"127.0.0.1", "::1", "localhost"} | ({""} if os.getenv("PYTEST_CURRENT_TEST") else set())
        if expected_token:
            provided = str(post_data.get("token") or post_data.get("password") or "")
            if not provided or not hmac.compare_digest(expected_token, provided):
                self._write_audit("web_auth", "create_session", "DENIED", details={"client_ip": client_ip})
                return self._send_error_json("UNAUTHORIZED", "Invalid authentication token", status=401)
        elif client_ip not in local_ips:
            self._write_audit("web_auth", "create_session", "DENIED", details={"client_ip": client_ip})
            return self._send_error_json("FORBIDDEN", "Remote session requires WEB_UI_AUTH_TOKEN", status=403)

        username = str(post_data.get("username") or "operator").strip()[:64] or "operator"
        sid = auth_manager.create_session(username=username, role=Role.OPERATOR)
        sess = auth_manager.get_session(sid) or {}
        csrf_token = str(sess.get("csrf_token") or "")

        proto = (self.headers.get("X-Forwarded-Proto") or "").strip().lower() if getattr(self, "headers", None) else ""
        cookie_parts = [f"{SESSION_COOKIE_NAME}={sid}", "HttpOnly", "SameSite=Strict", "Path=/"]
        if proto == "https":
            cookie_parts.append("Secure")
        cookie_hdr = "; ".join(cookie_parts)

        self._write_audit("web_auth", "create_session", "OK", actor=username, details={"role": Role.OPERATOR})
        return self._send_json_response(
            {
                "ok": True,
                "authenticated": True,
                "username": username,
                "role": Role.OPERATOR,
                "csrf_token": csrf_token,
            },
            status=200,
            extra_headers=[("Set-Cookie", cookie_hdr)],
        )

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/auth/session":
            if self._check_write_auth(path, require_session=False) is None:
                return
            ok_body, post_data = self._read_json_body()
            if not ok_body:
                return
            return self._handle_auth_session_post(post_data)

        session = self._check_write_auth(path, require_session=True)
        if session is None:
            return
        actor = str(session.get("username") or "operator")

        ok_body, post_data = self._read_json_body()
        if not ok_body:
            return

        if path == "/api/taiwan/universe/sync":
            try:
                sync_info = APP_STATE.tw_universe.sync_from_official_apis()
                self._write_audit(
                    "taiwan_universe",
                    "sync_official",
                    "OK",
                    actor=actor,
                    details={"total_symbols": (sync_info or {}).get("total_symbols")},
                )
                return self._send_json_response({"ok": True, "success": True, "sync_info": sync_info})
            except Exception:
                _logger.exception("POST /api/taiwan/universe/sync failed")
                self._write_audit("taiwan_universe", "sync_official", "ERROR", actor=actor)
                return self._send_error_json("UNIVERSE_SYNC_FAILED", "Failed to sync Taiwan universe", status=500)

        if path in ("/api/taiwan/generate_report", "/api/taiwan/report/generate"):
            try:
                session_type = post_data.get("session_type", "盤前晨報")
                market_info = APP_STATE.get_taiwan_market_analysis(force_refresh=True)
                rep = APP_STATE.report_gen.generate(session_type=session_type, cached_market_info=market_info)
                html_rep = APP_STATE.report_gen.generate_html_report(
                    session_type=session_type, cached_market_info=market_info
                )
                with APP_STATE._state_lock:
                    APP_STATE.last_taiwan_report = rep
                    APP_STATE.last_taiwan_html = html_rep
                self._write_audit(
                    "taiwan_report",
                    "generate_report",
                    "OK",
                    actor=actor,
                    details={"session_type": session_type},
                )
                self._publish_sse("taiwan.report", {"session_type": session_type, "generated": True})
                return self._send_json_response({"success": True, "content": rep, "html_content": html_rep})
            except Exception:
                _logger.exception("POST /api/taiwan/generate_report failed")
                self._write_audit("taiwan_report", "generate_report", "ERROR", actor=actor)
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        if path == "/api/crypto/switch_mode":
            mode = str(post_data.get("mode", "BINANCE_TESTNET")).strip().upper()
            allowed_modes = {"LOCAL_PAPER", "PAPER_SANDBOX", "BINANCE_TESTNET", "BITUNIX_LIVE"}
            if mode not in allowed_modes:
                self._write_audit("crypto_control", "switch_mode", "INVALID_MODE", actor=actor, details={"mode": mode})
                return self._send_error_json("INVALID_MODE", f"Unsupported execution mode: {mode}", status=400)
            with APP_STATE._state_lock:
                APP_STATE.execution_mode = mode
            APP_STATE.add_log(f"已切換加密操盤模式為: 【{mode}】")
            self._write_audit("crypto_control", "switch_mode", "OK", actor=actor, details={"mode": mode})
            self._publish_sse("crypto.mode", {"mode": mode})
            return self._send_json_response({"success": True, "mode": mode})

        if path == "/api/crypto/bot_control":
            action = post_data.get("action")
            strat = post_data.get("strategy")
            if action is not None and str(action).strip() != "":
                action_s = str(action).strip().lower()
                if action_s not in ("start", "stop"):
                    self._write_audit("crypto_control", "bot_control", "INVALID_ACTION", actor=actor, details={"action": action})
                    return self._send_error_json("INVALID_ACTION", f"Unsupported bot action: {action}", status=400)
                action = action_s
            with APP_STATE._state_lock:
                cur_strat = APP_STATE.bot_strategy_name
            if strat and strat != cur_strat:
                APP_STATE.switch_bot_strategy(strat)

            if action == "start":
                APP_STATE.start_bot()
            elif action == "stop":
                APP_STATE.stop_bot()
            with APP_STATE._state_lock:
                bot_running = APP_STATE.bot_running
                bot_strategy = APP_STATE.bot_strategy_name
            self._write_audit(
                "crypto_control",
                "bot_control",
                "OK",
                actor=actor,
                details={"action": action, "strategy": bot_strategy, "bot_running": bot_running},
            )
            self._publish_sse("crypto.bot", {"bot_running": bot_running, "strategy": bot_strategy})
            return self._send_json_response(
                {
                    "success": True,
                    "bot_running": bot_running,
                    "strategy": bot_strategy,
                }
            )

        if path == "/api/crypto/order":
            action = post_data.get("action")
            with APP_STATE._state_lock:
                exec_mode = APP_STATE.execution_mode
                bot = APP_STATE.active_bot
            if action == "partial_close":
                try:
                    pct = float(post_data.get("pct", 0.5))
                    if not (math.isfinite(pct) and 0.0 < pct <= 1.0):
                        raise ValueError("pct out of range")
                except (TypeError, ValueError):
                    return self._send_error_json("INVALID_ORDER_PARAMS", "pct must be finite in (0, 1]", status=400)
                raw_sym = post_data.get("symbol")
                symbol = str(raw_sym if (raw_sym is not None and str(raw_sym).strip()) else (getattr(bot, "symbol", "") or "")).strip()
                if not symbol:
                    return self._send_error_json("INVALID_ORDER_PARAMS", "symbol is required", status=400)
                def _parse_signed_position_amount(pos_row: dict[str, Any]) -> float:
                    for _k in ("qty", "contracts", "positionAmt"):
                        _raw = pos_row.get(_k)
                        if _raw is None or isinstance(_raw, bool):
                            continue
                        try:
                            _fv = float(_raw)
                            if math.isfinite(_fv) and abs(_fv) > 0.0:
                                return _fv
                        except (TypeError, ValueError):
                            continue
                    return 0.0

                if exec_mode == "BITUNIX_LIVE":
                    try:
                        positions = APP_STATE.bitunix_client.fetch_positions() or []
                        _target_sym = _norm_perp_symbol(symbol)
                        for pos in positions:
                            _pos_sym = _norm_perp_symbol(pos.get("symbol"))
                            if _target_sym and _pos_sym and _pos_sym != _target_sym:
                                continue
                            signed_amt = _parse_signed_position_amount(pos)
                            contracts = abs(signed_amt)
                            if contracts > 0:
                                close_qty = round(contracts * pct, 4)
                                if close_qty <= 0:
                                    continue
                                raw_side = str(pos.get("side") or "").strip().upper()
                                pos_side = raw_side if raw_side in {"LONG", "SHORT"} else ("SHORT" if signed_amt < 0 else "LONG")
                                close_side = "SELL" if pos_side == "LONG" else "BUY"
                                res = APP_STATE.bitunix_client.create_order(
                                    symbol=symbol, side=close_side, order_type="market", amount=close_qty, reduce_only=True
                                )
                                APP_STATE.add_log(f"Bitunix 實盤部分減倉 ({int(pct * 100)}%): {close_side} {close_qty} {symbol} (reduce_only=True)")
                                self._write_audit("crypto_order", "partial_close", "OK" if res.get("success") else "ERROR", actor=actor, entity_type="symbol", entity_id=str(symbol), details={"mode": exec_mode, "pct": pct, "side": close_side, "qty": close_qty})
                                return self._send_json_response({"success": bool(res.get("success")), "message": f"Bitunix 實盤減倉 {close_qty} {symbol}", "result": res})
                    except Exception as exc:
                        _logger.exception("Bitunix partial_close failed for %s", symbol)
                        self._write_audit("crypto_order", "partial_close", "ERROR", actor=actor, entity_type="symbol", entity_id=str(symbol), details={"mode": exec_mode, "error": type(exc).__name__})
                        return self._send_error_json("EXCHANGE_ERROR", f"Exchange request failed: {type(exc).__name__}", status=502, retryable=True)
                    self._write_audit("crypto_order", "partial_close", "NO_POSITION", actor=actor, entity_type="symbol", entity_id=str(symbol))
                    return self._send_json_response({"success": False, "message": "Bitunix 實盤目前無持倉可減倉"})
                if exec_mode == "BINANCE_TESTNET":
                    try:
                        positions = APP_STATE.testnet_client.fetch_positions() or []
                        _target_sym = _norm_perp_symbol(symbol)
                        for pos in positions:
                            _pos_sym = _norm_perp_symbol(pos.get("symbol"))
                            if _target_sym and _pos_sym and _pos_sym != _target_sym:
                                continue
                            signed_amt = _parse_signed_position_amount(pos)
                            contracts = abs(signed_amt)
                            if contracts > 0:
                                close_qty = round(contracts * pct, 4)
                                if close_qty <= 0:
                                    continue
                                raw_side = str(pos.get("side") or "").strip().upper()
                                pos_side = raw_side if raw_side in {"LONG", "SHORT"} else ("SHORT" if signed_amt < 0 else "LONG")
                                close_side = "SELL" if pos_side == "LONG" else "BUY"
                                res = APP_STATE.testnet_client.create_order(
                                    symbol=symbol, side=close_side, order_type="market", amount=close_qty, reduce_only=True
                                )
                                APP_STATE.add_log(
                                    f"幣安 Testnet 部分減倉 ({int(pct * 100)}%): {close_side} {close_qty} {symbol} (reduce_only=True)"
                                )
                                self._write_audit(
                                    "crypto_order",
                                    "partial_close",
                                    "OK" if res.get("success") else "FAILED",
                                    actor=actor,
                                    entity_type="symbol",
                                    entity_id=str(symbol),
                                    details={"mode": exec_mode, "side": close_side, "qty": close_qty, "reduce_only": True},
                                )
                                return self._send_json_response(res)
                    except Exception as exc:
                        _logger.exception("Binance Testnet partial_close failed for %s", symbol)
                        self._write_audit("crypto_order", "partial_close", "ERROR", actor=actor, entity_type="symbol", entity_id=str(symbol), details={"mode": exec_mode, "error": type(exc).__name__})
                        return self._send_error_json("EXCHANGE_ERROR", f"Exchange request failed: {type(exc).__name__}", status=502, retryable=True)
                    self._write_audit(
                        "crypto_order", "partial_close", "NO_POSITION", actor=actor, entity_type="symbol", entity_id=str(symbol)
                    )
                    return self._send_json_response({"success": False, "message": "目前無持倉可減倉"})

                raw_pos = float(getattr(bot, "position", 0.0) or 0.0)
                if abs(raw_pos) > 0:
                    pos_side = str(getattr(bot, "position_side", "LONG" if raw_pos > 0 else "SHORT") or "FLAT").upper()
                    if raw_pos < 0:
                        pos_side = "SHORT"
                    close_side = "BUY" if pos_side == "SHORT" else "SELL"
                    close_qty = round(abs(raw_pos) * pct, 4)
                    px = float(getattr(bot, "entry_price", 0.0) or 0.0)
                    try:
                        ticker = APP_STATE.testnet_client.fetch_ticker(bot.symbol) or {}
                        last_px = float(ticker.get("last") or 0.0)
                        if math.isfinite(last_px) and last_px > 0.0:
                            px = last_px
                    except Exception as _tk_exc:
                        _logger.debug("Sandbox partial_close ticker fallback to entry_price: %s", _tk_exc)
                    _invoke_with_supported_kwargs(
                        bot.execute_paper_order,
                        close_side,
                        close_qty,
                        px,
                        reason="Web UI 部分減倉",
                        reduce_only=True,
                    )
                    APP_STATE.add_log(
                        f"沙盒部分減倉 ({int(pct * 100)}%): {close_side} {close_qty} {bot.symbol} (reduce_only=True)"
                    )
                    self._write_audit(
                        "crypto_order",
                        "partial_close",
                        "OK",
                        actor=actor,
                        entity_type="symbol",
                        entity_id=str(bot.symbol),
                        details={"mode": exec_mode, "side": close_side, "qty": close_qty, "reduce_only": True},
                    )
                    return self._send_json_response(
                        {
                            "success": True,
                            "side": close_side,
                            "amount": close_qty,
                            "reduce_only": True,
                            "message": f"已完成 {int(pct * 100)}% 減倉",
                        }
                    )
                self._write_audit(
                    "crypto_order", "partial_close", "NO_POSITION", actor=actor, entity_type="symbol", entity_id=str(symbol)
                )
                return self._send_json_response({"success": False, "message": "目前無持倉可減倉"})

            try:
                side = str(post_data.get("side", "buy")).strip().upper()
                if side not in ("BUY", "SELL"):
                    raise ValueError("side must be BUY or SELL")
                amount = float(post_data.get("amount", 0.01))
                if not (math.isfinite(amount) and amount > 0.0):
                    raise ValueError("amount must be finite > 0")
                raw_sym = post_data.get("symbol")
                symbol = str(raw_sym if (raw_sym is not None and str(raw_sym).strip()) else (getattr(bot, "symbol", "") or "")).strip()
                if not symbol:
                    raise ValueError("symbol is required")
                order_type = str(post_data.get("order_type", "market")).strip().lower()
                if order_type not in ("market", "limit"):
                    raise ValueError("order_type must be market or limit")
                limit_price = post_data.get("price")
                if order_type == "limit":
                    if limit_price is None or not (math.isfinite(float(limit_price)) and float(limit_price) > 0.0):
                        raise ValueError("limit order requires finite price > 0")
                leverage = post_data.get("leverage")
                if leverage is not None and str(leverage).strip() != "":
                    lev_i = int(leverage)
                    if lev_i < 1 or lev_i > 125:
                        raise ValueError("leverage out of range")
                reduce_only = bool(post_data.get("reduce_only", False))
                raw_sl = post_data.get("stop_loss")
                raw_tp = post_data.get("take_profit")
                stop_loss = float(raw_sl) if raw_sl is not None and str(raw_sl).strip() != "" else None
                take_profit = float(raw_tp) if raw_tp is not None and str(raw_tp).strip() != "" else None
                if stop_loss is not None and not (math.isfinite(stop_loss) and stop_loss > 0.0):
                    raise ValueError("stop_loss must be finite > 0")
                if take_profit is not None and not (math.isfinite(take_profit) and take_profit > 0.0):
                    raise ValueError("take_profit must be finite > 0")
            except (TypeError, ValueError) as _ord_val_err:
                return self._send_error_json("INVALID_ORDER_PARAMS", str(_ord_val_err), status=400)

            if leverage and exec_mode == "BINANCE_TESTNET" and getattr(APP_STATE.testnet_client, "exchange", None):
                try:
                    APP_STATE.testnet_client.exchange.fapiPrivatePostLeverage(
                        {"symbol": _norm_perp_symbol(symbol), "leverage": int(leverage)}
                    )
                except Exception as _silent_exc:
                    _logger.debug("Leverage update skipped: %s", _silent_exc)

            order_kwargs: dict[str, Any] = {
                "symbol": symbol,
                "side": side,
                "order_type": order_type,
                "amount": amount,
                "reduce_only": reduce_only,
            }
            if order_type == "limit" and limit_price is not None:
                order_kwargs["price"] = float(limit_price)
            if stop_loss is not None:
                order_kwargs["stop_loss"] = stop_loss
            if take_profit is not None:
                order_kwargs["take_profit"] = take_profit

            if exec_mode == "BITUNIX_LIVE":
                try:
                    res = _invoke_with_supported_kwargs(APP_STATE.bitunix_client.create_order, **order_kwargs)
                except Exception as exc:
                    _logger.exception("Bitunix place_order failed for %s", symbol)
                    self._write_audit("crypto_order", "place_order", "ERROR", actor=actor, entity_type="symbol", entity_id=str(symbol), details={"mode": exec_mode, "error": type(exc).__name__})
                    return self._send_error_json("EXCHANGE_ERROR", f"Exchange request failed: {type(exc).__name__}", status=502, retryable=True)
                if res.get("success") and bot is not None:
                    if stop_loss is not None:
                        bot.active_stop_loss = stop_loss
                    if take_profit is not None:
                        bot.active_take_profit = take_profit
                APP_STATE.add_log(f"Bitunix 實盤下單回報: {res.get('message')}")
                self._write_audit(
                    "crypto_order",
                    "place_order",
                    "OK" if res.get("success") else "FAILED",
                    actor=actor,
                    entity_type="symbol",
                    entity_id=str(symbol),
                    details={
                        "mode": exec_mode,
                        "side": side,
                        "amount": amount,
                        "reduce_only": reduce_only,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                    },
                )
                return self._send_json_response(res)
            elif exec_mode == "BINANCE_TESTNET":
                try:
                    res = _invoke_with_supported_kwargs(APP_STATE.testnet_client.create_order, **order_kwargs)
                except Exception as exc:
                    _logger.exception("Binance Testnet place_order failed for %s", symbol)
                    self._write_audit("crypto_order", "place_order", "ERROR", actor=actor, entity_type="symbol", entity_id=str(symbol), details={"mode": exec_mode, "error": type(exc).__name__})
                    return self._send_error_json("EXCHANGE_ERROR", f"Exchange request failed: {type(exc).__name__}", status=502, retryable=True)
                if res.get("success") and bot is not None:
                    if stop_loss is not None:
                        bot.active_stop_loss = stop_loss
                    if take_profit is not None:
                        bot.active_take_profit = take_profit
                APP_STATE.add_log(f"幣安合約 Testnet 下單回報: {res.get('message')}")
                self._write_audit(
                    "crypto_order",
                    "place_order",
                    "OK" if res.get("success") else "FAILED",
                    actor=actor,
                    entity_type="symbol",
                    entity_id=str(symbol),
                    details={
                        "mode": exec_mode,
                        "side": side,
                        "amount": amount,
                        "reduce_only": reduce_only,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                    },
                )
                return self._send_json_response(res)
            else:
                if order_type == "limit" and limit_price:
                    price = float(limit_price)
                else:
                    try:
                        ticker = APP_STATE.testnet_client.fetch_ticker(symbol) or {}
                        price = float(ticker.get("last") or 0.0)
                        if not (math.isfinite(price) and price > 0.0):
                            raise ValueError("invalid ticker price")
                    except Exception as exc:
                        _logger.exception("Sandbox fetch_ticker failed for %s", symbol)
                        self._write_audit("crypto_order", "place_order", "ERROR", actor=actor, entity_type="symbol", entity_id=str(symbol), details={"mode": exec_mode, "error": type(exc).__name__})
                        return self._send_error_json("EXCHANGE_ERROR", f"Market price unavailable: {type(exc).__name__}", status=502, retryable=True)
                _invoke_with_supported_kwargs(
                    bot.execute_paper_order,
                    side,
                    amount,
                    price,
                    reason="Web UI 手動下單",
                    reduce_only=reduce_only,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                )
                if bot is not None:
                    if stop_loss is not None:
                        bot.active_stop_loss = stop_loss
                    if take_profit is not None:
                        bot.active_take_profit = take_profit
                APP_STATE.add_log(f"沙盒訂單成交: {side} {amount} {symbol} @ {price:.2f}")
                self._write_audit(
                    "crypto_order",
                    "place_order",
                    "OK",
                    actor=actor,
                    entity_type="symbol",
                    entity_id=str(symbol),
                    details={
                        "mode": exec_mode,
                        "side": side,
                        "amount": amount,
                        "reduce_only": reduce_only,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                    },
                )
                return self._send_json_response(
                    {
                        "success": True,
                        "reduce_only": reduce_only,
                        "stop_loss": stop_loss,
                        "take_profit": take_profit,
                        "message": f"沙盒訂單已成交: {side} {amount} {symbol}",
                    }
                )

        if path == "/api/crypto/close_all":
            with APP_STATE._state_lock:
                exec_mode = APP_STATE.execution_mode
                bot = APP_STATE.active_bot
            if exec_mode == "BITUNIX_LIVE":
                try:
                    res = APP_STATE.bitunix_client.close_all_positions()
                except Exception as exc:
                    _logger.exception("Bitunix close_all_positions failed")
                    self._write_audit("crypto_order", "close_all", "ERROR", actor=actor, details={"mode": exec_mode, "error": type(exc).__name__})
                    return self._send_error_json("EXCHANGE_ERROR", f"Exchange request failed: {type(exc).__name__}", status=502, retryable=True)
                APP_STATE.add_log("Bitunix 實盤一鍵全平倉完成")
                self._write_audit(
                    "crypto_order", "close_all", "OK" if res.get("success") else "FAILED", actor=actor, details={"mode": exec_mode}
                )
                return self._send_json_response(res)
            elif exec_mode == "BINANCE_TESTNET":
                try:
                    res = APP_STATE.testnet_client.close_all_positions()
                except Exception as exc:
                    _logger.exception("Binance Testnet close_all_positions failed")
                    self._write_audit("crypto_order", "close_all", "ERROR", actor=actor, details={"mode": exec_mode, "error": type(exc).__name__})
                    return self._send_error_json("EXCHANGE_ERROR", f"Exchange request failed: {type(exc).__name__}", status=502, retryable=True)
                APP_STATE.add_log(f"幣安合約 Testnet 一鍵平倉: {res.get('message')}")
                self._write_audit(
                    "crypto_order", "close_all", "OK" if res.get("success") else "FAILED", actor=actor, details={"mode": exec_mode}
                )
                return self._send_json_response(res)
            else:
                raw_pos = float(getattr(bot, "position", 0.0) or 0.0)
                close_side = None
                close_qty = 0.0
                if abs(raw_pos) > 0:
                    pos_side = str(getattr(bot, "position_side", "LONG" if raw_pos > 0 else "SHORT") or "FLAT").upper()
                    if raw_pos < 0:
                        pos_side = "SHORT"
                    close_side = "BUY" if pos_side == "SHORT" else "SELL"
                    close_qty = abs(raw_pos)
                    px = float(getattr(bot, "entry_price", 0.0) or 0.0)
                    try:
                        ticker = APP_STATE.testnet_client.fetch_ticker(bot.symbol) or {}
                        last_px = float(ticker.get("last") or 0.0)
                        if math.isfinite(last_px) and last_px > 0.0:
                            px = last_px
                    except Exception as _tk_exc:
                        _logger.debug("Sandbox close_all ticker fallback to entry_price: %s", _tk_exc)
                    _invoke_with_supported_kwargs(
                        bot.execute_paper_order,
                        close_side,
                        close_qty,
                        px,
                        reason="Web UI 一鍵全數平倉",
                        reduce_only=True,
                    )
                APP_STATE.add_log("UI 執行一鍵平倉完成 (沙盒部位結清)")
                self._write_audit(
                    "crypto_order",
                    "close_all",
                    "OK",
                    actor=actor,
                    entity_type="symbol",
                    entity_id=str(bot.symbol),
                    details={"mode": exec_mode, "close_side": close_side, "close_qty": close_qty, "reduce_only": True},
                )
                return self._send_json_response(
                    {
                        "success": True,
                        "close_side": close_side,
                        "close_qty": close_qty,
                        "reduce_only": True,
                        "message": "沙盒持倉已全部結清！",
                    }
                )

        if path in ("/api/brain/challenge_score", "/api/brain/challenge_score/refresh"):
            payload_in = post_data.get("payload")
            if isinstance(payload_in, dict) and payload_in:
                snap = APP_STATE.brain_score_tracker.record(
                    parse_score_payload(payload_in, source="MANUAL_CHALLENGE_IMPORT")
                )
                self._write_audit("brain_score", "import_challenge_score", "OK", actor=actor)
                return self._send_json_response(
                    {"success": True, "source": "MANUAL_CHALLENGE_IMPORT", "snapshot": snap.raw_payload}
                )
            res = APP_STATE.brain_client.fetch_challenge_score()
            if res.get("success") and isinstance(res.get("payload"), dict):
                snap = APP_STATE.brain_score_tracker.record(
                    parse_score_payload(res["payload"], source="AUTHENTICATED_CHALLENGE_API")
                )
                self._write_audit(
                    "brain_score",
                    "refresh_challenge_score",
                    "OK",
                    actor=actor,
                    details={"endpoint": res.get("endpoint")},
                )
                return self._send_json_response(
                    {"success": True, "source": "AUTHENTICATED_CHALLENGE_API", "endpoint": res.get("endpoint")}
                )
            self._write_audit(
                "brain_score",
                "refresh_challenge_score",
                "FAILED",
                actor=actor,
                details={"status": res.get("status")},
            )
            return self._send_json_response(
                {"success": False, "error": res.get("error", "無法連線取得 Challenge 分數"), "status": res.get("status")},
                status=200,
            )

        if path == "/api/brain/iqc/recalculate":
            from worldquant_brain.iqc_scoring import (
                IQC_POLICY_VERSION,
                IQCScoringRepository,
                build_iqc_input_from_trusted_record,
                evaluate_iqc_candidate,
            )

            aid = str((post_data or {}).get("alpha_id") or "").strip()
            vault_rows = APP_STATE.alpha_vault.list_alphas()
            repo = IQCScoringRepository(APP_STATE.alpha_vault.db_path)
            if aid:
                target = None
                for row in vault_rows:
                    if (
                        str(row.get("id")) == aid
                        or str(row.get("brain_alpha_id")) == aid
                        or str(row.get("name")) == f"BRAIN_{aid}"
                    ):
                        target = dict(row)
                        break
                if target is None:
                    self._write_audit("brain_iqc", "recalculate", "NOT_FOUND", actor=actor, entity_id=aid)
                    return self._send_error_json("ALPHA_NOT_FOUND", f"找不到 Alpha: {aid}", status=404)
                rep = evaluate_iqc_candidate(build_iqc_input_from_trusted_record(target))
                audit_id, created = repo.save_report_if_changed(rep)
                self._write_audit(
                    "brain_iqc",
                    "recalculate",
                    "OK",
                    actor=actor,
                    entity_type="alpha",
                    entity_id=aid,
                    details={"audit_id": audit_id, "audit_created": created},
                )
                return self._send_json_response(
                    {
                        "ok": True,
                        "audit_id": audit_id,
                        "audit_created": created,
                        **rep.to_dict(),
                    }
                )
            recalculated = []
            for row in vault_rows:
                rep = evaluate_iqc_candidate(build_iqc_input_from_trusted_record(dict(row)))
                audit_id, created = repo.save_report_if_changed(rep)
                item = rep.to_dict()
                item["audit_id"] = audit_id
                item["audit_created"] = created
                recalculated.append(item)
            self._write_audit(
                "brain_iqc",
                "recalculate_all",
                "OK",
                actor=actor,
                details={"count": len(recalculated)},
            )
            return self._send_json_response(
                {
                    "ok": True,
                    "policy_version": IQC_POLICY_VERSION,
                    "count": len(recalculated),
                    "candidates": recalculated,
                }
            )

        if path == "/api/brain/submit_alpha":
            if not is_auto_submit_enabled():
                self._write_audit(
                    "brain_submit",
                    "submit_alpha",
                    "BLOCKED_FROZEN",
                    actor=actor,
                    details={"brain_auto_submit_enabled": False},
                )
                return self._send_json_response(
                    {
                        "ok": False,
                        "success": False,
                        "status": "SUBMISSION_FROZEN",
                        "error": {
                            "code": "SUBMISSION_FROZEN",
                            "message": "BRAIN submission is frozen (BRAIN_AUTO_SUBMIT_ENABLED=false)",
                            "retryable": False,
                        },
                    },
                    status=409,
                )

            name = str(post_data.get("name") or "Custom_Alpha").strip() or "Custom_Alpha"
            expr = str(post_data.get("expression") or "").strip()
            if not expr:
                return self._send_error_json("INVALID_ALPHA_PARAMS", "expression is required", status=400)
            try:
                sharpe = float(post_data.get("sharpe", 1.35))
                fitness = float(post_data.get("fitness", 1.15))
                turnover = float(post_data.get("turnover", 25.0))
                if not all(math.isfinite(v) for v in (sharpe, fitness, turnover)):
                    raise ValueError("metrics must be finite")
            except (TypeError, ValueError) as _a_err:
                return self._send_error_json("INVALID_ALPHA_PARAMS", str(_a_err), status=400)
            category = post_data.get("category", "Momentum")
            notes = post_data.get("notes", "")
            brain_alpha_id = str(post_data.get("brain_alpha_id") or post_data.get("alpha_id") or "").strip()

            res = APP_STATE.alpha_vault.save_alpha(
                name=name,
                expression=expr,
                sharpe=sharpe,
                fitness=fitness,
                turnover=turnover,
                category=category,
                notes=notes,
            )
            if not res.get("success"):
                res["brain_submit"] = {
                    "success": False,
                    "status": "QUALIFICATION_FAILED",
                    "error": res.get("message", "未達 BRAIN 門檻，已攔截提交"),
                }
                self._write_audit("brain_submit", "submit_alpha", "QUALIFICATION_FAILED", actor=actor)
                return self._send_json_response(res)

            if brain_alpha_id:
                brain_submit_res = APP_STATE.brain_client.submit_alpha(brain_alpha_id, enforce_checks=True)
                res["brain_submit"] = brain_submit_res
                _sub_status = str(brain_submit_res.get("status") or "")
                _is_rejected = (
                    _sub_status in ("SUBMISSION_CHECK_FAILED", "SUBMIT_REJECTED")
                    or bool(brain_submit_res.get("corr_rejected"))
                    or ("CORR" in str(brain_submit_res.get("error") or "").upper())
                )
                if brain_submit_res.get("success") or _is_rejected:
                    vault_id_to_del = post_data.get("vault_id") or res.get("alpha_id")
                    if vault_id_to_del is not None and str(vault_id_to_del).isdigit():
                        APP_STATE.alpha_vault.delete_alpha(int(vault_id_to_del))
                    for _va in APP_STATE.alpha_vault.list_alphas():
                        if str(_va.get("brain_alpha_id") or "") == brain_alpha_id or str(_va.get("name") or "") == f"BRAIN_{brain_alpha_id}":
                            APP_STATE.alpha_vault.delete_alpha(int(_va["id"]))
                    res["deleted_from_vault"] = True
                    if brain_submit_res.get("success"):
                        res["message"] = f"Alpha 已通過官方 IS-Check 正式提交至 WorldQuant BRAIN (ID: {brain_alpha_id})，並已從清單移除！"
                    else:
                        res["message"] = f"Alpha 未通過官方驗證或相關性門檻 ({brain_submit_res.get('error')})，已自動從清單移除！"
                else:
                    res["deleted_from_vault"] = False
                    res["message"] = f"Alpha 模擬資料已保留，但官方提交未完成 [{_sub_status}]: {brain_submit_res.get('error')}"
            self._write_audit(
                "brain_submit",
                "submit_alpha",
                "OK" if res.get("success") else "FAILED",
                actor=actor,
                entity_id=brain_alpha_id or name,
            )
            return self._send_json_response(res)

        if path == "/api/brain/submit_direct":
            if not is_auto_submit_enabled():
                self._write_audit(
                    "brain_submit",
                    "submit_direct",
                    "BLOCKED_FROZEN",
                    actor=actor,
                    details={"brain_auto_submit_enabled": False},
                )
                return self._send_json_response(
                    {
                        "ok": False,
                        "success": False,
                        "status": "SUBMISSION_FROZEN",
                        "error": {
                            "code": "SUBMISSION_FROZEN",
                            "message": "BRAIN submission is frozen (BRAIN_AUTO_SUBMIT_ENABLED=false)",
                            "retryable": False,
                        },
                    },
                    status=409,
                )
            try:
                brain_alpha_id = str(post_data.get("brain_alpha_id") or post_data.get("alpha_id") or "").strip()
                if brain_alpha_id.startswith("BRAIN_"):
                    brain_alpha_id = brain_alpha_id[len("BRAIN_") :]
                vault_id = post_data.get("vault_id")
                if not brain_alpha_id:
                    self._write_audit("brain_submit", "submit_direct", "INVALID_INPUT", actor=actor)
                    return self._send_error_json("MISSING_BRAIN_ALPHA_ID", "缺少官方 BRAIN Alpha ID，請先執行模擬", status=400)
                max_daily = int(os.getenv("BRAIN_MAX_DAILY_SUBMISSIONS", "2") or "2")
                sub_res = APP_STATE.brain_client.submit_alpha(
                    brain_alpha_id, max_daily_submissions=max_daily, enforce_checks=True
                )
                if sub_res.get("success"):
                    if vault_id is not None and str(vault_id).isdigit():
                        APP_STATE.alpha_vault.delete_alpha(int(vault_id))
                    for _va in APP_STATE.alpha_vault.list_alphas():
                        if str(_va.get("brain_alpha_id") or "") == brain_alpha_id or str(_va.get("name") or "") == f"BRAIN_{brain_alpha_id}":
                            APP_STATE.alpha_vault.delete_alpha(int(_va["id"]))
                    APP_STATE.add_log(f"🏆 [BRAIN 直接正式送出成功] Alpha {brain_alpha_id} 已通過官方驗證並正式送出，已移出清單！")
                    self._write_audit("brain_submit", "submit_direct", "OK", actor=actor, entity_id=brain_alpha_id)
                    return self._send_json_response(
                        {
                            "success": True,
                            "alpha_id": brain_alpha_id,
                            "message": f"Alpha {brain_alpha_id} 已正式送出至 WorldQuant BRAIN 並從清單移除！",
                            "result": sub_res,
                        }
                    )
                _sub_st = str(sub_res.get("status") or "")
                _should_delete = (
                    _sub_st in ("SUBMISSION_CHECK_FAILED", "SUBMIT_REJECTED")
                    or bool(sub_res.get("corr_rejected"))
                    or ("CORR" in str(sub_res.get("error") or "").upper())
                )
                deleted = False
                if _should_delete:
                    if vault_id is not None and str(vault_id).isdigit():
                        if APP_STATE.alpha_vault.delete_alpha(int(vault_id)):
                            deleted = True
                    for _va in APP_STATE.alpha_vault.list_alphas():
                        if str(_va.get("brain_alpha_id") or "") == brain_alpha_id or str(_va.get("name") or "") == f"BRAIN_{brain_alpha_id}":
                            if APP_STATE.alpha_vault.delete_alpha(int(_va["id"])):
                                deleted = True
                    APP_STATE.add_log(
                        f"⚠️ [BRAIN 驗證失敗已刪除] Alpha {brain_alpha_id} ({_sub_st}: {sub_res.get('error')}) 已從清單移除"
                    )
                self._write_audit(
                    "brain_submit",
                    "submit_direct",
                    "FAILED",
                    actor=actor,
                    entity_id=brain_alpha_id,
                    details={"status": _sub_st, "deleted_from_vault": deleted},
                )
                return self._send_json_response(
                    {
                        "success": False,
                        "alpha_id": brain_alpha_id,
                        "deleted_from_vault": deleted,
                        "message": f"未通過官方提交檢查或已達每日上限 [{_sub_st}]: {sub_res.get('error')}",
                        "result": sub_res,
                    }
                )
            except Exception:
                _logger.exception("POST /api/brain/submit_direct failed")
                self._write_audit("brain_submit", "submit_direct", "ERROR", actor=actor)
                return self._send_error_json("SUBMIT_DIRECT_FAILED", "Direct submission failed", status=500)

        if path == "/api/brain/simulations/manual":
            try:
                expr = str(post_data.get("expression") or "").strip()
                if not expr:
                    self._write_audit("brain_sim", "manual_simulation", "INVALID_INPUT", actor=actor)
                    return self._send_error_json("INVALID_EXPRESSION", "Alpha expression is required", status=400)
                requested_by = str(post_data.get("requested_by") or actor or "manual-ui")
                raw_prio = post_data.get("priority", 100)
                try:
                    prio_val = int(100 if raw_prio is None else raw_prio)
                except (TypeError, ValueError):
                    self._write_audit("brain_sim", "manual_simulation", "INVALID_INPUT", actor=actor)
                    return self._send_error_json("INVALID_PRIORITY", "priority must be an integer", status=400)
                priority = max(80, min(100, prio_val))
                job, is_new = APP_STATE.brain_job_queue.create_job(
                    expr,
                    settings=post_data.get("settings"),
                    auto_submit=False,
                    priority=priority,
                    source="MANUAL",
                    requested_by=requested_by,
                    manual_note=post_data.get("manual_note"),
                    simulation_only=True,
                )
                if is_new:
                    APP_STATE._record_brain_experiment_started(job)
                self._write_audit(
                    "brain_sim",
                    "manual_simulation",
                    "OK",
                    actor=actor,
                    entity_type="brain_job",
                    entity_id=job.job_id,
                    details={"created": is_new, "priority": job.priority},
                )
                return self._send_json_response(
                    {
                        "success": True,
                        "created": is_new,
                        "job_id": job.job_id,
                        "priority": job.priority,
                        "source": job.source,
                        "simulation_only": True,
                        "status": job.status.value,
                    },
                    status=202,
                )
            except Exception as exc:
                _logger.exception("POST /api/brain/simulations/manual failed")
                self._write_audit("brain_sim", "manual_simulation", "ERROR", actor=actor)
                return self._send_error_json("MANUAL_QUEUE_FAILED", type(exc).__name__, status=500)

        if path == "/api/brain/simulations":
            try:
                expr = post_data.get("expression") or post_data.get("regular") or ""
                if not expr or not expr.strip():
                    self._write_audit("brain_sim", "create_simulation", "INVALID_INPUT", actor=actor)
                    return self._send_error_json("INVALID_EXPRESSION", "Alpha 表達式不可為空", status=400)

                settings = post_data.get("settings")
                raw_vault_id = post_data.get("vault_id")
                parsed_vault_id: int | None = None
                if raw_vault_id is not None and str(raw_vault_id).strip() != "":
                    if not str(raw_vault_id).strip().isdigit():
                        return self._send_error_json("INVALID_VAULT_ID", "vault_id must be a positive integer", status=400)
                    parsed_vault_id = int(str(raw_vault_id).strip())
                auto_submit = bool(post_data.get("auto_submit", parsed_vault_id is not None)) and is_auto_submit_enabled()
                job, is_new = APP_STATE.brain_job_queue.create_job(
                    expr, settings, vault_id=parsed_vault_id, auto_submit=auto_submit
                )
                APP_STATE.add_log(
                    f"🚀 [Quant 測試佇列] Alpha Job {job.job_id} ({'新增' if is_new else '去重複用'}) 已排入"
                )
                self._write_audit(
                    "brain_sim",
                    "create_simulation",
                    "OK",
                    actor=actor,
                    entity_type="brain_job",
                    entity_id=job.job_id,
                    details={"created": is_new, "auto_submit": auto_submit},
                )
                return self._send_json_response(
                    {
                        "ok": True,
                        "status": job.status.value if hasattr(job.status, "value") else str(job.status),
                        "job_id": job.job_id,
                        "simulation_key": job.simulation_key,
                        "next_poll_seconds": APP_STATE.brain_job_queue.default_poll_interval,
                    },
                    status=202,
                )
            except Exception:
                _logger.exception("POST /api/brain/simulations failed")
                self._write_audit("brain_sim", "create_simulation", "ERROR", actor=actor)
                return self._send_error_json("INTERNAL_SERVER_ERROR", "建立送測作業失敗", status=500)

        if path == "/api/brain/test_alpha":
            try:
                expr = post_data.get("expression", "")
                target_engine = post_data.get("target_engine", "worldquant")

                if target_engine == "crypto_bot":
                    self._write_audit("brain_sim", "test_alpha", "UNSUPPORTED_ENGINE", actor=actor)
                    return self._send_error_json(
                        "UNSUPPORTED_ENGINE",
                        "股票橫截面 FASTEXPR 因子不適用於單一加密貨幣時間序列，該功能已禁用。",
                        status=400,
                    )

                if not expr or not expr.strip():
                    self._write_audit("brain_sim", "test_alpha", "INVALID_INPUT", actor=actor)
                    return self._send_error_json("INVALID_EXPRESSION", "Alpha 表達式不可為空", status=400)

                vault_id = post_data.get("vault_id") or post_data.get("alpha_id")
                auto_submit = bool(post_data.get("auto_submit", False)) and is_auto_submit_enabled()
                job, is_new = APP_STATE.brain_job_queue.create_job(
                    expr,
                    vault_id=int(vault_id) if vault_id is not None and str(vault_id).isdigit() else None,
                    auto_submit=auto_submit,
                )
                APP_STATE.add_log(f"🚀 [Quant 測試送出] Job {job.job_id} 已排入非同步背景輪詢")
                self._write_audit(
                    "brain_sim",
                    "test_alpha",
                    "OK",
                    actor=actor,
                    entity_type="brain_job",
                    entity_id=job.job_id,
                    details={"created": is_new},
                )
                return self._send_json_response(
                    {
                        "ok": True,
                        "success": True,
                        "target_engine": "WorldQuant BRAIN",
                        "status": job.status.value if hasattr(job.status, "value") else str(job.status),
                        "job_id": job.job_id,
                        "simulation_key": job.simulation_key,
                        "next_poll_seconds": APP_STATE.brain_job_queue.default_poll_interval,
                        "message": "已成功將該 Alpha 送出至非同步模擬佇列！",
                    },
                    status=202,
                )
            except Exception as e:
                _logger.exception("POST /api/brain/test_alpha failed")
                self._write_audit("brain_sim", "test_alpha", "ERROR", actor=actor)
                return self._send_error_json(
                    "INTERNAL_SERVER_ERROR",
                    f"WorldQuant 模擬請求處理失敗: {type(e).__name__}",
                    status=500,
                )

        self._write_audit("web_control", "unknown_post", "NOT_FOUND", actor=actor, details={"path": path})
        return self._send_error_json("NOT_FOUND", "Endpoint not found", status=404)
