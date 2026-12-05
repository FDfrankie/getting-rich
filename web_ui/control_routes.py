"""HTTP POST/PUT/DELETE/CORS control route handlers for Web UI server."""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any
from urllib.parse import urlparse

from crypto_trading.settings import TradingMode
from quant_core.settings import get_bool_env, get_env
from worldquant_brain.score_tracker import parse_score_payload

_logger = logging.getLogger(__name__)


class _AppStateProxy:
    """Lazy proxy forwarding to web_ui.server.APP_STATE so monkeypatches apply cleanly."""
    def __getattr__(self, name: str) -> Any:
        srv = sys.modules.get("web_ui.server")
        return getattr(srv.APP_STATE, name)


APP_STATE = _AppStateProxy()


def _server_const(name: str, default: str = "") -> str:
    srv = sys.modules.get("web_ui.server")
    if srv is not None and hasattr(srv, name):
        return str(getattr(srv, name))
    return default


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ControlRoutesMixin:
    """Write authentication, CORS, JSON response helpers, and POST control routes."""

    def _allowed_cors_origin(self) -> str:
        origin = (self.headers.get("Origin") or "").strip() if getattr(self, "headers", None) else ""
        raw_allow = os.getenv(
            "WEB_UI_ALLOWED_ORIGINS",
            "http://127.0.0.1:8999,http://localhost:8999,http://127.0.0.1:8000,http://localhost:8000",
        )
        allowed = {o.strip() for o in raw_allow.split(",") if o.strip()}
        if origin and origin in allowed:
            return origin
        return next(iter(allowed), "http://127.0.0.1:8999")

    @staticmethod
    def _extract_hostname(host_header: str) -> str:
        raw = (host_header or "").strip()
        if not raw:
            return ""
        if raw.startswith("["):
            return raw[1:].split("]", 1)[0].strip().lower()
        return raw.split(":", 1)[0].strip().lower()

    def _check_write_auth(self, path: str) -> bool:
        """Default-deny authentication + CSRF check for ALL mutating HTTP routes."""
        local_addrs = {"127.0.0.1", "localhost", "::1"}
        auth_req_env = get_env("WEB_UI_AUTH_REQUIRED", "").lower()
        env_host = get_env("HOST", "127.0.0.1").lower()

        srv_addr = getattr(getattr(self, "server", None), "server_address", None)
        if isinstance(srv_addr, (tuple, list)) and len(srv_addr) >= 1 and isinstance(srv_addr[0], str) and srv_addr[0].strip():
            bind_host = srv_addr[0].strip().lower()
        else:
            bind_host = env_host

        cli_addr = getattr(self, "client_address", None)
        client_ip = (
            cli_addr[0].strip().lower()
            if (isinstance(cli_addr, (tuple, list)) and len(cli_addr) >= 1 and isinstance(cli_addr[0], str))
            else ""
        )

        raw_host_hdr = (self.headers.get("Host") or "").strip() if getattr(self, "headers", None) else ""
        host_hdr_name = self._extract_hostname(raw_host_hdr)

        is_local_only = (
            (bind_host in local_addrs)
            and (client_ip in local_addrs)
            and (not raw_host_hdr or host_hdr_name in local_addrs)
        )
        auth_required = (auth_req_env == "true") or (auth_req_env != "false" and not is_local_only)
        if not auth_required:
            return True

        from web_ui.auth import Role, auth_manager
        token = (self.headers.get("X-Session-Token") or "").strip() if getattr(self, "headers", None) else ""
        csrf = (self.headers.get("X-CSRF-Token") or "").strip() if getattr(self, "headers", None) else ""
        if not token or not csrf or not auth_manager.check_permission(token, Role.OPERATOR) or not auth_manager.validate_csrf(token, csrf):
            _logger.warning("Blocked unauthorized mutating request path=%s client=%s bind=%s", path, client_ip, bind_host)
            self._send_error_json("UNAUTHORIZED", "Operator session and valid CSRF token required", status=403)
            return False
        return True

    def _send_json_response(self, data: dict[str, Any], status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", self._allowed_cors_origin())
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-Token, X-CSRF-Token")
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_error_json(self, code: str, message: str, status: int = 400, retryable: bool = False):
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
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-Token, X-CSRF-Token")
        self.end_headers()

    def do_PUT(self):
        parsed = urlparse(self.path)
        if not self._check_write_auth(parsed.path):
            return
        return self._send_error_json("METHOD_NOT_ALLOWED", "PUT method is not supported", status=405)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if not self._check_write_auth(parsed.path):
            return
        return self._send_error_json("METHOD_NOT_ALLOWED", "DELETE method is not supported", status=405)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if not self._check_write_auth(path):
            return
        raw_len = self.headers.get("Content-Length") if getattr(self, "headers", None) else None
        if raw_len is None or str(raw_len).strip() == "":
            return self._send_error_json("LENGTH_REQUIRED", "Content-Length header is required", status=411)
        try:
            length = int(str(raw_len).strip())
        except (TypeError, ValueError):
            return self._send_error_json("INVALID_CONTENT_LENGTH", "Invalid Content-Length header", status=400)
        if length < 0:
            return self._send_error_json("INVALID_CONTENT_LENGTH", "Negative Content-Length header", status=400)
        if length > 1_048_576:
            return self._send_error_json("PAYLOAD_TOO_LARGE", "Request payload exceeds 1 MiB limit", status=413)
        post_data = {}
        if length > 0:
            raw_body = self.rfile.read(length)
            if len(raw_body) > 1_048_576:
                return self._send_error_json("PAYLOAD_TOO_LARGE", "Request payload exceeds 1 MiB limit", status=413)
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
                post_data = parsed_body if isinstance(parsed_body, dict) else {}
            except Exception:
                return self._send_error_json("INVALID_JSON", "Malformed JSON request body", status=400)

        # 觸發台股報告生成 (強制同步更新大盤與報告，杜絕分數打架)
        if path == "/api/taiwan/generate_report":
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
                return self._send_json_response({"success": True, "content": rep, "html_content": html_rep})
            except Exception:
                _logger.exception("POST /api/taiwan/generate_report failed")
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        # 切換執行模式 (本地沙盒 vs 幣安合約 Testnet vs Bitunix 實盤)
        if path == "/api/crypto/switch_mode":
            mode = post_data.get("mode", "BINANCE_TESTNET")
            with APP_STATE._state_lock:
                APP_STATE.execution_mode = mode
            APP_STATE.add_log(f"已切換加密操盤模式為: 【{mode}】")
            return self._send_json_response({"success": True, "mode": mode})

        # 啟動 / 暫停機器人
        if path == "/api/crypto/bot_control":
            action = post_data.get("action")
            strat = post_data.get("strategy")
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
            return self._send_json_response(
                {
                    "success": True,
                    "bot_running": bot_running,
                    "strategy": bot_strategy,
                }
            )

        # 加密貨幣手動下單 / 平倉
        if path == "/api/crypto/order":
            action = post_data.get("action")
            with APP_STATE._state_lock:
                exec_mode = APP_STATE.execution_mode
                bot = APP_STATE.active_bot
            if action == "partial_close":
                pct = float(post_data.get("pct", 0.5))
                symbol = post_data.get("symbol", bot.symbol)
                if exec_mode == "BINANCE_TESTNET":
                    positions = APP_STATE.testnet_client.fetch_positions() or []
                    _target_sym = str(symbol or "").replace("/", "").upper()
                    for pos in positions:
                        _pos_sym = str(pos.get("symbol") or "").replace("/", "").upper()
                        if _target_sym and _pos_sym and _pos_sym != _target_sym:
                            continue  # P103: Never close a different symbol's position!
                        contracts = abs(float(pos.get("contracts") or pos.get("positionAmt") or 0.0))
                        if contracts > 0:
                            close_qty = round(contracts * pct, 4)
                            pos_side = str(pos.get("side") or "LONG").upper()
                            close_side = "SELL" if pos_side == "LONG" else "BUY"
                            res = APP_STATE.testnet_client.create_order(
                                symbol=symbol, side=close_side, order_type="market", amount=close_qty, reduce_only=True
                            )
                            APP_STATE.add_log(f"幣安 Testnet 部分減倉 ({int(pct*100)}%): {close_side} {close_qty} {symbol} (reduce_only=True)")
                            return self._send_json_response(res)
                    return self._send_json_response({"success": False, "message": "目前無持倉可減倉"})
                elif bot.position > 0:
                    close_qty = round(bot.position * pct, 4)
                    ticker = APP_STATE.testnet_client.fetch_ticker(bot.symbol)
                    bot.execute_paper_order("SELL", close_qty, ticker.get("last") or bot.entry_price, reason="Web UI 部分減倉")
                    APP_STATE.add_log(f"沙盒部分減倉 ({int(pct*100)}%): {close_qty} {bot.symbol}")
                    return self._send_json_response({"success": True, "message": f"已完成 {int(pct*100)}% 減倉"})
                return self._send_json_response({"success": False, "message": "目前無持倉可減倉"})

            side = post_data.get("side", "buy").upper()
            amount = float(post_data.get("amount", 0.01))
            symbol = post_data.get("symbol", bot.symbol)
            order_type = str(post_data.get("order_type", "market")).lower()
            limit_price = post_data.get("price")
            leverage = post_data.get("leverage")
            if leverage and exec_mode == "BINANCE_TESTNET" and getattr(APP_STATE.testnet_client, "exchange", None):
                try:
                    APP_STATE.testnet_client.exchange.fapiPrivatePostLeverage({"symbol": symbol.replace("/", ""), "leverage": int(leverage)})
                except Exception as _silent_exc:
                    _logger.debug("web_ui/server.py:L2164 suppressed exception: %s", _silent_exc)

            if exec_mode == "BITUNIX_LIVE":
                res = APP_STATE.bitunix_client.create_order(
                    symbol=symbol, side=side, order_type=order_type, amount=amount
                )
                APP_STATE.add_log(f"Bitunix 實盤下單回報: {res.get('message')}")
                return self._send_json_response(res)
            elif exec_mode == "BINANCE_TESTNET":
                res = APP_STATE.testnet_client.create_order(
                    symbol=symbol, side=side, order_type=order_type, amount=amount, price=float(limit_price) if (order_type == "limit" and limit_price) else None
                )
                APP_STATE.add_log(f"幣安合約 Testnet 下單回報: {res.get('message')}")
                return self._send_json_response(res)
            else:  # PAPER_SANDBOX
                ticker = APP_STATE.testnet_client.fetch_ticker(symbol)
                price = ticker["last"]
                bot.execute_paper_order(side, amount, price, reason="Web UI 手動下單")
                APP_STATE.add_log(f"沙盒訂單成交: {side} {amount} {symbol} @ {price:.2f}")
                return self._send_json_response(
                    {
                        "success": True,
                        "message": f"沙盒訂單已成交: {side} {amount} {symbol}",
                    }
                )

        # 加密貨幣一鍵平倉
        if path == "/api/crypto/close_all":
            with APP_STATE._state_lock:
                exec_mode = APP_STATE.execution_mode
                bot = APP_STATE.active_bot
            if exec_mode == "BITUNIX_LIVE":
                res = APP_STATE.bitunix_client.close_all_positions()
                APP_STATE.add_log("Bitunix 實盤一鍵全平倉完成")
                return self._send_json_response(res)
            elif exec_mode == "BINANCE_TESTNET":
                res = APP_STATE.testnet_client.close_all_positions()
                APP_STATE.add_log(f"幣安合約 Testnet 一鍵平倉: {res.get('message')}")
                return self._send_json_response(res)
            else:  # PAPER_SANDBOX
                if bot.position > 0:
                    ticker = APP_STATE.testnet_client.fetch_ticker(bot.symbol)
                    bot.execute_paper_order(
                        "SELL",
                        bot.position,
                        ticker["last"],
                        reason="Web UI 一鍵全數平倉",
                    )
                APP_STATE.add_log("UI 執行一鍵平倉完成 (沙盒部位結清)")
                return self._send_json_response({"success": True, "message": "沙盒持倉已全部結清！"})

        # WorldQuant BRAIN: 提交與儲存 Alpha
        # POST /api/brain/challenge_score：手動觸發從 BRAIN Challenge 同步或匯入 JSON 快照
        if path == "/api/brain/challenge_score":
            payload_in = post_data.get("payload")
            if isinstance(payload_in, dict) and payload_in:
                snap = APP_STATE.brain_score_tracker.record(
                    parse_score_payload(payload_in, source="MANUAL_CHALLENGE_IMPORT")
                )
                return self._send_json_response({"success": True, "source": "MANUAL_CHALLENGE_IMPORT", "snapshot": snap.raw_payload})
            res = APP_STATE.brain_client.fetch_challenge_score()
            if res.get("success") and isinstance(res.get("payload"), dict):
                snap = APP_STATE.brain_score_tracker.record(
                    parse_score_payload(res["payload"], source="AUTHENTICATED_CHALLENGE_API")
                )
                return self._send_json_response({"success": True, "source": "AUTHENTICATED_CHALLENGE_API", "endpoint": res.get("endpoint")})
            return self._send_json_response({"success": False, "error": res.get("error", "無法連線取得 Challenge 分數"), "status": res.get("status")}, status=200)

        # POST /api/brain/iqc/recalculate：僅從後端可信 Vault 重算 IQC 評分（忽略任何用戶端傳入指標，並依 input_snapshot_hash 冪等）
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
                    if str(row.get("id")) == aid or str(row.get("brain_alpha_id")) == aid or str(row.get("name")) == f"BRAIN_{aid}":
                        target = dict(row)
                        break
                if target is None:
                    return self._send_error_json("ALPHA_NOT_FOUND", f"找不到 Alpha: {aid}", status=404)
                rep = evaluate_iqc_candidate(build_iqc_input_from_trusted_record(target))
                audit_id, created = repo.save_report_if_changed(rep)
                return self._send_json_response({
                    "ok": True,
                    "audit_id": audit_id,
                    "audit_created": created,
                    **rep.to_dict(),
                })
            recalculated = []
            for row in vault_rows:
                rep = evaluate_iqc_candidate(build_iqc_input_from_trusted_record(dict(row)))
                audit_id, created = repo.save_report_if_changed(rep)
                item = rep.to_dict()
                item["audit_id"] = audit_id
                item["audit_created"] = created
                recalculated.append(item)
            return self._send_json_response({
                "ok": True,
                "policy_version": IQC_POLICY_VERSION,
                "count": len(recalculated),
                "candidates": recalculated,
            })

        if path == "/api/brain/submit_alpha":
            name = post_data.get("name", "Custom_Alpha")
            expr = post_data.get("expression", "").strip()
            sharpe = float(post_data.get("sharpe", 1.35))
            fitness = float(post_data.get("fitness", 1.15))
            turnover = float(post_data.get("turnover", 25.0))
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
            return self._send_json_response(res)

        # POST /api/brain/submit_direct：對已有官方 brain_alpha_id 的因子直接執行 IS-Check + 正式 Submit（不再重跑 Simulate），送出成功即從清單移除
        if path == "/api/brain/submit_direct":
            try:
                brain_alpha_id = str(post_data.get("brain_alpha_id") or post_data.get("alpha_id") or "").strip()
                if brain_alpha_id.startswith("BRAIN_"):
                    brain_alpha_id = brain_alpha_id[len("BRAIN_"):]
                vault_id = post_data.get("vault_id")
                if not brain_alpha_id:
                    return self._send_error_json("MISSING_BRAIN_ALPHA_ID", "缺少官方 BRAIN Alpha ID，請先執行模擬", status=400)
                max_daily = int(os.getenv("BRAIN_MAX_DAILY_SUBMISSIONS", "2") or "2")
                sub_res = APP_STATE.brain_client.submit_alpha(brain_alpha_id, max_daily_submissions=max_daily, enforce_checks=True)
                if sub_res.get("success"):
                    if vault_id is not None and str(vault_id).isdigit():
                        APP_STATE.alpha_vault.delete_alpha(int(vault_id))
                    for _va in APP_STATE.alpha_vault.list_alphas():
                        if str(_va.get("brain_alpha_id") or "") == brain_alpha_id or str(_va.get("name") or "") == f"BRAIN_{brain_alpha_id}":
                            APP_STATE.alpha_vault.delete_alpha(int(_va["id"]))
                    APP_STATE.add_log(f"🏆 [BRAIN 直接正式送出成功] Alpha {brain_alpha_id} 已通過官方驗證並正式送出，已移出清單！")
                    return self._send_json_response({"success": True, "alpha_id": brain_alpha_id, "message": f"Alpha {brain_alpha_id} 已正式送出至 WorldQuant BRAIN 並從清單移除！", "result": sub_res})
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
                    APP_STATE.add_log(f"⚠️ [BRAIN 驗證失敗已刪除] Alpha {brain_alpha_id} ({_sub_st}: {sub_res.get('error')}) 已從清單移除")
                return self._send_json_response({"success": False, "alpha_id": brain_alpha_id, "deleted_from_vault": deleted, "message": f"未通過官方提交檢查或已達每日上限 [{_sub_st}]: {sub_res.get('error')}", "result": sub_res})
            except Exception:
                _logger.exception("POST /api/brain/submit_direct failed")
                return self._send_error_json("SUBMIT_DIRECT_FAILED", "Direct submission failed", status=500)

        if path == "/api/brain/simulations/manual":
            try:
                expr = str(post_data.get("expression") or "").strip()
                if not expr:
                    return self._send_error_json("INVALID_EXPRESSION", "Alpha expression is required", status=400)
                requested_by = str(post_data.get("requested_by") or "manual-ui")
                priority = max(80, min(100, int(post_data.get("priority", 100))))
                job, is_new = APP_STATE.brain_job_queue.create_job(
                    expr, settings=post_data.get("settings"), auto_submit=False,
                    priority=priority, source="MANUAL", requested_by=requested_by,
                    manual_note=post_data.get("manual_note"), simulation_only=True,
                )
                if is_new:
                    APP_STATE._record_brain_experiment_started(job)
                return self._send_json_response({
                    "success": True, "created": is_new, "job_id": job.job_id,
                    "priority": job.priority, "source": job.source,
                    "simulation_only": True, "status": job.status.value,
                }, status=202)
            except Exception as exc:
                _logger.exception("POST /api/brain/simulations/manual failed")
                return self._send_error_json("MANUAL_QUEUE_FAILED", type(exc).__name__, status=500)

        # 🚀 POST /api/brain/simulations：建立非同步送測 job (符合 docs/BRAIN_WEB_API_ASYNC_FIX_SPEC.md)
        if path == "/api/brain/simulations":
            try:
                expr = post_data.get("expression") or post_data.get("regular") or ""
                if not expr or not expr.strip():
                    return self._send_error_json("INVALID_EXPRESSION", "Alpha 表達式不可為空", status=400)

                settings = post_data.get("settings")
                vault_id = post_data.get("vault_id")
                auto_submit = bool(post_data.get("auto_submit", vault_id is not None))
                job, is_new = APP_STATE.brain_job_queue.create_job(
                    expr, settings, vault_id=int(vault_id) if vault_id is not None else None, auto_submit=auto_submit
                )
                APP_STATE.add_log(
                    f"🚀 [Quant 測試佇列] Alpha Job {job.job_id} ({'新增' if is_new else '去重複用'}) 已排入"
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
                return self._send_error_json("INTERNAL_SERVER_ERROR", "建立送測作業失敗", status=500)

        # 🚀 一鍵自動送出至 Quant 測試 (向後相容舊端點，升級為 202 非同步 job 回應)
        if path == "/api/brain/test_alpha":
            try:
                post_data.get("alpha_id")
                expr = post_data.get("expression", "")
                target_engine = post_data.get("target_engine", "worldquant")

                if target_engine == "crypto_bot":
                    return self._send_error_json(
                        "UNSUPPORTED_ENGINE",
                        "股票橫截面 FASTEXPR 因子不適用於單一加密貨幣時間序列，該功能已禁用。",
                        status=400,
                    )

                if not expr or not expr.strip():
                    return self._send_error_json("INVALID_EXPRESSION", "Alpha 表達式不可為空", status=400)

                vault_id = post_data.get("vault_id") or post_data.get("alpha_id")
                auto_submit = bool(post_data.get("auto_submit", True))
                job, is_new = APP_STATE.brain_job_queue.create_job(
                    expr, vault_id=int(vault_id) if vault_id is not None and str(vault_id).isdigit() else None, auto_submit=auto_submit
                )
                APP_STATE.add_log(f"🚀 [Quant 測試送出] Job {job.job_id} 已排入非同步背景輪詢")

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
                return self._send_error_json(
                    "INTERNAL_SERVER_ERROR",
                    f"WorldQuant 模擬請求處理失敗: {type(e).__name__}",
                    status=500,
                )

        return self._send_error_json("NOT_FOUND", "Endpoint not found", status=404)
