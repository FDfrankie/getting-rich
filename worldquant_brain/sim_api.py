"""WorldQuant BRAIN simulation, polling, dataset metadata, and PnL API mixin."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import hashlib
import json
import logging
import math
import os
import re
import time
from typing import Any

import requests
from worldquant_brain.auth_session import BrainBiometricRequired, BrainWAFBlocked, _parse_retry_after, mask_sensitive_data
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl

logger = logging.getLogger("BrainClient")


def _sim_safe_float(
    val: Any,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or val is None:
        out = float(default)
    else:
        try:
            out = float(val)
        except (TypeError, ValueError):
            out = float(default)
    if not math.isfinite(out):
        out = float(default)
    if min_val is not None and out < min_val:
        out = float(min_val)
    if max_val is not None and out > max_val:
        out = float(max_val)
    return out


def _sim_safe_int(
    val: Any,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or val is None:
        out = int(default)
    else:
        try:
            f_val = float(val)
            out = int(f_val) if math.isfinite(f_val) else int(default)
        except (TypeError, ValueError):
            out = int(default)
    if min_val is not None and out < min_val:
        out = int(min_val)
    if max_val is not None and out > max_val:
        out = int(max_val)
    return out


class BrainSimAPIMixin:
    """Simulation submission, polling, dataset/field/operator APIs, and alpha PnL helpers."""

    @staticmethod
    def _key(payload: Mapping[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()

    @staticmethod
    def _number(obj: Mapping[str, Any], *names: str) -> float | None:
        queue: deque[Any] = deque([obj])
        target_names = tuple(n.lower() for n in names)
        while queue:
            cur = queue.popleft()
            if isinstance(cur, dict):
                lowered = {str(k).lower(): v for k, v in cur.items()}
                for n in target_names:
                    if n in lowered and lowered[n] is not None and not isinstance(lowered[n], bool):
                        try:
                            f_val = float(lowered[n])
                            if math.isfinite(f_val):
                                return f_val
                        except (TypeError, ValueError) as _num_exc:
                            logger.debug("Non-numeric metric field ignored: %s", _num_exc)
                for v in cur.values():
                    if isinstance(v, (dict, list)):
                        queue.append(v)
            elif isinstance(cur, list):
                queue.extend(cur)
        return None

    def _offline_result(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "success": False,
            "status": "OFFLINE",
            "submitted": False,
            "simulation_id": None,
            "alpha_id": None,
            "sharpe": None,
            "fitness": None,
            "turnover": None,
            "margin": None,
            "message": "WorldQuant 線上模擬未完成",
            "error": "BRAIN_EMAIL/BRAIN_PASSWORD 未設定，未送出任何網路請求。",
            "error_code": "OFFLINE_CREDENTIALS_MISSING",
            "retryable": False,
            "request": dict(payload),
        }

    def submit_and_poll_simulation(
        self,
        payload: Mapping[str, Any],
        poll_interval: float | None = None,
        max_wait_seconds: float = 1800.0,
    ) -> dict[str, Any]:
        body = dict(payload)
        key = self._key(body)
        cached = self._get_cached_submitted(key)
        if cached is not None:
            cached_copy = dict(cached)
            cached_copy["deduplicated"] = True
            return cached_copy
        if self.offline_mode:
            result = self._offline_result(body)
            self._cache_submitted(key, result)
            return dict(result)

        if not self.authenticated:
            self.authenticate()

        submit_url = f"{self.BASE_URL}/simulations"
        response = None
        max_retries = 3
        for attempt in range(max_retries + 1):
            t0 = time.monotonic()
            _sim_req_gen = int(getattr(self, "_auth_generation", 0) or 0)
            try:
                response = self.session.post(submit_url, json=body, timeout=self.timeout)
                elapsed = time.monotonic() - t0
            except Exception as e:
                elapsed = time.monotonic() - t0
                logger.error(
                    "WorldQuant POST /simulations connection failed (attempt %d): type=%s, message=%s, elapsed=%.2fs",
                    attempt,
                    type(e).__name__,
                    mask_sensitive_data(str(e)),
                    elapsed,
                )
                if attempt >= max_retries:
                    raise
                if isinstance(e, (requests.exceptions.SSLError, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError)):
                    self._reset_thread_session()
                time.sleep(2**attempt)
                continue

            if response.status_code in (204, 401) and attempt < max_retries:
                logger.warning("POST /simulations returned HTTP %d (session expired); coordinating thread-safe re-auth...", response.status_code)
                if hasattr(self, "reauthenticate_if_stale"):
                    _reauth_ok = self.reauthenticate_if_stale(_sim_req_gen)
                else:
                    self._clear_session_cookies()
                    self.authenticated = False
                    _reauth_ok = bool(self.authenticate())
                if _reauth_ok:
                    continue
                if response.status_code == 204:
                    raise RuntimeError(f"WorldQuant POST /simulations returned HTTP 204 (session expired) and re-authentication failed for url: {submit_url}")
                response.raise_for_status()
            if response.status_code == 429:
                hdr_ra = _parse_retry_after(response.headers.get("Retry-After"), default=float(2 ** (attempt + 1)), cap=30.0)
                retry_after = min(30.0, max(hdr_ra, float(2 ** (attempt + 1))))
                logger.warning("POST /simulations hit 429 rate limit. Retry-After: %.1fs", retry_after)
                if attempt >= max_retries:
                    _detail_429 = mask_sensitive_data(str(getattr(response, "text", "") or "")[:240])
                    raise requests.HTTPError(
                        f"429 Client Error: Too Many Requests ({_detail_429}) for url: {submit_url}",
                        response=response,
                    )
                time.sleep(retry_after)
                continue
            elif response.status_code in (502, 503, 504):
                logger.warning(
                    "POST /simulations server error %d. Retrying in %ds...",
                    response.status_code,
                    2**attempt,
                )
                if attempt >= max_retries:
                    response.raise_for_status()
                time.sleep(2**attempt)
                continue
            break

        if response is None:
            raise RuntimeError("WorldQuant /simulations response is None")

        if response.status_code not in (200, 201, 202):
            _body_snip = mask_sensitive_data(str(getattr(response, "text", "") or "").strip()[:500])
            logger.error(
                "WorldQuant /simulations failed: status=%s, content_type=%s, body_prefix=%s",
                response.status_code,
                response.headers.get("Content-Type"),
                _body_snip,
            )
            if _body_snip:
                _reason = str(getattr(response, "reason", "") or "HTTP Error")
                _kind = "Client Error" if 400 <= int(response.status_code) < 500 else "Server Error"
                raise requests.HTTPError(
                    f"{response.status_code} {_kind}: {_reason} for url: {submit_url} | body={_body_snip[:300]}",
                    response=response,
                )
            response.raise_for_status()

        location = response.headers.get("Location") or response.headers.get("location")
        if not location:
            body_dict: dict[str, Any] = {}
            try:
                parsed_body = response.json() if response.content else {}
                if isinstance(parsed_body, Mapping):
                    body_dict = dict(parsed_body)
            except Exception as _silent_exc:
                logger.debug("worldquant_brain/sim_api.py location fallback JSON parse failed: %s", _silent_exc)
            loc = body_dict.get("location") or body_dict.get("id")
            if loc:
                location = loc if str(loc).startswith("http") else f"{self.BASE_URL}/simulations/{loc}"

        if not location:
            raise RuntimeError(
                f"WorldQuant /simulations 未回傳 Location header 或 ID (status={response.status_code}, body={mask_sensitive_data(response.text[:500])})"
            )

        if location.startswith("/"):
            location = f"{self.BASE_URL}{location}"

        interval = _sim_safe_float(
            self.poll_interval if poll_interval is None else poll_interval,
            2.0,
            min_val=0.05,
            max_val=60.0,
        )
        _base_wait = _sim_safe_float(max_wait_seconds, 1800.0, min_val=1.0, max_val=86400.0)
        _grace_sec = _sim_safe_float(
            os.getenv("BRAIN_SIM_PROGRESS_GRACE_SEC", "180.0") or "180.0",
            180.0,
            min_val=0.0,
            max_val=3600.0,
        )
        deadline = time.monotonic() + _base_wait
        hard_cap_deadline = deadline + _grace_sec
        last_progress = -1.0
        last_progress_ts = time.monotonic()
        last: dict[str, Any] = {}
        poll_net_errors = 0
        poll_srv_errors = 0
        poll_reauth_used = False

        while True:
            _now_mono = time.monotonic()
            if _now_mono > deadline:
                if last_progress > 0.0 and _now_mono < hard_cap_deadline and (_now_mono - last_progress_ts) <= 60.0:
                    deadline = min(hard_cap_deadline, _now_mono + 60.0)
                    logger.warning(
                        "WorldQuant simulation still progressing (progress=%.3f); extending polling deadline by up to 60s; Location=%s",
                        last_progress,
                        location,
                    )
                else:
                    logger.error("WorldQuant simulation polling TIMEOUT; Location=%s", location)
                    raise TimeoutError(f"BRAIN simulation polling 超過 {max_wait_seconds} 秒；Location={location}")

            t0 = time.monotonic()
            _poll_req_gen = int(getattr(self, "_auth_generation", 0) or 0)
            try:
                poll = self.session.get(location, timeout=self.timeout)
                poll_net_errors = 0
            except Exception as poll_exc:
                poll_net_errors += 1
                logger.warning(
                    "WorldQuant simulation poll connection error (%d/4): %s",
                    poll_net_errors,
                    mask_sensitive_data(str(poll_exc)),
                )
                if poll_net_errors >= 4:
                    raise
                if isinstance(poll_exc, (requests.exceptions.SSLError, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError)):
                    self._reset_thread_session()
                time.sleep(min(15.0, interval * poll_net_errors))
                continue
            elapsed = time.monotonic() - t0

            if poll.status_code in (204, 401):
                if not poll_reauth_used:
                    poll_reauth_used = True
                    logger.warning("Polling hit HTTP %d (session expired); coordinating thread-safe re-auth...", poll.status_code)
                    if hasattr(self, "reauthenticate_if_stale"):
                        _poll_reauth_ok = self.reauthenticate_if_stale(_poll_req_gen)
                    else:
                        self._clear_session_cookies()
                        self.authenticated = False
                        _poll_reauth_ok = bool(self.authenticate())
                    if _poll_reauth_ok:
                        time.sleep(1.0)
                        continue
                if poll.status_code == 204:
                    raise RuntimeError(f"WorldQuant simulation polling returned HTTP 204 (session expired) and re-authentication failed; Location={location}")
                poll.raise_for_status()
            if poll.status_code == 429:
                poll_srv_errors += 1
                if poll_srv_errors >= 6:
                    raise RuntimeError(f"WorldQuant simulation polling hit consecutive HTTP 429 ({poll_srv_errors}x); Location={location}")
                retry_header = poll.headers.get("Retry-After")
                sleep_sec = _parse_retry_after(retry_header, default=interval, cap=30.0)
                logger.warning("Polling hit 429 (%d/6). Retry-After: %.1fs", poll_srv_errors, sleep_sec)
                time.sleep(max(interval, sleep_sec))
                continue
            elif poll.status_code in (500, 502, 503, 504):
                poll_srv_errors += 1
                if poll_srv_errors >= 6:
                    raise RuntimeError(f"WorldQuant simulation polling hit consecutive HTTP {poll.status_code} ({poll_srv_errors}x); Location={location}")
                backoff_s = min(30.0, max(interval, 1.0) * (2 ** min(4, poll_srv_errors - 1)))
                logger.warning("Polling server error %d (%d/6). Retrying in %.1fs", poll.status_code, poll_srv_errors, backoff_s)
                time.sleep(backoff_s)
                continue
            poll_srv_errors = 0

            poll.raise_for_status()
            try:
                last = poll.json() if poll.content else {}
            except ValueError as json_exc:
                poll_net_errors += 1
                logger.warning(
                    "WorldQuant simulation poll invalid JSON (%d/4): %s",
                    poll_net_errors,
                    mask_sensitive_data(str(json_exc)),
                )
                if poll_net_errors >= 4:
                    raise
                time.sleep(min(15.0, interval * poll_net_errors))
                continue
            if not isinstance(last, dict):
                last = {}
            _raw_prog = last.get("progress")
            if _raw_prog is not None:
                try:
                    _prog_val = float(_raw_prog)
                    if math.isfinite(_prog_val) and _prog_val > last_progress:
                        last_progress = _prog_val
                        last_progress_ts = time.monotonic()
                except (TypeError, ValueError):
                    _prog_val = -1.0
            status = str(last.get("status") or last.get("state") or "").upper()

            if status in ("COMPLETE", "COMPLETED") or (status == "WARNING" and last.get("alpha")):
                if status == "WARNING":
                    logger.warning(
                        "WorldQuant simulation finished with WARNING (extracting alpha=%s): %s",
                        last.get("alpha"),
                        last.get("message") or "",
                    )
                sim_id = last.get("id") or location.rstrip("/").split("/")[-1]
                alpha_id = last.get("alpha") or last.get("alpha_id") or sim_id
                
                alpha_data = {}
                if last.get("alpha"):
                    alpha_url = f"{self.BASE_URL}/alphas/{last['alpha']}"
                    alpha_reauth_used = False
                    for _a_try in range(3):
                        try:
                            _alpha_req_gen = int(getattr(self, "_auth_generation", 0) or 0)
                            alpha_resp = self.session.get(alpha_url, timeout=self.timeout)
                            if alpha_resp.status_code == 200 and getattr(alpha_resp, "content", None):
                                _parsed_alpha = alpha_resp.json()
                                alpha_data = dict(_parsed_alpha) if isinstance(_parsed_alpha, Mapping) else {}
                                break
                            if alpha_resp.status_code in (204, 401) and not alpha_reauth_used and _a_try < 2:
                                alpha_reauth_used = True
                                if hasattr(self, "reauthenticate_if_stale"):
                                    _alpha_reauth_ok = self.reauthenticate_if_stale(_alpha_req_gen)
                                else:
                                    self._clear_session_cookies()
                                    self.authenticated = False
                                    _alpha_reauth_ok = bool(self.authenticate())
                                if _alpha_reauth_ok:
                                    time.sleep(1.0)
                                    continue
                                break
                            if alpha_resp.status_code in (429, 502, 503, 504) and _a_try < 2:
                                time.sleep(2.0 * (_a_try + 1))
                                continue
                            break
                        except Exception as e:
                            logger.warning("Failed to fetch alpha record %s (try %d/3): %s", last["alpha"], _a_try + 1, e)
                            if _a_try < 2:
                                time.sleep(2.0 * (_a_try + 1))

                metrics_source = dict(last)
                if alpha_data:
                    metrics_source.update(alpha_data)
                    if "is" in alpha_data and isinstance(alpha_data["is"], dict):
                        metrics_source.update(alpha_data["is"])

                sharpe = self._number(metrics_source, "sharpe")
                fitness = self._number(metrics_source, "fitness")
                turnover = self._number(metrics_source, "turnover")
                margin = self._number(metrics_source, "margin")
                returns_val = self._number(metrics_source, "returns")
                drawdown_val = self._number(metrics_source, "drawdown")

                checks_raw = metrics_source.get("checks")
                failed_checks: list[str] = []
                if isinstance(checks_raw, list):
                    for chk in checks_raw:
                        if isinstance(chk, Mapping):
                            res_st = str(chk.get("result") or "").upper()
                            if res_st in ("FAIL", "FAILED", "ERROR"):
                                failed_checks.append(str(chk.get("name") or chk.get("message") or "CHECK_FAILED"))
                    checks_passed = len(failed_checks) == 0
                else:
                    checks_passed = False

                has_valid_metrics = (sharpe is not None) and (fitness is not None)
                result = {
                    "success": has_valid_metrics,
                    "status": "COMPLETED" if has_valid_metrics else "FAILED",
                    "submitted": True,
                    "simulation_id": sim_id,
                    "alpha_id": alpha_id,
                    "sharpe": sharpe,
                    "fitness": fitness,
                    "turnover": turnover,
                    "margin": margin,
                    "returns": returns_val,
                    "drawdown": drawdown_val,
                    "checks_passed": checks_passed,
                    "failed_checks": failed_checks,
                    "message": "Alpha 模擬成功完成"
                    if has_valid_metrics
                    else "模擬完成但未取得有效 Sharpe/Fitness 指標",
                    "error": None if has_valid_metrics else "Missing Sharpe or Fitness in simulation result",
                    "sim_warning": str(last.get("message") or "") if status == "WARNING" else "",
                    "raw": alpha_data or last,
                    "location": location,
                    "deduplicated": False,
                }
                if has_valid_metrics:
                    self._cache_submitted(key, result)
                return dict(result)

            if status in {"ERROR", "FAILED", "CANCELLED", "CANCELED", "WARNING"}:
                err_msg = last.get("message") or last.get("error") or f"Simulation {status}"
                logger.error(
                    "WorldQuant simulation failed: status=%s, location=%s, body_prefix=%s",
                    status,
                    location,
                    mask_sensitive_data(str(last)[:500]),
                )
                raise RuntimeError(f"WorldQuant simulation {status}: {err_msg}")

            retry = poll.headers.get("Retry-After")
            sleep_time = _parse_retry_after(retry, default=interval, cap=60.0) if retry else interval
            time.sleep(max(0.5, sleep_time) if retry else sleep_time)

    @staticmethod
    def _count_fastexpr_operators(expression: str) -> int:
        func_calls = len(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(", expression))
        infix_ops = len(re.findall(r"<=|>=|==|!=|&&|\|\||[+\-*/<>?]", expression))
        return func_calls + infix_ops

    def _get_with_reauth(self, url: str, *, params: dict[str, Any] | None = None, timeout: float | None = None):
        req_timeout = _sim_safe_float(self.timeout if timeout is None else timeout, 30.0, min_val=0.1, max_val=300.0)
        reauth_done = False
        resp = None
        for attempt in range(3):
            _get_req_gen = int(getattr(self, "_auth_generation", 0) or 0)
            resp = self.session.get(url, params=params, timeout=req_timeout)
            if resp.status_code in (204, 401) and not reauth_done:
                reauth_done = True
                if hasattr(self, "reauthenticate_if_stale"):
                    _get_reauth_ok = self.reauthenticate_if_stale(_get_req_gen)
                else:
                    self._clear_session_cookies()
                    self.authenticated = False
                    _get_reauth_ok = bool(self.authenticate())
                if _get_reauth_ok:
                    continue
            if resp.status_code == 429 and attempt < 2:
                retry_s = _parse_retry_after(resp.headers.get("Retry-After"), default=float(2 ** (attempt + 1)), cap=30.0)
                time.sleep(retry_s)
                continue
            if resp.status_code in (502, 503, 504) and attempt < 2:
                time.sleep(float(2 ** (attempt + 1)))
                continue
            break
        return resp

    def simulate_alpha(
        self,
        expression: str,
        settings: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        from worldquant_brain.multi_sim_client import sanitize_sim_settings, strip_universe_flag_backfill
        clean_expr = strip_universe_flag_backfill(expression)
        op_count = self._count_fastexpr_operators(clean_expr)
        if op_count > 64:
            return {
                "success": False,
                "status": "OPERATOR_LIMIT_EXCEEDED",
                "submitted": False,
                "error": f"Expression exceeds BRAIN 64-operator limit ({op_count})",
                "retryable": False,
            }
        safe_settings = sanitize_sim_settings(settings)
        payload = {
            "type": "REGULAR",
            "settings": safe_settings,
            "regular": clean_expr,
        }
        return self.submit_and_poll_simulation(payload, **kwargs)

    def simulate_super_alpha(
        self,
        combo: str = "combo_a(alpha, nlength=255, mode='algo1')",
        selection: str = "own && (self_correlation < 0.30) && (prod_correlation < 0.70) && (turnover >= 0.02) && (turnover <= 0.40) && (operator_count <= 200) ? (sharpe * fitness) : 0",
        settings: Mapping[str, Any] | None = None,
        *,
        selection_limit: int = 50,
        selection_handling: str = "POSITIVE",
        component_activation: str = "IS",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Simulate a SuperAlpha (type='SUPER') with complete official BRAIN settings."""
        from worldquant_brain.multi_sim_client import DEFAULT_SIM_SETTINGS, strip_universe_flag_backfill

        sel_clean = strip_universe_flag_backfill(str(selection or "").strip())
        combo_clean = strip_universe_flag_backfill(str(combo or "combo_a(alpha, nlength=255, mode='algo1')").strip())
        if not sel_clean or not combo_clean:
            return {"success": False, "status": "INVALID_SUPERALPHA_EXPR", "error": "Empty selection or combo expression"}

        settings_map = dict(settings) if isinstance(settings, Mapping) else {}
        merged: dict[str, Any] = dict(DEFAULT_SIM_SETTINGS)
        req_region = str(settings_map.get("region") or "GLB").strip().upper() or "GLB"
        default_neut = "COUNTRY" if req_region == "GLB" else "SUBINDUSTRY"
        safe_sel_limit = _sim_safe_int(selection_limit, 50, min_val=10, max_val=1000)
        merged.update({
            "instrumentType": "EQUITY",
            "region": req_region,
            "universe": "TOP3000",
            "delay": 1,
            "decay": 0,
            "neutralization": default_neut,
            "truncation": 0.08,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "OFF",
            "language": "FASTEXPR",
            "visualization": False,
            "maxTrade": "OFF",
            "selectionLimit": safe_sel_limit,
            "selectionHandling": str(selection_handling or "POSITIVE").strip().upper(),
            "componentActivation": str(component_activation or "IS").strip().upper(),
        })
        if settings_map:
            merged.update(settings_map)
        reg_u = str(merged.get("region") or "GLB").strip().upper() or "GLB"
        merged["region"] = reg_u
        merged["selectionLimit"] = _sim_safe_int(merged.get("selectionLimit"), safe_sel_limit, min_val=10, max_val=1000)
        merged["selectionHandling"] = str(merged.get("selectionHandling") or selection_handling or "POSITIVE").strip().upper()
        merged["componentActivation"] = str(merged.get("componentActivation") or component_activation or "IS").strip().upper()
        if reg_u == "GLB" and not settings_map.get("neutralization"):
            merged["neutralization"] = "COUNTRY"
        payload = {
            "type": "SUPER",
            "settings": merged,
            "selection": sel_clean,
            "combo": combo_clean,
        }
        return self.submit_and_poll_simulation(payload, **kwargs)

    def fetch_challenge_score(self) -> dict[str, Any]:
        """Fetch authenticated user's Challenge score, daily score, rank, and progress toward 10,000 points
        corresponding to https://platform.worldquantbrain.com/competition/challenge.
        """
        if self.offline_mode:
            return {
                "success": False,
                "status": "OFFLINE",
                "error": "BRAIN_EMAIL/BRAIN_PASSWORD 未設定，無法連線抓取 Challenge 分數",
            }
        if not self.is_authenticated and not self.authenticate():
            return {"success": False, "status": "AUTH_FAILED", "error": "BRAIN 登入認證失敗"}

        candidate_endpoints = (
            f"{self.BASE_URL}/users/self/competitions/challenge",
            f"{self.BASE_URL}/competitions/challenge",
            f"{self.BASE_URL}/users/self",
        )
        merged_payload: dict[str, Any] = {}
        last_status = 0
        hit_endpoint = None

        for url in candidate_endpoints:
            try:
                _score_req_gen = int(getattr(self, "_auth_generation", 0) or 0)
                resp = self.session.get(url, timeout=self.timeout)
                last_status = resp.status_code
                if resp.status_code in (204, 401):
                    if hasattr(self, "reauthenticate_if_stale"):
                        _score_reauth_ok = self.reauthenticate_if_stale(_score_req_gen)
                    else:
                        self._clear_session_cookies()
                        self.authenticated = False
                        _score_reauth_ok = bool(self.authenticate())
                    if _score_reauth_ok:
                        resp = self.session.get(url, timeout=self.timeout)
                        last_status = resp.status_code
                if resp.status_code == 200 and resp.content:
                    data = resp.json()
                    if isinstance(data, dict):
                        merged_payload.update(data)
                        if hit_endpoint is None:
                            hit_endpoint = url
                        if any(k in data for k in ("totalScore", "total_score", "score", "dailyScore", "daily_score")):
                            break
            except Exception as _score_exc:
                logger.debug("Challenge score endpoint %s failed: %s", url, _score_exc)
                continue

        if not merged_payload:
            return {
                "success": False,
                "status": "ENDPOINT_UNAVAILABLE",
                "http_status": last_status,
                "error": f"無法從 BRAIN Challenge API 取得分數資料 (HTTP {last_status})",
            }

        return {
            "success": True,
            "status": "OK",
            "endpoint": hit_endpoint,
            "payload": merged_payload,
        }

    def ensure_novelty_survey_tables(self, conn) -> None:
        """Create the 6 idempotent novelty, survey, budget, and correlation precheck tables."""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS public_expression_denylist (
                exact_hash TEXT PRIMARY KEY,
                normalized_hash TEXT NOT NULL,
                structural_hash TEXT NOT NULL,
                expression TEXT NOT NULL,
                source_title TEXT,
                source_url TEXT,
                license TEXT,
                fields_json TEXT,
                operators_json TEXT,
                family TEXT,
                imported_at TEXT NOT NULL
            )
            """
        )
        ensure_schema_from_ddl(conn, '\n            CREATE TABLE IF NOT EXISTS public_expression_denylist (\n                exact_hash TEXT PRIMARY KEY,\n                normalized_hash TEXT NOT NULL,\n                structural_hash TEXT NOT NULL,\n                expression TEXT NOT NULL,\n                source_title TEXT,\n                source_url TEXT,\n                license TEXT,\n                fields_json TEXT,\n                operators_json TEXT,\n                family TEXT,\n                imported_at TEXT NOT NULL\n            )\n            ')
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alpha_fingerprints (
                alpha_id TEXT PRIMARY KEY,
                exact_hash TEXT NOT NULL,
                normalized_hash TEXT NOT NULL,
                structural_hash TEXT NOT NULL,
                fields_json TEXT,
                operators_json TEXT,
                family TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        ensure_schema_from_ddl(conn, '\n            CREATE TABLE IF NOT EXISTS alpha_fingerprints (\n                alpha_id TEXT PRIMARY KEY,\n                exact_hash TEXT NOT NULL,\n                normalized_hash TEXT NOT NULL,\n                structural_hash TEXT NOT NULL,\n                fields_json TEXT,\n                operators_json TEXT,\n                family TEXT,\n                created_at TEXT NOT NULL\n            )\n            ')
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS field_catalog (
                field_id TEXT PRIMARY KEY,
                dataset_id TEXT,
                category TEXT,
                field_type TEXT,
                description TEXT,
                region TEXT,
                universe TEXT,
                delay INTEGER,
                coverage REAL,
                alpha_count INTEGER,
                user_count INTEGER,
                update_frequency TEXT,
                availability TEXT,
                metadata_hash TEXT NOT NULL,
                last_probed_at TEXT,
                vector_reducer_required INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        ensure_schema_from_ddl(conn, '\n            CREATE TABLE IF NOT EXISTS field_catalog (\n                field_id TEXT PRIMARY KEY,\n                dataset_id TEXT,\n                category TEXT,\n                field_type TEXT,\n                description TEXT,\n                region TEXT,\n                universe TEXT,\n                delay INTEGER,\n                coverage REAL,\n                alpha_count INTEGER,\n                user_count INTEGER,\n                update_frequency TEXT,\n                availability TEXT,\n                metadata_hash TEXT NOT NULL,\n                last_probed_at TEXT,\n                vector_reducer_required INTEGER NOT NULL DEFAULT 0\n            )\n            ')
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS field_probe_cache (
                field_id TEXT PRIMARY KEY,
                metadata_hash TEXT NOT NULL,
                long_count INTEGER,
                short_count INTEGER,
                turnover REAL,
                nan_ratio REAL,
                probed_at TEXT NOT NULL
            )
            """
        )
        ensure_schema_from_ddl(conn, '\n            CREATE TABLE IF NOT EXISTS field_probe_cache (\n                field_id TEXT PRIMARY KEY,\n                metadata_hash TEXT NOT NULL,\n                long_count INTEGER,\n                short_count INTEGER,\n                turnover REAL,\n                nan_ratio REAL,\n                probed_at TEXT NOT NULL\n            )\n            ')
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS simulation_queue_decisions (
                decision_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL,
                blueprint_family TEXT,
                admitted INTEGER NOT NULL,
                reason TEXT NOT NULL,
                priority_score REAL,
                created_at TEXT NOT NULL
            )
            """
        )
        ensure_schema_from_ddl(conn, '\n            CREATE TABLE IF NOT EXISTS simulation_queue_decisions (\n                decision_id TEXT PRIMARY KEY,\n                candidate_id TEXT NOT NULL,\n                blueprint_family TEXT,\n                admitted INTEGER NOT NULL,\n                reason TEXT NOT NULL,\n                priority_score REAL,\n                created_at TEXT NOT NULL\n            )\n            ')
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS correlation_prechecks (
                precheck_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL,
                local_corr REAL NOT NULL,
                shares_raw_fields INTEGER NOT NULL DEFAULT 0,
                decision TEXT NOT NULL,
                allowed_for_brain INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        ensure_schema_from_ddl(conn, '\n            CREATE TABLE IF NOT EXISTS correlation_prechecks (\n                precheck_id TEXT PRIMARY KEY,\n                candidate_id TEXT NOT NULL,\n                local_corr REAL NOT NULL,\n                shares_raw_fields INTEGER NOT NULL DEFAULT 0,\n                decision TEXT NOT NULL,\n                allowed_for_brain INTEGER NOT NULL,\n                created_at TEXT NOT NULL\n            )\n            ')
        try:
            from worldquant_brain.alpha_novelty import seed_public_denylist
            seed_public_denylist(conn)
        except Exception as _silent_exc:
            logger.debug("worldquant_brain/brain_client.py:L1152 suppressed exception: %s", _silent_exc)

    def fetch_data_fields(
        self,
        *,
        region: str = "USA",
        universe: str = "TOP3000",
        delay: int = 1,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Fetch available data fields from WorldQuant BRAIN /data-fields endpoint."""
        if self.offline_mode:
            return []
        if not self.is_authenticated and not self.authenticate():
            return []
        safe_limit = _sim_safe_int(limit, 50, min_val=1, max_val=100)
        safe_offset = _sim_safe_int(offset, 0, min_val=0)
        safe_delay = _sim_safe_int(delay, 1, min_val=0, max_val=1)
        try:
            resp = self._get_with_reauth(
                f"{self.BASE_URL}/data-fields",
                params={
                    "instrumentType": "EQUITY",
                    "region": region,
                    "universe": universe,
                    "delay": safe_delay,
                    "limit": safe_limit,
                    "offset": safe_offset,
                },
                timeout=min(_sim_safe_float(self.timeout, 20.0, min_val=0.1), 20.0),
            )
            if resp is None or resp.status_code != 200:
                return []
            payload = resp.json() or {}
            results = payload.get("results") if isinstance(payload, Mapping) else []
            return list(results) if isinstance(results, list) else []
        except Exception as _df_exc:
            logger.debug("fetch_data_fields failed: %s", _df_exc)
            return []

    def fetch_alpha_pnl(self, alpha_id: str) -> list[float]:
        """Fetch daily PnL series from /alphas/{alpha_id}/recordsets/pnl for local correlation prechecks."""
        if self.offline_mode or not alpha_id:
            return []
        if not self.is_authenticated and not self.authenticate():
            return []
        try:
            data: dict[str, Any] = {}
            url = f"{self.BASE_URL}/alphas/{alpha_id}/recordsets/pnl"
            for attempt in range(4):
                resp = self._get_with_reauth(
                    url,
                    timeout=min(_sim_safe_float(self.timeout, 20.0, min_val=0.1), 20.0),
                )
                if resp is None or resp.status_code != 200:
                    return []
                retry_hdr = resp.headers.get("Retry-After") if hasattr(resp, "headers") and resp.headers else None
                content = getattr(resp, "content", None)
                if (not content or retry_hdr) and attempt < 3:
                    wait_s = _parse_retry_after(retry_hdr, default=1.5, cap=5.0) if retry_hdr else min(1.5 * (attempt + 1), 4.0)
                    time.sleep(wait_s)
                    if content:
                        try:
                            parsed = resp.json()
                            if isinstance(parsed, Mapping) and parsed.get("records"):
                                data = dict(parsed)
                                break
                        except Exception as _json_exc:
                            logger.debug("Empty/unparseable JSON body during PnL retry: %s", _json_exc)
                    continue
                if content:
                    parsed = resp.json() or {}
                    data = dict(parsed) if isinstance(parsed, Mapping) else {}
                break
            records = data.get("records") if isinstance(data, Mapping) else []
            out: list[float] = []
            for row in (records or []):
                if isinstance(row, (list, tuple)) and len(row) >= 2:
                    if row[1] is None or isinstance(row[1], bool):
                        continue
                    try:
                        val = float(row[1])
                        if math.isfinite(val):
                            out.append(val)
                    except (TypeError, ValueError):
                        continue
            return out
        except Exception as _pnl_exc:
            logger.debug("fetch_alpha_pnl failed for %s: %s", alpha_id, _pnl_exc)
            return []
