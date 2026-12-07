"""Read-only full backup exporter for WorldQuant BRAIN Research Consultant re-testing.

Strictly read-only against WorldQuant BRAIN API:
  - Only permits ``POST /authentication`` and ``GET /users/self/alphas``.
  - Never invokes any alpha submission or simulation creation endpoint.
  - Paginates and union-deduplicates ACTIVE + high-potential / dual-passing /
    near-miss UNSUBMITTED alphas, merges with local SQLite records, classifies
    into priority re-test tiers, atomically writes master JSON + UTF-8-SIG CSV,
    idempotently upserts qualified_alpha_archive, and refreshes synced
    qualified_alpha_formulas_vault.json copies.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from data_persistence.env_loader import load_quant_dotenv

    load_quant_dotenv(ROOT, override=False)
except ImportError as _env_exc:
    logging.getLogger(__name__).debug("env_loader unavailable: %s", _env_exc)

_logger = logging.getLogger(__name__)

from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.brain_client import BrainClient
from worldquant_brain.sqlite_resilience import execute_with_sqlite_retry

BRAIN_API_BASE = "https://api.worldquantbrain.com"
DEFAULT_MASTER_JSON = ROOT / "BRAIN_官方知識庫與研究紀錄" / "consultant_retest_master_vault.json"
DEFAULT_MASTER_CSV = ROOT / "BRAIN_官方知識庫與研究紀錄" / "consultant_retest_master_vault.csv"
DEFAULT_OBS_VAULT_JSON = ROOT / "observability" / "qualified_alpha_formulas_vault.json"
DEFAULT_DP_VAULT_JSON = ROOT / "data_persistence" / "qualified_alpha_formulas_vault.json"
DEFAULT_XLSX_PATH = ROOT / "BRAIN_官方知識庫與研究紀錄" / "worldquant_brain_qualified_alphas_latest.xlsx"

SETTINGS_KEYS: tuple[str, ...] = (
    "region",
    "universe",
    "delay",
    "decay",
    "neutralization",
    "truncation",
    "pasteurization",
    "unitHandling",
    "nanHandling",
    "language",
    "testPeriod",
)

TIER_SUBMITTED_ACTIVE = "SUBMITTED_ACTIVE"
TIER_1_RESERVE_0FAIL = "TIER1_CONSULTANT_RESERVE_0FAIL"
TIER_1B_HIGH_POTENTIAL_REVIEW = "TIER1B_HIGH_POTENTIAL_CHECK_REVIEW"
TIER_2_STANDARD_PASSED_0FAIL = "TIER2_STANDARD_PASSED_0FAIL"
TIER_2B_STANDARD_METRICS = "TIER2B_STANDARD_METRICS"
TIER_3_NEAR_MISS_OR_OTHER = "TIER3_NEAR_MISS_OR_OTHER"

TIER_ORDER: tuple[str, ...] = (
    TIER_SUBMITTED_ACTIVE,
    TIER_1_RESERVE_0FAIL,
    TIER_1B_HIGH_POTENTIAL_REVIEW,
    TIER_2_STANDARD_PASSED_0FAIL,
    TIER_2B_STANDARD_METRICS,
    TIER_3_NEAR_MISS_OR_OTHER,
)
TIER_PRIORITY: dict[str, int] = {name: idx for idx, name in enumerate(TIER_ORDER)}

READ_ONLY_QUERY_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("ACTIVE", {"status": "ACTIVE", "order": "-is.sharpe"}),
    ("UNSUBMITTED_SHARPE_150", {"status": "UNSUBMITTED", "order": "-is.sharpe", "is.sharpe>": 1.4999}),
    ("UNSUBMITTED_FITNESS_120", {"status": "UNSUBMITTED", "order": "-is.sharpe", "is.fitness>": 1.1999}),
    (
        "UNSUBMITTED_DUAL_PASSED",
        {"status": "UNSUBMITTED", "order": "-is.sharpe", "is.sharpe>": 1.2499, "is.fitness>": 0.9999},
    ),
    (
        "UNSUBMITTED_NEAR_MISS",
        {"status": "UNSUBMITTED", "order": "-is.sharpe", "is.sharpe>": 1.1499, "is.fitness>": 0.8999},
    ),
)

CSV_COLUMNS: list[str] = [
    "tier",
    "alpha_id",
    "status",
    "date_created",
    "sharpe",
    "fitness",
    "turnover",
    "margin",
    "returns",
    "drawdown",
    "sub_universe_sharpe",
    "fail_count",
    "fail_checks",
    "warn_checks",
    *SETTINGS_KEYS,
    "source",
    "expression",
]


def assert_read_only_request(method: str, url: str) -> None:
    """Enforce strictly read-only HTTP access (only /authentication POST and /users/self/alphas GET)."""
    m = str(method or "").strip().upper()
    u = str(url or "").strip()
    low = u.lower()
    if "/submit" in low or "/simulations" in low:
        raise RuntimeError(f"Read-only guard blocked forbidden endpoint: {m} {u}")
    if m == "POST" and low.rstrip("/").endswith("/authentication"):
        return
    if m == "GET" and "/users/self/alphas" in low and "?" not in low.split("/users/self/alphas", 1)[0]:
        return
    raise RuntimeError(f"Read-only guard blocked non-whitelisted request: {m} {u}")


def _to_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def _normalize_turnover(val: Any) -> float:
    num = _to_float(val, 0.0) or 0.0
    if 2.0 < num <= 100.0:
        return round(num / 100.0, 6)
    return round(num, 6)


def _normalize_settings(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    raw_map = dict(raw or {})
    out: dict[str, Any] = {}
    for key in SETTINGS_KEYS:
        out[key] = raw_map.get(key)
    for key, val in raw_map.items():
        if key not in out:
            out[key] = val
    return out


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
        except Exception as _json_exc:
            _logger.debug("Skipping invalid JSON settings dict: %s", _json_exc)
    return {}


def parse_api_alpha_record(item: Mapping[str, Any], *, query_tag: str = "API") -> dict[str, Any] | None:
    """Normalize a single record from GET /users/self/alphas."""
    alpha_id = str(item.get("id") or item.get("alpha_id") or "").strip()
    if not alpha_id:
        return None

    reg = item.get("regular") if isinstance(item.get("regular"), Mapping) else {}
    combo = item.get("combo") if isinstance(item.get("combo"), Mapping) else {}
    expression = str(
        reg.get("code")
        or combo.get("code")
        or item.get("expression")
        or ""
    ).strip()
    if not expression:
        return None

    is_blk = item.get("is") if isinstance(item.get("is"), Mapping) else {}
    checks = is_blk.get("checks") if isinstance(is_blk.get("checks"), list) else []

    fail_checks: list[str] = []
    warn_checks: list[str] = []
    sub_universe_sharpe: float | None = _to_float(item.get("sub_universe_sharpe"), None)

    for chk in checks:
        if not isinstance(chk, Mapping):
            continue
        cname = str(chk.get("name") or "").strip()
        cres = str(chk.get("result") or "").strip().upper()
        if cname.upper() == "LOW_SUB_UNIVERSE_SHARPE":
            val = _to_float(chk.get("value"), None)
            if val is not None:
                sub_universe_sharpe = val
        if cres in {"FAIL", "FAILED", "ERROR"} and cname:
            fail_checks.append(cname)
        elif cres in {"WARNING", "WARN"} and cname:
            warn_checks.append(cname)

    sharpe = _to_float(is_blk.get("sharpe"), _to_float(item.get("sharpe"), 0.0)) or 0.0
    fitness = _to_float(is_blk.get("fitness"), _to_float(item.get("fitness"), 0.0)) or 0.0
    turnover = _normalize_turnover(is_blk.get("turnover") if "turnover" in is_blk else item.get("turnover"))
    margin = _to_float(is_blk.get("margin"), _to_float(item.get("margin"), 0.0)) or 0.0
    returns = _to_float(is_blk.get("returns"), _to_float(item.get("returns"), 0.0)) or 0.0
    drawdown = _to_float(is_blk.get("drawdown"), _to_float(item.get("drawdown"), 0.0)) or 0.0

    raw_status = str(item.get("status") or "UNSUBMITTED").strip().upper()
    date_created = str(item.get("dateCreated") or item.get("date_created") or "").strip()
    settings = _normalize_settings(item.get("settings") if isinstance(item.get("settings"), Mapping) else {})

    return {
        "alpha_id": alpha_id,
        "status": raw_status,
        "date_created": date_created,
        "expression": expression,
        "sharpe": round(sharpe, 4),
        "fitness": round(fitness, 4),
        "turnover": round(turnover, 6),
        "margin": round(margin, 6),
        "returns": round(returns, 6),
        "drawdown": round(drawdown, 6),
        "sub_universe_sharpe": round(sub_universe_sharpe, 4) if sub_universe_sharpe is not None else None,
        "fail_count": len(fail_checks),
        "fail_checks": fail_checks,
        "warn_checks": warn_checks,
        "settings": settings,
        "source": f"BRAIN_API:{query_tag}",
        "api_backed": True,
    }


def classify_retest_tier(record: Mapping[str, Any]) -> str:
    """Assign consultant re-test priority tier."""
    status = str(record.get("status") or "").strip().upper()
    if status in {"ACTIVE", "SUBMITTED"}:
        return TIER_SUBMITTED_ACTIVE

    sharpe = float(_to_float(record.get("sharpe"), 0.0) or 0.0)
    fitness = float(_to_float(record.get("fitness"), 0.0) or 0.0)
    fail_count = int(record.get("fail_count") or 0)

    is_high_potential = sharpe >= 1.50 or fitness >= 1.20
    if is_high_potential:
        return TIER_1_RESERVE_0FAIL if fail_count == 0 else TIER_1B_HIGH_POTENTIAL_REVIEW

    is_dual_passed = sharpe >= 1.25 and fitness >= 1.00
    if is_dual_passed:
        return TIER_2_STANDARD_PASSED_0FAIL if fail_count == 0 else TIER_2B_STANDARD_METRICS

    return TIER_3_NEAR_MISS_OR_OTHER


def _retest_sort_key(record: Mapping[str, Any]) -> tuple[int, int, float, float, str]:
    tier = str(record.get("tier") or TIER_3_NEAR_MISS_OR_OTHER)
    prio = TIER_PRIORITY.get(tier, 99)
    fail_count = int(record.get("fail_count") or 0)
    fitness = float(_to_float(record.get("fitness"), 0.0) or 0.0)
    sharpe = float(_to_float(record.get("sharpe"), 0.0) or 0.0)
    alpha_id = str(record.get("alpha_id") or "")
    return (prio, fail_count, -fitness, -sharpe, alpha_id)


def _merge_record(existing: dict[str, Any] | None, incoming: dict[str, Any]) -> dict[str, Any]:
    """Merge records by alpha_id; live API fields take priority, local fills gaps."""
    if existing is None:
        merged = dict(incoming)
        merged["settings"] = _normalize_settings(incoming.get("settings"))
        merged["fail_checks"] = list(incoming.get("fail_checks") or [])
        merged["warn_checks"] = list(incoming.get("warn_checks") or [])
        merged["fail_count"] = int(incoming.get("fail_count") if incoming.get("fail_count") is not None else len(merged["fail_checks"]))
        return merged

    api_in = bool(incoming.get("api_backed"))
    api_ex = bool(existing.get("api_backed"))
    primary, secondary = (incoming, existing) if (api_in and not api_ex) else (existing, incoming)
    if api_in and api_ex and str(incoming.get("status") or "").upper() in {"ACTIVE", "SUBMITTED"}:
        primary, secondary = incoming, existing

    merged = dict(primary)
    for field in ("date_created", "expression", "sub_universe_sharpe"):
        if not merged.get(field) and secondary.get(field) is not None:
            merged[field] = secondary.get(field)

    if str(secondary.get("status") or "").upper() in {"ACTIVE", "SUBMITTED"}:
        merged["status"] = "ACTIVE" if str(merged.get("status") or "").upper() == "ACTIVE" else str(secondary["status"]).upper()

    merged_settings = _normalize_settings(secondary.get("settings"))
    for k, v in _normalize_settings(primary.get("settings")).items():
        if v is not None and v != "":
            merged_settings[k] = v
    merged["settings"] = merged_settings

    if not merged.get("fail_checks") and secondary.get("fail_checks"):
        merged["fail_checks"] = list(secondary.get("fail_checks") or [])
    if not merged.get("warn_checks") and secondary.get("warn_checks"):
        merged["warn_checks"] = list(secondary.get("warn_checks") or [])
    merged["fail_count"] = max(
        int(merged.get("fail_count") or 0),
        len(merged.get("fail_checks") or []),
    )

    src_parts = []
    for s in (existing.get("source"), incoming.get("source")):
        for tok in str(s or "").split("+"):
            tok = tok.strip()
            if tok and tok not in src_parts:
                src_parts.append(tok)
    merged["source"] = "+".join(src_parts) if src_parts else "UNKNOWN"
    merged["api_backed"] = api_in or api_ex
    return merged


def load_local_vault_records(db_path: str | Path) -> list[dict[str, Any]]:
    """Load archived / passed / near-miss records with an alpha_id from local SQLite DB."""
    db_file = Path(db_path)
    if not db_file.exists():
        return []

    out: list[dict[str, Any]] = []
    conn = sqlite3.connect(str(db_file), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        if "qualified_alpha_archive" in tables:
            for r in conn.execute("SELECT * FROM qualified_alpha_archive").fetchall():
                aid = str(r["alpha_id"] or "").strip()
                expr = str(r["expression"] or "").strip()
                if not aid or not expr:
                    continue
                st_raw = str(r["submit_status"] or "").strip().upper()
                norm_status = "SUBMITTED" if st_raw == "SUBMITTED" else "UNSUBMITTED"
                fail_cnt = 1 if st_raw in {"FAILED_CHECKS", "CHECK_REVIEW", "SUBMIT_REJECTED"} else 0
                out.append(
                    {
                        "alpha_id": aid,
                        "status": norm_status,
                        "date_created": str(r["archived_at"] or ""),
                        "expression": expr,
                        "sharpe": float(r["sharpe"] or 0.0),
                        "fitness": float(r["fitness"] or 0.0),
                        "turnover": _normalize_turnover(r["turnover"]),
                        "margin": float(r["margin"] or 0.0),
                        "returns": float(r["returns"] or 0.0),
                        "drawdown": float(r["drawdown"] or 0.0),
                        "sub_universe_sharpe": _to_float(r["sub_universe_sharpe"], None),
                        "fail_count": fail_cnt,
                        "fail_checks": [st_raw] if fail_cnt > 0 else [],
                        "warn_checks": [],
                        "settings": _normalize_settings(_parse_json_dict(r["settings_json"])),
                        "source": f"SQLITE_ARCHIVE:{r['source'] or 'LOCAL'}",
                        "api_backed": False,
                    }
                )

        if "alphas" in tables:
            for r in conn.execute(
                "SELECT * FROM alphas WHERE COALESCE(brain_alpha_id, alpha_id, '') != ''"
            ).fetchall():
                aid = str(r["brain_alpha_id"] or r["alpha_id"] or "").strip()
                expr = str(r["expression"] or "").strip()
                if not aid or not expr:
                    continue
                sh = float(_to_float(r["sharpe"], 0.0) or 0.0)
                fit = float(_to_float(r["fitness"], 0.0) or 0.0)
                st_raw = str(r["status"] or "").strip().upper()
                is_sub = st_raw in {"SUBMITTED", "ACTIVE"}
                if not is_sub and not ((sh >= 1.15 and fit >= 0.90) or sh >= 1.50 or fit >= 1.20):
                    continue
                out.append(
                    {
                        "alpha_id": aid,
                        "status": "SUBMITTED" if is_sub else "UNSUBMITTED",
                        "date_created": str(r["created_at"] or ""),
                        "expression": expr,
                        "sharpe": sh,
                        "fitness": fit,
                        "turnover": _normalize_turnover(r["turnover"]),
                        "margin": float(_to_float(r["margin"], 0.0) or 0.0),
                        "returns": float(_to_float(r["returns"], 0.0) or 0.0),
                        "drawdown": float(_to_float(r["drawdown"], 0.0) or 0.0),
                        "sub_universe_sharpe": None,
                        "fail_count": 0 if str(r["is_check_status"] or "").upper() in {"PASS", "PASSED", ""} else 1,
                        "fail_checks": [],
                        "warn_checks": [],
                        "settings": _normalize_settings(
                            {
                                "universe": r["universe"],
                                "decay": r["decay"],
                                "delay": r["delay"],
                            }
                        ),
                        "source": "SQLITE_ALPHAS",
                        "api_backed": False,
                    }
                )

        if "brain_candidate_pool" in tables:
            for r in conn.execute("SELECT * FROM brain_candidate_pool").fetchall():
                aid = str(r["alpha_id"] or "").strip()
                expr = str(r["expression"] or "").strip()
                if not aid or not expr:
                    continue
                sh = float(_to_float(r["sharpe"], 0.0) or 0.0)
                fit = float(_to_float(r["fitness"], 0.0) or 0.0)
                st_raw = str(r["status"] or "").strip().upper()
                is_sub = st_raw in {"SUBMITTED", "ACTIVE"}
                if not is_sub and not ((sh >= 1.15 and fit >= 0.90) or sh >= 1.50 or fit >= 1.20):
                    continue
                fail_cnt = 1 if st_raw in {"FAILED_CHECKS", "FAILED_CORR", "SUBMIT_REJECTED"} else 0
                out.append(
                    {
                        "alpha_id": aid,
                        "status": "SUBMITTED" if is_sub else "UNSUBMITTED",
                        "date_created": str(r["created_at"] or ""),
                        "expression": expr,
                        "sharpe": sh,
                        "fitness": fit,
                        "turnover": _normalize_turnover(r["turnover"]),
                        "margin": float(_to_float(r["margin"], 0.0) or 0.0),
                        "returns": 0.0,
                        "drawdown": 0.0,
                        "sub_universe_sharpe": None,
                        "fail_count": fail_cnt,
                        "fail_checks": [st_raw] if fail_cnt > 0 else [],
                        "warn_checks": [],
                        "settings": _normalize_settings({}),
                        "source": "SQLITE_CANDIDATE_POOL",
                        "api_backed": False,
                    }
                )

        if "funnel_reference_db" in tables:
            for r in conn.execute(
                "SELECT * FROM funnel_reference_db WHERE COALESCE(alpha_id, '') != '' AND UPPER(outcome) IN ('PASSED', 'NEAR_MISS')"
            ).fetchall():
                aid = str(r["alpha_id"] or "").strip()
                expr = str(r["expression"] or "").strip()
                if not aid or not expr:
                    continue
                sh = float(_to_float(r["sharpe"], 0.0) or 0.0)
                fit = float(_to_float(r["fitness"], 0.0) or 0.0)
                if not ((sh >= 1.15 and fit >= 0.90) or sh >= 1.50 or fit >= 1.20):
                    continue
                out.append(
                    {
                        "alpha_id": aid,
                        "status": "UNSUBMITTED",
                        "date_created": str(r["updated_at"] or ""),
                        "expression": expr,
                        "sharpe": sh,
                        "fitness": fit,
                        "turnover": _normalize_turnover(r["turnover"]),
                        "margin": float(_to_float(r["margin"], 0.0) or 0.0),
                        "returns": 0.0,
                        "drawdown": 0.0,
                        "sub_universe_sharpe": None,
                        "fail_count": 0,
                        "fail_checks": [],
                        "warn_checks": [],
                        "settings": _normalize_settings(_parse_json_dict(r["settings_json"])),
                        "source": f"SQLITE_FUNNEL:{r['outcome'] or 'LOCAL'}",
                        "api_backed": False,
                    }
                )
    finally:
        conn.close()
    return out


class ReadOnlyBrainSession:
    """Wrapper enforcing strictly read-only BRAIN API calls with 429/401 retry."""

    def __init__(
        self,
        *,
        client: BrainClient | None = None,
        base_url: str = BRAIN_API_BASE,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.sleep_fn = sleep_fn
        self.client = client
        self._fallback_session: requests.Session | None = None
        self.email = os.getenv("BRAIN_EMAIL", "").strip()
        self.password = os.getenv("BRAIN_PASSWORD", "").strip()

    @property
    def session(self) -> requests.Session:
        if self.client is not None:
            return self.client.session
        if self._fallback_session is None:
            self._fallback_session = requests.Session()
        return self._fallback_session

    def authenticate(self) -> bool:
        if self.client is not None:
            try:
                if self.client.is_authenticated or self.client.authenticate():
                    return True
            except Exception as _auth_exc:
                _logger.warning("Client session auth fallback to direct auth: %s", _auth_exc)
        if not self.email or not self.password:
            raise RuntimeError("BRAIN_EMAIL / BRAIN_PASSWORD missing for authentication.")
        auth_url = f"{self.base_url}/authentication"
        assert_read_only_request("POST", auth_url)
        sess = self.session
        resp = sess.post(auth_url, auth=(self.email, self.password), timeout=30.0)
        if resp.status_code not in (200, 201):
            raise RuntimeError(f"BRAIN authentication failed with HTTP {resp.status_code}")
        if self.client is not None:
            self.client.authenticated = True
        return True

    def get_alphas_page(self, params: Mapping[str, Any], *, max_retries: int = 6) -> dict[str, Any]:
        url = f"{self.base_url}/users/self/alphas"
        assert_read_only_request("GET", url)
        for attempt in range(max_retries + 1):
            try:
                resp = self.session.get(url, params=dict(params), timeout=30.0)
            except requests.RequestException as exc:
                if attempt >= max_retries:
                    raise RuntimeError(f"GET /users/self/alphas failed after retries: {exc}") from exc
                self.sleep_fn(min(30.0, float(2**attempt)))
                continue

            if resp.status_code == 401 and attempt < max_retries:
                self.authenticate()
                continue

            if resp.status_code == 429 and attempt < max_retries:
                retry_after = _to_float(resp.headers.get("Retry-After"), None)
                wait_s = retry_after if (retry_after is not None and retry_after > 0) else min(60.0, float(2 ** (attempt + 1)))
                self.sleep_fn(wait_s)
                continue

            if resp.status_code >= 500 and attempt < max_retries:
                self.sleep_fn(min(30.0, float(2**attempt)))
                continue

            if resp.status_code != 200:
                raise RuntimeError(f"GET /users/self/alphas returned HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        raise RuntimeError("Exhausted retries fetching GET /users/self/alphas")


def _fetch_query_with_cap_split(
    ro_session: ReadOnlyBrainSession,
    *,
    query_tag: str,
    base_params: Mapping[str, Any],
    limit: int,
    max_pages: int,
    depth: int = 0,
    prev_upper: float | None = None,
) -> list[dict[str, Any]]:
    """Paginate up to BRAIN's 1,000-offset cap and automatically slice remaining lower-Sharpe bands."""
    collected: list[dict[str, Any]] = []
    offset = 0
    total_reported = 0
    max_safe_offset = 1000 - limit
    hit_cap = False

    for _ in range(max_pages):
        if offset > max_safe_offset and offset >= 1000:
            hit_cap = True
            break
        params = dict(base_params)
        params["limit"] = limit
        params["offset"] = offset
        payload = ro_session.get_alphas_page(params)
        items = payload.get("results") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
        if not isinstance(items, list) or not items:
            break

        for raw_item in items:
            if not isinstance(raw_item, Mapping):
                continue
            parsed = parse_api_alpha_record(raw_item, query_tag=query_tag)
            if parsed is not None:
                collected.append(parsed)

        if isinstance(payload, dict) and payload.get("count") is not None:
            total_reported = int(payload.get("count") or 0)
        offset += len(items)
        if len(items) < limit:
            break
        if total_reported > 0 and offset >= total_reported:
            break
        if offset >= 1000:
            hit_cap = total_reported > offset or len(items) == limit
            break

    if hit_cap and depth < 8 and collected:
        min_seen = min(float(r.get("sharpe") or 0.0) for r in collected)
        next_upper = round(min_seen + 0.001, 4)
        lower_bound = _to_float(base_params.get("is.sharpe>"), None)
        can_narrow = (prev_upper is None or next_upper < prev_upper - 1e-4) and (
            lower_bound is None or next_upper > lower_bound + 1e-4
        )
        if can_narrow:
            child_params = dict(base_params)
            child_params["order"] = "-is.sharpe"
            child_params["is.sharpe<"] = next_upper
            collected.extend(
                _fetch_query_with_cap_split(
                    ro_session,
                    query_tag=f"{query_tag}_SLICE{depth + 1}",
                    base_params=child_params,
                    limit=limit,
                    max_pages=max_pages,
                    depth=depth + 1,
                    prev_upper=next_upper,
                )
            )
        elif str(base_params.get("order") or "") != "is.sharpe":
            # Reverse-order fallback covers the tail when many alphas tie at the exact same Sharpe
            rev_params = dict(base_params)
            rev_params["order"] = "is.sharpe"
            collected.extend(
                _fetch_query_with_cap_split(
                    ro_session,
                    query_tag=f"{query_tag}_REV{depth + 1}",
                    base_params=rev_params,
                    limit=limit,
                    max_pages=max_pages,
                    depth=depth + 1,
                    prev_upper=prev_upper,
                )
            )
    return collected


def fetch_all_api_alphas(
    ro_session: ReadOnlyBrainSession,
    *,
    query_specs: Iterable[tuple[str, dict[str, Any]]] = READ_ONLY_QUERY_SPECS,
    page_size: int = 100,
    max_pages: int = 200,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Paginate every configured read-only query spec and return raw parsed records + counts per query."""
    ro_session.authenticate()
    limit = int(max(1, min(100, page_size)))
    all_records: list[dict[str, Any]] = []
    query_counts: dict[str, int] = {}

    for query_tag, base_params in query_specs:
        q_records = _fetch_query_with_cap_split(
            ro_session,
            query_tag=query_tag,
            base_params=base_params,
            limit=limit,
            max_pages=max_pages,
        )
        all_records.extend(q_records)
        query_counts[query_tag] = len({r["alpha_id"] for r in q_records})
    return all_records, query_counts


def build_master_records(
    api_records: Iterable[dict[str, Any]],
    local_records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Union-deduplicate by alpha_id, classify tiers, and sort by re-test priority."""
    by_id: dict[str, dict[str, Any]] = {}
    for rec in api_records:
        aid = str(rec.get("alpha_id") or "").strip()
        if aid:
            by_id[aid] = _merge_record(by_id.get(aid), rec)
    for rec in local_records:
        aid = str(rec.get("alpha_id") or "").strip()
        if aid:
            by_id[aid] = _merge_record(by_id.get(aid), rec)

    final_records: list[dict[str, Any]] = []
    for rec in by_id.values():
        cleaned = dict(rec)
        cleaned.pop("api_backed", None)
        cleaned["tier"] = classify_retest_tier(cleaned)
        final_records.append(cleaned)

    final_records.sort(key=_retest_sort_key)
    return final_records


def _atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception as _unlink_exc:
                _logger.warning("Failed removing temp file %s: %s", tmp, _unlink_exc)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_master_json_and_csv(
    records: list[dict[str, Any]],
    *,
    json_path: Path = DEFAULT_MASTER_JSON,
    csv_path: Path = DEFAULT_MASTER_CSV,
    query_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Atomically write master retest JSON and UTF-8-SIG CSV and return summary + SHA-256."""
    tier_counts: dict[str, int] = {t: 0 for t in TIER_ORDER}
    dual_passing = 0
    high_potential = 0
    for r in records:
        tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1
        sh = float(r.get("sharpe") or 0.0)
        fit = float(r.get("fitness") or 0.0)
        if sh >= 1.25 and fit >= 1.00:
            dual_passing += 1
        if sh >= 1.50 or fit >= 1.20:
            high_potential += 1

    now_utc = datetime.now(timezone.utc)
    now_tpe = now_utc.astimezone(timezone(timedelta(hours=8)))
    payload = {
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_taipei": now_tpe.strftime("%Y-%m-%d %H:%M:%S+08:00"),
        "read_only_verified": True,
        "summary": {
            "total_unique_alphas": len(records),
            "dual_passing_count": dual_passing,
            "high_potential_count": high_potential,
            "tier_counts": tier_counts,
            "api_query_counts": dict(query_counts or {}),
        },
        "alphas": records,
    }
    json_sha256 = _atomic_write_text(
        json_path,
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = csv_path.parent / f".{csv_path.name}.{os.getpid()}.tmp"
    try:
        with open(tmp_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for r in records:
                sett = r.get("settings") or {}
                row = {
                    "tier": r.get("tier", ""),
                    "alpha_id": r.get("alpha_id", ""),
                    "status": r.get("status", ""),
                    "date_created": r.get("date_created", ""),
                    "sharpe": r.get("sharpe", ""),
                    "fitness": r.get("fitness", ""),
                    "turnover": r.get("turnover", ""),
                    "margin": r.get("margin", ""),
                    "returns": r.get("returns", ""),
                    "drawdown": r.get("drawdown", ""),
                    "sub_universe_sharpe": "" if r.get("sub_universe_sharpe") is None else r.get("sub_universe_sharpe"),
                    "fail_count": r.get("fail_count", 0),
                    "fail_checks": ";".join(r.get("fail_checks") or []),
                    "warn_checks": ";".join(r.get("warn_checks") or []),
                    "source": r.get("source", ""),
                    "expression": r.get("expression", ""),
                }
                for sk in SETTINGS_KEYS:
                    val = sett.get(sk)
                    row[sk] = "" if val is None else val
                writer.writerow(row)
        os.replace(tmp_csv, csv_path)
    finally:
        if tmp_csv.exists():
            try:
                tmp_csv.unlink()
            except Exception as _unlink_exc:
                _logger.warning("Failed removing temp CSV %s: %s", tmp_csv, _unlink_exc)
    csv_sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    return {
        "total_unique_alphas": len(records),
        "dual_passing_count": dual_passing,
        "high_potential_count": high_potential,
        "tier_counts": tier_counts,
        "json_path": str(json_path),
        "json_sha256": json_sha256,
        "csv_path": str(csv_path),
        "csv_sha256": csv_sha256,
    }


def upsert_qualified_archive(db_path: str | Path, records: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Idempotently upsert all submitted, high-potential, and dual-passing records into qualified_alpha_archive."""
    eligible_tiers = {
        TIER_SUBMITTED_ACTIVE,
        TIER_1_RESERVE_0FAIL,
        TIER_1B_HIGH_POTENTIAL_REVIEW,
        TIER_2_STANDARD_PASSED_0FAIL,
        TIER_2B_STANDARD_METRICS,
    }
    candidates = [r for r in records if r.get("tier") in eligible_tiers]
    now_iso = datetime.now(timezone.utc).isoformat()

    def _op(conn: sqlite3.Connection) -> dict[str, int]:
        BrainClient._ensure_qualified_archive_table(conn)
        existing_rows = {
            str(row[0]): (str(row[1] or ""), str(row[2] or ""), str(row[3] or "{}"))
            for row in conn.execute(
                "SELECT alpha_id, archived_at, submit_status, settings_json FROM qualified_alpha_archive"
            ).fetchall()
        }
        upserted = 0
        inserted = 0
        for rec in candidates:
            aid = str(rec["alpha_id"])
            tier_name = rec["tier"]
            sh = float(rec.get("sharpe") or 0.0)
            fit = float(rec.get("fitness") or 0.0)
            is_reserve = sh >= 1.50 or fit >= 1.20
            archive_tier = "CONSULTANT_RESERVE" if is_reserve else "BRONZE_SUBMITTABLE"

            if tier_name == TIER_SUBMITTED_ACTIVE:
                submit_status = "SUBMITTED"
            elif tier_name == TIER_1_RESERVE_0FAIL:
                submit_status = "CONSULTANT_RESERVE"
            elif tier_name in {TIER_1B_HIGH_POTENTIAL_REVIEW, TIER_2B_STANDARD_METRICS}:
                submit_status = "CHECK_REVIEW"
            else:
                submit_status = "ARCHIVED"

            prev = existing_rows.get(aid)
            if prev is None:
                inserted += 1
            archived_at = prev[0] if (prev and prev[0]) else now_iso
            if prev and prev[1].upper() == "SUBMITTED":
                submit_status = "SUBMITTED"

            sett = rec.get("settings") or {}
            has_real_sett = any(v is not None and v != "" for v in sett.values())
            if has_real_sett:
                sett_json = json.dumps(sett, ensure_ascii=False, sort_keys=True)
            elif prev and prev[2] and prev[2] != "{}":
                sett_json = prev[2]
            else:
                sett_json = json.dumps(sett, ensure_ascii=False, sort_keys=True)

            conn.execute(
                "INSERT OR REPLACE INTO qualified_alpha_archive "
                "(alpha_id, expression, settings_json, sharpe, fitness, turnover, margin, returns, drawdown, "
                "sub_universe_sharpe, tier, submit_status, source, archived_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    aid,
                    str(rec.get("expression") or "").strip(),
                    sett_json,
                    sh,
                    fit,
                    float(rec.get("turnover") or 0.0),
                    float(rec.get("margin") or 0.0),
                    float(rec.get("returns") or 0.0),
                    float(rec.get("drawdown") or 0.0),
                    rec.get("sub_universe_sharpe"),
                    archive_tier,
                    submit_status,
                    str(rec.get("source") or "CONSULTANT_BACKUP"),
                    archived_at,
                    now_iso,
                ),
            )
            upserted += 1
        total_rows = int(conn.execute("SELECT COUNT(*) FROM qualified_alpha_archive").fetchone()[0])
        return {"inserted_new": inserted, "upserted": upserted, "archive_total": total_rows}

    return execute_with_sqlite_retry(str(db_path), _op, max_retries=6, base_delay=0.15, timeout=30.0)


def run_export(
    *,
    db_path: Path | None = None,
    json_path: Path = DEFAULT_MASTER_JSON,
    csv_path: Path = DEFAULT_MASTER_CSV,
    vault_json_paths: tuple[Path, ...] = (DEFAULT_OBS_VAULT_JSON, DEFAULT_DP_VAULT_JSON),
    xlsx_path: Path | None = DEFAULT_XLSX_PATH,
    ro_session: ReadOnlyBrainSession | None = None,
) -> dict[str, Any]:
    """Execute the full read-only export, SQLite archive upsert, and vault JSON refresh."""
    resolved_db = Path(db_path or AlphaVault.DEFAULT_DB_PATH)
    client = BrainClient()
    client.quota_db_path = str(resolved_db)

    before_count = 0
    if vault_json_paths and vault_json_paths[0].exists():
        try:
            prev_payload = json.loads(vault_json_paths[0].read_text(encoding="utf-8"))
            before_count = int((prev_payload.get("summary") or {}).get("total_archived", 0))
        except Exception:
            before_count = 0

    sess = ro_session or ReadOnlyBrainSession(client=client)
    api_records, query_counts = fetch_all_api_alphas(sess)
    local_records = load_local_vault_records(resolved_db)
    master_records = build_master_records(api_records, local_records)

    export_info = write_master_json_and_csv(
        master_records,
        json_path=json_path,
        csv_path=csv_path,
        query_counts=query_counts,
    )
    db_stats = upsert_qualified_archive(resolved_db, master_records)

    refreshed_payload: dict[str, Any] = {}
    for vp in vault_json_paths:
        refreshed_payload = client.export_qualified_formula_vault(output_path=vp)

    if xlsx_path is not None and refreshed_payload:
        try:
            from scripts.backfill_brain_passed_alphas import export_vault_to_xlsx

            export_vault_to_xlsx(refreshed_payload, xlsx_path)
        except Exception as _xlsx_exc:
            _logger.warning("Vault XLSX export skipped (%s): %s", xlsx_path, _xlsx_exc)

    after_summary = refreshed_payload.get("summary") or {}
    return {
        "ok": True,
        "read_only_verified": True,
        "vault_before_archived": before_count,
        "vault_after_summary": after_summary,
        "db_stats": db_stats,
        **export_info,
    }


def main() -> int:
    auto_submit_env = os.getenv("BRAIN_AUTO_SUBMIT_ENABLED", "false").strip().lower()
    if auto_submit_env == "true":
        raise RuntimeError("Safety abort: BRAIN_AUTO_SUBMIT_ENABLED must remain false.")
    result = run_export()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
