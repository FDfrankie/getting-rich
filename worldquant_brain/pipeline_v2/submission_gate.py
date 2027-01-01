from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote as _url_quote

CROWDED_CORR_REGIONS: frozenset[str] = frozenset({"USA", "IND", "EUR"})
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "rank",
        "zscore",
        "winsorize",
        "ts_mean",
        "ts_std_dev",
        "ts_sum",
        "ts_rank",
        "ts_zscore",
        "ts_delta",
        "ts_delay",
        "ts_decay_linear",
        "group_neutralize",
        "group_rank",
        "group_zscore",
        "vector_neut",
        "hump",
        "signed_power",
        "scale",
        "quantile",
        "std",
        "driver",
        "gaussian",
        "cauchy",
        "sigma",
        "filter",
        "true",
        "false",
        "subindustry",
        "industry",
        "sector",
        "market",
        "nan",
        "inf",
    }
)


def _finite_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def _safe_int(val: Any, default: int = 1) -> int:
    f = _finite_float(val, None)
    if f is None:
        return int(default)
    return int(f)


def _expr_sha1(expr: str) -> str:
    norm = re.sub(r"\s+", " ", str(expr or "").strip())
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


def expression_token_set(expr: Any) -> frozenset[str]:
    if not isinstance(expr, str):
        return frozenset()
    toks = [t.lower() for t in _TOKEN_RE.findall(expr) if len(t) >= 2]
    core = {t for t in toks if t not in _STOP_TOKENS}
    return frozenset(core or toks)


def max_ast_jaccard_similarity(
    expr: str,
    fingerprints: Sequence[frozenset[str]] | None,
) -> float:
    if not fingerprints:
        return 0.0
    cand = expression_token_set(expr)
    if not cand:
        return 0.0
    best = 0.0
    for fp in fingerprints:
        if not fp:
            continue
        inter = len(cand & fp)
        if inter == 0:
            continue
        union = len(cand | fp)
        if union > 0:
            sim = inter / float(union)
            if sim > best:
                best = sim
    return round(best, 4)


def _ro_sqlite_uri(db_path: Path) -> str:
    return f"file:{_url_quote(db_path.resolve().as_posix(), safe='/:')}?mode=ro"


def load_failed_corr_fingerprints(
    db_path: str | Path,
    *,
    region: str | None = None,
    limit: int = 900,
) -> tuple[frozenset[str], ...]:
    dp = Path(str(db_path or "").strip())
    if not str(db_path or "").strip() or not dp.is_file():
        return ()
    lim = max(1, min(2000, _safe_int(limit, 900)))
    reg_u = str(region or "").strip().upper()
    out: list[frozenset[str]] = []
    seen: set[frozenset[str]] = set()
    try:
        with closing(sqlite3.connect(_ro_sqlite_uri(dp), uri=True, timeout=5.0)) as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            rows = conn.execute(
                "SELECT expression FROM brain_candidate_pool WHERE UPPER(status) = 'FAILED_CORR' "
                "ORDER BY created_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
            for (raw_ex,) in rows:
                ex = str(raw_ex or "").strip()
                if not ex:
                    continue
                if reg_u and reg_u not in CROWDED_CORR_REGIONS and len(out) >= 300:
                    break
                toks = expression_token_set(ex)
                if toks and toks not in seen:
                    seen.add(toks)
                    out.append(toks)
    except (sqlite3.Error, OSError, ValueError):
        return ()
    return tuple(out)


def load_failed_expr_hashes(
    db_path: str | Path,
    *,
    limit: int = 2000,
) -> frozenset[str]:
    dp = Path(str(db_path or "").strip())
    if not str(db_path or "").strip() or not dp.is_file():
        return frozenset()
    lim = max(1, min(5000, _safe_int(limit, 2000)))
    out: set[str] = set()
    try:
        with closing(sqlite3.connect(_ro_sqlite_uri(dp), uri=True, timeout=5.0)) as conn:
            conn.execute("PRAGMA busy_timeout=5000")
            rows = conn.execute(
                "SELECT COALESCE(expression_hash, ''), COALESCE(expression, '') "
                "FROM brain_candidate_pool "
                "WHERE UPPER(status) IN ('FAILED_CORR', 'FAILED_CHECKS', 'SUBMIT_REJECTED') "
                "ORDER BY created_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
            for h_val, ex_val in rows:
                hs = str(h_val or "").strip().lower()
                if hs:
                    out.add(hs)
                ex = str(ex_val or "").strip()
                if ex:
                    out.add(_expr_sha1(ex))
    except (sqlite3.Error, OSError, ValueError):
        return frozenset()
    return frozenset(out)


@dataclass(frozen=True)
class SubmissionGateDecision:
    allowed: bool
    track: str
    reason: str
    reroute_to_pmr: bool
    min_sharpe: float
    min_fitness: float
    max_corr_sim: float
    corr_proxy: float | None


def _resolve_regular_thresholds(region: str, delay: int) -> tuple[float, float]:
    try:
        from worldquant_brain.consultant_rules import get_delay_submission_thresholds

        sh_t, fit_t = get_delay_submission_thresholds(region, delay)
        return float(sh_t), float(fit_t)
    except Exception:
        reg_u = str(region or "USA").strip().upper()
        dly = int(delay)
        if dly == 0:
            return (3.49, 1.50) if reg_u == "CHN" else (2.69, 1.50)
        return (2.08, 1.00) if reg_u == "CHN" else (1.58, 1.00)


def _check_power_pool_pure(
    expr: str,
    *,
    sharpe: float,
    fitness: float,
    turnover: float,
    margin: float | None,
    region: str,
    delay: int,
    self_corr: float | None,
    prod_corr: float | None,
    pp_corr: float | None,
) -> bool:
    if sharpe < 1.00 or fitness < 0.50 or not (0.01 <= turnover <= 0.70):
        return False
    if pp_corr is not None and abs(pp_corr) >= 0.50:
        return False
    try:
        from worldquant_brain.consultant_rules import classify_alpha_submission_track

        trk = classify_alpha_submission_track(
            expr,
            sharpe=sharpe,
            fitness=fitness,
            turnover=turnover,
            margin=margin,
            region=region,
            delay=delay,
            self_correlation=self_corr,
            prod_correlation=prod_corr,
            power_pool_correlation=pp_corr,
        )
        return str(trk.get("track") or "") == "POWER_POOL_PURE"
    except Exception:
        return False


def classify_and_gate_submission(
    candidate: Mapping[str, Any] | None,
    *,
    failed_corr_fingerprints: Sequence[frozenset[str]] = (),
    failed_expr_hashes: frozenset[str] = frozenset(),
    corr_proxy_score: float | None = None,
    max_corr_proxy: float = 0.72,
    max_ast_sim_crowded: float = 0.82,
    max_prod_or_self_corr: float = 0.68,
    min_turnover: float = 0.01,
    max_turnover_d1: float = 0.70,
    max_turnover_d0: float = 0.90,
) -> SubmissionGateDecision:
    if not isinstance(candidate, Mapping):
        return SubmissionGateDecision(False, "NONE", "INVALID_CANDIDATE", False, 1.58, 1.00, 0.0, None)
    expr = str(candidate.get("expression") or candidate.get("regular") or "").strip()
    if not expr:
        return SubmissionGateDecision(False, "NONE", "EMPTY_EXPRESSION", False, 1.58, 1.00, 0.0, None)

    sett = candidate.get("settings") if isinstance(candidate.get("settings"), Mapping) else {}
    region = str(candidate.get("region") or sett.get("region") or "USA").strip().upper() or "USA"
    delay = _safe_int(candidate.get("delay") if candidate.get("delay") is not None else sett.get("delay"), 1)
    min_sh, min_fit = _resolve_regular_thresholds(region, delay)

    is_chk = str(candidate.get("is_check_status") or "").strip().upper()
    failed_rsn = str(candidate.get("failed_reasons") or candidate.get("reason") or "").strip().upper()
    if "OLD_SIMULATION" in is_chk or "OLD_SIMULATION" in failed_rsn:
        return SubmissionGateDecision(False, "NONE", "OLD_SIMULATION_BLOCKED", True, min_sh, min_fit, 0.0, None)

    eh = str(candidate.get("expression_hash") or "").strip().lower()
    if failed_expr_hashes and ((eh and eh in failed_expr_hashes) or (_expr_sha1(expr) in failed_expr_hashes)):
        return SubmissionGateDecision(False, "NONE", "FAILED_FINGERPRINT_BLOCKED", False, min_sh, min_fit, 0.0, None)

    sh = _finite_float(candidate.get("sharpe"), None)
    fit = _finite_float(candidate.get("fitness"), None)
    to = _finite_float(candidate.get("turnover"), None)
    if sh is None or fit is None or to is None:
        return SubmissionGateDecision(False, "NONE", "NON_FINITE_METRICS", False, min_sh, min_fit, 0.0, None)

    margin = _finite_float(candidate.get("margin"), None)
    pc = _finite_float(candidate.get("prod_correlation"), None)
    sc = _finite_float(
        candidate.get("self_correlation")
        if candidate.get("self_correlation") is not None
        else candidate.get("local_self_correlation"),
        None,
    )
    ppc = _finite_float(
        candidate.get("power_pool_correlation")
        if candidate.get("power_pool_correlation") is not None
        else sc,
        None,
    )
    proxy_in = _finite_float(
        corr_proxy_score if corr_proxy_score is not None else candidate.get("corr_proxy_score"),
        None,
    )

    if pc is not None and abs(pc) >= max_prod_or_self_corr:
        return SubmissionGateDecision(False, "NONE", "CACHED_PROD_CORR_HIGH", True, min_sh, min_fit, 0.0, proxy_in)
    if sc is not None and abs(sc) >= max_prod_or_self_corr:
        return SubmissionGateDecision(False, "NONE", "CACHED_SELF_CORR_HIGH", True, min_sh, min_fit, 0.0, proxy_in)

    max_to = max_turnover_d0 if delay == 0 else max_turnover_d1
    if to < min_turnover or to > max_to:
        return SubmissionGateDecision(False, "NONE", "TURNOVER_OUT_OF_RANGE", True, min_sh, min_fit, 0.0, proxy_in)

    is_regular_ok = (sh >= min_sh) and (fit >= min_fit)
    is_pp_ok = _check_power_pool_pure(
        expr,
        sharpe=sh,
        fitness=fit,
        turnover=to,
        margin=margin,
        region=region,
        delay=delay,
        self_corr=sc,
        prod_corr=pc,
        pp_corr=ppc,
    )
    if not is_regular_ok and not is_pp_ok:
        return SubmissionGateDecision(
            False,
            "NONE",
            f"BELOW_THRESHOLD(S={sh:.2f}<{min_sh:.2f},F={fit:.2f}<{min_fit:.2f})",
            False,
            min_sh,
            min_fit,
            0.0,
            proxy_in,
        )

    track = "REGULAR" if is_regular_ok else "POWER_POOL_PURE"
    ast_sim = max_ast_jaccard_similarity(expr, failed_corr_fingerprints)
    if region in CROWDED_CORR_REGIONS:
        if proxy_in is not None and proxy_in >= max_corr_proxy:
            return SubmissionGateDecision(
                False,
                track,
                "PRE_SUBMIT_CORR_PROXY_HIGH",
                True,
                min_sh,
                min_fit,
                ast_sim,
                proxy_in,
            )
        if ast_sim >= max_ast_sim_crowded:
            return SubmissionGateDecision(
                False,
                track,
                "PRE_SUBMIT_CORR_AST_CROWDED",
                True,
                min_sh,
                min_fit,
                ast_sim,
                proxy_in,
            )
    return SubmissionGateDecision(True, track, "OK", False, min_sh, min_fit, ast_sim, proxy_in)
