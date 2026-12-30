from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping

from worldquant_brain.consultant_rules import (
    JAN27_PP_EXCLUDED_REGIONS,
    UNDERUTILIZED_ALLOWED_META_FIELDS,
    UNDERUTILIZED_FORBIDDEN_PV_FIELDS,
    is_quota_free_underutilized_alpha,
    load_cached_underutilized_fields,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr

_logger = logging.getLogger(__name__)

_DEFAULT_CATALOG_PATH = Path(__file__).resolve().parents[1] / "data_persistence" / "brain_underutilized_catalog.json"

_REGION_UNIVERSE_MAP: dict[str, str] = {
    "USA": "TOP3000",
    "EUR": "TOP2500",
    "ASI": "MINVOL1M",
    "GLB": "TOP3000",
    "JPN": "TOP1600",
    "CHN": "TOP2000U",
    "IND": "TOP500",
}

_MAX_TRADE_ON_REGIONS: frozenset[str] = frozenset({"ASI", "JPN", "CHN", "KOR", "TWN", "HKG"})

_DEFAULT_NEUT_BY_REGION: dict[str, str] = {
    "USA": "SUBINDUSTRY",
    "EUR": "SUBINDUSTRY",
    "ASI": "SUBINDUSTRY",
    "GLB": "COUNTRY",
    "JPN": "SUBINDUSTRY",
    "CHN": "SUBINDUSTRY",
    "IND": "SUBINDUSTRY",
}

_ONE_SLOT_PRIORITY_REGIONS: tuple[str, ...] = ("USA", "EUR", "ASI", "CHN", "IND", "JPN", "USA", "EUR", "ASI", "GLB")
_ONE_SLOT_PRIORITY_TARGETS: tuple[tuple[str, int], ...] = (
    ("EUR", 1), ("USA", 1), ("CHN", 1), ("EUR", 1), ("IND", 1),
    ("USA", 0), ("ASI", 1), ("EUR", 1), ("USA", 1), ("CHN", 1),
    ("EUR", 1), ("IND", 1), ("GLB", 1), ("JPN", 1), ("ASI", 1),
)
_BANNED_FREE_REGION_DATASETS: frozenset[tuple[str, str]] = frozenset({
    ("IND", "pv70"),
    ("JPN", "pv70"),
    ("GLB", "event_relation"),
    ("JPN", "pattern_scores"),
    ("IND", "pv106"),
    ("EUR", "multifactor_return_pred"),
})
_BANNED_FREE_USA_D0_DATASETS: frozenset[str] = frozenset({
    "ai_news_scores",
    "social_sent_score",
    "acquisition_model",
    "other545",
    "model68",
    "forward_beta_risk",
    "event_sentiment_signals",
    "model267",
    "news_sentiment_nlp",
    "news_sentiment_transfer",
    "finnews_nlp_scores",
    "other596",
    "quant_factor_lib",
    "model237",
    "filing_sentiment",
})
_USA_D0_NEUT_ROTATION: tuple[str, ...] = ("CROWDING", "FAST", "INDUSTRY", "REVERSION_AND_MOMENTUM")
_BANNED_FREE_FIELD_SUBSTRINGS: tuple[str, ...] = (
    "_relation",
    "relationship_type",
    "letter_rating",
    "letter_grade",
)

_TEMPLATES_D0_MATRIX: tuple[tuple[str, int], ...] = (
    ("winsorize(zscore(ts_rank(ts_backfill({f}, 20), 20)), std=3.0)", 2),
    ("winsorize(group_rank(ts_decay_linear(ts_backfill({f}, 20), 4), industry), std=3.0)", 2),
    ("hump(winsorize(zscore(ts_rank(ts_backfill({f}, 20), 40)), std=3.0), hump=0.003)", 3),
    ("winsorize(zscore(ts_decay_linear(ts_rank(ts_backfill({f}, 20), 15), 4)), std=3.0)", 1),
    ("winsorize(group_rank(ts_rank(ts_backfill({f}, 20), 30), industry), std=3.0)", 2),
    ("winsorize(zscore(-ts_rank(ts_backfill({f}, 20), 20)), std=3.0)", 2),
    ("quantile(group_rank(ts_decay_linear(ts_backfill({f}, 20), 5), industry), driver=gaussian)", 2),
    ("group_neutralize(winsorize(zscore(ts_delta(ts_backfill({f}, 20), 5)), std=3.0), industry)", 3),
)

_TEMPLATES_D0_PAIR: tuple[tuple[str, int], ...] = (
    ("winsorize(zscore(add(rank(ts_rank(ts_backfill({f1}, 20), 20)), rank(ts_rank(ts_backfill({f2}, 20), 20)))), std=3.0)", 2),
    ("winsorize(group_rank(subtract(ts_rank(ts_backfill({f1}, 20), 20), ts_rank(ts_backfill({f2}, 20), 20)), industry), std=3.0)", 3),
)

_TEMPLATES_MATRIX: tuple[tuple[str, int], ...] = (
    ("group_rank(ts_zscore(ts_backfill({f}, 60), 20), subindustry)", 4),
    ("group_rank(ts_rank(ts_backfill({f}, 60), 60), industry)", 6),
    ("winsorize(ts_decay_linear(group_rank(ts_backfill({f}, 60), subindustry), 6), std=3.0)", 4),
    ("group_neutralize(ts_delta(ts_backfill({f}, 60), 5), industry)", 4),
    ("hump(group_rank(ts_backfill({f}, 60), subindustry), hump=0.005)", 4),
    ("group_rank(-ts_zscore(ts_backfill({f}, 60), 20), subindustry)", 4),
    ("group_rank(-ts_rank(ts_backfill({f}, 60), 120), industry)", 6),
    ("group_neutralize(winsorize(ts_zscore(ts_backfill({f}, 60), 40), std=3.0), subindustry)", 4),
    ("group_rank(ts_delta(ts_backfill({f}, 60), 20), industry)", 6),
    ("winsorize(group_zscore(ts_decay_linear(ts_backfill({f}, 60), 8), subindustry), std=3.0)", 4),
    ("winsorize(ts_decay_linear(group_rank(ts_rank(ts_backfill({f}, 60), 120), industry), 10), std=3.0)", 8),
    ("group_neutralize(ts_decay_linear(ts_av_diff(ts_backfill({f}, 60), 60), 8), subindustry)", 8),
)

_TEMPLATES_PAIR: tuple[tuple[str, int], ...] = (
    ("group_rank(ts_zscore(ts_backfill({f1}, 60), 20) + ts_zscore(ts_backfill({f2}, 60), 20), subindustry)", 4),
    ("group_rank(ts_rank(ts_backfill({f1}, 60), 60) - ts_rank(ts_backfill({f2}, 60), 60), industry)", 6),
    ("winsorize(group_rank(ts_decay_linear(ts_backfill({f1}, 60), 6), subindustry) + group_rank(ts_decay_linear(ts_backfill({f2}, 60), 6), subindustry), std=3.0)", 4),
)

_TOKEN_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_DEAD_DS_CACHE: dict[str, tuple[float, set[tuple[str, int, str]]]] = {}


def _load_empirical_dead_datasets(
    vault_db_path: str | Path | None,
    *,
    min_sims: int = 80,
    max_nm_rate: float = 0.02,
    ttl_sec: float = 600.0,
) -> set[tuple[str, int, str]]:
    import time as _t_dd
    if vault_db_path is None:
        return set()
    p = Path(vault_db_path)
    if not p.is_file():
        return set()
    key = str(p.resolve())
    now_m = _t_dd.monotonic()
    hit = _DEAD_DS_CACHE.get(key)
    if hit is not None and (now_m - hit[0]) < ttl_sec:
        return set(hit[1])
    dead: set[tuple[str, int, str]] = set()
    try:
        stats: dict[tuple[str, int, str], list[int]] = {}
        with closing(sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=2.0)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='funnel_reference_db'").fetchone():
                return set()
            for sj_r, ds_r, out_r in conn.execute(
                "SELECT settings_json, dataset_id, outcome FROM funnel_reference_db "
                "WHERE updated_at >= datetime('now', '-7 days')"
            ).fetchall():
                ds_s = str(ds_r or "").strip().lower()
                if not ds_s:
                    continue
                try:
                    s = json.loads(sj_r or "{}") if sj_r else {}
                except Exception:
                    s = {}
                rk = str(s.get("region") or "").strip().upper()
                try:
                    dv = int(s.get("delay") if s.get("delay") is not None else 1)
                except (TypeError, ValueError):
                    dv = 1
                k = (rk, dv, ds_s)
                rec = stats.setdefault(k, [0, 0, 0])
                rec[0] += 1
                ou = str(out_r or "").upper()
                if ou == "PASSED":
                    rec[1] += 1
                elif ou == "NEAR_MISS":
                    rec[2] += 1
        for k, (tot, passed, nm) in stats.items():
            if tot >= int(min_sims) and passed == 0 and (nm / float(tot)) < float(max_nm_rate):
                dead.add(k)
        _DEAD_DS_CACHE[key] = (now_m, set(dead))
    except Exception as exc:
        _logger.debug("empirical dead dataset scan skipped: %s", exc)
    return dead


def _is_free_ds_circuit_broken(region: str, dataset_id: str) -> bool:
    try:
        from worldquant_brain.throughput_and_prescreen import get_feedback_circuit_breaker

        blocked, _ = get_feedback_circuit_breaker().is_blocked(region, dataset_id)
        return bool(blocked)
    except Exception as exc:
        _logger.debug("free track circuit breaker check skipped: %s", exc)
        return False


def _load_catalog_cached(catalog_path: str | Path | None = None) -> dict[str, Any]:
    p = Path(catalog_path) if catalog_path else _DEFAULT_CATALOG_PATH
    if not p.is_file():
        return {}
    try:
        st = p.stat()
        key = (str(p.resolve()), int(st.st_size), int(st.st_mtime_ns))
        hit = _TOKEN_CACHE.get(key)
        if hit is not None:
            return hit
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, Mapping):
            return {}
        data = dict(raw)
        by_rd = data.get("by_region_dataset")
        f2ds: dict[str, dict[str, set[str]]] = {}
        if isinstance(by_rd, Mapping):
            for rk, ds_map in by_rd.items():
                if not isinstance(ds_map, Mapping):
                    continue
                rm: dict[str, set[str]] = {}
                for ds_id, flist in ds_map.items():
                    if not isinstance(flist, list):
                        continue
                    for fmeta in flist:
                        fid = str((fmeta.get("id") if isinstance(fmeta, Mapping) else fmeta) or "").strip().lower()
                        if fid:
                            rm.setdefault(fid, set()).add(str(ds_id))
                f2ds[str(rk).strip().upper()] = rm
        data["_field_to_datasets"] = f2ds
        if len(_TOKEN_CACHE) > 8:
            _TOKEN_CACHE.clear()
        _TOKEN_CACHE[key] = data
        return data
    except Exception as exc:
        _logger.debug("underutilized catalog read skipped: %s", exc)
        return {}


def _extract_data_tokens(expr: str) -> set[str]:
    cleaned = re.sub(r'"[^"]*"|\'[^\']*\'', " ", str(expr or ""))
    func_names = {m.group(1).lower() for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", cleaned)}
    kw_names = {m.group(1).lower() for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", cleaned)}
    assign_lhs = {m.group(1).lower() for m in re.finditer(r"(?:^|;)\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", cleaned)}
    ignore_toks = func_names | kw_names | assign_lhs | {"true", "false", "nan", "none", "inf"}
    all_ids = {m.group(0).lower() for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", cleaned)}
    return all_ids - ignore_toks


def is_single_dataset_underutilized_alpha(
    expression: str,
    region: str,
    delay: int = 1,
    catalog_path: str | Path | None = None,
) -> tuple[bool, str | None, bool]:
    reg_u = str(region or "").strip().upper()
    if reg_u in JAN27_PP_EXCLUDED_REGIONS or int(delay) not in (0, 1):
        return False, None, False
    cached_fields = load_cached_underutilized_fields(reg_u, delay, catalog_path=str(catalog_path) if catalog_path else None)
    if not is_quota_free_underutilized_alpha(expression, cached_fields):
        return False, None, False
    toks = _extract_data_tokens(expression)
    if toks & UNDERUTILIZED_FORBIDDEN_PV_FIELDS:
        return False, None, False
    data_toks = sorted(toks - UNDERUTILIZED_ALLOWED_META_FIELDS)
    if not data_toks:
        return False, None, False
    cat = _load_catalog_cached(catalog_path)
    f2ds = ((cat.get("_field_to_datasets") or {}).get(f"{reg_u}_D{int(delay)}")) or {}
    if not f2ds:
        return True, None, False
    common_ds: set[str] | None = None
    for tok in data_toks:
        ds_set = f2ds.get(tok)
        if not ds_set:
            common_ds = set()
            break
        common_ds = set(ds_set) if common_ds is None else (common_ds & ds_set)
    if common_ds:
        return True, sorted(common_ds)[0], True
    return True, None, False


def is_verified_quota_free_batch(
    batch: list[Mapping[str, Any]],
    *,
    catalog_path: str | Path | None = None,
) -> bool:
    if not batch:
        return False
    cat_arg = str(catalog_path) if catalog_path else None
    for item in batch:
        if not isinstance(item, Mapping):
            return False
        sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
        reg = str(sett.get("region") or item.get("region") or "USA").strip().upper()
        dly = int(sett.get("delay") if sett.get("delay") is not None else (item.get("delay") if item.get("delay") is not None else 1))
        if reg in JAN27_PP_EXCLUDED_REGIONS or dly not in (0, 1):
            return False
        uf = load_cached_underutilized_fields(reg, dly, catalog_path=cat_arg)
        if not is_quota_free_underutilized_alpha(str(item.get("expression") or ""), uf):
            return False
    return True


def count_verified_quota_free_items(
    items: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    *,
    catalog_path: str | Path | None = None,
    exclude_rate_limited: bool = True,
) -> int:
    if not items:
        return 0
    cat_arg = str(catalog_path) if catalog_path else None
    uf_cache: dict[tuple[str, int], frozenset[str]] = {}
    cnt = 0
    for item in items:
        if not isinstance(item, Mapping):
            continue
        if exclude_rate_limited:
            st = str(item.get("status") or "").strip().upper()
            err_l = str(item.get("error") or "").lower()
            if (
                st in ("RATE_LIMITED", "MULTI_SIM_TIMEOUT", "SUBMIT_ERROR", "AUTH_FAILED", "SKIPPED", "CANCELLED")
                or "429" in err_l
                or "too many requests" in err_l
                or "multi_sim_timeout" in err_l
            ):
                continue
        sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
        reg = str(sett.get("region") or item.get("region") or "USA").strip().upper()
        raw_dly = sett.get("delay") if sett.get("delay") is not None else item.get("delay")
        try:
            dly = int(raw_dly) if raw_dly is not None else 1
        except (TypeError, ValueError):
            continue
        if reg in JAN27_PP_EXCLUDED_REGIONS or dly not in (0, 1):
            continue
        rk = (reg, dly)
        if rk not in uf_cache:
            uf_cache[rk] = frozenset(load_cached_underutilized_fields(reg, dly, catalog_path=cat_arg))
        uf = uf_cache[rk]
        if uf and is_quota_free_underutilized_alpha(str(item.get("expression") or ""), uf):
            cnt += 1
    return cnt


class UnderutilizedFreeTrackProducer:
    def __init__(
        self,
        *,
        catalog_path: str | Path | None = None,
        vault_db_path: str | Path | None = None,
    ) -> None:
        self.catalog_path = Path(catalog_path) if catalog_path else _DEFAULT_CATALOG_PATH
        self.vault_db_path = Path(vault_db_path) if vault_db_path else None
        self._rr_idx: int = 0
        self._ds_cursor: dict[str, int] = {}
        self._field_cursor: dict[str, int] = {}
        self._tmpl_cursor: dict[str, int] = {}
        self._seen_keys: set[str] = set()
        self._runtime_banned_ds: set[tuple[str, int, str]] = set()
        self._db_loaded: bool = False

    def quarantine_dataset(self, region: str, delay: int, dataset_id: str) -> None:
        reg_u = str(region or "").strip().upper()
        ds_l = str(dataset_id or "").strip().lower()
        try:
            dly_i = int(delay)
        except (TypeError, ValueError):
            dly_i = 1
        if reg_u and ds_l:
            self._runtime_banned_ds.add((reg_u, dly_i, ds_l))

    def _load_seen_from_db(self) -> None:
        if self._db_loaded or self.vault_db_path is None or not self.vault_db_path.is_file():
            self._db_loaded = True
            return
        self._db_loaded = True
        try:
            with closing(sqlite3.connect(f"file:{self.vault_db_path.as_posix()}?mode=ro", uri=True, timeout=2.0)) as conn:
                if not conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='funnel_reference_db'").fetchone():
                    return
                for expr_r, sj_r in conn.execute(
                    "SELECT expression, settings_json FROM funnel_reference_db WHERE stage IN ('UNDERUTILIZED_FREE_D1', 'UNDERUTILIZED_FREE_D0') LIMIT 50000"
                ).fetchall():
                    try:
                        s = json.loads(sj_r or "{}") if sj_r else {}
                    except Exception:
                        s = {}
                    rk = str(s.get("region") or "").strip().upper()
                    dly_v = int(s.get("delay") if s.get("delay") is not None else 1)
                    ex_norm = " ".join(str(expr_r or "").strip().split())
                    if ex_norm:
                        self._seen_keys.add(f"{rk}|{dly_v}|{ex_norm}")
        except Exception as exc:
            _logger.debug("UnderutilizedFreeTrackProducer DB seen preload skipped: %s", exc)

    def has_available_catalog(self) -> bool:
        cat = _load_catalog_cached(self.catalog_path)
        by_rd = cat.get("by_region_dataset")
        if not isinstance(by_rd, Mapping):
            return False
        return any(bool(v) for k, v in by_rd.items() if str(k).split("_")[0].upper() not in JAN27_PP_EXCLUDED_REGIONS)

    def next_batch(
        self,
        *,
        batch_size: int = 10,
        exclude_regions: tuple[str, ...] | set[str] | list[str] = (),
        preferred_region: str | None = None,
        preferred_delay: int | None = None,
    ) -> list[dict[str, Any]]:
        self._load_seen_from_db()
        cat = _load_catalog_cached(self.catalog_path)
        by_rd = cat.get("by_region_dataset")
        if not isinstance(by_rd, Mapping) or not by_rd:
            return []
        excl = {str(r).strip().upper() for r in (exclude_regions or ()) if str(r).strip()} | set(JAN27_PP_EXCLUDED_REGIONS)
        avail_targets = [
            (r, d) for (r, d) in _ONE_SLOT_PRIORITY_TARGETS
            if r not in excl and isinstance(by_rd.get(f"{r}_D{d}"), Mapping) and bool(by_rd.get(f"{r}_D{d}"))
        ]
        if not avail_targets:
            for k, v in by_rd.items():
                parts = str(k).split("_D")
                if len(parts) != 2:
                    continue
                rk_reg = parts[0].strip().upper()
                try:
                    rk_dly = int(parts[1])
                except ValueError:
                    continue
                if rk_dly in (0, 1) and rk_reg not in excl and isinstance(v, Mapping) and bool(v):
                    avail_targets.append((rk_reg, rk_dly))
        if not avail_targets:
            return []

        if preferred_region:
            pr_u = str(preferred_region).strip().upper()
            if preferred_delay is not None:
                pd_i = int(preferred_delay)
                head = [(r, d) for (r, d) in avail_targets if r == pr_u and d == pd_i]
            else:
                head_d0 = [(r, d) for (r, d) in avail_targets if r == pr_u and d == 0]
                head_d1 = [(r, d) for (r, d) in avail_targets if r == pr_u and d == 1]
                head = head_d0 + head_d1
            rest_d0 = [t for t in avail_targets if t not in head and t[1] == 0]
            rest_d1 = [t for t in avail_targets if t not in head and t[1] != 0]
            target_order = head + rest_d0 + rest_d1
        else:
            start = self._rr_idx % len(avail_targets)
            self._rr_idx += 1
            target_order = avail_targets[start:] + avail_targets[:start]

        target_n = max(1, min(10, int(batch_size or 10)))
        for reg, dly in dict.fromkeys(target_order):
            rk = f"{reg}_D{dly}"
            ds_map = by_rd.get(rk) or {}
            cached_fields = load_cached_underutilized_fields(reg, dly, catalog_path=str(self.catalog_path))
            if not cached_fields:
                continue
            dead_ds = _load_empirical_dead_datasets(self.vault_db_path)
            ds_ids = sorted(
                (
                    did for did in ds_map.keys()
                    if (reg, str(did).strip().lower()) not in _BANNED_FREE_REGION_DATASETS
                    and not (reg == "USA" and int(dly) == 0 and str(did).strip().lower() in _BANNED_FREE_USA_D0_DATASETS)
                    and (reg, int(dly), str(did).strip().lower()) not in dead_ds
                    and (reg, int(dly), str(did).strip().lower()) not in self._runtime_banned_ds
                    and not _is_free_ds_circuit_broken(reg, str(did).strip().lower())
                ),
                key=lambda did: (
                    0 if any(isinstance(x, Mapping) and bool(x.get("recommended_jan27")) for x in (ds_map.get(did) or [])) else 1,
                    -len(ds_map.get(did) or []),
                    did,
                ),
            )
            if not ds_ids:
                continue
            cur_rk = f"{reg}|D{dly}"
            ds_start = self._ds_cursor.get(cur_rk, 0) % len(ds_ids)
            univ = _REGION_UNIVERSE_MAP.get(reg, "TOP3000")
            max_trade = "ON" if reg in _MAX_TRADE_ON_REGIONS else "OFF"
            neut = _DEFAULT_NEUT_BY_REGION.get(reg, "SUBINDUSTRY")
            stage_name = "UNDERUTILIZED_FREE_D0" if dly == 0 else "UNDERUTILIZED_FREE_D1"
            track_hint = "EXPERT_USA_D0" if dly == 0 else "POWER_POOL"
            theme_mult = (2.0 if reg == "USA" else 1.5) if dly == 0 else 3.0

            batch: list[dict[str, Any]] = []
            for d_off in range(len(ds_ids)):
                did = ds_ids[(ds_start + d_off) % len(ds_ids)]
                raw_fields = [
                    x for x in (ds_map.get(did) or [])
                    if isinstance(x, Mapping)
                    and str(x.get("id") or "").strip()
                    and not any(sub in str(x.get("id") or "").strip().lower() for sub in _BANNED_FREE_FIELD_SUBSTRINGS)
                ]
                if not raw_fields:
                    continue
                f_cur_key = f"{reg}|D{dly}|{did}"
                f_cur = self._field_cursor.get(f_cur_key, 0)
                t_cur = self._tmpl_cursor.get(f_cur_key, 0)
                t_mat = _TEMPLATES_D0_MATRIX if dly == 0 else _TEMPLATES_MATRIX
                t_pair = _TEMPLATES_D0_PAIR if dly == 0 else _TEMPLATES_PAIR
                local_seen: set[str] = set()
                attempts = 0
                max_attempts = max(len(raw_fields) * (len(t_mat) + len(t_pair)), 20)
                while len(batch) < target_n and attempts < max_attempts:
                    f_idx = (f_cur + attempts) % len(raw_fields)
                    t_idx = (t_cur + (attempts // max(1, len(raw_fields)))) % (len(t_mat) + len(t_pair))
                    attempts += 1
                    fm1 = raw_fields[f_idx]
                    fid1 = str(fm1["id"]).strip().lower()
                    ft1 = str(fm1.get("type") or "MATRIX").upper()
                    f1_expr = f"vec_avg({fid1})" if ft1 == "VECTOR" else fid1
                    if t_idx < len(t_mat):
                        tmpl, decay = t_mat[t_idx]
                        expr = tmpl.format(f=f1_expr)
                    elif len(raw_fields) >= 2:
                        fm2 = raw_fields[(f_idx + 1) % len(raw_fields)]
                        fid2 = str(fm2["id"]).strip().lower()
                        ft2 = str(fm2.get("type") or "MATRIX").upper()
                        f2_expr = f"vec_avg({fid2})" if ft2 == "VECTOR" else fid2
                        tmpl, decay = t_pair[t_idx - len(t_mat)]
                        expr = tmpl.format(f1=f1_expr, f2=f2_expr)
                    else:
                        continue
                    eff_decay = min(int(decay), 6) if dly == 0 else int(decay)
                    ex_norm = " ".join(expr.strip().split())
                    sk = f"{reg}|{dly}|{ex_norm}"
                    if sk in self._seen_keys or ex_norm in local_seen:
                        continue
                    eff_neut = (
                        _USA_D0_NEUT_ROTATION[(len(batch) + d_off) % len(_USA_D0_NEUT_ROTATION)]
                        if (reg == "USA" and int(dly) == 0)
                        else neut
                    )
                    sett = {
                        "instrumentType": "EQUITY",
                        "region": reg,
                        "universe": univ,
                        "delay": int(dly),
                        "decay": int(eff_decay),
                        "neutralization": eff_neut,
                        "truncation": 0.03 if int(dly) == 0 else 0.05,
                        "pasteurization": "ON",
                        "unitHandling": "VERIFY",
                        "nanHandling": "ON",
                        "maxTrade": max_trade,
                        "language": "FASTEXPR",
                        "visualization": False,
                        "simulationMode": "QUICK",
                        "testPeriod": "P2Y0M",
                    }
                    if not is_quota_free_underutilized_alpha(expr, cached_fields):
                        continue
                    if not lint_fastexpr(expr, settings=sett, consultant_mode=True).get("ok"):
                        continue
                    local_seen.add(ex_norm)
                    self._seen_keys.add(sk)
                    batch.append({
                        "expression": expr,
                        "settings": sett,
                        "stage": stage_name,
                        "dataset_id": did,
                        "source": "UNDERUTILIZED_FREE_TRACK_P568",
                        "quota_free_underutilized": True,
                        "single_dataset_underutilized": True,
                        "theme_multiplier": theme_mult,
                        "track_hint": track_hint,
                        "candidate_hash": hashlib.sha1(sk.encode("utf-8")).hexdigest()[:16],
                    })
                self._field_cursor[f_cur_key] = (f_cur + attempts) % max(1, len(raw_fields))
                self._tmpl_cursor[f_cur_key] = (t_cur + 1) % (len(t_mat) + len(t_pair))
                if len(batch) >= target_n:
                    self._ds_cursor[cur_rk] = (ds_start + d_off + 1) % len(ds_ids)
                    return batch
            if batch:
                self._ds_cursor[cur_rk] = (ds_start + 1) % len(ds_ids)
                return batch
        return []

    def next_padding_items(
        self,
        *,
        region: str,
        delay: int,
        universe: str,
        simulation_mode: str = "QUICK",
        needed: int = 1,
        exclude_expressions: set[str] | frozenset[str] | None = None,
        exclude_regions: tuple[str, ...] | set[str] | list[str] = (),
    ) -> list[dict[str, Any]]:
        target_n = max(0, min(10, int(needed or 0)))
        if target_n <= 0:
            return []
        reg_u = str(region or "").strip().upper()
        try:
            dly = int(delay)
        except (TypeError, ValueError):
            return []
        univ_u = str(universe or "").strip().upper()
        sim_m = str(simulation_mode or "QUICK").strip().upper() or "QUICK"
        excl = {str(r).strip().upper() for r in (exclude_regions or ()) if str(r).strip()} | set(JAN27_PP_EXCLUDED_REGIONS)
        if not reg_u or reg_u in excl or dly not in (0, 1):
            return []
        expected_univ = _REGION_UNIVERSE_MAP.get(reg_u, "")
        if not expected_univ or univ_u != expected_univ.upper():
            return []
        self._load_seen_from_db()
        cat = _load_catalog_cached(self.catalog_path)
        by_rd = cat.get("by_region_dataset")
        if not isinstance(by_rd, Mapping):
            return []
        ds_map = by_rd.get(f"{reg_u}_D{dly}")
        if not isinstance(ds_map, Mapping) or not ds_map:
            return []
        cached_fields = load_cached_underutilized_fields(reg_u, dly, catalog_path=str(self.catalog_path))
        if not cached_fields:
            return []
        dead_ds_pad = _load_empirical_dead_datasets(self.vault_db_path)
        ds_ids = sorted(
            (
                did for did in ds_map.keys()
                if (reg_u, str(did).strip().lower()) not in _BANNED_FREE_REGION_DATASETS
                and not (reg_u == "USA" and dly == 0 and str(did).strip().lower() in _BANNED_FREE_USA_D0_DATASETS)
                and (reg_u, dly, str(did).strip().lower()) not in dead_ds_pad
                and (reg_u, dly, str(did).strip().lower()) not in self._runtime_banned_ds
                and not _is_free_ds_circuit_broken(reg_u, str(did).strip().lower())
            ),
            key=lambda did: (
                0 if any(isinstance(x, Mapping) and bool(x.get("recommended_jan27")) for x in (ds_map.get(did) or [])) else 1,
                -len(ds_map.get(did) or []),
                did,
            ),
        )
        if not ds_ids:
            return []
        cur_rk = f"{reg_u}|D{dly}"
        ds_start = self._ds_cursor.get(cur_rk, 0) % len(ds_ids)
        max_trade = "ON" if reg_u in _MAX_TRADE_ON_REGIONS else "OFF"
        neut = _DEFAULT_NEUT_BY_REGION.get(reg_u, "SUBINDUSTRY")
        stage_name = "UNDERUTILIZED_FREE_D0" if dly == 0 else "UNDERUTILIZED_FREE_D1"
        track_hint = "EXPERT_USA_D0" if dly == 0 else "POWER_POOL"
        theme_mult = (2.0 if reg_u == "USA" else 1.5) if dly == 0 else 3.0
        test_period = "P0Y0M" if sim_m == "FULL" else "P2Y0M"
        excl_expr_norms = {" ".join(str(e or "").strip().split()) for e in (exclude_expressions or ()) if e}
        padded: list[dict[str, Any]] = []
        local_seen: set[str] = set()
        for d_off in range(len(ds_ids)):
            did = ds_ids[(ds_start + d_off) % len(ds_ids)]
            raw_fields = [
                x for x in (ds_map.get(did) or [])
                if isinstance(x, Mapping)
                and str(x.get("id") or "").strip()
                and not any(sub in str(x.get("id") or "").strip().lower() for sub in _BANNED_FREE_FIELD_SUBSTRINGS)
            ]
            if not raw_fields:
                continue
            f_cur_key = f"{reg_u}|D{dly}|{did}"
            f_cur = self._field_cursor.get(f_cur_key, 0)
            t_cur = self._tmpl_cursor.get(f_cur_key, 0)
            t_mat = _TEMPLATES_D0_MATRIX if dly == 0 else _TEMPLATES_MATRIX
            t_pair = _TEMPLATES_D0_PAIR if dly == 0 else _TEMPLATES_PAIR
            attempts = 0
            max_attempts = max(len(raw_fields) * (len(t_mat) + len(t_pair)), 20)
            while len(padded) < target_n and attempts < max_attempts:
                f_idx = (f_cur + attempts) % len(raw_fields)
                t_idx = (t_cur + (attempts // max(1, len(raw_fields)))) % (len(t_mat) + len(t_pair))
                attempts += 1
                fm1 = raw_fields[f_idx]
                fid1 = str(fm1["id"]).strip().lower()
                ft1 = str(fm1.get("type") or "MATRIX").upper()
                f1_expr = f"vec_avg({fid1})" if ft1 == "VECTOR" else fid1
                if t_idx < len(t_mat):
                    tmpl, decay = t_mat[t_idx]
                    expr = tmpl.format(f=f1_expr)
                elif len(raw_fields) >= 2:
                    fm2 = raw_fields[(f_idx + 1) % len(raw_fields)]
                    fid2 = str(fm2["id"]).strip().lower()
                    ft2 = str(fm2.get("type") or "MATRIX").upper()
                    f2_expr = f"vec_avg({fid2})" if ft2 == "VECTOR" else fid2
                    tmpl, decay = t_pair[t_idx - len(t_mat)]
                    expr = tmpl.format(f1=f1_expr, f2=f2_expr)
                else:
                    continue
                eff_decay = min(int(decay), 6) if dly == 0 else int(decay)
                ex_norm = " ".join(expr.strip().split())
                sk = f"{reg_u}|{dly}|{ex_norm}"
                if sk in self._seen_keys or ex_norm in local_seen or ex_norm in excl_expr_norms:
                    continue
                eff_neut = (
                    _USA_D0_NEUT_ROTATION[(len(padded) + d_off) % len(_USA_D0_NEUT_ROTATION)]
                    if (reg_u == "USA" and dly == 0)
                    else neut
                )
                sett = {
                    "instrumentType": "EQUITY",
                    "region": reg_u,
                    "universe": expected_univ,
                    "delay": dly,
                    "decay": int(eff_decay),
                    "neutralization": eff_neut,
                    "truncation": 0.03 if dly == 0 else 0.05,
                    "pasteurization": "ON",
                    "unitHandling": "VERIFY",
                    "nanHandling": "ON",
                    "maxTrade": max_trade,
                    "language": "FASTEXPR",
                    "visualization": False,
                    "simulationMode": sim_m,
                    "testPeriod": test_period,
                }
                if not is_quota_free_underutilized_alpha(expr, cached_fields):
                    continue
                if not lint_fastexpr(expr, settings=sett, consultant_mode=True).get("ok"):
                    continue
                local_seen.add(ex_norm)
                self._seen_keys.add(sk)
                padded.append({
                    "expression": expr,
                    "settings": sett,
                    "stage": stage_name,
                    "dataset_id": did,
                    "source": "UNDERUTILIZED_TAIL_PAD_P583",
                    "quota_free_underutilized": True,
                    "single_dataset_underutilized": True,
                    "tail_padded": True,
                    "theme_multiplier": theme_mult,
                    "track_hint": track_hint,
                    "candidate_hash": hashlib.sha1(sk.encode("utf-8")).hexdigest()[:16],
                })
            self._field_cursor[f_cur_key] = (f_cur + attempts) % max(1, len(raw_fields))
            self._tmpl_cursor[f_cur_key] = (t_cur + 1) % (len(t_mat) + len(t_pair))
            if len(padded) >= target_n:
                self._ds_cursor[cur_rk] = (ds_start + d_off + 1) % len(ds_ids)
                return padded
        if padded:
            self._ds_cursor[cur_rk] = (ds_start + 1) % len(ds_ids)
        return padded
