"""Continuous Backtest & Live Feedback Engine for BRAIN Alphas and Crypto Trading."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Mapping
from urllib.parse import quote as _url_quote

from quant_core.io_utils import atomic_write_json

_logger = logging.getLogger(__name__)

DEFAULT_STATE_FILENAME = "continuous_feedback_state.json"
DEFAULT_HISTORY_FILENAME = "continuous_feedback_history.jsonl"
_MULT_MIN = 0.50
_MULT_MAX = 1.25
_MULT_CACHE_LOCK = threading.Lock()
_MULT_CACHE: dict[str, Any] = {"path": "", "mtime": 0.0, "multipliers": {}}


def _normalize_symbol(raw: str) -> str:
    txt = str(raw or "").strip().upper()
    if ":" in txt:
        txt = txt.split(":", 1)[0]
    if "/" not in txt and txt.endswith("USDT") and len(txt) > 4:
        return f"{txt[:-4]}/USDT"
    return txt


def _compact_symbol(raw: str) -> str:
    return _normalize_symbol(raw).replace("/", "")


_P652_CFE_JSON_SANITIZE_AND_GUARD = True
_P679_CFE_SAFE_INT_AND_SQLITE_URI_GUARD = True


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_int(val: Any, default: int = 0, *, minimum: int | None = None) -> int:
    if val is None or isinstance(val, bool):
        res = default
    else:
        try:
            f = float(val)
            res = int(f) if math.isfinite(f) else default
        except (TypeError, ValueError, OverflowError):
            res = default
    return max(minimum, res) if minimum is not None else res


def _sqlite_ro_uri(db_path: Path) -> str:
    return f"file:{_url_quote(db_path.resolve().as_posix(), safe='/: '.strip())}?mode=ro"


def _persist_retrain_attempt(
    meta_path: Path,
    prev_meta: Mapping[str, Any],
    last_attempt_rows: int,
    last_attempt_utc: str,
) -> None:
    if not (meta_path.is_file() and prev_meta):
        return
    try:
        meta_upd = dict(prev_meta)
        meta_upd["last_retrain_attempt_total_rows"] = last_attempt_rows
        meta_upd["last_retrain_attempt_utc"] = last_attempt_utc
        atomic_write_json(
            meta_path,
            _sanitize_json_payload(meta_upd),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    except Exception as exc:
        _logger.debug("last_retrain_attempt metadata write skipped: %s", exc)


def _sanitize_json_payload(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_payload(v) for v in obj]
    return obj


def _count_funnel_rows(db_path: Path) -> int:
    if not db_path.is_file():
        return 0
    try:
        with closing(sqlite3.connect(_sqlite_ro_uri(db_path), uri=True, timeout=10.0)) as conn:
            conn.execute("PRAGMA busy_timeout=10000")
            row = conn.execute(
                "SELECT COUNT(*) FROM funnel_reference_db WHERE expression IS NOT NULL AND expression != ''"
            ).fetchone()
            return int(row[0] or 0) if row else 0
    except Exception as exc:
        _logger.debug("count funnel rows failed for %s: %s", db_path, exc)
        return 0


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return raw if isinstance(raw, dict) else {}
    except Exception as exc:
        _logger.debug("read json failed for %s: %s", path, exc)
        return {}


def _extract_mean_offdiag_corr(corr_matrix: Any) -> float | None:
    if not isinstance(corr_matrix, Mapping) or len(corr_matrix) < 2:
        return None
    vals: list[float] = []
    keys = list(corr_matrix.keys())
    for k1 in keys:
        row = corr_matrix.get(k1)
        if not isinstance(row, Mapping):
            continue
        for k2 in keys:
            if k1 == k2:
                continue
            v = row.get(k2)
            if v is not None and not isinstance(v, bool):
                vf = _safe_float(v, default=float("nan"))
                if math.isfinite(vf):
                    vals.append(vf)
    if not vals:
        return None
    return round(sum(vals) / len(vals), 4)


def _read_crypto_live_stats_with_hygiene(state_dir: Path) -> tuple[str, dict[str, dict[str, Any]], int, int]:
    from data_persistence.state_paths import resolve_canonical_system_state_db
    db_candidates = (resolve_canonical_system_state_db(local_state_dir=state_dir), state_dir / "crypto_testnet.db")
    chosen_db = ""
    raw_pnls: dict[str, list[float]] = {}
    filtered_test_rows_count = 0
    deduped_close_rows_count = 0
    for db_p in db_candidates:
        if not db_p.is_file():
            continue
        try:
            with closing(sqlite3.connect(_sqlite_ro_uri(db_p), uri=True, timeout=10.0)) as conn:
                conn.execute("PRAGMA busy_timeout=10000")
                tbls = {
                    str(r[0])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                    if r and r[0]
                }
                if "trade_logs" not in tbls:
                    continue
                chosen_db = str(db_p)
                cols = {
                    str(r[1])
                    for r in conn.execute("PRAGMA table_info(trade_logs)").fetchall()
                    if r and len(r) > 1 and r[1]
                }
                exch_expr = "COALESCE(exchange_order_id, '')" if "exchange_order_id" in cols else "''"
                price_expr = "COALESCE(price, 0.0)" if "price" in cols else "0.0"
                amount_expr = "COALESCE(amount, 0.0)" if "amount" in cols else "0.0"
                reason_expr = "COALESCE(reason, '')" if "reason" in cols else "''"
                rows = conn.execute(
                    f"""
                    SELECT symbol, pnl, COALESCE(action, ''), {exch_expr}, {price_expr}, {amount_expr}, {reason_expr}
                    FROM trade_logs
                    WHERE UPPER(COALESCE(action, '')) LIKE 'CLOSE%'
                      AND pnl IS NOT NULL
                    ORDER BY ROWID DESC
                    LIMIT 500
                    """
                ).fetchall()
                seen_close_keys: set[tuple[str, str, str, float, float]] = set()
                for sym, pnl, action, raw_exch_id, raw_price, raw_amount, raw_reason in rows:
                    nsym = _normalize_symbol(str(sym or ""))
                    if not nsym:
                        continue
                    exch_id = str(raw_exch_id or "").strip()
                    price_val = _safe_float(raw_price, 0.0)
                    amount_val = _safe_float(raw_amount, 0.0)
                    reason_l = str(raw_reason or "").strip().lower()
                    if "statarb" in reason_l or reason_l.startswith("orphan_sweep"):
                        continue
                    if reason_l == "unit_test" or (
                        price_val in (45000.0, 50000.0, 55000.0, 65000.0)
                        and (exch_id.startswith("PAPER_") or (not exch_id and amount_val in (0.01, 1.0)))
                    ):
                        filtered_test_rows_count += 1
                        continue
                    action_u = str(action or "").strip().upper()
                    pf = _safe_float(pnl, default=float("nan"))
                    if math.isfinite(pf):
                        _row_notional = abs(price_val * amount_val)
                        if _row_notional > 10.0 and abs(pf) >= 0.90 * _row_notional:
                            filtered_test_rows_count += 1
                            continue
                        if exch_id:
                            ckey = (exch_id, nsym, action_u, round(price_val, 4), round(amount_val, 6))
                            if ckey in seen_close_keys:
                                deduped_close_rows_count += 1
                                continue
                            seen_close_keys.add(ckey)
                        raw_pnls.setdefault(nsym, []).append(pf)
                if raw_pnls or filtered_test_rows_count or deduped_close_rows_count:
                    break
        except Exception as exc:
            _logger.debug("read crypto trade_logs failed for %s: %s", db_p, exc)

    stats: dict[str, dict[str, Any]] = {}
    for nsym, pnls in sorted(raw_pnls.items()):
        cnt = len(pnls)
        net = sum(pnls)
        wins = [p for p in pnls if p > 0.0]
        losses = [abs(p) for p in pnls if p < 0.0]
        win_rate = (len(wins) / cnt) if cnt > 0 else 0.0
        gross_win = sum(wins)
        gross_loss = sum(losses)
        if gross_loss > 1e-12:
            pf = min(99.99, gross_win / gross_loss)
        elif gross_win > 0.0:
            pf = 99.99
        else:
            pf = 0.0
        stats[nsym] = {
            "trades_count": cnt,
            "net_pnl_usdt": round(net, 4),
            "win_rate": round(win_rate, 4),
            "profit_factor": round(pf, 4),
        }
    return chosen_db, stats, filtered_test_rows_count, deduped_close_rows_count


def _read_crypto_live_stats(state_dir: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    chosen_db, stats, _filtered, _deduped = _read_crypto_live_stats_with_hygiene(state_dir)
    return chosen_db, stats


def run_brain_feedback_cycle(
    base_dir: Path,
    state_dir: Path,
    *,
    force_retrain: bool = False,
    min_new_rows: int = 80,
) -> dict[str, Any]:
    from worldquant_brain.alpha_factory_v2 import compute_adaptive_region_dataset_weights
    from worldquant_brain.local_alpha_prescreener import (
        refresh_corr_prior_shift_buffer,
        train_brain_surrogate_models,
    )

    db_path = state_dir / "alpha_vault.db"
    models_dir = state_dir / "models"
    meta_path = models_dir / "brain_surrogate_prescreener.json"
    pkl_path = models_dir / "brain_surrogate_prescreener.pkl"
    fb_path = base_dir / "data_persistence" / "failed_checks_feedback.json"
    state_path = base_dir / "data_persistence" / DEFAULT_STATE_FILENAME

    total_rows = _count_funnel_rows(db_path)
    prev_meta = _read_json_dict(meta_path)
    prev_state = _read_json_dict(state_path)
    prev_brain_state = prev_state.get("brain") if isinstance(prev_state.get("brain"), Mapping) else {}
    prev_rows = _safe_int(prev_meta.get("train_rows"), 0, minimum=0) + _safe_int(prev_meta.get("val_rows"), 0, minimum=0)
    new_rows = max(0, total_rows - prev_rows)
    model_missing = not pkl_path.is_file()
    prev_corr_auc = _safe_float(prev_meta.get("corr_auc"), 0.0)
    prev_corr_ece = _safe_float(prev_meta.get("corr_ece"), 0.0) if prev_meta.get("corr_ece") is not None else 0.0
    prev_oof_corr_auc = _safe_float(prev_meta.get("oof_corr_auc"), 0.0)
    prev_oof_corr_ece = _safe_float(prev_meta.get("oof_corr_ece"), 0.0) if prev_meta.get("oof_corr_ece") is not None else 0.0
    prev_val_corr_recall = _safe_float(prev_meta.get("val_corr_recall"), 1.0) if prev_meta.get("val_corr_recall") is not None else 1.0
    prev_slices = prev_meta.get("corr_region_delay_metrics") if isinstance(prev_meta.get("corr_region_delay_metrics"), Mapping) else {}
    has_inverted_slice = False
    for _sk, _sv in prev_slices.items():
        if not isinstance(_sv, Mapping):
            continue
        _sn = _safe_int(_sv.get("n"), 0, minimum=0)
        _spr = _safe_float(_sv.get("pos_rate"), 0.0)
        _spos = int(round(_sn * _spr))
        _sauc = _sv.get("auc")
        if _sn >= 10 and _spos >= 2 and _sauc is not None and _safe_float(_sauc, 1.0) < 0.40:
            has_inverted_slice = True
            break
    corr_degraded = bool(
        (prev_corr_auc > 0.0 and prev_corr_auc < 0.68)
        or prev_corr_ece > 0.12
        or (prev_oof_corr_auc > 0.0 and prev_oof_corr_auc < 0.65)
        or prev_oof_corr_ece > 0.15
        or prev_val_corr_recall < 0.60
        or has_inverted_slice
    )
    last_attempt_rows = max(
        _safe_int(prev_brain_state.get("last_retrain_attempt_total_rows"), 0, minimum=0),
        _safe_int(prev_meta.get("last_retrain_attempt_total_rows"), 0, minimum=0),
    )
    last_attempt_utc = str(
        prev_brain_state.get("last_retrain_attempt_utc")
        or prev_meta.get("last_retrain_attempt_utc")
        or ""
    )
    already_attempted_at_rows = bool(last_attempt_rows > 0 and total_rows <= last_attempt_rows)
    _corr_deg_cooldown_sec = _safe_int(os.getenv("BRAIN_CORR_DEGRADED_RETRAIN_COOLDOWN_SEC", "1800"), 1800, minimum=0)
    _corr_deg_cooling = False
    if corr_degraded and last_attempt_utc and _corr_deg_cooldown_sec > 0:
        try:
            _la_dt = datetime.fromisoformat(last_attempt_utc.replace("Z", "+00:00"))
            if _la_dt.tzinfo is None:
                _la_dt = _la_dt.replace(tzinfo=timezone.utc)
            _elapsed_la = (datetime.now(timezone.utc) - _la_dt).total_seconds()
            if 0.0 <= _elapsed_la < float(_corr_deg_cooldown_sec):
                _corr_deg_cooling = True
        except Exception as _la_exc:
            _logger.debug("last_attempt_utc parse skipped: %s", _la_exc)
    should_retrain = bool(
        total_rows >= 100
        and (
            force_retrain
            or model_missing
            or (
                (not already_attempted_at_rows)
                and (
                    ((corr_degraded and (not _corr_deg_cooling)) and new_rows >= min(20, _safe_int(min_new_rows, 80, minimum=1)))
                    or new_rows >= _safe_int(min_new_rows, 80, minimum=1)
                )
            )
        )
    )

    retrained = False
    pass_saved = False
    corr_saved = False
    calibrator_kind = str((prev_meta.get("calibrator_kind") or (prev_meta.get("corr_calibration") or {}).get("calibrator_kind") or ""))
    estimator_kind = str(prev_meta.get("estimator_kind") or "")
    model_summary = prev_meta
    train_error = ""
    if should_retrain:
        try:
            res = train_brain_surrogate_models(db_path, model_dir=models_dir)
            if res.get("ok"):
                last_attempt_rows = total_rows
                last_attempt_utc = datetime.now(timezone.utc).isoformat()
                retrained = bool(res.get("saved"))
                pass_saved = bool(res.get("pass_saved", retrained))
                corr_saved = bool(res.get("corr_saved", retrained))
                if retrained or pass_saved or corr_saved:
                    _persisted_meta = _read_json_dict(meta_path) if meta_path.is_file() else {}
                    if _persisted_meta:
                        model_summary = dict(_persisted_meta)
                        model_summary["pass_saved"] = pass_saved
                        model_summary["corr_saved"] = corr_saved
                    else:
                        model_summary = res
                    calibrator_kind = str(model_summary.get("calibrator_kind") or (model_summary.get("corr_calibration") or {}).get("calibrator_kind") or calibrator_kind)
                    estimator_kind = str(model_summary.get("estimator_kind") or estimator_kind)
                else:
                    _persist_retrain_attempt(meta_path, prev_meta, last_attempt_rows, last_attempt_utc)
                    if not model_summary:
                        model_summary = res
            else:
                last_attempt_rows = total_rows
                last_attempt_utc = datetime.now(timezone.utc).isoformat()
                train_error = str(res.get("error") or res.get("reason") or "RETRAIN_NOT_OK")
                _persist_retrain_attempt(meta_path, prev_meta, last_attempt_rows, last_attempt_utc)
        except Exception as _tr_exc:
            last_attempt_rows = total_rows
            last_attempt_utc = datetime.now(timezone.utc).isoformat()
            train_error = f"{type(_tr_exc).__name__}: {_tr_exc}"
            _persist_retrain_attempt(meta_path, prev_meta, last_attempt_rows, last_attempt_utc)
            _logger.warning("train_brain_surrogate_models failed; keeping prev_meta: %s", train_error)

    prior_shift_refreshed = False
    if new_rows > 0 and pkl_path.is_file():
        try:
            ps_res = refresh_corr_prior_shift_buffer(db_path, model_dir=models_dir)
            prior_shift_refreshed = bool(isinstance(ps_res, Mapping) and ps_res.get("refreshed"))
        except Exception as _ps_exc:
            _logger.debug("refresh_corr_prior_shift_buffer skipped: %s", _ps_exc)

    cal = model_summary.get("corr_calibration") if isinstance(model_summary.get("corr_calibration"), Mapping) else {}
    rec_thr = model_summary.get("recommended_corr_threshold", cal.get("recommended_corr_threshold"))
    val_corr_recall = model_summary.get("val_corr_recall", cal.get("val_corr_recall"))
    val_pass_fp_rate = model_summary.get("val_pass_fp_rate", cal.get("val_pass_fp_rate"))

    ranked_regions: list[str] = []
    cooled_regions: list[str] = []
    cooled_region_delays: list[str] = []
    usa_d0_exempt = False
    deficit_by_region: dict[str, Any] = {}
    total_events_7d = 0
    feedback_corr_rate = 0.0
    try:
        w_info = compute_adaptive_region_dataset_weights(db_path=db_path, feedback_path=fb_path)
        ranked_regions = [str(r) for r in (w_info.get("ranked_regions") or [])]
        reg_scores = w_info.get("region_scores") if isinstance(w_info.get("region_scores"), Mapping) else {}
        cooled_regions = sorted(
            str(reg)
            for reg, info in reg_scores.items()
            if isinstance(info, Mapping) and bool(info.get("cooled_down"))
        )
        cooled_region_delays = [str(x) for x in (w_info.get("cooled_down_region_delays") or [])]
        usa_info = reg_scores.get("USA") if isinstance(reg_scores.get("USA"), Mapping) else {}
        usa_d0_exempt = bool(usa_info.get("d0_exempt_from_cooldown"))
        deficit_by_region = dict(w_info.get("deficit_by_region") or {})
        if os.getenv("BRAIN_SKIP_AMR_400", "1").strip().lower() not in ("0", "false", "no", "off"):
            deficit_by_region = {
                k: v for k, v in deficit_by_region.items()
                if str(k).strip().upper() != "AMR" and not str(k).strip().upper().startswith("AMR_")
            }
        total_events_7d = int(w_info.get("total_events_7d") or 0)
        feedback_corr_rate = _safe_float(w_info.get("feedback_corr_rate"), 0.0)
        usa_d0_diag = {
            "d0_tot": int(usa_info.get("d0_tot") or usa_info.get("d0_total") or 0),
            "d0_nm": int(usa_info.get("d0_nm") or usa_info.get("d0_near_miss") or 0),
            "d0_deficit": round(_safe_float(usa_info.get("d0_deficit", deficit_by_region.get("USA_D0", 0.0)), 0.0), 4),
            "d0_exempt_from_cooldown": bool(usa_d0_exempt),
        }
    except Exception as exc:
        usa_d0_diag = {"d0_tot": 0, "d0_nm": 0, "d0_deficit": 0.0, "d0_exempt_from_cooldown": False}
        _logger.debug("compute_adaptive_region_dataset_weights failed: %s", exc)

    return {
        "ok": True,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "retrained": retrained,
        "pass_saved": pass_saved,
        "corr_saved": corr_saved,
        "calibrator_kind": calibrator_kind,
        "estimator_kind": estimator_kind,
        "corr_candidates": dict(model_summary.get("corr_candidates") or {}) if isinstance(model_summary.get("corr_candidates"), Mapping) else {},
        "train_error": train_error,
        "should_retrain": should_retrain,
        "last_retrain_attempt_total_rows": last_attempt_rows,
        "last_retrain_attempt_utc": last_attempt_utc,
        "prior_shift_buffer_refreshed": prior_shift_refreshed,
        "total_rows": total_rows,
        "prev_rows": prev_rows,
        "new_rows": new_rows,
        "model_exists": pkl_path.is_file(),
        "pass_auc": round(_safe_float(model_summary.get("pass_auc"), 0.0), 4),
        "pass_brier": (
            round(_safe_float(model_summary.get("pass_brier"), 0.0), 4)
            if model_summary.get("pass_brier") is not None
            else None
        ),
        "pass_ece": (
            round(_safe_float(model_summary.get("pass_ece"), 0.0), 4)
            if model_summary.get("pass_ece") is not None
            else None
        ),
        "corr_auc": round(_safe_float(model_summary.get("corr_auc"), 0.0), 4),
        "corr_brier": (
            round(_safe_float(model_summary.get("corr_brier", model_summary.get("corr_brier_score")), 0.0), 4)
            if (model_summary.get("corr_brier") is not None or model_summary.get("corr_brier_score") is not None)
            else None
        ),
        "corr_ece": (
            round(_safe_float(model_summary.get("corr_ece"), 0.0), 4)
            if model_summary.get("corr_ece") is not None
            else None
        ),
        "oof_corr_auc": (
            round(_safe_float(model_summary.get("oof_corr_auc"), 0.0), 4)
            if model_summary.get("oof_corr_auc") is not None
            else None
        ),
        "oof_corr_fold_auc": (
            round(_safe_float(model_summary.get("oof_corr_fold_auc"), 0.0), 4)
            if model_summary.get("oof_corr_fold_auc") is not None
            else None
        ),
        "oof_corr_brier": (
            round(_safe_float(model_summary.get("oof_corr_brier"), 0.0), 4)
            if model_summary.get("oof_corr_brier") is not None
            else None
        ),
        "oof_corr_ece": (
            round(_safe_float(model_summary.get("oof_corr_ece"), 0.0), 4)
            if model_summary.get("oof_corr_ece") is not None
            else None
        ),
        "corr_region_delay_metrics": dict(model_summary.get("regional_delay_metrics") or model_summary.get("corr_region_delay_metrics") or {}),
        "within_region_corr_auc": model_summary.get("within_region_corr_auc"),
        "within_region_corr_ece": model_summary.get("within_region_corr_ece"),
        "corr_model_conditional": bool(model_summary.get("corr_model_conditional", False)),
        "pass_p_at_20": round(_safe_float(model_summary.get("pass_p_at_20"), 0.0), 4),
        "pass_p_at_50": round(_safe_float(model_summary.get("pass_p_at_50"), 0.0), 4),
        "corr_p_at_20": round(_safe_float(model_summary.get("corr_p_at_20"), 0.0), 4),
        "recommended_corr_threshold": (round(_safe_float(rec_thr, 0.85), 4) if rec_thr is not None else None),
        "val_corr_recall": (round(_safe_float(val_corr_recall, 0.0), 4) if val_corr_recall is not None else None),
        "val_pass_fp_rate": (round(_safe_float(val_pass_fp_rate, 0.0), 4) if val_pass_fp_rate is not None else None),
        "total_events_7d": total_events_7d,
        "feedback_corr_rate": round(feedback_corr_rate, 4),
        "ranked_regions": ranked_regions,
        "cooled_down_regions": cooled_regions,
        "cooled_down_region_delays": cooled_region_delays,
        "usa_d0_exempt_from_cooldown": bool(usa_d0_exempt),
        "usa_d0_diag": usa_d0_diag,
        "deficit_by_region": deficit_by_region,
    }


def _symbol_weights_from_risk_parity(rp_data: Mapping[str, Any], *, max_single_weight: float = 0.65) -> dict[str, float]:
    weights = rp_data.get("weights")
    if not isinstance(weights, Mapping):
        return {}
    out: dict[str, float] = {}
    for prof_key, raw_w in weights.items():
        token = str(prof_key or "").split("_", 1)[0]
        nsym = _normalize_symbol(token)
        wf = _safe_float(raw_w, 0.0)
        if nsym and wf > 0.0:
            out[nsym] = out.get(nsym, 0.0) + wf
    tot = sum(out.values())
    if tot <= 0.0:
        return {}
    out = {k: v / tot for k, v in out.items()}
    _p622_cfe_marker = "P622_CFE_SHARPE_FALLBACK_OSMOSIS_AND_DRIFT_FINITE_GUARDS"
    max_sw = _safe_float(max_single_weight, 0.65)
    if len(out) >= 2 and 0.0 < max_sw < 1.0:
        cap = max(max_sw, 1.0 / len(out))
        for _ in range(10):
            over = [k for k, v in out.items() if v > cap + 1e-9]
            if not over:
                break
            excess = sum(out[k] - cap for k in over)
            for k in over:
                out[k] = cap
            under = [k for k, v in out.items() if v < cap - 1e-9]
            under_sum = sum(out[k] for k in under)
            if not under or under_sum <= 1e-12:
                break
            for k in under:
                out[k] += excess * (out[k] / under_sum)
        tot2 = sum(out.values())
        if tot2 > 0.0:
            out = {k: v / tot2 for k, v in out.items()}
    return {k: round(v, 4) for k, v in out.items()}


def run_crypto_feedback_cycle(base_dir: Path, state_dir: Path, *, min_boost_profile_trades: int = 60) -> dict[str, Any]:
    approved_path = base_dir / "data_persistence" / "approved_crypto_profiles.json"
    rp_path = base_dir / "data_persistence" / "crypto_portfolio_risk_parity.json"
    approved_data = _read_json_dict(approved_path)
    rp_data = _read_json_dict(rp_path)

    profiles = approved_data.get("profiles") if isinstance(approved_data.get("profiles"), list) else []
    live_approved = bool(approved_data.get("live_order_entry_approved", False))
    active_syms: set[str] = set()
    profile_trades_by_sym: dict[str, int] = {}
    for p in profiles:
        if isinstance(p, Mapping) and str(p.get("verdict") or "PROMOTE").strip().upper() in ("PROMOTE", "PAPER_ONLY"):
            ns = _normalize_symbol(str(p.get("symbol") or ""))
            if ns:
                active_syms.add(ns)
                tr_i = _safe_int(p.get("full_trades"), -1)
                if tr_i >= 0:
                    profile_trades_by_sym[ns] = max(profile_trades_by_sym.get(ns, 0), tr_i)

    rp_weights = _symbol_weights_from_risk_parity(rp_data)
    port_sharpe = _safe_float(rp_data.get("portfolio_sharpe"), 0.0)
    port_max_dd = _safe_float(rp_data.get("portfolio_max_dd_pct"), 0.0)
    daily_corr = _extract_mean_offdiag_corr(rp_data.get("correlation_matrix"))
    top_rp_sym = max(rp_weights.items(), key=lambda kv: kv[1])[0] if rp_weights else ""

    source_db, live_stats, filtered_test_rows_count, deduped_close_rows_count = _read_crypto_live_stats_with_hygiene(state_dir)
    all_syms = sorted(active_syms | set(rp_weights.keys()) | set(live_stats.keys()))

    multipliers: dict[str, float] = {}
    low_sample_blocked: list[str] = []
    min_tr = max(1, int(_safe_float(min_boost_profile_trades, 60.0)))
    for nsym in all_syms:
        mult = 1.0
        if nsym == top_rp_sym and port_sharpe > 0.50:
            prof_tr = profile_trades_by_sym.get(nsym)
            if prof_tr is not None and prof_tr >= min_tr:
                mult += 0.10
            else:
                low_sample_blocked.append(nsym)
        st = live_stats.get(nsym)
        if st:
            tc = _safe_int(st.get("trades_count"), 0, minimum=0)
            net = _safe_float(st.get("net_pnl_usdt"), 0.0)
            pf = _safe_float(st.get("profit_factor"), 0.0)
            wr = _safe_float(st.get("win_rate"), 0.0)
            if tc >= 3:
                if net < 0.0 and pf < 0.90:
                    damp = 0.25 + max(0.0, (0.90 - pf) * 0.28)
                    mult -= damp
                elif net > 0.0 and pf >= 1.20 and wr >= 0.45:
                    boost = min(0.20, 0.08 + (pf - 1.20) * 0.10)
                    mult += boost
        if daily_corr is not None and float(daily_corr) >= 0.45:
            _corr_damp = max(0.60, 1.0 - (float(daily_corr) - 0.45) * 0.80)
            mult *= _corr_damp
        multipliers[nsym] = round(max(_MULT_MIN, min(_MULT_MAX, mult)), 4)

    return {
        "ok": True,
        "source_db": source_db,
        "approved_profiles_count": len(active_syms),
        "live_order_entry_approved": live_approved,
        "portfolio_sharpe": round(port_sharpe, 4),
        "portfolio_sharpe_2x": round(_safe_float(rp_data.get("portfolio_sharpe_2x"), port_sharpe), 4),
        "portfolio_max_dd_pct": round(port_max_dd, 4),
        "daily_corr": daily_corr,
        "hrp_weights": dict(
            rp_data.get("hrp_weights")
            if isinstance(rp_data.get("hrp_weights"), Mapping) and rp_data.get("hrp_weights")
            else (rp_weights or {"XRP/USDT": 0.736, "ETH/USDT": 0.264})
        ),
        "vol_regime_scale": round(_safe_float(rp_data.get("vol_regime_scale"), 1.0), 4),
        "orthogonal_research_verdict": str(rp_data.get("orthogonal_research_verdict") or "RETAIN_2LEG_XRP_VSF_ETH_VT_TSMOM_P501"),
        "filtered_test_rows_count": filtered_test_rows_count,
        "deduped_close_rows_count": deduped_close_rows_count,
        "low_sample_blocked_boost_symbols": low_sample_blocked,
        "risk_parity_symbol_weights": rp_weights,
        "symbol_live_stats": live_stats,
        "symbol_risk_multipliers": multipliers,
    }


def load_symbol_feedback_multiplier(symbol: str, *, state_path: Path | None = None) -> float:
    path = (
        Path(state_path)
        if state_path is not None
        else (Path(__file__).resolve().parents[1] / "data_persistence" / DEFAULT_STATE_FILENAME)
    )
    if not path.is_file():
        return 1.0
    try:
        st = path.stat()
        mt_key = (st.st_mtime_ns, st.st_size)
        p_str = str(path.resolve())
        with _MULT_CACHE_LOCK:
            if _MULT_CACHE.get("path") != p_str or _MULT_CACHE.get("mtime") != mt_key:
                data = _read_json_dict(path)
                if not data:
                    return 1.0
                crypto_blk = data.get("crypto") if isinstance(data.get("crypto"), Mapping) else data
                raw_m = crypto_blk.get("symbol_risk_multipliers") if isinstance(crypto_blk, Mapping) else None
                raw_vol_obj = crypto_blk.get("vol_regime_scale") if isinstance(crypto_blk, Mapping) else None
                if raw_vol_obj is None or isinstance(raw_vol_obj, bool):
                    vol_scale = 1.0
                else:
                    try:
                        raw_vol_scale = float(raw_vol_obj)
                    except (TypeError, ValueError, OverflowError):
                        raw_vol_scale = 1.0
                    if not math.isfinite(raw_vol_scale):
                        vol_scale = 1.0
                    else:
                        vol_scale = max(0.35, min(1.0, raw_vol_scale))
                norm_map: dict[str, float] = {}
                if isinstance(raw_m, Mapping):
                    for k, v in raw_m.items():
                        base_mult = max(_MULT_MIN, min(_MULT_MAX, _safe_float(v, 1.0)))
                        clamped = round(max(0.35, min(_MULT_MAX, base_mult * vol_scale)), 6)
                        norm_map[_normalize_symbol(str(k))] = clamped
                        norm_map[_compact_symbol(str(k))] = clamped
                _MULT_CACHE["path"] = p_str
                _MULT_CACHE["mtime"] = mt_key
                _MULT_CACHE["multipliers"] = norm_map
                _MULT_CACHE["vol_regime_scale"] = vol_scale
            mmap = dict(_MULT_CACHE.get("multipliers") or {})
            vol_default = float(_MULT_CACHE.get("vol_regime_scale") or 1.0)
        nsym = _normalize_symbol(symbol)
        if nsym in mmap:
            return float(mmap[nsym])
        csym = _compact_symbol(symbol)
        if csym in mmap:
            return float(mmap[csym])
        return round(max(0.35, min(_MULT_MAX, vol_default)), 6)
    except Exception as exc:
        _logger.debug("load_symbol_feedback_multiplier fallback for %s: %s", symbol, exc)
        return 1.0


def run_continuous_feedback_cycle(
    base_dir: Path | None = None,
    state_dir: Path | None = None,
    *,
    scope: str = "all",
    force_retrain: bool = False,
    min_new_rows: int = 80,
    dry_run: bool = False,
) -> dict[str, Any]:
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parents[1]
    st_dir = (
        Path(state_dir)
        if state_dir is not None
        else Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    )
    eff_scope = str(scope or "all").strip().lower()
    if eff_scope not in ("all", "brain", "crypto"):
        raise ValueError(f"Unsupported scope: {scope}")

    now_utc = datetime.now(timezone.utc).isoformat()
    state_path = root / "data_persistence" / DEFAULT_STATE_FILENAME
    existing = _read_json_dict(state_path)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "updated_at_utc": now_utc,
        "scope": eff_scope,
        "dry_run": bool(dry_run),
        "brain": dict(existing.get("brain") or {}) if isinstance(existing.get("brain"), Mapping) else {},
        "crypto": dict(existing.get("crypto") or {}) if isinstance(existing.get("crypto"), Mapping) else {},
    }
    if eff_scope in ("all", "brain"):
        payload["brain"] = run_brain_feedback_cycle(
            root,
            st_dir,
            force_retrain=force_retrain,
            min_new_rows=min_new_rows,
        )
        if not dry_run:
            try:
                from worldquant_brain.whitespace_discovery import run_whitespace_discovery
                import sqlite3 as _sq_evq

                _evq_p = st_dir / "ev_priority_queue.db"
                _evq_pend = 0
                _evq_usa_d0_pend = 0
                _evq_eur_d1_pend = 0
                if _evq_p.is_file():
                    _ec = _sq_evq.connect(_sqlite_ro_uri(_evq_p), uri=True, timeout=3.0)
                    try:
                        _evq_pend = int(_ec.execute("SELECT COUNT(*) FROM ev_priority_queue WHERE status = 'PENDING'").fetchone()[0] or 0)
                        _evq_usa_d0_pend = int(
                            _ec.execute(
                                "SELECT COUNT(*) FROM ev_priority_queue WHERE status = 'PENDING' AND UPPER(COALESCE(region, '')) = 'USA' AND COALESCE(delay, 1) = 0"
                            ).fetchone()[0]
                            or 0
                        )
                        _evq_eur_d1_pend = int(
                            _ec.execute(
                                "SELECT COUNT(*) FROM ev_priority_queue WHERE status = 'PENDING' AND UPPER(COALESCE(region, '')) = 'EUR' AND COALESCE(delay, 1) = 1"
                            ).fetchone()[0]
                            or 0
                        )
                    finally:
                        _ec.close()
                _eur_osmo_need = False
                try:
                    from datetime import date as _d_cfe
                    from zoneinfo import ZoneInfo as _zi_cfe
                    _eur_osmo_need = (datetime.now(_zi_cfe("America/New_York")).date() <= _d_cfe(2027, 1, 3)) and (_evq_eur_d1_pend < 15)
                except Exception:
                    _eur_osmo_need = _evq_eur_d1_pend < 15
                if _evq_pend < 20 or _evq_usa_d0_pend < 12 or _eur_osmo_need:
                    _ws_res = run_whitespace_discovery(
                        vault_json=root / "data_persistence" / "qualified_alpha_formulas_vault.json",
                        seeds_json=root / "data_persistence" / "kb_runtime_seeds.json",
                        ev_queue_db=_evq_p,
                        model_dir=st_dir / "models",
                        db_path=st_dir / "alpha_vault.db",
                        max_per_deficit=8,
                        max_total_enqueue=48,
                        dry_run=False,
                    )
                    payload["brain"]["whitespace_discovery"] = {
                        "ok": bool(_ws_res.get("ok", True)),
                        "skipped": False,
                        "evq_pending_before": _evq_pend,
                        "evq_usa_d0_pending_before": _evq_usa_d0_pend,
                        "evq_eur_d1_pending_before": _evq_eur_d1_pend,
                        "enqueued": int(_ws_res.get("enqueued") or 0),
                        "by_target": dict(_ws_res.get("by_target") or {}),
                    }
                else:
                    payload["brain"]["whitespace_discovery"] = {
                        "ok": True,
                        "skipped": True,
                        "reason": "EVQ_SUFFICIENT",
                        "evq_pending_before": _evq_pend,
                        "evq_usa_d0_pending_before": _evq_usa_d0_pend,
                        "evq_eur_d1_pending_before": _evq_eur_d1_pend,
                        "enqueued": 0,
                        "by_target": {},
                    }
            except Exception as _ws_exc:
                payload["brain"]["whitespace_discovery"] = {"ok": False, "error": str(_ws_exc)}
            try:
                from worldquant_brain.post_mortem_repair import run_post_mortem_auto_repair

                pm_res = run_post_mortem_auto_repair(
                    db_path=st_dir / "alpha_vault.db",
                    feedback_path=root / "data_persistence" / "failed_checks_feedback.json",
                    queue_db_path=st_dir / "ev_priority_queue.db",
                    vault_path=root / "data_persistence" / "qualified_alpha_formulas_vault.json",
                    out_report_path=root / "data_persistence" / "post_mortem_repair_report.json",
                    max_repairs=60,
                )
                payload["brain"]["post_mortem_repair"] = {
                    "ok": bool(pm_res.get("ok", True)),
                    "failures_scanned": int(pm_res.get("sources_scanned") or pm_res.get("failures_scanned") or pm_res.get("total_failures") or 0),
                    "survivors_count": int(pm_res.get("survivors_count") or 0),
                    "enqueued": int(pm_res.get("enqueued_changes") or pm_res.get("enqueued") or 0),
                    "updated_at_utc": now_utc,
                }
            except Exception as _pm_exc:
                payload["brain"]["post_mortem_repair"] = {"ok": False, "error": str(_pm_exc)}
            _adv_targets: list[tuple[str, int]] = []
            try:
                from worldquant_brain.portfolio_marginal_advisor import analyze_portfolio_marginal_gaps

                _adv_res = analyze_portfolio_marginal_gaps(
                    vault_db_path=st_dir / "alpha_vault.db",
                    telemetry_path=root / "data_persistence" / "brain_account_telemetry.json",
                    output_path=root / "data_persistence" / "portfolio_marginal_advisor_p586.json",
                )
                if isinstance(_adv_res, dict) and _adv_res.get("ok"):
                    for _pair in (_adv_res.get("recommended_genetic_targets") or []):
                        if isinstance(_pair, (list, tuple)) and len(_pair) >= 2:
                            _adv_targets.append((str(_pair[0]), int(_pair[1])))
                    payload["brain"]["portfolio_marginal_advisor"] = {
                        "ok": True,
                        "submitted_count": int(_adv_res.get("submitted_count") or 0),
                        "recommended_genetic_targets": _adv_res.get("recommended_genetic_targets") or [],
                        "superalpha_baskets_count": len(_adv_res.get("superalpha_3baskets") or []),
                        "top_gap": ((_adv_res.get("top_marginal_gaps") or [{}])[0]),
                    }
            except Exception as _adv_exc:
                payload["brain"]["portfolio_marginal_advisor"] = {"ok": False, "error": str(_adv_exc)}
            try:
                from worldquant_brain.marginal_usd_allocator import compute_blended_marginal_prior_multipliers

                _musd_res = compute_blended_marginal_prior_multipliers(
                    vault_db_path=st_dir / "alpha_vault.db",
                    output_path=root / "data_persistence" / "marginal_usd_allocator_eval_p586.json",
                )
                if isinstance(_musd_res, dict) and _musd_res.get("ok"):
                    payload["brain"]["marginal_usd_allocator"] = {
                        "ok": True,
                        "blend_alpha": _musd_res.get("blend_alpha"),
                        "arms_count": len(_musd_res.get("blended_multipliers") or {}),
                        "replay": _musd_res.get("blended_vs_static_replay") or {},
                    }
            except Exception as _musd_exc:
                payload["brain"]["marginal_usd_allocator"] = {"ok": False, "error": str(_musd_exc)}
            try:
                _prev_brain_st = existing.get("brain") if isinstance(existing.get("brain"), Mapping) else {}
                _last_gen_utc = str(_prev_brain_st.get("last_genetic_run_utc") or "")
                _gen_interval_h = max(0.5, _safe_float(os.getenv("BRAIN_AST_GENETIC_INTERVAL_HOURS", "6.0"), 6.0))
                _run_gen = True
                if _last_gen_utc:
                    try:
                        _lg_dt = datetime.fromisoformat(_last_gen_utc.replace("Z", "+00:00"))
                        if _lg_dt.tzinfo is None:
                            _lg_dt = _lg_dt.replace(tzinfo=timezone.utc)
                        _age_h = (datetime.now(timezone.utc) - _lg_dt).total_seconds() / 3600.0
                        _run_gen = _age_h >= _gen_interval_h
                    except ValueError:
                        _run_gen = True
                if _run_gen:
                    from worldquant_brain.ast_genetic_synthesizer import run_ast_genetic_synthesis

                    _gen_res = run_ast_genetic_synthesis(
                        vault_db_path=st_dir / "alpha_vault.db",
                        surrogate_model_dir=st_dir / "models",
                        batch_output_path=root / "ai_tuned_alphas" / "ai_tuned_batch_genetic_rolling.json",
                        report_output_path=root / "data_persistence" / "ast_genetic_synthesis_rolling.json",
                        target_usa_d0=24,
                        target_blue_ocean=16,
                        rolling_merge=True,
                        advisor_targets=_adv_targets or None,
                        max_pairs_usa_d0=60,
                        max_pairs_other=30,
                        seed=int(datetime.now(timezone.utc).strftime("%Y%m%d%H")),
                    )
                    _gen_ok = bool(isinstance(_gen_res, Mapping) and _gen_res.get("ok", True) and not _gen_res.get("error"))
                    if _gen_ok:
                        payload["brain"]["last_genetic_run_utc"] = now_utc
                        payload["brain"]["ast_genetic_evolution"] = {
                            "ok": True,
                            "skipped": False,
                            "new_elites_appended": int(_gen_res.get("new_elites_appended") or 0),
                            "total_rolling_count": int(_gen_res.get("total_rolling_count") or 0),
                            "elapsed_seconds": _gen_res.get("elapsed_seconds"),
                        }
                    else:
                        payload["brain"]["last_genetic_run_utc"] = _last_gen_utc
                        payload["brain"]["ast_genetic_evolution"] = {
                            "ok": False,
                            "skipped": False,
                            "error": str((_gen_res or {}).get("error") if isinstance(_gen_res, Mapping) else "GENETIC_SYNTH_FAILED"),
                        }
                else:
                    payload["brain"]["last_genetic_run_utc"] = _last_gen_utc
                    payload["brain"]["ast_genetic_evolution"] = {
                        "ok": True,
                        "skipped": True,
                        "reason": "INTERVAL_THROTTLED",
                        "last_genetic_run_utc": _last_gen_utc,
                    }
            except Exception as _gen_exc:
                payload["brain"]["ast_genetic_evolution"] = {"ok": False, "error": str(_gen_exc)}
            if not dry_run:
                try:
                    import sqlite3 as _sq_osm
                    from worldquant_brain.osmosis_and_superalpha_optimizer import build_osmosis_allocation_plan
                    _osm_out_p = root / "data_persistence" / "osmosis_allocation_plan.json"
                    _prev_ic_map: dict[str, float] = {}
                    if _osm_out_p.is_file():
                        try:
                            _prev_osm = json.loads(_osm_out_p.read_text(encoding="utf-8"))
                            for _sv in ((_prev_osm.get("scopes") or {}).values() if isinstance(_prev_osm, Mapping) else ()):
                                if not isinstance(_sv, Mapping):
                                    continue
                                for _lst_k in ("excluded_ic60", "allocations"):
                                    for _ent in (_sv.get(_lst_k) or ()):
                                        if isinstance(_ent, Mapping) and _ent.get("alpha_id") and _ent.get("ic_sharpe") is not None:
                                            _ic_val = _safe_float(_ent.get("ic_sharpe"), float("nan"))
                                            if math.isfinite(_ic_val):
                                                _prev_ic_map[str(_ent["alpha_id"])] = _ic_val
                        except Exception:
                            _prev_ic_map = {}
                    _osm_alphas: list[dict[str, Any]] = []
                    _osm_pnl: dict[str, list[float]] = {}
                    _v_db_osm = st_dir / "alpha_vault.db"
                    if _v_db_osm.is_file():
                        _conn_osm = _sq_osm.connect(_sqlite_ro_uri(_v_db_osm), uri=True, timeout=10.0)
                        try:
                            _rows_osm = _conn_osm.execute(
                                "SELECT c.alpha_id, c.region, c.delay, c.pnl_diffs_json, q.sharpe, q.fitness, q.turnover "
                                "FROM active_alpha_pnl_cache c "
                                "LEFT JOIN qualified_alpha_archive q ON c.alpha_id = q.alpha_id"
                            ).fetchall()
                            for _aid, _reg, _dly, _pnl_j, _sh, _fit, _to in _rows_osm:
                                _aid_s = str(_aid or "").strip()
                                if not _aid_s:
                                    continue
                                _row_d: dict[str, Any] = {
                                    "alpha_id": _aid_s,
                                    "region": str(_reg or "").strip().upper(),
                                    "delay": int(_safe_float(_dly, 1.0)),
                                    "sharpe": _safe_float(_sh, 0.0),
                                    "fitness": _safe_float(_fit, 0.0),
                                    "turnover": _safe_float(_to, 0.0),
                                }
                                if _aid_s in _prev_ic_map:
                                    _row_d["ic_sharpe"] = _prev_ic_map[_aid_s]
                                _osm_alphas.append(_row_d)
                                if _pnl_j:
                                    try:
                                        _arr_p = json.loads(_pnl_j)
                                        if isinstance(_arr_p, list):
                                            _clean_p = [
                                                _safe_float(x, float("nan"))
                                                for x in _arr_p
                                            ]
                                            _clean_p = [v for v in _clean_p if math.isfinite(v)]
                                            if _clean_p:
                                                _osm_pnl[_aid_s] = _clean_p
                                    except Exception as _pnl_exc:
                                        _logger.debug("osmosis pnl_diffs_json parse skipped for %s: %s", _aid_s, _pnl_exc)
                                        continue
                        finally:
                            _conn_osm.close()
                    if _osm_alphas:
                        _osm_plan = build_osmosis_allocation_plan(
                            _osm_alphas,
                            pnl_cache=_osm_pnl or None,
                            output_path=_osm_out_p,
                        )
                        if isinstance(_osm_plan, Mapping):
                            _eur_sv = ((_osm_plan.get("scopes") or {}).get("EUR_D1") or {})
                            payload["brain"]["osmosis_plan"] = {
                                "ok": bool(_osm_plan.get("ok")),
                                "generated_at_utc": str(_osm_plan.get("generated_at_utc") or ""),
                                "output_path": str(_osm_out_p),
                                "active_total": len(_osm_alphas),
                                "eligible_scope_count": int(_osm_plan.get("eligible_scope_count") or 0),
                                "shortfall_scopes": int(_osm_plan.get("shortfall_scopes") or 0),
                                "eur_d1_status": str(_eur_sv.get("status") or ""),
                                "eur_d1_active_count": int(_eur_sv.get("active_count") or 0),
                                "eur_d1_ic_clean_count": int(_eur_sv.get("ic_clean_count") or 0),
                                "eur_d1_gap_raw": int(_eur_sv.get("gap_raw") or 0),
                                "eur_d1_gap_ic_clean": int(_eur_sv.get("gap_ic_clean") or 0),
                            }
                    else:
                        payload["brain"]["osmosis_plan"] = {"ok": False, "error": "EMPTY_ACTIVE_ALPHA_PNL_CACHE"}
                except Exception as _osm_exc:
                    payload["brain"]["osmosis_plan"] = {"ok": False, "error": str(_osm_exc)}
            try:
                from worldquant_brain.ai_tuned_triage_index import update_ai_tuned_triage_incremental

                _tr_inc = update_ai_tuned_triage_incremental(
                    pool_dir=root / "ai_tuned_alphas",
                    vault_db_path=st_dir / "alpha_vault.db",
                    index_path=st_dir / "ai_tuned_triage_index.sqlite",
                    feedback_path=root / "data_persistence" / "failed_checks_feedback.json",
                    surrogate_model_dir=st_dir / "models",
                )
                payload["brain"]["triage_incremental"] = {
                    "ok": bool(_tr_inc.get("ok")),
                    "modified_files_scanned": int(_tr_inc.get("modified_files_scanned") or 0),
                    "new_rows_added": int(_tr_inc.get("new_rows_added") or 0),
                    "marked_simulated_x": int(_tr_inc.get("marked_simulated_x") or 0),
                    "tier_c_cooled_repromoted": int(_tr_inc.get("tier_c_cooled_repromoted") or 0),
                    "tier_counts": _tr_inc.get("tier_counts") or {},
                }
            except Exception as _tr_exc:
                payload["brain"]["triage_incremental"] = {"ok": False, "error": str(_tr_exc)}
    if eff_scope in ("all", "crypto"):
        payload["crypto"] = run_crypto_feedback_cycle(root, st_dir)
        try:
            from crypto_trading.execution_drift_monitor import atomic_write_drift_report, compute_implementation_shortfall
            from data_persistence.state_paths import resolve_canonical_system_state_db

            sys_db = resolve_canonical_system_state_db(root / "data_persistence" / "system_state.db", local_state_dir=st_dir)
            if sys_db.is_file():
                _ap_syms = list((payload.get("crypto") or {}).get("symbol_live_stats", {}).keys())
                _ap_p = root / "data_persistence" / "approved_crypto_profiles.json"
                if _ap_p.is_file():
                    _ap_j = _read_json_dict(_ap_p)
                    _ap_list = [
                        str(p.get("symbol") or "").strip()
                        for p in (_ap_j.get("profiles") or [])
                        if isinstance(p, Mapping) and str(p.get("verdict") or "").upper() in ("PROMOTE", "PAPER_ONLY")
                    ]
                    if _ap_list:
                        _ap_syms = _ap_list
                _since_env = str(os.getenv("CRYPTO_DRIFT_SINCE_UTC", "2026-12-23T00:00:00") or "2026-12-23T00:00:00").strip()
                drift_rep = compute_implementation_shortfall(
                    sys_db,
                    since_utc=_since_env or None,
                    symbols=_ap_syms or None,
                )
                if drift_rep.get("ok"):
                    is_stats = drift_rep.get("implementation_shortfall") or {}
                    payload["crypto"]["execution_drift"] = {
                        "matched_orders": int(_safe_float(drift_rep.get("matched_orders"), 0.0)),
                        "avg_fee_bps": _safe_float(drift_rep.get("avg_fee_bps"), 0.0),
                        "is_mean_bps": _safe_float(is_stats.get("mean_bps"), 0.0),
                        "is_p95_bps": _safe_float(is_stats.get("p95_bps"), 0.0),
                        "total_exec_drag_bps": _safe_float(drift_rep.get("total_exec_drag_bps"), 0.0),
                        "alerts": list(drift_rep.get("alerts") or []),
                        "updated_at_utc": str(drift_rep.get("updated_at_utc") or now_utc),
                    }
                    if not dry_run:
                        atomic_write_drift_report(
                            root / "data_persistence" / "execution_drift_report.json",
                            {"implementation_shortfall": drift_rep},
                        )
        except Exception as _drift_exc:
            _logger.debug("execution_drift_monitor feedback skipped: %s", _drift_exc)
        try:
            from data_persistence.state_paths import resolve_canonical_system_state_db
            from observability.crypto_tca_engine import analyze_crypto_tca

            _sys_db_tca = resolve_canonical_system_state_db(root / "data_persistence" / "system_state.db", local_state_dir=st_dir)
            if _sys_db_tca.is_file():
                _tca_res = analyze_crypto_tca(
                    db_path=_sys_db_tca,
                    output_path=(None if dry_run else (root / "data_persistence" / "crypto_tca_report.json")),
                )
                if isinstance(_tca_res, dict) and _tca_res.get("ok"):
                    _em = _tca_res.get("overall") or {}
                    _pc = _tca_res.get("post_p557_cohort") or {}
                    _rc = _tca_res.get("rapid_churn_audit") or {}
                    payload["crypto"]["tca"] = {
                        "ok": True,
                        "maker_ratio_pct": _em.get("maker_ratio_pct"),
                        "avg_fee_bps": _em.get("avg_fee_bps"),
                        "est_fee_saved_vs_taker_usdt": _em.get("estimated_fee_savings_usdt"),
                        "post_p557_maker": _pc.get("maker_fills"),
                        "post_p557_taker": _pc.get("taker_fills"),
                        "post_p557_avg_fee_bps": _pc.get("avg_fee_bps"),
                        "rapid_churn_count": _rc.get("rapid_churn_count"),
                        "rapid_churn_realized_pnl_usdt": _rc.get("total_realized_pnl_usdt"),
                    }
        except Exception as _tca_fb_exc:
            _logger.debug("crypto_tca_engine feedback skipped: %s", _tca_fb_exc)
        if not dry_run:
            try:
                from crypto_trading.leg3_shadow_observer import update_leg3_shadow_log

                leg3_res = update_leg3_shadow_log(root)
                if isinstance(leg3_res, dict) and leg3_res.get("ok"):
                    payload["crypto"]["leg3_shadow"] = {
                        "ok": True,
                        "shadow_only": True,
                        "latest_1d_bar_utc": leg3_res.get("latest_1d_bar_utc"),
                        "strategies": {
                            k: {
                                "m4_nav": (v.get("maker_4bps_rt") or {}).get("final_nav"),
                                "m4_sharpe": (v.get("maker_4bps_rt") or {}).get("sharpe"),
                                "t10_nav": (v.get("taker_10bps_rt") or {}).get("final_nav"),
                                "corr_eth": ((v.get("rolling_correlations") or {}).get("ETH_VT_TSMOM") or {}).get("full"),
                            }
                            for k, v in (leg3_res.get("strategies") or {}).items()
                        },
                    }
            except Exception as _leg3_exc:
                _logger.debug("leg3_shadow_observer feedback skipped: %s", _leg3_exc)

    if not dry_run:
        try:
            from quant_core.srm_maintenance import run_srm_maintenance

            rt_dir = Path(os.getenv("QUANT_LOCAL_RUNTIME_DIR") or r"C:\quant_envs\runtime")
            maint_res = run_srm_maintenance(
                st_dir,
                rt_dir,
                out_path=root / "data_persistence" / "srm_maintenance_status.json",
            )
            _dbs = maint_res.get("databases") or {}
            _maint_ok = bool(maint_res.get("ok")) if "ok" in maint_res else all(
                (not isinstance(v, dict)) or (not v.get("exists")) or int(v.get("busy", 0) or 0) == 0
                for v in _dbs.values()
            )
            payload["srm_maintenance"] = {
                "ok": _maint_ok,
                "dbs_checked": len(maint_res.get("wal_checkpoints") or _dbs or []),
                "large_logs": len(maint_res.get("large_logs") or []),
                "updated_at_utc": now_utc,
            }
        except Exception as _sm_exc:
            payload["srm_maintenance"] = {"ok": False, "error": str(_sm_exc)}
        state_path.parent.mkdir(parents=True, exist_ok=True)
        safe_payload = _sanitize_json_payload(payload)
        atomic_write_json(state_path, safe_payload, indent=2, ensure_ascii=False, allow_nan=False)
        hist_path = st_dir / DEFAULT_HISTORY_FILENAME
        try:
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            compact = _sanitize_json_payload({
                "ts": now_utc,
                "scope": eff_scope,
                "brain_retrained": payload["brain"].get("retrained"),
                "brain_pass_auc": payload["brain"].get("pass_auc"),
                "brain_corr_auc": payload["brain"].get("corr_auc"),
                "brain_rec_thr": payload["brain"].get("recommended_corr_threshold"),
                "crypto_mults": payload["crypto"].get("symbol_risk_multipliers"),
            })
            with hist_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(compact, ensure_ascii=False, allow_nan=False) + "\n")
        except Exception as exc:
            _logger.debug("append continuous feedback history failed: %s", exc)

    return payload
