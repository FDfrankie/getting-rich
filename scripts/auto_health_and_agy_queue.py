from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


PRIORITY_RANK = {
    "P0_CRITICAL": 0,
    "HIGH": 1,
    "P1_HIGH": 1,
    "MEDIUM": 2,
    "P2_MEDIUM": 2,
    "LOW": 3,
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _utc_now_iso(now: datetime | None = None) -> str:
    dt = now or _utc_now()
    return dt.isoformat().replace("+00:00", "Z")


def _parse_iso(raw: Any) -> datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(str(tmp), str(path))


def _count_ai_pool(root: Path) -> tuple[int, int]:
    pool_dir = root / "ai_tuned_alphas"
    if not pool_dir.is_dir():
        return 0, 0
    master_file = pool_dir / "ai_tuned_batch_master.json"
    master_cnt = 0
    if master_file.is_file():
        data = _read_json(master_file)
        items = data.get("alphas") or data.get("items") or []
        if isinstance(items, list):
            master_cnt = len(items)
    batch_files = list(pool_dir.glob("ai_tuned_batch_*.json"))
    return master_cnt, len(batch_files)


def _count_collection(obj: Any) -> int:
    if isinstance(obj, (list, dict)):
        return len(obj)
    return 0


def _detect_tracks(root: Path, *, now: datetime) -> list[dict[str, Any]]:
    now_iso = _utc_now_iso(now)
    dp = root / "data_persistence"
    tracks: list[dict[str, Any]] = []

    try:
        from worldquant_brain.account_telemetry import load_cached_brain_account_telemetry

        acct = load_cached_brain_account_telemetry(root=root) or {}
    except Exception:
        acct = _read_json(dp / "brain_account_telemetry.json")
    tier = str(acct.get("tier") or acct.get("level") or "GOLD").strip().upper()
    if tier != "EXPERT":
        tracks.append(
            {
                "task_key": "brain_expert_usa_d0_gap",
                "domain": "BRAIN",
                "priority": "P0_CRITICAL",
                "recurring_hours": 6,
                "title": "Expert Tier Sprint: USA D0 pv & USA D0 fundamental alpha generation + local pre-screen",
                "evidence": f"tier={tier}, target_missing_themes=USA_D0_pv,USA_D0_fundamental",
                "target_files": [
                    "worldquant_brain/d0_and_ast_engine.py",
                    "worldquant_brain/local_alpha_prescreener.py",
                    "ai_tuned_alphas/",
                ],
                "action": "Run local AST search and pre-screen focused strictly on USA Delay 0 pv and fundamental datasets (decay<=4, low turnover, low prod correlation); output high-conviction batch to ai_tuned_alphas/ and run consolidate_ai_tuned_pool.py --apply.",
                "status": "PENDING",
                "detected_at_utc": now_iso,
            }
        )

    cac_deadline = datetime(2027, 1, 4, 5, 0, 0, tzinfo=timezone.utc)
    if now < cac_deadline:
        days_left = max(0, (cac_deadline - now).days)
        tracks.append(
            {
                "task_key": "brain_cac2026_chn_competition",
                "domain": "BRAIN",
                "priority": "P0_CRITICAL",
                "recurring_hours": 12,
                "title": "CAC 2026 China Alpha Competition Sprint (10 low-corr CHN alphas for $25k stipend pool)",
                "evidence": f"days_to_submission_close={days_left}, target_universe=CHN_TOP2000U",
                "target_files": [
                    "worldquant_brain/alpha_factory_v2.py",
                    "data_persistence/brain_pending_status.json",
                    "ai_tuned_alphas/",
                ],
                "action": "Backtest and orthogonalize CHN Delay 1 / Delay 0 candidates optimizing After-Cost Sharpe and low pairwise correlation; prioritize top 10+ submission-ready CHN alphas.",
                "status": "PENDING",
                "detected_at_utc": now_iso,
            }
        )

    fb = _read_json(dp / "failed_checks_feedback.json")
    fb_entries = fb.get("items") or fb.get("failures") or fb.get("records") or fb
    fb_count = _count_collection(fb_entries)
    if fb_count >= 10:
        tracks.append(
            {
                "task_key": "brain_failure_root_cause_and_blacklist",
                "domain": "BRAIN",
                "priority": "P0_CRITICAL",
                "recurring_hours": 4,
                "title": "Live BRAIN Failure Anatomy & Bad-Field/Template Blacklist Repair",
                "evidence": f"failed_check_records={fb_count}",
                "target_files": [
                    "data_persistence/failed_checks_feedback.json",
                    "worldquant_brain/miner_service.py",
                    "worldquant_brain/alpha_factory_v2.py",
                ],
                "action": "Query recent failures from alpha_vault.db and failed_checks_feedback.json, classify invalid fields / unsupported operators / MULTI_SIM_TIMEOUT causes, blacklist broken templates, and verify via pytest.",
                "status": "PENDING",
                "detected_at_utc": now_iso,
            }
        )

    master_cnt, batch_file_cnt = _count_ai_pool(root)
    if master_cnt >= 1000 or batch_file_cnt >= 5:
        tracks.append(
            {
                "task_key": "brain_surrogate_rescore_master",
                "domain": "BRAIN",
                "priority": "P1_HIGH",
                "recurring_hours": 6,
                "title": "Re-train Local Surrogate Model from alpha_vault.db & Re-score Full AI Pool (Zero Pruning)",
                "evidence": f"master_count={master_cnt}, batch_files={batch_file_cnt}, zero_pruning=true",
                "target_files": [
                    "ai_tuned_alphas/ai_tuned_batch_master.json",
                    "worldquant_brain/ai_tuned_pool_loader.py",
                    "scripts/consolidate_ai_tuned_pool.py",
                ],
                "action": "Fit lightweight surrogate model on alpha_vault.db realized Sharpe/Fitness/Corr outcomes, update ev_score for 100% of candidates WITHOUT deleting any item, and run consolidate_ai_tuned_pool.py --apply.",
                "status": "PENDING",
                "detected_at_utc": now_iso,
            }
        )

    tracks.append(
        {
            "task_key": "brain_nearmiss_rescue_factory",
            "domain": "BRAIN",
            "priority": "P1_HIGH",
            "recurring_hours": 8,
            "title": "Near-Miss Rescue Factory (Sharpe 1.35-1.57 or Single-Check Fail Parameter Sweep)",
            "evidence": "continuous_rescue_track=active",
            "target_files": [
                "worldquant_brain/near_miss_rescuer.py",
                "worldquant_brain/post_mortem_repair.py",
                "ai_tuned_alphas/",
            ],
            "action": "Extract near-miss alphas from alpha_vault.db failing only HIGH_TURNOVER, CONCENTRATED_WEIGHT, or LOW_SUB_UNIVERSE_SHARPE; sweep decay/truncation/neutralization/group_rank and push rescued candidates to ai_tuned_alphas/.",
            "status": "PENDING",
            "detected_at_utc": now_iso,
        }
    )

    crypto_pnl = _read_json(dp / "crypto_pnl_status.json")
    _recon = crypto_pnl.get("reconciliation") if isinstance(crypto_pnl.get("reconciliation"), dict) else {}
    _sq = crypto_pnl.get("sqlite") if isinstance(crypto_pnl.get("sqlite"), dict) else {}
    ex_pnl = _recon.get("exchange_recent_net_usdt")
    if ex_pnl is None:
        ex_pnl = crypto_pnl.get("exchange_realized_net_pnl_usdt")
    if ex_pnl is None:
        ex_pnl = crypto_pnl.get("exchange_realized_pnl")
    loc_pnl = _recon.get("sqlite_adjusted_realized_pnl_usdt")
    if loc_pnl is None:
        loc_pnl = _sq.get("adjusted_realized_pnl_usdt")
    if loc_pnl is None:
        loc_pnl = crypto_pnl.get("adjusted_realized_pnl_usdt")
    if loc_pnl is None:
        loc_pnl = crypto_pnl.get("local_ledger_net_pnl_usdt")
    if loc_pnl is None:
        loc_pnl = crypto_pnl.get("local_realized_pnl")
    try:
        _adj_raw = float(_recon.get("reconciliation_adjustment_usdt") if _recon.get("reconciliation_adjustment_usdt") is not None else (crypto_pnl.get("reconciliation_adjustment_usdt") or 0.0))
    except (TypeError, ValueError):
        _adj_raw = 0.0
    _already_adj = (_recon.get("sqlite_adjusted_realized_pnl_usdt") is not None) or (_sq.get("adjusted_realized_pnl_usdt") is not None) or (crypto_pnl.get("adjusted_realized_pnl_usdt") is not None)
    if loc_pnl is not None and (not _already_adj) and _adj_raw != 0.0:
        try:
            loc_pnl = float(loc_pnl) + _adj_raw
        except (TypeError, ValueError) as _exc_l226:
            _logger.debug("Suppressed %s at auto_health_and_agy_queue.py:226: %s", type(_exc_l226).__name__, _exc_l226)
    try:
        drift = abs(float(ex_pnl) - float(loc_pnl)) if ex_pnl is not None and loc_pnl is not None else 0.0
    except (TypeError, ValueError):
        drift = 0.0
    drift_rep = _read_json(dp / "execution_drift_report.json")
    drift_alerts = drift_rep.get("alerts") or []
    alert_cnt = len(drift_alerts) if isinstance(drift_alerts, list) else 0
    tracks.append(
        {
            "task_key": "crypto_pnl_reconciliation_and_walkforward",
            "domain": "CRYPTO",
            "priority": "P1_HIGH",
            "recurring_hours": 12,
            "title": "Crypto Ledger Reconciliation + Multi-Symbol Out-of-Sample Walk-Forward & Risk Parity",
            "evidence": f"exchange_pnl={ex_pnl}, local_pnl={loc_pnl}, abs_drift={drift:.2f}, drift_alerts={alert_cnt}",
            "target_files": [
                "data_persistence/crypto_pnl_status.json",
                "data_persistence/CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.json",
                "scripts/headless_crypto_bot.py",
                "crypto_trading/position_lifecycle.py",
            ],
            "action": "Reconcile local ledger vs exchange fills, audit execution slippage alerts, run multi-symbol Out-of-Sample Walk-Forward with fee/funding impact, and verify Risk Parity allocation without enabling live_order_entry_approved.",
            "status": "PENDING",
            "detected_at_utc": now_iso,
        }
    )

    pyr = _read_json(dp / "consultant_pyramid_and_superalpha_plan.json")
    pyr_gaps = _count_collection(pyr.get("uncovered_slots") or pyr.get("gaps") or [])
    tracks.append(
        {
            "task_key": "brain_pyramid_blue_ocean_expansion",
            "domain": "BRAIN",
            "priority": "P2_MEDIUM",
            "recurring_hours": 12,
            "title": "Pyramid Blue-Ocean Expansion Using Complete P551 D1+D0 Dataset Catalog",
            "evidence": f"uncovered_slots_hint={pyr_gaps}, catalog_mode=P551_complete_d1_d0",
            "target_files": [
                "data_persistence/consultant_pyramid_and_superalpha_plan.json",
                "scripts/crawl_brain_full_authenticated_catalog.py",
                "worldquant_brain/alpha_template_expander.py",
            ],
            "action": "Migrate proven high-Sharpe alpha structures into uncovered high-multiplier Pyramid regions/datasets from the full D1+D0 catalog and locally screen pairwise correlation before queueing.",
            "status": "PENDING",
            "detected_at_utc": now_iso,
        }
    )

    sa = _read_json(dp / "superalpha_basket_candidates.json")
    sa_cnt = _count_collection(sa.get("candidates") or sa.get("alphas") or sa)
    tracks.append(
        {
            "task_key": "brain_superalpha_and_8x10_throughput_audit",
            "domain": "BRAIN",
            "priority": "P2_MEDIUM",
            "recurring_hours": 12,
            "title": "SuperAlpha Basket Optimization & Live 8x10 Batch Fill-Rate Audit",
            "evidence": f"superalpha_candidates={sa_cnt}, target_batch_fill_avg>=8.0",
            "target_files": [
                "data_persistence/superalpha_basket_candidates.json",
                "data_persistence/superalpha_basket_plan.json",
                "worldquant_brain/miner_service.py",
            ],
            "action": "Optimize low-correlation SuperAlpha combination weights and verify live miner logs achieve >=8.0 alphas/batch across 8 concurrent multi-sim lanes after P553.",
            "status": "PENDING",
            "detected_at_utc": now_iso,
        }
    )

    return tracks


def run_monitor(root: Path, *, write_queue: bool = True, now: datetime | None = None) -> dict[str, Any]:
    cur_now = now or _utc_now()
    now_iso = _utc_now_iso(cur_now)
    q_path = root / "data_persistence" / "agy_backtest_queue.json"
    existing = _read_json(q_path)
    existing_items = existing.get("items") or []
    if not isinstance(existing_items, list):
        existing_items = []

    by_key: dict[str, dict[str, Any]] = {}
    for item in existing_items:
        if isinstance(item, dict) and item.get("task_key"):
            by_key[str(item["task_key"])] = dict(item)

    detected = _detect_tracks(root, now=cur_now)
    added = 0
    refreshed = 0
    reopened = 0
    for issue in detected:
        key = str(issue["task_key"])
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = issue
            added += 1
            continue
        prev_status = str(prev.get("status") or "").upper()
        if prev_status in ("PENDING", "IN_PROGRESS"):
            prev["evidence"] = issue["evidence"]
            prev["priority"] = issue["priority"]
            prev["recurring_hours"] = issue.get("recurring_hours", 12)
            prev["last_seen_utc"] = now_iso
            by_key[key] = prev
            refreshed += 1
        elif prev_status == "DONE":
            rec_h = int(issue.get("recurring_hours") or 12)
            done_dt = _parse_iso(prev.get("completed_at_utc") or prev.get("last_seen_utc"))
            if done_dt is not None and (cur_now - done_dt) >= timedelta(hours=rec_h):
                updated = dict(issue)
                updated["reopened_from_done_at_utc"] = now_iso
                updated["prev_completed_at_utc"] = prev.get("completed_at_utc")
                by_key[key] = updated
                reopened += 1

    ordered = sorted(
        by_key.values(),
        key=lambda x: (
            0 if str(x.get("status") or "").upper() in ("IN_PROGRESS", "PENDING") else 1,
            PRIORITY_RANK.get(str(x.get("priority") or "").upper(), 9),
            str(x.get("task_key") or ""),
        ),
    )

    payload = {
        "schema_version": 2,
        "updated_at_utc": now_iso,
        "zero_pruning_policy": True,
        "summary": {
            "total": len(ordered),
            "pending": sum(1 for x in ordered if str(x.get("status") or "").upper() == "PENDING"),
            "in_progress": sum(1 for x in ordered if str(x.get("status") or "").upper() == "IN_PROGRESS"),
            "done": sum(1 for x in ordered if str(x.get("status") or "").upper() == "DONE"),
            "added_this_run": added,
            "refreshed_this_run": refreshed,
            "reopened_this_run": reopened,
        },
        "items": ordered,
    }
    if write_queue:
        _write_json_atomic(q_path, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-quota 8-track health monitor and agy continuous queue builder")
    parser.add_argument("--root", type=str, default=".", help="Repository root directory")
    parser.add_argument("--dry-run", action="store_true", help="Do not write agy_backtest_queue.json")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    result = run_monitor(root, write_queue=not args.dry_run)
    print(json.dumps(result["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
