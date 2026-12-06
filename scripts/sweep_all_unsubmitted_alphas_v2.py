#!/usr/bin/env python3
"""
Sweep & Recover ALL UNSUBMITTED Alphas v2 (Full-Sim Auto-Backfill + Power Pool Description Pre-Patch)
=====================================================================================================
Upgrades v1 with:
  1. 100% Quick-Sim -> FULL 10Y Auto-Queue:
     Every potentially submittable UNSUBMITTED alpha that was only Quick-Simulated
     (simulationMode == QUICK or 'quick simulate' check) is enqueued at priority 99.0
     into `ReserveRetestEngine` (`reserve_retest_queue`, `simulationMode="FULL"`), so
     `Quant_BrainMiner` continuously re-runs FULL 10Y simulations on ALL of them.
  2. Automatic Power Pool 3-Section Description Pre-Fill (`PATCH /alphas/{id}`):
     Every recovered `POWER_POOL_COMBINED` and `POWER_POOL_PURE` alpha whose
     `regular.description` is missing, < 100 chars, or missing the exact official
     headers (`Idea:` / `Rationale for data used:` / `Rationale for operators used:`)
     is automatically patched with a formula-specific English description via
     `build_formula_aware_description()`.
     (Intentionally does NOT stamp `PowerPoolSelected` tag during sweep so
      unsubmitted alphas never pollute your permanent Power Pool self-corr pool;
      P115/P116 `submit_alpha()` adds `PowerPoolSelected` right before `/submit`.)

Usage:
  python scripts/sweep_all_unsubmitted_alphas_v2.py --max-pages 200 --flush
  python scripts/sweep_all_unsubmitted_alphas_v2.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_dotenv_if_present() -> None:
    env_p = ROOT / ".env"
    if not env_p.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_p, override=False)
    except Exception:
        for line in env_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v) if v is not None else default
    except Exception:
        return default


def _extract_checks_map(is_blk: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    checks = is_blk.get("checks") if isinstance(is_blk, dict) else None
    if isinstance(checks, list):
        for c in checks:
            if isinstance(c, dict) and c.get("name"):
                out[str(c["name"]).strip().upper()] = c
    return out


def _has_valid_official_desc(alpha: dict[str, Any]) -> bool:
    reg = alpha.get("regular") if isinstance(alpha.get("regular"), dict) else {}
    desc = str(reg.get("description") or "").strip()
    if len(desc) < 100:
        return False
    return (
        "Idea:" in desc
        and "Rationale for data used:" in desc
        and "Rationale for operators used:" in desc
    )


def _is_hard_blocked(checks_map: dict[str, dict[str, Any]], is_pure_pp: bool) -> tuple[bool, str]:
    for name in ("CONCENTRATED_WEIGHT", "LOW_SUB_UNIVERSE_SHARPE", "SUB_UNIVERSE"):
        chk = checks_map.get(name)
        if chk and str(chk.get("result") or "").upper() in ("FAIL", "FAILED", "ERROR"):
            return True, f"{name}=FAIL"
    if not is_pure_pp:
        for name in ("PROD_CORRELATION", "LOW_FITNESS", "LOW_SHARPE", "LOW_TURNOVER", "HIGH_TURNOVER"):
            chk = checks_map.get(name)
            if chk and str(chk.get("result") or "").upper() in ("FAIL", "FAILED", "ERROR"):
                return True, f"{name}=FAIL"
    return False, ""


def sweep_unsubmitted_v2(
    *,
    dry_run: bool = False,
    page_size: int = 100,
    max_pages: int = 200,
    patch_pp_desc: bool = True,
    flush_after: bool = False,
) -> dict[str, Any]:
    _load_dotenv_if_present()

    from worldquant_brain.brain_client import BrainClient
    from worldquant_brain.consultant_rules import (
        build_formula_aware_description,
        classify_alpha_submission_track,
    )
    from worldquant_brain.pre_submission_gate import is_quick_simulation
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    client = BrainClient()
    if getattr(client, "offline_mode", True):
        raise RuntimeError("BrainClient is in offline_mode (missing credentials in environment/.env).")
    if not client.is_authenticated and not client.authenticate():
        raise RuntimeError("WorldQuant BRAIN authentication failed.")

    db_p = getattr(client, "_quota_db", lambda: None)() or os.getenv("ALPHA_VAULT_DB_PATH") or r"C:\quant_envs\state\alpha_vault.db"
    retest_engine = ReserveRetestEngine(db_p)

    counts: Counter[str] = Counter()
    by_region: Counter[str] = Counter()
    recovered_samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    offset = 0
    total_api_count: int | None = None

    for page_idx in range(max_pages):
        params = {
            "status": "UNSUBMITTED",
            "limit": page_size,
            "offset": offset,
            "order": "-is.sharpe",
        }
        resp = None
        for attempt in range(5):
            resp = client.session.get(f"{client.BASE_URL}/users/self/alphas", params=params, timeout=30.0)
            if resp.status_code == 429:
                ra = _safe_float(resp.headers.get("Retry-After"), 5.0 * (attempt + 1))
                time.sleep(min(max(ra, 2.0), 30.0))
                continue
            if resp.status_code == 401 and attempt == 0:
                client.authenticate()
                continue
            break

        if resp is None or resp.status_code != 200:
            counts["api_error_pages"] += 1
            print(f"[SWEEP_V2] Page {page_idx} offset={offset} stopped with HTTP {getattr(resp, 'status_code', 'ERR')}", flush=True)
            break

        payload = resp.json() if resp.content else {}
        if total_api_count is None and isinstance(payload, dict) and payload.get("count") is not None:
            total_api_count = int(payload["count"])
        results = payload.get("results") if isinstance(payload, dict) else []
        if not results:
            break

        for alpha in results:
            if not isinstance(alpha, dict):
                continue
            aid = str(alpha.get("id") or "").strip()
            if not aid or aid in seen_ids:
                continue
            seen_ids.add(aid)
            counts["scanned"] += 1

            alpha_type = str(alpha.get("type") or "REGULAR").strip().upper()
            reg_blk = alpha.get("regular") if isinstance(alpha.get("regular"), dict) else {}
            expr = str(reg_blk.get("code") or alpha.get("expression") or "").strip()
            if not expr and alpha_type != "SUPER":
                counts["skipped_no_expr"] += 1
                continue

            sett = alpha.get("settings") if isinstance(alpha.get("settings"), dict) else {}
            is_blk = alpha.get("is") if isinstance(alpha.get("is"), dict) else {}
            sharpe = _safe_float(is_blk.get("sharpe"), 0.0)
            fitness = _safe_float(is_blk.get("fitness"), 0.0)
            turnover = _safe_float(is_blk.get("turnover"), 0.0)
            margin = is_blk.get("margin")
            returns = _safe_float(is_blk.get("returns"), 0.0)
            drawdown = _safe_float(is_blk.get("drawdown"), 0.0)
            region = str(sett.get("region") or "USA").strip().upper() or "USA"
            delay = int(_safe_float(sett.get("delay"), 1))

            if sharpe < 1.0:
                counts["skipped_sharpe_lt_1"] += 1
                continue

            checks_map = _extract_checks_map(is_blk)
            sub_u_chk = checks_map.get("LOW_SUB_UNIVERSE_SHARPE") or checks_map.get("SUB_UNIVERSE")
            sub_u_val = _safe_float(sub_u_chk.get("value"), 0.0) if isinstance(sub_u_chk, dict) and sub_u_chk.get("value") is not None else None
            prod_chk = checks_map.get("PROD_CORRELATION")
            prod_val = _safe_float(prod_chk.get("value"), 0.0) if isinstance(prod_chk, dict) and prod_chk.get("value") is not None else None
            self_chk = checks_map.get("SELF_CORRELATION")
            self_val = _safe_float(self_chk.get("value"), 0.0) if isinstance(self_chk, dict) and self_chk.get("value") is not None else None

            track_info = classify_alpha_submission_track(
                expr,
                sharpe=sharpe,
                fitness=fitness,
                turnover=turnover,
                margin=_safe_float(margin, 0.0) if margin is not None else None,
                region=region,
                delay=delay,
                self_correlation=self_val,
                prod_correlation=prod_val,
                alpha_type=alpha_type,
            )
            track = str(track_info.get("track") or "INELIGIBLE")
            if not track_info.get("eligible") or track == "INELIGIBLE":
                counts["skipped_ineligible"] += 1
                continue

            blocked, block_reason = _is_hard_blocked(checks_map, is_pure_pp=(track == "POWER_POOL_PURE"))
            if blocked:
                counts[f"skipped_{block_reason}"] += 1
                continue

            # 1) Quick-Sim -> enqueue 100% into ReserveRetestEngine for FULL 10Y simulation
            if is_quick_simulation(alpha) or "quick simulate" in str(is_blk).lower():
                counts["QUICK_REQUEUE_FULL_SIM"] += 1
                if not dry_run and expr:
                    try:
                        full_sett = dict(sett)
                        full_sett["simulationMode"] = "FULL"
                        retest_engine.enqueue_job(
                            expression=expr,
                            settings=full_sett,
                            job_type="STAGE2_FULL_PROMOTE",
                            priority=99.0 if track.startswith("POWER_POOL") else 95.0,
                            source_alpha_id=aid,
                        )
                        counts["quick_enqueued_ok"] += 1
                    except Exception as exc:
                        counts["quick_enqueue_errors"] += 1
                        print(f"[SWEEP_V2_QUICK_ERR] {aid}: {exc}", flush=True)
                continue

            # 2) Pre-write official 3-section description for Power Pool alphas (WITHOUT prematurely stamping PowerPoolSelected tag)
            if patch_pp_desc and track in ("POWER_POOL_COMBINED", "POWER_POOL_PURE") and expr:
                if _has_valid_official_desc(alpha):
                    counts["pp_desc_already_ok"] += 1
                else:
                    desc_txt = build_formula_aware_description(
                        expr,
                        region=region,
                        delay=delay,
                        track=track,
                    )
                    if dry_run:
                        counts["pp_desc_would_patch"] += 1
                    else:
                        try:
                            pres = client.patch_alpha_description(aid, desc_txt, tags=None)
                            if pres.get("success"):
                                counts["pp_desc_patched_ok"] += 1
                            else:
                                counts["pp_desc_patch_failed"] += 1
                            time.sleep(0.15)
                        except Exception as exc:
                            counts["pp_desc_patch_failed"] += 1
                            print(f"[SWEEP_V2_DESC_ERR] {aid}: {exc}", flush=True)

            # 3) Archive & stage into daily selection pool
            counts[f"RECOVERED_{track}"] += 1
            by_region[region] += 1
            if len(recovered_samples) < 50:
                recovered_samples.append(
                    {
                        "alpha_id": aid,
                        "track": track,
                        "region": region,
                        "delay": delay,
                        "sharpe": round(sharpe, 3),
                        "fitness": round(fitness, 3),
                        "turnover": round(turnover, 4),
                        "margin": margin,
                    }
                )

            if not dry_run:
                try:
                    client.stage_candidate_for_daily_selection(
                        aid,
                        expr,
                        sharpe,
                        fitness,
                        turnover,
                        _safe_float(margin, 0.0),
                        self_correlation=self_val,
                        settings=sett,
                        returns=returns,
                        drawdown=drawdown,
                        sub_universe_sharpe=sub_u_val,
                        source=f"UNSUBMITTED_SWEEP_V2_{track}",
                    )
                    counts["staged_ok"] += 1
                except Exception as exc:
                    counts["stage_errors"] += 1
                    print(f"[SWEEP_V2_STAGE_ERR] {aid}: {exc}", flush=True)

        offset += len(results)
        if len(results) < page_size:
            break
        if total_api_count is not None and offset >= total_api_count:
            break
        time.sleep(0.25)

    flush_results: list[dict[str, Any]] = []
    if flush_after and not dry_run:
        try:
            flush_results = client.flush_daily_candidates()
            counts["flushed_submitted"] = sum(1 for r in flush_results if isinstance(r, dict) and r.get("success"))
        except Exception as exc:
            print(f"[SWEEP_V2_FLUSH_ERR] {exc}", flush=True)

    pending_full_sim_queue = retest_engine.pending_count()
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "total_api_unsubmitted": total_api_count,
        "reserve_retest_pending_full_sim": pending_full_sim_queue,
        "counts": dict(counts),
        "recovered_by_region": dict(by_region),
        "top_samples": recovered_samples,
        "flush_count": len(flush_results),
    }
    out_p = ROOT / "data_persistence" / "unsubmitted_sweep_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "OK",
                "report": str(out_p),
                "reserve_retest_pending_full_sim": pending_full_sim_queue,
                "counts": dict(counts),
                "by_region": dict(by_region),
            },
            ensure_ascii=False,
        )
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Sweep UNSUBMITTED alphas: full-sim auto-queue + Power Pool 3-part description pre-patch.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--page-size", type=int, default=100)
    ap.add_argument("--max-pages", type=int, default=200)
    ap.add_argument("--no-patch-pp-desc", action="store_true", help="Skip pre-patching Power Pool 3-part descriptions.")
    ap.add_argument("--flush", action="store_true", help="Flush daily candidates after sweep.")
    args = ap.parse_args()
    sweep_unsubmitted_v2(
        dry_run=args.dry_run,
        page_size=max(10, min(args.page_size, 100)),
        max_pages=max(1, args.max_pages),
        patch_pp_desc=not args.no_patch_pp_desc,
        flush_after=args.flush,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
