#!/usr/bin/env python3
"""
Sweep & Recover 100% of UNSUBMITTED Alphas v3 (Segmented Region x Sharpe-Band Sweep)
====================================================================================
Bypasses WorldQuant BRAIN API's single-query `offset <= 1,000` pagination wall by
slicing `GET /users/self/alphas?status=UNSUBMITTED` across:
  - All 13 live-unlocked regions (`USA, GLB, EUR, ASI, CHN, KOR, TWN, HKG, JPN, IND, DEU, GBR, AMR`)
  - 4 Sharpe bands (`>=2.0`, `1.5-2.0`, `1.2-1.5`, `1.0-1.2`)

Recovers EVERY `Sharpe >= 1.0` Power Pool (Combined + Pure) & Regular Alpha across
the entire 10,000+ UNSUBMITTED backlog:
  1. Quick-Sim gems -> 100% enqueued as `STAGE2_FULL_PROMOTE` (priority 99.0) into
     `reserve_retest_queue` (with `maxTrade="ON"` for ASI/JPN/HKG/KOR/TWN).
  2. Power Pool alphas (`COMBINED` & `PURE`) -> automatically pre-patch official
     3-section English description via `P119` Gemini API (cached) / deterministic fallback
     (without prematurely stamping `PowerPoolSelected` tag).
  3. Stages all FULL-sim eligible alphas into `brain_candidate_pool` and writes
     `data_persistence/unsubmitted_sweep_report_v3.json`.

Usage:
  python scripts/sweep_all_unsubmitted_alphas_v3.py
  python scripts/sweep_all_unsubmitted_alphas_v3.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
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

from quant_core.io_utils import atomic_write_json

SHARPE_BANDS: tuple[tuple[str, float, float | None], ...] = (
    ("ge_2.0", 2.0, None),
    ("1.5_to_2.0", 1.5, 2.0),
    ("1.2_to_1.5", 1.2, 1.5),
    ("1.0_to_1.2", 1.0, 1.2),
)

ALL_REGIONS: tuple[str, ...] = (
    "USA", "ASI", "GLB", "EUR", "JPN", "IND", "CHN", "KOR", "TWN", "HKG", "GBR", "DEU", "AMR",
)


def _load_dotenv_if_present() -> None:
    from data_persistence.env_loader import load_quant_dotenv

    load_quant_dotenv(ROOT, override=False)


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None or isinstance(v, bool):
        return default
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else default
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
    return (
        len(desc) >= 100
        and "Idea:" in desc
        and "Rationale for data used:" in desc
        and "Rationale for operators used:" in desc
    )


def _is_hard_blocked(checks_map: dict[str, dict[str, Any]], is_pure_pp: bool) -> tuple[bool, str]:
    old_chk = checks_map.get("OLD_SIMULATION")
    if old_chk and str(old_chk.get("result") or "").upper() in ("FAIL", "FAILED", "ERROR", "WARNING", "PENDING"):
        return True, "OLD_SIMULATION"
    ct_chk = checks_map.get("CLUSTER_TEST")
    if ct_chk and str(ct_chk.get("result") or "").upper() == "ERROR":
        return True, "CLUSTER_TEST=ERROR"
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


def sweep_unsubmitted_v3(
    *,
    dry_run: bool = False,
    page_size: int = 100,
    max_pages_per_slice: int = 10,
    patch_pp_desc: bool = True,
) -> dict[str, Any]:
    _load_dotenv_if_present()

    from worldquant_brain.brain_client import BrainClient
    from worldquant_brain.consultant_rules import (
        classify_alpha_submission_track,
        generate_alpha_description_with_gemini_fallback,
        sanitize_v183_regional_settings,
    )
    from worldquant_brain.pre_submission_gate import is_quick_simulation
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    client = BrainClient()
    if getattr(client, "offline_mode", True):
        raise RuntimeError("BrainClient is in offline_mode.")
    if not client.is_authenticated and not client.authenticate():
        raise RuntimeError("WorldQuant BRAIN authentication failed.")

    _default_db = (
        r"C:\quant_envs\state\alpha_vault.db"
        if os.name == "nt"
        else str(Path.home() / ".quant_envs" / "state" / "alpha_vault.db")
    )
    db_p = getattr(client, "_quota_db", lambda: None)() or os.getenv("ALPHA_VAULT_DB_PATH") or _default_db
    page_size = max(1, min(100, int(_safe_float(page_size, 100))))
    max_pages_per_slice = max(1, min(10, int(_safe_float(max_pages_per_slice, 10))))
    retest_engine = ReserveRetestEngine(db_p)

    counts: Counter[str] = Counter()
    by_region: Counter[str] = Counter()
    by_band: Counter[str] = Counter()
    seen_ids: set[str] = set()
    top_samples: list[dict[str, Any]] = []

    for reg_target in ALL_REGIONS:
        for band_name, lo, hi in SHARPE_BANDS:
            offset = 0
            for _ in range(max_pages_per_slice):
                qs_parts = [
                    "status=UNSUBMITTED",
                    f"settings.region={reg_target}",
                    f"is.sharpe>={lo}",
                    f"limit={page_size}",
                    f"offset={offset}",
                    "order=-is.sharpe",
                ]
                if hi is not None:
                    qs_parts.append(f"is.sharpe<{hi}")
                req_url = f"{client.BASE_URL}/users/self/alphas?" + "&".join(qs_parts)

                resp = None
                for attempt in range(4):
                    try:
                        resp = client.session.get(req_url, timeout=30.0)
                    except Exception:
                        resp = None
                        if attempt < 3:
                            time.sleep(min(2.0 * (attempt + 1), 15.0))
                            continue
                        break
                    if resp.status_code == 429:
                        ra = _safe_float(resp.headers.get("Retry-After"), 4.0 * (attempt + 1))
                        time.sleep(min(max(ra, 2.0), 25.0))
                        continue
                    if resp.status_code == 401 and attempt == 0:
                        client.authenticate()
                        continue
                    break

                if resp is None or resp.status_code != 200:
                    counts["slice_api_errors"] += 1
                    break

                try:
                    payload = resp.json() if resp.content else {}
                except ValueError:
                    counts["slice_api_errors"] += 1
                    break
                results = payload.get("results") if isinstance(payload, dict) else []
                if not isinstance(results, list) or not results:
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
                        continue

                    sett = alpha.get("settings") if isinstance(alpha.get("settings"), dict) else {}
                    is_blk = alpha.get("is") if isinstance(alpha.get("is"), dict) else {}
                    sharpe = _safe_float(is_blk.get("sharpe"), 0.0)
                    fitness = _safe_float(is_blk.get("fitness"), 0.0)
                    turnover = _safe_float(is_blk.get("turnover"), 0.0)
                    margin = is_blk.get("margin")
                    returns = _safe_float(is_blk.get("returns"), 0.0)
                    drawdown = _safe_float(is_blk.get("drawdown"), 0.0)
                    region = str(sett.get("region") or reg_target).strip().upper() or reg_target
                    delay = int(_safe_float(sett.get("delay"), 1))
                    if sharpe < 1.0:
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
                        if block_reason == "OLD_SIMULATION" and expr and sharpe >= 1.58 and fitness >= 1.00:
                            counts["OLD_SIMULATION_REQUEUE_FULL"] += 1
                            if not dry_run:
                                try:
                                    full_sett = sanitize_v183_regional_settings({**dict(sett), "simulationMode": "FULL", "testPeriod": "P0Y0M"})
                                    retest_engine.enqueue_job(
                                        expression=expr,
                                        settings=full_sett,
                                        job_type="STAGE2_FULL_PROMOTE",
                                        priority=98.0 if track.startswith("POWER_POOL") else 92.0,
                                        source_alpha_id=aid,
                                    )
                                    counts["old_sim_enqueued_ok"] += 1
                                except Exception as exc:
                                    counts["old_sim_enqueue_errors"] += 1
                                    print(f"[SWEEP_V3_OLD_SIM_ENQUEUE_ERR] {aid}: {exc}", flush=True)
                        else:
                            counts[f"skipped_{block_reason}"] += 1
                        continue

                    if is_quick_simulation(alpha) or "quick simulate" in str(is_blk).lower():
                        counts["QUICK_REQUEUE_FULL_SIM"] += 1
                        if not dry_run and expr:
                            try:
                                full_sett = sanitize_v183_regional_settings({**dict(sett), "simulationMode": "FULL", "testPeriod": "P0Y0M"})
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
                                print(f"[SWEEP_V3_ENQUEUE_ERR] {aid}: {exc}", flush=True)
                        continue

                    if patch_pp_desc and track in ("POWER_POOL_COMBINED", "POWER_POOL_PURE") and expr:
                        if _has_valid_official_desc(alpha):
                            counts["pp_desc_already_ok"] += 1
                        elif dry_run:
                            counts["pp_desc_would_patch"] += 1
                        else:
                            desc_txt = generate_alpha_description_with_gemini_fallback(
                                expr, region=region, delay=delay, track=track, db_path=db_p,
                            )
                            pres = client.patch_alpha_description(aid, desc_txt, tags=None)
                            counts["pp_desc_patched_ok" if pres.get("success") else "pp_desc_patch_failed"] += 1
                            time.sleep(0.12)

                    counts[f"RECOVERED_{track}"] += 1
                    by_region[region] += 1
                    by_band[band_name] += 1
                    if len(top_samples) < 50:
                        top_samples.append(
                            {
                                "alpha_id": aid,
                                "track": track,
                                "region": region,
                                "delay": delay,
                                "sharpe": round(sharpe, 3),
                                "fitness": round(fitness, 3),
                                "turnover": round(turnover, 4),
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
                                source=f"UNSUBMITTED_SWEEP_V3_{track}",
                            )
                            counts["staged_ok"] += 1
                        except Exception as exc:
                            counts["stage_errors"] += 1
                            print(f"[SWEEP_V3_STAGE_ERR] {aid}: {exc}", flush=True)

                offset += len(results)
                if len(results) < page_size:
                    break
                time.sleep(0.20)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "counts": dict(counts),
        "recovered_by_region": dict(by_region),
        "recovered_by_sharpe_band": dict(by_band),
        "top_samples": top_samples,
    }
    out_p = ROOT / "data_persistence" / "unsubmitted_sweep_report_v3.json"
    atomic_write_json(out_p, report, indent=2, ensure_ascii=False)
    print(json.dumps({"status": "OK", "report": str(out_p), "counts": dict(counts), "by_region": dict(by_region), "by_band": dict(by_band)}, ensure_ascii=False))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Segmented 13-region x 4-Sharpe-band UNSUBMITTED sweeper (bypasses offset<=1000 wall).")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-pages-per-slice", type=int, default=10)
    ap.add_argument("--no-patch-pp-desc", action="store_true")
    args = ap.parse_args()
    sweep_unsubmitted_v3(
        dry_run=args.dry_run,
        max_pages_per_slice=max(1, min(args.max_pages_per_slice, 10)),
        patch_pp_desc=not args.no_patch_pp_desc,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
