#!/usr/bin/env python3
"""Read-only diagnostics for WorldQuant BRAIN Alpha submission/elite rate and Crypto PnL/model freshness."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

_P429_BRAIN_ELITE_DIAGNOSTICS = True


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _age_days(iso_ts: str | None, now_utc: datetime | None = None) -> float | None:
    raw = str(iso_ts or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ref = now_utc or datetime.now(timezone.utc)
        return round((ref - dt.astimezone(timezone.utc)).total_seconds() / 86400.0, 2)
    except Exception:
        return None


def build_diagnostics_report(root: Path, now_utc: datetime | None = None) -> dict[str, Any]:
    dp = Path(root).resolve() / "data_persistence"
    pending = _load_json(dp / "brain_pending_status.json")
    failed = _load_json(dp / "failed_checks_feedback.json")
    pnl = _load_json(dp / "crypto_pnl_status.json")

    miner = pending.get("miner_stats") if isinstance(pending.get("miner_stats"), dict) else {}
    completed = int(miner.get("completed") or 0)
    accepted = int(miner.get("accepted") or 0)
    submitted = int(miner.get("submitted") or 0)
    seeds_promoted = int(miner.get("seeds_promoted") or 0)
    pending_alphas = pending.get("pending_alphas") if isinstance(pending.get("pending_alphas"), list) else []
    elite_pending = [
        a for a in pending_alphas
        if isinstance(a, dict)
        and float(a.get("sharpe") or 0.0) >= 2.0
        and float(a.get("fitness") or 0.0) >= 1.5
    ]

    recent_failures = failed.get("recent_failures") if isinstance(failed.get("recent_failures"), list) else []
    failure_counts = failed.get("failure_code_counts") if isinstance(failed.get("failure_code_counts"), dict) else {}
    prod_corr_count = int(failure_counts.get("PROD_CORRELATION") or 0)
    region_failures = Counter(str(x.get("region") or "UNKNOWN").upper() for x in recent_failures if isinstance(x, dict))
    usa_fail_share = round(region_failures.get("USA", 0) / len(recent_failures), 4) if recent_failures else 0.0
    prod_corr_share = round(prod_corr_count / len(recent_failures), 4) if recent_failures else 0.0

    sqlite_info = pnl.get("sqlite") if isinstance(pnl.get("sqlite"), dict) else {}
    exchange_info = pnl.get("exchange") if isinstance(pnl.get("exchange"), dict) else {}
    models_info = pnl.get("models") if isinstance(pnl.get("models"), dict) else {}
    lgbm_info = models_info.get("crypto_lgbm") if isinstance(models_info.get("crypto_lgbm"), dict) else {}
    lgbm_archived = str(lgbm_info.get("deployment_stage") or "").strip().upper() == "ARCHIVED"
    lgbm_age = _age_days(lgbm_info.get("trained_at"), now_utc=now_utc)

    return {
        "ok": True,
        "brain": {
            "completed": completed,
            "seeds_promoted": seeds_promoted,
            "accepted": accepted,
            "submitted_session": submitted,
            "acceptance_rate_pct": round(100.0 * accepted / completed, 2) if completed > 0 else 0.0,
            "pending_count": len(pending_alphas),
            "elite_pending_count": len(elite_pending),
            "elite_pending_rate_pct": round(100.0 * len(elite_pending) / len(pending_alphas), 2) if pending_alphas else 0.0,
            "recent_failures_count": len(recent_failures),
            "prod_corr_failure_share": prod_corr_share,
            "usa_failure_share": usa_fail_share,
            "top_failure_codes": sorted(
                ((str(k), int(v)) for k, v in failure_counts.items()),
                key=lambda kv: -kv[1],
            )[:6],
        },
        "crypto": {
            "trading_mode": pnl.get("trading_mode"),
            "total_equity_usdt": exchange_info.get("total_equity_usdt"),
            "unrealized_pnl_usdt": exchange_info.get("unrealized_pnl_usdt"),
            "realized_pnl_usdt": sqlite_info.get("realized_pnl_usdt"),
            "win_rate_pct": sqlite_info.get("win_rate_pct"),
            "total_closes": sqlite_info.get("total_closes"),
            "total_fees_usdt": sqlite_info.get("total_fees_usdt"),
            "lgbm_archived": lgbm_archived,
            "lgbm_age_days": lgbm_age,
            "lgbm_stale_over_3d": False if lgbm_archived else bool(lgbm_age is None or lgbm_age >= 3.0),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BRAIN Alpha elite rate and Crypto PnL diagnostics")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args(argv)
    report = build_diagnostics_report(args.root)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
