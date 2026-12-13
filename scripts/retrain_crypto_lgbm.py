#!/usr/bin/env python3
"""CLI runner to retrain SHADOW-only crypto_lgbm weights when stale (>7 days)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.ml_trainer import crypto_lgbm_is_stale, retrain_crypto_lgbm_shadow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrain SHADOW crypto_lgbm model")
    parser.add_argument("--if-stale", action="store_true", help="Skip if manifest is fresher than --max-age-days")
    parser.add_argument("--max-age-days", type=float, default=7.0)
    parser.add_argument("--refresh", action="store_true", help="Attempt live exchange fetch before cache fallback")
    args = parser.parse_args(argv)

    mf = ROOT / "data_persistence" / "models" / "crypto_lgbm_manifest.json"
    if args.if_stale and not crypto_lgbm_is_stale(mf, max_age_days=args.max_age_days):
        print(json.dumps({"ok": True, "skipped": True, "reason": "model_fresh"}))
        return 0

    res = retrain_crypto_lgbm_shadow(root=ROOT, refresh_from_exchange=bool(args.refresh))
    if not res.get("ok"):
        print(json.dumps(res, ensure_ascii=False))
        return 1
    out = {
        "ok": True,
        "trained_at": res["manifest"].get("trained_at"),
        "deployment_stage": res["manifest"].get("deployment_stage"),
        "approved_for_order_entry": res["manifest"].get("approved_for_order_entry"),
        "oos_metrics": res["manifest"].get("oos_metrics"),
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
