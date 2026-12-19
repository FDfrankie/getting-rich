#!/usr/bin/env python3
"""CLI runner to retrain SHADOW-only crypto_lgbm weights when stale (>7 days)."""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.ml_trainer import crypto_lgbm_is_stale, retrain_crypto_lgbm_shadow


_P388_MARKER = "p388_crypto_scripts_input_and_json_guard"
_P428_RETRAIN_CADENCE_3D = True


def _sanitize_json(obj: Any) -> Any:
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            obj = obj.item()
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at retrain_crypto_lgbm.py:%d: %s", type(_srm_exc).__name__, 29, _srm_exc)
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")
    if hasattr(obj, "isoformat") and callable(getattr(obj, "isoformat")):
        try:
            return obj.isoformat()
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at retrain_crypto_lgbm.py:%d: %s", type(_srm_exc).__name__, 40, _srm_exc)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrain SHADOW crypto_lgbm model")
    parser.add_argument("--if-stale", action="store_true", help="Skip if manifest is fresher than --max-age-days")
    parser.add_argument("--max-age-days", type=float, default=3.0)
    parser.add_argument("--refresh", action="store_true", help="Attempt live exchange fetch before cache fallback")
    parser.add_argument("--root", type=Path, default=ROOT, help="Override project root directory")
    args = parser.parse_args(argv)

    if isinstance(args.max_age_days, bool) or not math.isfinite(args.max_age_days) or args.max_age_days <= 0:
        print(json.dumps({"ok": False, "error": "invalid_max_age_days"}, ensure_ascii=False, allow_nan=False), file=sys.stderr)
        return 2

    target_root = Path(args.root).resolve()
    mf = target_root / "data_persistence" / "models" / "crypto_lgbm_manifest.json"
    try:
        if args.if_stale and not crypto_lgbm_is_stale(mf, max_age_days=args.max_age_days):
            print(json.dumps({"ok": True, "skipped": True, "reason": "model_fresh"}, allow_nan=False))
            return 0
        res = retrain_crypto_lgbm_shadow(root=target_root, refresh_from_exchange=bool(args.refresh))
    except Exception as exc:
        print(
            json.dumps(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 1
    if not isinstance(res, dict) or not res.get("ok"):
        print(json.dumps(_sanitize_json(res if isinstance(res, dict) else {"ok": False, "raw": res}), ensure_ascii=False, allow_nan=False))
        return 1
    manifest = res.get("manifest") if isinstance(res.get("manifest"), dict) else {}
    out = {
        "ok": True,
        "trained_at": manifest.get("trained_at"),
        "deployment_stage": manifest.get("deployment_stage"),
        "approved_for_order_entry": manifest.get("approved_for_order_entry"),
        "oos_metrics": manifest.get("oos_metrics"),
    }
    print(json.dumps(_sanitize_json(out), ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
