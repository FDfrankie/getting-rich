from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.digital_twin import build_digital_twin_report


def main() -> int:
    parser = argparse.ArgumentParser(description="P587 Crypto Live-vs-Backtest Digital Twin")
    parser.add_argument("--since-utc", default="2026-12-23T00:00:00Z")
    parser.add_argument("--out", default=str(ROOT / "data_persistence" / "crypto_digital_twin_report.json"))
    args = parser.parse_args()
    rep = build_digital_twin_report(since_utc=args.since_utc, out_path=pathlib.Path(args.out))
    eq_rec = rep.get("equity_reconciliation") or {}
    five = rep.get("five_drift_components") or {}
    summary = {
        "ok": True,
        "out": args.out,
        "live_cycle": (rep.get("heartbeat_snapshot") or {}).get("cycle"),
        "live_overlap_pnl_usdt": eq_rec.get("live_overlap_pnl_usdt"),
        "offline_ideal_pnl_usdt": eq_rec.get("offline_ideal_pnl_usdt"),
        "total_drift_usdt": eq_rec.get("total_live_minus_ideal_drift_usdt"),
        "components_usdt": {k: (v or {}).get("usdt") for k, v in five.items()},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
