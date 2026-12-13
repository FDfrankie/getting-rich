#!/usr/bin/env python3
"""Fetch and audit recent simulated alphas directly from WorldQuant BRAIN platform API."""
from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.brain_client import BrainClient


def main() -> int:
    try:
        raw_limit = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    except ValueError:
        print(f"[ERROR] Invalid limit argument: {sys.argv[1]!r}", file=sys.stderr)
        return 2
    limit = max(1, min(raw_limit, 500))
    client = BrainClient()
    if not client._load_persisted_cookies() and not client.is_authenticated:
        print("[ERROR] Not authenticated to WorldQuant BRAIN. Please refresh brain_session_cookies.json.")
        return 1

    url = f"{client.BASE_URL}/users/self/alphas?limit={limit}&offset=0&order=-dateCreated"
    resp = client.session.get(url, timeout=30)
    if resp.status_code != 200:
        print(f"[ERROR] HTTP {resp.status_code}: {resp.text[:300]}")
        return 1

    try:
        payload = resp.json() or {}
    except ValueError as exc:
        print(f"[ERROR] Non-JSON response from BRAIN API: {exc}", file=sys.stderr)
        return 1
    results = payload.get("results") or []
    print(f"=== WorldQuant BRAIN Recent {len(results)} Alphas ===")
    by_region: Counter[str] = Counter()
    neg_by_region: Counter[str] = Counter()
    severe_neg_by_region: Counter[str] = Counter()
    pos_by_region: Counter[str] = Counter()

    for idx, item in enumerate(results, 1):
        aid = item.get("id")
        sett = item.get("settings") or {}
        reg = str(sett.get("region") or "?")
        mode = str(sett.get("simulationMode") or "?")
        is_m = item.get("is") or {}
        sh = is_m.get("sharpe")
        fit = is_m.get("fitness")
        to = is_m.get("turnover")
        code = str((item.get("regular") or {}).get("code") or "").replace("\n", " ")[:75]
        by_region[reg] += 1
        if isinstance(sh, (int, float)) and not isinstance(sh, bool) and math.isfinite(sh):
            if sh > 0:
                pos_by_region[reg] += 1
            if sh < 0:
                neg_by_region[reg] += 1
            if sh <= -2.0:
                severe_neg_by_region[reg] += 1
        if idx <= 25:
            print(f"{idx:2d}. {aid} | {reg:3s} | {mode:5s} | Sh={sh} | Fit={fit} | TO={to} | {code}")

    print("\n=== Summary by Region ===")
    for reg, cnt in by_region.most_common():
        print(
            f"  {reg:3s}: total={cnt:3d} | pos(Sh>0)={pos_by_region[reg]:3d} | "
            f"neg(Sh<0)={neg_by_region[reg]:3d} | severe(Sh<=-2)={severe_neg_by_region[reg]:3d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
