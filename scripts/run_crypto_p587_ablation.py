from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from crypto_trading.research_frontier_p587 import run_p587_ablation


def main() -> int:
    parser = argparse.ArgumentParser(description="P587 Crypto Non-Traditional R&D Frontier & Keep-or-Revert Gate")
    parser.add_argument("--windows", nargs="+", type=int, default=[2000, 3500, 4494])
    parser.add_argument("--fee-rt-bps", type=float, default=14.0)
    parser.add_argument("--out", default=str(ROOT / "data_persistence" / "crypto_p587_frontier_ablation.json"))
    args = parser.parse_args()
    rep = run_p587_ablation(
        windows=tuple(args.windows),
        fee_rt_bps=float(args.fee_rt_bps),
        out_path=pathlib.Path(args.out),
    )
    summary = {
        "ok": True,
        "out": args.out,
        "strict_causality_verified": rep.get("strict_causality_verified"),
        "overall_verdict": rep.get("overall_verdict"),
        "strict_winners": rep.get("strict_winners"),
        "keep_vs_revert_table": rep.get("keep_vs_revert_table"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
