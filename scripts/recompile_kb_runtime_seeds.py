from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import argparse
import gzip
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from scripts.kb_pipeline import _is_clean_executable_formula

EXPERT_GAP_USA_D0_SEEDS: list[dict[str, Any]] = [
    {
        "id": "P394_USA_D0_PV_01",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 0,
        "category": "pv",
        "neutralization": "SUBINDUSTRY",
        "decay": 4,
        "truncation": 0.05,
        "expression": "hump(group_neutralize(vector_neut(vector_neut(winsorize(rank(ts_zscore((vwap - close) / (high - low + 0.0001), 20)), std=3.0), rank(ts_mean(returns, 20))), rank(ts_std_dev(returns, 20))), subindustry), hump=0.008)",
        "source": "P394_EXPERT_GAP_D0",
    },
    {
        "id": "P394_USA_D0_PV_02",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 0,
        "category": "pv",
        "neutralization": "INDUSTRY",
        "decay": 4,
        "truncation": 0.05,
        "expression": "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(rank(-ts_skewness(returns, 20)), std=3.0), rank(log(cap + 1.0))), industry), lambda_min=0, lambda_max=1, target_tvr=0.14)",
        "source": "P394_EXPERT_GAP_D0",
    },
    {
        "id": "P394_USA_D0_PV_03",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 0,
        "category": "pv",
        "neutralization": "SUBINDUSTRY",
        "decay": 4,
        "truncation": 0.05,
        "expression": "hump(group_neutralize(vector_neut(winsorize(rank(ts_corr(rank(volume), rank(close - open), 10)), std=3.0), rank(returns)), subindustry), hump=0.008)",
        "source": "P394_EXPERT_GAP_D0",
    },
    {
        "id": "P394_USA_D0_FND_01",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 0,
        "category": "fundamental",
        "neutralization": "SUBINDUSTRY",
        "decay": 6,
        "truncation": 0.05,
        "expression": "hump(group_neutralize(vector_neut(vector_neut(winsorize(group_rank(ts_zscore(ts_backfill(cashflow_op, 60) / (abs(ts_backfill(fnd6_at, 60)) + 1.0), 63), subindustry), std=3.0), rank(ts_mean(returns, 20))), rank(cap)), subindustry), hump=0.008)",
        "source": "P394_EXPERT_GAP_D0",
    },
    {
        "id": "P394_USA_D0_FND_02",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 0,
        "category": "fundamental",
        "neutralization": "INDUSTRY",
        "decay": 6,
        "truncation": 0.05,
        "expression": "ts_target_tvr_decay(group_neutralize(vector_neut(winsorize(group_rank(ts_rank(ts_backfill(fnd6_ebitda, 60) / (abs(ts_backfill(fnd6_sale, 60)) + 1.0), 63), subindustry), std=3.0), rank(returns)), industry), lambda_min=0, lambda_max=1, target_tvr=0.12)",
        "source": "P394_EXPERT_GAP_D0",
    },
    {
        "id": "P394_USA_D0_FND_03",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 0,
        "category": "fundamental",
        "neutralization": "SUBINDUSTRY",
        "decay": 6,
        "truncation": 0.05,
        "expression": "hump(group_neutralize(vector_neut(winsorize(group_rank(-ts_delta(ts_backfill(fnd6_invt, 60) / (abs(ts_backfill(fnd6_cogs, 60)) + 1.0), 63), subindustry), std=3.0), rank(ts_std_dev(returns, 20))), subindustry), hump=0.008)",
        "source": "P394_EXPERT_GAP_D0",
    },
]

_EXPR_RE = re.compile(r"(?:group_rank|group_neutralize|ts_rank|ts_zscore|vector_neut|trade_when|hump|rank)\([^\n]{12,260}\)")


def _extract_expressions_from_obj(obj: Any, *, source_name: str, limit: int = 300) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _walk(node: Any) -> None:
        if len(found) >= limit:
            return
        if isinstance(node, dict):
            expr_val = node.get("expression") or node.get("formula") or node.get("regular")
            if isinstance(expr_val, str):
                cleaned = " ".join(expr_val.split()).strip()
                if 15 <= len(cleaned) <= 320 and "(" in cleaned and ")" in cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    found.append(
                        {
                            "region": str(node.get("region") or "USA").strip().upper() or "USA",
                            "universe": str(node.get("universe") or "TOP3000").strip().upper() or "TOP3000",
                            "delay": int(node.get("delay") if node.get("delay") is not None else 1),
                            "category": str(node.get("category") or "other").strip().lower() or "other",
                            "expression": cleaned,
                            "source": source_name,
                        }
                    )
            for v in node.values():
                if len(found) >= limit:
                    break
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                if len(found) >= limit:
                    break
                _walk(item)
        elif isinstance(node, str) and len(node) >= 20:
            for m in _EXPR_RE.findall(node):
                cleaned = " ".join(m.split()).strip()
                if cleaned.count("(") == cleaned.count(")") and cleaned not in seen:
                    seen.add(cleaned)
                    found.append(
                        {
                            "region": "USA",
                            "universe": "TOP3000",
                            "delay": 1,
                            "category": "kb_extracted",
                            "expression": cleaned,
                            "source": source_name,
                        }
                    )
                    if len(found) >= limit:
                        break

    _walk(obj)
    return found


def recompile_kb_runtime_seeds(root: Path) -> dict[str, Any]:
    out_path = root / "data_persistence" / "kb_runtime_seeds.json"
    existing_seeds: list[dict[str, Any]] = []
    if out_path.is_file():
        try:
            raw_prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(raw_prev, list):
                existing_seeds = [x for x in raw_prev if isinstance(x, dict)]
            elif isinstance(raw_prev, dict):
                prev_list = raw_prev.get("seeds") or raw_prev.get("templates") or []
                if isinstance(prev_list, list):
                    existing_seeds = [x for x in prev_list if isinstance(x, dict)]
        except Exception:
            existing_seeds = []

    merged: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _add(item: dict[str, Any]) -> None:
        expr = " ".join(str(item.get("expression") or "").split()).strip()
        if not expr:
            return
        ok_clean, _ = _is_clean_executable_formula(expr)
        if not ok_clean:
            return
        reg = str(item.get("region") or "USA").strip().upper() or "USA"
        dly = int(item.get("delay") if item.get("delay") is not None else 1)
        key = (reg, dly, expr)
        if key in seen_keys:
            return
        seen_keys.add(key)
        entry = dict(item)
        entry["region"] = reg
        entry["delay"] = dly
        entry["expression"] = expr
        if not entry.get("op_count"):
            _ops = re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", expr)
            entry["op_count"] = max(1, len(_ops))
            if "power_pool_op_ok" not in entry:
                _cnt = sum(1 for o in _ops if o.lower() not in ("ts_backfill", "group_backfill", "vec_avg", "vec_sum"))
                entry["power_pool_op_ok"] = _cnt <= 8
        merged.append(entry)

    for s in EXPERT_GAP_USA_D0_SEEDS:
        _add(s)

    try:
        from worldquant_brain.alpha_factory_v2 import USA_D0_FUND_TEMPLATES, USA_D0_PV_TEMPLATES

        for cat_name, tmpl_list in (("pv", USA_D0_PV_TEMPLATES), ("fundamental", USA_D0_FUND_TEMPLATES)):
            for tid, texpr in tmpl_list:
                if "{x}" not in texpr:
                    _add({"id": tid, "region": "USA", "universe": "TOP3000", "delay": 0, "category": cat_name, "expression": texpr, "source": "AFV2_USA_D0"})
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at recompile_kb_runtime_seeds.py:%d: %s", type(_srm_exc).__name__, 205, _srm_exc)

    sources_scanned: list[str] = []
    kb_candidates = sorted(
        list(root.glob("**/worldquant_brain_kb_v*.json"))
        + list(root.glob("**/brain_knowledge_base_v*.json"))
        + list(root.glob("BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v*.json.gz"))
        + list(root.glob("BRAIN_官方知識庫與研究紀錄/survey_consolidated_latest.json.gz"))
    )
    for fp in kb_candidates[:12]:
        try:
            if fp.suffix == ".gz":
                with gzip.open(fp, "rt", encoding="utf-8", errors="ignore") as gf:
                    data = json.load(gf)
            else:
                data = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
            extracted = _extract_expressions_from_obj(data, source_name=fp.name, limit=250)
            for item in extracted:
                _add(item)
            sources_scanned.append(fp.name)
        except Exception:
            continue

    for prev in existing_seeds:
        _add(prev)

    payload = {
        "schema_version": "p394_kb_runtime_seeds_v1",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources_scanned": sources_scanned,
        "usa_d0_seed_count": sum(1 for x in merged if x.get("region") == "USA" and int(x.get("delay", 1)) == 0),
        "total_seeds": len(merged),
        "seeds": merged,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return {
        "output_path": str(out_path),
        "total_seeds": len(merged),
        "usa_d0_seed_count": payload["usa_d0_seed_count"],
        "sources_scanned": sources_scanned,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    summary = recompile_kb_runtime_seeds(Path(args.root).resolve())
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
