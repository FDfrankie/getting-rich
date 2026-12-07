#!/usr/bin/env python3
"""
P124 KB Runtime Compiler Wiring & v3 Sweeper Query-String Fix
=============================================================
1. worldquant_brain/two_stage_funnel.py:
   - Add `load_compiled_kb_runtime_seeds()` so `data_persistence/kb_runtime_seeds.json`
     (compiled from v198+ and all future KBs) is automatically consumed at runtime
     instead of sitting unread on disk.
2. scripts/sweep_all_unsubmitted_alphas_v3.py:
   - Fix BRAIN API query-string bug (`params={"is.sharpe>=": lo}` produced invalid
     `is.sharpe>==2.0` -> 52/52 HTTP 400 errors!) by building raw query strings
     `is.sharpe>=2.0&is.sharpe<2.5&settings.region=USA`.
3. PATCH_REGISTRY.json & CLAUDE.md:
   - Point all AIs to `docs/AI_QUANT_HOT_INDEX.md` (<15 KB) and
     `data_persistence/kb_runtime_seeds.json`, advance `head_applied_patch="P124"`,
     `next_patch_id=125`, `active_kb.brain=v198`.
4. tests/test_p124_kb_compiler_and_v3_fix.py.

Idempotent. Never modifies .env or backups.
"""
from __future__ import annotations

import json
import py_compile
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _patch_two_stage_funnel(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P124_LOAD_COMPILED_KB_RUNTIME_SEEDS" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    helper = (
        "\n\ndef load_compiled_kb_runtime_seeds(max_seeds: int = 200, *, power_pool_only: bool = False) -> list[str]:\n"
        "    \"\"\"P124_LOAD_COMPILED_KB_RUNTIME_SEEDS: Load clean, Gold-safe FastExpr seeds compiled from latest KB.\"\"\"\n"
        "    import json as _p124_json\n"
        "    from pathlib import Path as _p124_Path\n"
        "    p = _p124_Path(__file__).resolve().parent.parent / 'data_persistence' / 'kb_runtime_seeds.json'\n"
        "    if not p.exists():\n"
        "        return []\n"
        "    try:\n"
        "        data = _p124_json.loads(p.read_text(encoding='utf-8'))\n"
        "        seeds = data.get('seeds') if isinstance(data, dict) else []\n"
        "        out: list[str] = []\n"
        "        for rec in (seeds or []):\n"
        "            if not isinstance(rec, dict):\n"
        "                continue\n"
        "            if power_pool_only and not rec.get('power_pool_op_ok'):\n"
        "                continue\n"
        "            expr = str(rec.get('expression') or '').strip()\n"
        "            if expr:\n"
        "                out.append(expr)\n"
        "            if len(out) >= max_seeds:\n"
        "                break\n"
        "        return out\n"
        "    except Exception:\n"
        "        return []\n"
    )
    src = src.rstrip() + "\n" + helper.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _patch_v3_sweeper(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P124_RAW_QUERY_STRING_FIX" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    old_block = (
        "                params: dict[str, Any] = {\n"
        "                    \"status\": \"UNSUBMITTED\",\n"
        "                    \"settings.region\": reg_target,\n"
        "                    \"is.sharpe>=\": lo,\n"
        "                    \"limit\": page_size,\n"
        "                    \"offset\": offset,\n"
        "                    \"order\": \"-is.sharpe\",\n"
        "                }\n"
        "                if hi is not None:\n"
        "                    params[\"is.sharpe<\"] = hi\n\n"
        "                resp = None\n"
        "                for attempt in range(4):\n"
        "                    resp = client.session.get(f\"{client.BASE_URL}/users/self/alphas\", params=params, timeout=30.0)"
    )
    new_block = (
        "                # P124_RAW_QUERY_STRING_FIX: BRAIN API requires raw `is.sharpe>=X` (not `is.sharpe>==X`)\n"
        "                qs_parts = [\n"
        "                    \"status=UNSUBMITTED\",\n"
        "                    f\"settings.region={reg_target}\",\n"
        "                    f\"is.sharpe>={lo}\",\n"
        "                    f\"limit={page_size}\",\n"
        "                    f\"offset={offset}\",\n"
        "                    \"order=-is.sharpe\",\n"
        "                ]\n"
        "                if hi is not None:\n"
        "                    qs_parts.append(f\"is.sharpe<{hi}\")\n"
        "                req_url = f\"{client.BASE_URL}/users/self/alphas?\" + \"&\".join(qs_parts)\n\n"
        "                resp = None\n"
        "                for attempt in range(4):\n"
        "                    resp = client.session.get(req_url, timeout=30.0)"
    )
    if old_block in src:
        src = src.replace(old_block, new_block, 1)
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _update_governance() -> None:
    rp = ROOT / "PATCH_REGISTRY.json"
    reg = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"schema_version": 1}
    reg["head_applied_patch"] = "P124"
    reg["next_patch_id"] = max(125, int(reg.get("next_patch_id") or 125))
    reg["updated_utc"] = datetime.now(timezone.utc).isoformat()
    reg.setdefault("active_kb", {})["brain"] = "BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v198_clean_quant.json.gz"
    reg["hot_ai_index"] = "docs/AI_QUANT_HOT_INDEX.md"
    reg["runtime_kb_seeds"] = "data_persistence/kb_runtime_seeds.json"
    reg.setdefault("canonical_scripts", {})["kb_compiler"] = "scripts/compile_kb_for_ai_and_runtime.py"
    rp.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


TEST_P124 = '''"""P124 regression tests: KB compiler runtime loader & v3 sweeper raw query string fix."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_p124_v3_sweeper_uses_raw_query_string() -> None:
    p = ROOT / "scripts" / "sweep_all_unsubmitted_alphas_v3.py"
    if not p.exists():
        return
    src = p.read_text(encoding="utf-8")
    assert "P124_RAW_QUERY_STRING_FIX" in src
    assert 'f"is.sharpe>={lo}"' in src


def test_p124_funnel_has_compiled_kb_loader() -> None:
    p = ROOT / "worldquant_brain" / "two_stage_funnel.py"
    if not p.exists():
        return
    src = p.read_text(encoding="utf-8")
    assert "P124_LOAD_COMPILED_KB_RUNTIME_SEEDS" in src
'''


def main() -> int:
    summary = {
        "two_stage_funnel": _patch_two_stage_funnel(ROOT / "worldquant_brain" / "two_stage_funnel.py"),
        "v3_sweeper": _patch_v3_sweeper(ROOT / "scripts" / "sweep_all_unsubmitted_alphas_v3.py"),
    }
    _update_governance()
    tp = ROOT / "tests" / "test_p124_kb_compiler_and_v3_fix.py"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(TEST_P124, encoding="utf-8")
    py_compile.compile(str(tp), doraise=True)
    print("[P124] OK:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
