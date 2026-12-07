#!/usr/bin/env python3
"""
P119 Gemini API Power-Pool Description Engine & Alpha Generation Quality Upgrade
================================================================================
1. worldquant_brain/consultant_rules.py:
   - Add `generate_alpha_description_with_gemini_fallback(...)`:
     * Tier 0: SQLite cache (`alpha_description_cache` keyed by sha256(expression))
       so retested/identical formulas never pay API tokens twice.
     * Tier 1: Gemini REST API (`gemini-2.5-flash` via standard `requests`,
       zero extra SDK dependency) when `GEMINI_API_KEY` / `GOOGLE_API_KEY` is
       present in `.env` / environment, strictly validating exact 3 headers
       (`Idea:`, `Rationale for data used:`, `Rationale for operators used:`)
       and length >= 120 English chars.
     * Tier 2: Seamless deterministic `build_formula_aware_description()`
       fallback whenever API key is absent or network/quota fails.
2. worldquant_brain/submit_api.py:
   - Wire `submit_alpha()` to call `generate_alpha_description_with_gemini_fallback()`
     automatically before `PATCH /alphas/{id}`.
3. worldquant_brain/miner_service.py:
   - Pass active `region` and regional default `universe` into
     `fetch_available_datasets()` & `fetch_dataset_fields()` (L839/L849) so
     non-US regions stop fetching USA-only fields and producing HTTP 400 /
     negative Sharpe waste.
4. worldquant_brain/reserve_retest_engine.py:
   - Block US-only dataset prefixes (e.g., `fnd14_`, `fnd6_`, `anl4_`, `opt8_`)
     from leaking into `RESERVE_10REGION_PORT` non-US jobs.
   - Boost `RESERVE_FULL_RETEST` priority (`+15.0`) above `RESERVE_10REGION_PORT`
     so FULL 10Y retests always drain first.
5. PATCH_REGISTRY.json & tests/test_p119_gemini_desc_and_quality.py.

Idempotent. Safe to run after P116/P118. Never modifies .env or backups.
"""
from __future__ import annotations

import json
import py_compile
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GEMINI_DESC_APPEND = '''

# =============================================================================
# P119_GEMINI_HYBRID_DESCRIPTION_ENGINE
# =============================================================================
def _is_valid_three_part_description(text: str) -> bool:
    t = str(text or "").strip()
    if len(t) < 120:
        return False
    return (
        "Idea:" in t
        and "Rationale for data used:" in t
        and "Rationale for operators used:" in t
    )


def _load_cached_alpha_description(db_path: str | Path | None, expr_hash: str) -> str | None:
    if not db_path:
        return None
    try:
        import sqlite3
        p = Path(db_path)
        if not p.exists():
            return None
        conn = sqlite3.connect(str(p), timeout=5.0)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS alpha_description_cache ("
                "expr_hash TEXT PRIMARY KEY, description TEXT NOT NULL, source TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            row = conn.execute(
                "SELECT description FROM alpha_description_cache WHERE expr_hash = ?",
                (expr_hash,),
            ).fetchone()
            if row and _is_valid_three_part_description(row[0]):
                return str(row[0]).strip()
        finally:
            conn.close()
    except Exception:
        return None
    return None


def _save_cached_alpha_description(db_path: str | Path | None, expr_hash: str, description: str, source: str) -> None:
    if not db_path or not _is_valid_three_part_description(description):
        return
    try:
        import sqlite3
        from datetime import datetime, timezone
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p), timeout=5.0)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS alpha_description_cache ("
                "expr_hash TEXT PRIMARY KEY, description TEXT NOT NULL, source TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO alpha_description_cache (expr_hash, description, source, updated_at) VALUES (?, ?, ?, ?)",
                (expr_hash, description.strip(), source, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        return


def generate_alpha_description_with_gemini_fallback(
    expression: str,
    *,
    region: str = "USA",
    delay: int = 1,
    category: str = "",
    track: str = "POWER_POOL_COMBINED",
    db_path: str | Path | None = None,
    timeout: float = 12.0,
) -> str:
    """P119: Generate high-quality 3-section BRAIN description via Gemini API (cached) with deterministic fallback."""
    import hashlib
    expr = str(expression or "").strip()
    if not expr:
        return build_formula_aware_description(expr, region=region, delay=delay, category=category, track=track)

    expr_hash = hashlib.sha256(f"{region}|{delay}|{expr}".encode("utf-8")).hexdigest()[:32]
    cached = _load_cached_alpha_description(db_path, expr_hash)
    if cached:
        return cached

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    use_gemini = os.getenv("BRAIN_USE_GEMINI_DESC", "true").strip().lower() not in ("0", "false", "no")
    if api_key and use_gemini:
        model = (os.getenv("BRAIN_GEMINI_DESC_MODEL") or "gemini-2.5-flash").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        prompt = (
            "Write a concise, authentic English WorldQuant BRAIN Power Pool Alpha description "
            "for the following FastExpr formula. Output ONLY the exact three sections below "
            "(no markdown fences, no bullet points, total 250-650 characters, naming the exact "
            "data fields and operators used in the formula):\\n\\n"
            "Idea: <economic intuition and market inefficiency captured>\\n\\n"
            "Rationale for data used: <economic meaning of each data field and grouping field>\\n\\n"
            "Rationale for operators used: <functional role of each operator in the formula>\\n\\n"
            f"Region: {region}, Delay: {delay}, Track: {track}\\n"
            f"Formula: {expr}"
        )
        try:
            import requests
            resp = requests.post(
                url,
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.35, "maxOutputTokens": 400},
                },
                timeout=timeout,
            )
            if resp.status_code == 200:
                body = resp.json() if resp.content else {}
                cands = body.get("candidates") if isinstance(body, dict) else []
                if cands and isinstance(cands[0], dict):
                    parts = ((cands[0].get("content") or {}).get("parts") or [])
                    txt = "".join(str(pt.get("text") or "") for pt in parts if isinstance(pt, dict)).strip()
                    txt = txt.replace("```text", "").replace("```", "").strip()
                    if _is_valid_three_part_description(txt):
                        _save_cached_alpha_description(db_path, expr_hash, txt, f"gemini:{model}")
                        return txt
        except Exception:
            pass

    fallback = build_formula_aware_description(
        expr,
        region=region,
        delay=delay,
        category=category,
        track=track,
    )
    _save_cached_alpha_description(db_path, expr_hash, fallback, "deterministic_fallback")
    return fallback
'''


def _patch_consultant_rules(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if "P119_GEMINI_HYBRID_DESCRIPTION_ENGINE" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    src = src.rstrip() + "\n" + GEMINI_DESC_APPEND.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _patch_submit_api(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if "P119_USE_GEMINI_DESC_ENGINE" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    old_call = (
        "                    from worldquant_brain.consultant_rules import build_formula_aware_description\n"
        "                    _desc_text = build_formula_aware_description(\n"
        "                        _eff_expr,\n"
        "                        region=_eff_region,\n"
        "                        delay=_eff_delay,\n"
        "                        category=_eff_cat,\n"
        "                        track=_eff_sub_type,\n"
        "                    )"
    )
    new_call = (
        "                    # P119_USE_GEMINI_DESC_ENGINE: Gemini API (cached) with deterministic fallback\n"
        "                    from worldquant_brain.consultant_rules import generate_alpha_description_with_gemini_fallback\n"
        "                    _desc_text = generate_alpha_description_with_gemini_fallback(\n"
        "                        _eff_expr,\n"
        "                        region=_eff_region,\n"
        "                        delay=_eff_delay,\n"
        "                        category=_eff_cat,\n"
        "                        track=_eff_sub_type,\n"
        "                        db_path=(self._quota_db() if hasattr(self, '_quota_db') else None),\n"
        "                    )"
    )
    if old_call in src:
        src = src.replace(old_call, new_call, 1)
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_miner_service(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    orig = src
    if "P119_REGIONAL_DATASET_DISCOVERY" not in src:
        old_ds = "        discovered = fetch_available_datasets(client)"
        new_ds = (
            "        # P119_REGIONAL_DATASET_DISCOVERY: Pass active region & universe instead of pinning to USA\n"
            "        _disc_reg = str(os.getenv(\"BRAIN_REGION\", \"USA\")).strip().upper() or \"USA\"\n"
            "        _disc_univ = str(os.getenv(\"BRAIN_UNIVERSE\", \"\") or (\"TOP3000\" if _disc_reg in (\"USA\", \"GLB\") else \"TOP1200\")).strip().upper()\n"
            "        try:\n"
            "            discovered = fetch_available_datasets(client, region=_disc_reg, universe=_disc_univ)\n"
            "        except TypeError:\n"
            "            discovered = fetch_available_datasets(client)"
        )
        if old_ds in src:
            src = src.replace(old_ds, new_ds, 1)

        old_fld = "        fields = fetch_dataset_fields(client, ds_id, limit=80)"
        new_fld = (
            "        _fld_reg = str(os.getenv(\"BRAIN_REGION\", \"USA\")).strip().upper() or \"USA\"\n"
            "        _fld_univ = str(os.getenv(\"BRAIN_UNIVERSE\", \"\") or (\"TOP3000\" if _fld_reg in (\"USA\", \"GLB\") else \"TOP1200\")).strip().upper()\n"
            "        try:\n"
            "            fields = fetch_dataset_fields(client, ds_id, region=_fld_reg, universe=_fld_univ, limit=80)\n"
            "        except TypeError:\n"
            "            fields = fetch_dataset_fields(client, ds_id, limit=80)"
        )
        if old_fld in src:
            src = src.replace(old_fld, new_fld, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_reserve_retest(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    orig = src
    if "P119_RETEST_PRIORITY_AND_US_FIELD_GUARD" not in src:
        old_p = "            prio = round(float(r.get(\"fitness\") or 0.0) * 1.5 + float(r.get(\"sharpe\") or 0.0) + 10.0, 4)"
        new_p = "            # P119_RETEST_PRIORITY_AND_US_FIELD_GUARD: FULL retests always outrank QUICK port probes\n            prio = round(float(r.get(\"fitness\") or 0.0) * 1.5 + float(r.get(\"sharpe\") or 0.0) + 15.0, 4)"
        if old_p in src:
            src = src.replace(old_p, new_p, 1)

        old_port = (
            "        for r in list(reserve_alphas)[:max_port_sources]:\n"
            "            expr = str(r.get(\"expression\") or \"\").strip()\n"
            "            if not expr:\n"
            "                continue"
        )
        new_port = (
            "        _US_ONLY_PREFIXES = (\"fnd14_\", \"fnd6_\", \"anl4_\", \"news12_\", \"opt8_\", \"opt9_\", \"snt_\", \"socialmedia\")\n"
            "        for r in list(reserve_alphas)[:max_port_sources]:\n"
            "            expr = str(r.get(\"expression\") or \"\").strip()\n"
            "            if not expr or any(p in expr.lower() for p in _US_ONLY_PREFIXES):\n"
            "                continue"
        )
        if old_port in src:
            src = src.replace(old_port, new_port, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _update_registry() -> None:
    rp = ROOT / "PATCH_REGISTRY.json"
    if rp.exists():
        try:
            reg = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            reg = {}
    else:
        reg = {"schema_version": 1}
    reg["head_applied_patch"] = "P119"
    reg["next_patch_id"] = max(120, int(reg.get("next_patch_id") or 120))
    reg["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rp.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


TEST_P119 = '''"""P119 tests: Gemini hybrid Power Pool description engine (cached + fallback) & quality guards."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from worldquant_brain.consultant_rules import (
    _is_valid_three_part_description,
    generate_alpha_description_with_gemini_fallback,
)


def test_p119_deterministic_fallback_when_no_gemini_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    db_p = tmp_path / "desc_cache.db"
    expr = "Group_rank(ts_rank(anl4_afv4_eps_high / cap, 60), industry)"
    desc = generate_alpha_description_with_gemini_fallback(expr, region="USA", delay=1, db_path=db_p)
    assert _is_valid_three_part_description(desc)
    assert "anl4_afv4_eps_high" in desc


def test_p119_gemini_api_used_and_cached_when_key_present(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    db_p = tmp_path / "desc_cache.db"
    expr = "rank(ts_delta(close / cap, 5))"
    fake_text = (
        "Idea: Captures short-term mean reversion in inverse equity price scaled by market capitalization.\\n\\n"
        "Rationale for data used: close and cap jointly reflect valuation-scaled price dislocations across equities.\\n\\n"
        "Rationale for operators used: ts_delta(..., 5) isolates weekly shocks and rank() removes cross-sectional outliers."
    )
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.content = b"{}"
    fake_resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": fake_text}]}}]}

    with patch("requests.post", return_value=fake_resp) as mock_post:
        d1 = generate_alpha_description_with_gemini_fallback(expr, region="JPN", delay=1, db_path=db_p)
        d2 = generate_alpha_description_with_gemini_fallback(expr, region="JPN", delay=1, db_path=db_p)
        assert d1 == fake_text
        assert d2 == fake_text
        assert mock_post.call_count == 1  # Second call served from SQLite cache!
'''


def main() -> int:
    summary = {
        "consultant_rules": _patch_consultant_rules(ROOT / "worldquant_brain" / "consultant_rules.py"),
        "submit_api": _patch_submit_api(ROOT / "worldquant_brain" / "submit_api.py"),
        "miner_service": _patch_miner_service(ROOT / "worldquant_brain" / "miner_service.py"),
        "reserve_retest_engine": _patch_reserve_retest(ROOT / "worldquant_brain" / "reserve_retest_engine.py"),
    }
    _update_registry()
    tp = ROOT / "tests" / "test_p119_gemini_desc_and_quality.py"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(TEST_P119, encoding="utf-8")
    py_compile.compile(str(tp), doraise=True)
    print("[P119] OK:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
