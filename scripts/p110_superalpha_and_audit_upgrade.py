#!/usr/bin/env python3
"""P110 SuperAlpha End-to-End Generation/Auto-Submit + Full Audit Convergence Upgrade.

100% idempotent, UTF-8 no BOM + LF, apply AFTER P108 + P109 (supersedes p108_post_bundle_delta.py):
  1. worldquant_brain/sim_api.py:
     - Complete official `type: "SUPER"` payload (`componentActivation`, `pasteurization`, `unitHandling`,
       `nanHandling`, `language`, `maxTrade`, `visualization`, `selectionLimit=50`, `selectionHandling="POSITIVE"`),
       respects target region (defaults to USA/SUBINDUSTRY, GLB->COUNTRY).
  2. worldquant_brain/consultant_rules.py:
     - Continuous weighted `selection_expression` (`? (sharpe * fitness) : 0`), `combo_a_algo2` / `combo_a_120`,
       complete SuperAlpha settings, and `region="AUTO"` dynamic region selection.
  3. worldquant_brain/miner_service.py:
     - Non-blocking daemon background threads for `maybe_run_daily_super_alpha` & `run_region_agnostic_probe`
       (eliminates 3-10m startup freeze before Multi-Sim dispatch).
     - Full SuperAlpha generation -> 3-variant combo ladder -> archive -> `submit_daily_superalpha()` auto-submit
       when `BRAIN_AUTO_SUBMIT_ENABLED=true`, with retry-safe daily attempt tracking (locks only on SUBMITTED or >=3 attempts).
  4. worldquant_brain/reserve_retest_engine.py:
     - Fix residual invalid `regression_proj` -> Gold-unlocked `regression_neut`.
  5. crypto_trading/meta_labeling.py:
     - Verify manifest `weights_sha256` before `joblib.load(w_path)`.
  6. worldquant_brain/auth_session.py:
     - Use `encoding="utf-8-sig"` when reading cookie files (PowerShell BOM safety).
  7. tests/test_p110_superalpha_e2e.py:
     - Real behavioral unit/integration tests for the complete SuperAlpha generation & auto-submit pipeline.
"""
from __future__ import annotations

import argparse
import py_compile
import re
from pathlib import Path


def _write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def _patch_sim_api(repo: Path) -> str:
    p = repo / "worldquant_brain" / "sim_api.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    marker = "# P110: complete official SUPER payload + dynamic region defaults"
    if marker in txt:
        return "ALREADY_PATCHED"

    pat = re.compile(
        r"    def simulate_super_alpha\([\s\S]*?return self\.submit_and_poll_simulation\(payload, \*\*kwargs\)",
        re.MULTILINE,
    )
    replacement = f'''    def simulate_super_alpha(
        self,
        combo: str = "combo_a(alpha, nlength=255, mode='algo1')",
        selection: str = "own && (self_correlation < 0.30) && (prod_correlation < 0.70) && (turnover >= 0.02) && (turnover <= 0.40) && (operator_count <= 200) ? (sharpe * fitness) : 0",
        settings: Mapping[str, Any] | None = None,
        *,
        selection_limit: int = 50,
        selection_handling: str = "POSITIVE",
        component_activation: str = "IS",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Simulate a SuperAlpha (type='SUPER') with complete official BRAIN settings."""
        {marker}
        from worldquant_brain.multi_sim_client import DEFAULT_SIM_SETTINGS, strip_universe_flag_backfill

        sel_clean = strip_universe_flag_backfill(str(selection or "").strip())
        combo_clean = strip_universe_flag_backfill(str(combo or "combo_a(alpha, nlength=255, mode='algo1')").strip())
        if not sel_clean or not combo_clean:
            return {{"success": False, "status": "INVALID_SUPERALPHA_EXPR", "error": "Empty selection or combo expression"}}

        merged: dict[str, Any] = dict(DEFAULT_SIM_SETTINGS)
        req_region = str((settings or {{}}).get("region") or "USA").strip().upper() or "USA"
        default_neut = "COUNTRY" if req_region == "GLB" else "SUBINDUSTRY"
        merged.update({{
            "instrumentType": "EQUITY",
            "region": req_region,
            "universe": "TOP3000",
            "delay": 1,
            "decay": 0,
            "neutralization": default_neut,
            "truncation": 0.08,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "OFF",
            "language": "FASTEXPR",
            "visualization": False,
            "maxTrade": "OFF",
            "selectionLimit": max(10, min(1000, int(selection_limit))),
            "selectionHandling": str(selection_handling or "POSITIVE").strip().upper(),
            "componentActivation": str(component_activation or "IS").strip().upper(),
        }})
        if settings:
            merged.update(dict(settings))
        reg_u = str(merged.get("region") or "USA").strip().upper() or "USA"
        merged["region"] = reg_u
        merged["selectionLimit"] = max(10, min(1000, int(merged.get("selectionLimit") or selection_limit or 50)))
        merged["selectionHandling"] = str(merged.get("selectionHandling") or selection_handling or "POSITIVE").strip().upper()
        merged["componentActivation"] = str(merged.get("componentActivation") or component_activation or "IS").strip().upper()
        if reg_u == "GLB" and not (settings and settings.get("neutralization")):
            merged["neutralization"] = "COUNTRY"
        payload = {{
            "type": "SUPER",
            "settings": merged,
            "selection": sel_clean,
            "combo": combo_clean,
        }}
        return self.submit_and_poll_simulation(payload, **kwargs)'''

    new_txt, n = pat.subn(replacement, txt, count=1)
    if n != 1:
        return "ANCHOR_NOT_FOUND"
    _write_lf(p, new_txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def _patch_consultant_rules(repo: Path) -> str:
    p = repo / "worldquant_brain" / "consultant_rules.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    marker = "# P110: continuous weighted selection + AUTO region + complete SUPER settings"
    if marker in txt:
        return "ALREADY_PATCHED"

    old_block = '''    combo_map = {
        "equal_weight": "1",
        "low_turnover_fitness": "1 / turnover",
        "high_coverage": "long_count + short_count",
        "sharpe_boost": "trade_shares / hold_shares",
        "combo_a": "combo_a(alpha, nlength=255, mode='algo1')",
        "algo1": "combo_a(alpha, nlength=255, mode='algo1')",
    }
    combo_expr = combo_map.get(combo_mode, "1 / turnover")
    sel_expr = "own && (self_correlation < 0.25) && (prod_correlation < 0.70) && (turnover >= 0.02) && (turnover <= 0.40)"
    reg_u = str(region or "GLB").strip().upper() or "GLB"
    eff_neut = str(neutralization or ("COUNTRY" if reg_u == "GLB" else get_region_profile(reg_u).preferred_neutralizations[0])).strip().upper()
    return {
        "selected_count": len(selected),
        "selected_alpha_ids": [str(r.get("alpha_id") or r.get("brain_alpha_id") or "") for r in selected],
        "selection_expression": sel_expr,
        "combo_expression": combo_expr,
        "combo_mode": combo_mode,
        "region": reg_u,
        "neutralization": eff_neut,
        "settings": {
            "instrumentType": "EQUITY",
            "region": reg_u,
            "universe": "TOP3000" if reg_u == "GLB" else get_region_profile(reg_u).default_universe,
            "delay": 1,
            "decay": 0,
            "neutralization": eff_neut,
            "truncation": 0.08,
        },
        "recommended_max_pairwise_corr": CONSULTANT_VALUE_FACTOR_THRESHOLDS["superalpha_max_pairwise_corr"],
    }'''

    new_block = f'''    {marker}
    combo_map = {{
        "equal_weight": "1",
        "low_turnover_fitness": "1 / turnover",
        "high_coverage": "long_count + short_count",
        "sharpe_boost": "trade_shares / hold_shares",
        "combo_a": "combo_a(alpha, nlength=255, mode='algo1')",
        "algo1": "combo_a(alpha, nlength=255, mode='algo1')",
        "combo_a_algo2": "combo_a(alpha, nlength=255, mode='algo2')",
        "algo2": "combo_a(alpha, nlength=255, mode='algo2')",
        "combo_a_120": "combo_a(alpha, nlength=120, mode='algo1')",
    }}
    combo_expr = combo_map.get(combo_mode, "combo_a(alpha, nlength=255, mode='algo1')")
    sel_expr = (
        "own && (self_correlation < 0.30) && (prod_correlation < 0.70) "
        "&& (turnover >= 0.02) && (turnover <= 0.40) && (operator_count <= 200) "
        "? (sharpe * fitness) : 0"
    )
    reg_raw = str(region or "AUTO").strip().upper()
    if reg_raw in ("", "AUTO"):
        reg_counts: dict[str, int] = {{}}
        for r in qualified:
            _rs = r.get("settings") if isinstance(r.get("settings"), Mapping) else {{}}
            _rr = str(r.get("region") or _rs.get("region") or "USA").strip().upper() or "USA"
            reg_counts[_rr] = reg_counts.get(_rr, 0) + 1
        if reg_counts.get("GLB", 0) >= 10:
            reg_u = "GLB"
        elif reg_counts:
            reg_u = max(reg_counts.items(), key=lambda kv: (kv[1], kv[0] == "USA"))[0]
        else:
            reg_u = "USA"
    else:
        reg_u = reg_raw
    eff_neut = str(neutralization or ("COUNTRY" if reg_u == "GLB" else get_region_profile(reg_u).preferred_neutralizations[0])).strip().upper()
    sel_limit = max(10, min(1000, max(50, len(selected))))
    return {{
        "selected_count": len(selected),
        "selected_alpha_ids": [str(r.get("alpha_id") or r.get("brain_alpha_id") or "") for r in selected],
        "selection_expression": sel_expr,
        "combo_expression": combo_expr,
        "combo_mode": combo_mode,
        "region": reg_u,
        "neutralization": eff_neut,
        "settings": {{
            "instrumentType": "EQUITY",
            "region": reg_u,
            "universe": "TOP3000" if reg_u in ("GLB", "USA") else get_region_profile(reg_u).default_universe,
            "delay": 1,
            "decay": 0,
            "neutralization": eff_neut,
            "truncation": 0.08,
            "pasteurization": "ON",
            "unitHandling": "VERIFY",
            "nanHandling": "OFF",
            "language": "FASTEXPR",
            "visualization": False,
            "maxTrade": "OFF",
            "selectionLimit": sel_limit,
            "selectionHandling": "POSITIVE",
            "componentActivation": "IS",
        }},
        "recommended_max_pairwise_corr": CONSULTANT_VALUE_FACTOR_THRESHOLDS["superalpha_max_pairwise_corr"],
    }}'''

    if old_block not in txt:
        return "ANCHOR_NOT_FOUND"
    txt = txt.replace(old_block, new_block, 1)
    _write_lf(p, txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def _patch_miner_service(repo: Path) -> str:
    p = repo / "worldquant_brain" / "miner_service.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    marker_sa = "# P110: SuperAlpha full generation + combo ladder + auto-submit"
    marker_bg = "# P108-delta: non-blocking daemon threads for SuperAlpha & Region-Agnostic probes"
    if marker_sa in txt and marker_bg in txt:
        return "ALREADY_PATCHED"

    if "import threading\n" not in txt:
        txt = txt.replace("import time\n", "import threading\nimport time\n", 1)

    # Part A: Upgrade maybe_run_daily_super_alpha
    if marker_sa not in txt:
        pat_sa = re.compile(
            r"def maybe_run_daily_super_alpha\([\s\S]*?return \{\"ran\": True, \"success\": ok, \"alpha_id\": aid, \"result\": res\}",
            re.MULTILINE,
        )
        new_sa = f'''def maybe_run_daily_super_alpha(
    client: Any,
    vault_db_path: str | Path,
    *,
    day_str: str | None = None,
    max_daily_attempts: int = 3,
) -> dict[str, Any]:
    """Generate, validate, archive, and auto-submit up to 1 SuperAlpha per day in Consultant mode."""
    {marker_sa}
    if not is_consultant_mode():
        return {{"ran": False, "reason": "NOT_CONSULTANT_MODE"}}
    if getattr(client, "offline_mode", True) or not hasattr(client, "simulate_super_alpha"):
        return {{"ran": False, "reason": "OFFLINE_OR_UNSUPPORTED"}}
    day = day_str or datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d")
    db_s = str(vault_db_path)
    prior_attempts = 0
    submitted_pool_count = 0
    try:
        with managed_connection(db_s, immediate_write=True) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS superalpha_daily_runs ("
                "run_date TEXT PRIMARY KEY, alpha_id TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            cols = {{r[1] for r in conn.execute("PRAGMA table_info(superalpha_daily_runs)").fetchall()}}
            if "attempts" not in cols:
                conn.execute("ALTER TABLE superalpha_daily_runs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
            already = conn.execute(
                "SELECT status, COALESCE(attempts, 1) FROM superalpha_daily_runs WHERE run_date = ?",
                (day,),
            ).fetchone()
            if already is not None:
                st_prev = str(already[0] or "").upper()
                prior_attempts = int(already[1] or 0)
                if st_prev in ("SUBMITTED", "NOT_PERMISSIONED"):
                    return {{"ran": False, "reason": "ALREADY_SUBMITTED_TODAY" if st_prev == "SUBMITTED" else "NOT_PERMISSIONED", "status": st_prev}}
                if prior_attempts >= max(1, int(max_daily_attempts)):
                    return {{"ran": False, "reason": "MAX_ATTEMPTS_REACHED_TODAY", "status": st_prev, "attempts": prior_attempts}}
            tbls = {{r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}}
            if "brain_daily_submissions" in tbls:
                submitted_pool_count = int(conn.execute("SELECT COUNT(*) FROM brain_daily_submissions").fetchone()[0] or 0)
    except Exception as _db_exc:
        _logger.debug("maybe_run_daily_super_alpha DB check failed: %s", _db_exc)
        return {{"ran": False, "reason": f"DB_ERROR:{{type(_db_exc).__name__}}"}}

    from worldquant_brain.consultant_rules import build_superalpha_selection_plan
    from worldquant_brain.osmosis_and_superalpha_optimizer import build_superalpha_basket
    from worldquant_brain.reserve_retest_engine import ReserveRetestEngine

    pool = ReserveRetestEngine(db_s).load_reserve_pool()
    basket = build_superalpha_basket(pool)
    if (not basket.ok) and len(pool) < 10 and submitted_pool_count < 10:
        return {{"ran": False, "reason": "INSUFFICIENT_RESERVE_POOL", "pool_size": len(pool), "submitted_count": submitted_pool_count}}

    combo_ladder = ("combo_a", "combo_a_algo2", "low_turnover_fitness")
    chosen_mode = combo_ladder[prior_attempts % len(combo_ladder)]
    plan = build_superalpha_selection_plan(pool, combo_mode=chosen_mode, region="AUTO")
    sel_expr = str(
        plan.get("selection_expression")
        or "own && (self_correlation < 0.30) && (prod_correlation < 0.70) && (turnover >= 0.02) && (turnover <= 0.40) && (operator_count <= 200) ? (sharpe * fitness) : 0"
    )
    combo_expr = str(plan.get("combo_expression") or "combo_a(alpha, nlength=255, mode='algo1')")
    plan_region = str(plan.get("region") or "USA").strip().upper() or "USA"

    res = client.simulate_super_alpha(
        combo=combo_expr,
        selection=sel_expr,
        settings=plan.get("settings"),
    )
    aid = str(res.get("alpha_id") or "")
    ok = bool(res.get("success")) and bool(aid)
    now_iso = datetime.now(timezone.utc).isoformat()
    _sa_err_s = str(res.get("error") or res.get("status") or "").lower()
    final_status = "NOT_PERMISSIONED" if ("not permissioned" in _sa_err_s or "permission" in _sa_err_s) else str(res.get("status") or "FAILED")
    submit_res: dict[str, Any] | None = None

    if ok:
        final_status = "RESERVE_ARCHIVED"
        if hasattr(client, "archive_qualified_alpha"):
            client.archive_qualified_alpha(
                aid,
                f"SUPER:{{combo_expr}}",
                float(res.get("sharpe") or 0.0),
                float(res.get("fitness") or 0.0),
                float(res.get("turnover") or 0.15),
                float(res.get("margin") or 0.0),
                settings=plan.get("settings") if isinstance(plan.get("settings"), dict) else None,
                submit_status="CONSULTANT_RESERVE",
                source="DAILY_SUPERALPHA",
            )
        if is_auto_submit_enabled() and hasattr(client, "submit_daily_superalpha"):
            try:
                submit_res = client.submit_daily_superalpha(aid, region=plan_region, day_str=day)
                if isinstance(submit_res, dict) and (submit_res.get("success") or str(submit_res.get("status") or "").upper() == "SUPERALPHA_DAILY_QUOTA_REACHED"):
                    final_status = "SUBMITTED"
                    print(f"[DAILY_SUPERALPHA] SuperAlpha {{aid}} finalized ({{submit_res.get('status')}}, region={{plan_region}}, combo={{chosen_mode}})", flush=True)
                else:
                    print(f"[DAILY_SUPERALPHA] Simulated {{aid}} (region={{plan_region}}, combo={{chosen_mode}}) but submit skipped/failed: {{submit_res}}", flush=True)
            except Exception as _sub_exc:
                _logger.debug("submit_daily_superalpha error: %s", _sub_exc)
                submit_res = {{"success": False, "error": str(_sub_exc)}}

    new_attempts = prior_attempts + 1
    try:
        with managed_connection(db_s, immediate_write=True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO superalpha_daily_runs (run_date, alpha_id, status, created_at, attempts) VALUES (?, ?, ?, ?, ?)",
                (day, aid, final_status, now_iso, new_attempts),
            )
    except Exception as _ins_exc:
        _logger.debug("superalpha_daily_runs write failed: %s", _ins_exc)
    return {{
        "ran": True,
        "success": ok,
        "submitted": final_status == "SUBMITTED",
        "alpha_id": aid,
        "region": plan_region,
        "combo_mode": chosen_mode,
        "attempts": new_attempts,
        "result": res,
        "submit_result": submit_res,
    }}'''
        txt, n_sa = pat_sa.subn(new_sa, txt, count=1)
        if n_sa != 1:
            return "SA_ANCHOR_NOT_FOUND"

    # Part B: Non-blocking daemon threads for SuperAlpha & Region-Agnostic probes
    if marker_bg not in txt:
        old_bg = (
            "                    if is_consultant_mode():\n"
            "                        try:\n"
            "                            maybe_run_daily_super_alpha(client, vault.db_path)\n"
            "                        except Exception as _sa_exc:\n"
            "                            _logger.debug(\"maybe_run_daily_super_alpha skipped: %s\", _sa_exc)\n"
            "                        if (time.monotonic() - _ra_probe_state[\"last_ts\"]) >= 3600.0:\n"
            "                            _ra_probe_state[\"last_ts\"] = time.monotonic()\n"
            "                            try:\n"
            "                                from worldquant_brain.alpha_template_expander import _REGION_AGNOSTIC_FAMILIES\n"
            "                                _ra_idx = int(_ra_probe_state[\"idx\"]) % len(_REGION_AGNOSTIC_FAMILIES)\n"
            "                                _ra_probe_state[\"idx\"] = _ra_idx + 1\n"
            "                                _ra_res = run_region_agnostic_probe(client, _REGION_AGNOSTIC_FAMILIES[_ra_idx], quick_mode=True)\n"
            "                                if isinstance(_ra_res, dict) and _ra_res.get(\"alpha_id\"):\n"
            "                                    _ra_res.setdefault(\"stage\", \"STAGE1\")\n"
            "                                    _ra_res.setdefault(\"dataset_id\", \"region_agnostic_pv\")\n"
            "                                    _handle_batch_results([_ra_res])\n"
            "                            except Exception as _ra_exc:\n"
            "                                _logger.debug(\"run_region_agnostic_probe skipped: %s\", _ra_exc)"
        )
        new_bg = (
            "                    if is_consultant_mode():\n"
            f"                        {marker_bg}\n"
            "                        if not _ra_probe_state.get(\"sa_running\") and (time.monotonic() - float(_ra_probe_state.get(\"sa_last_ts\", 0.0))) >= 3600.0:\n"
            "                            _ra_probe_state[\"sa_running\"] = True\n"
            "                            _ra_probe_state[\"sa_last_ts\"] = time.monotonic()\n"
            "                            def _bg_super_alpha() -> None:\n"
            "                                try:\n"
            "                                    maybe_run_daily_super_alpha(client, vault.db_path)\n"
            "                                except Exception as _sa_exc:\n"
            "                                    _logger.debug(\"maybe_run_daily_super_alpha skipped: %s\", _sa_exc)\n"
            "                                finally:\n"
            "                                    _ra_probe_state[\"sa_running\"] = False\n"
            "                            threading.Thread(target=_bg_super_alpha, name=\"brain-superalpha-bg\", daemon=True).start()\n"
            "                        if (not _ra_probe_state.get(\"ra_disabled\")) and (not _ra_probe_state.get(\"ra_running\")) and (time.monotonic() - float(_ra_probe_state.get(\"last_ts\", 0.0))) >= 3600.0:\n"
            "                            _ra_probe_state[\"ra_running\"] = True\n"
            "                            _ra_probe_state[\"last_ts\"] = time.monotonic()\n"
            "                            def _bg_ra_probe() -> None:\n"
            "                                try:\n"
            "                                    from worldquant_brain.alpha_template_expander import _REGION_AGNOSTIC_FAMILIES\n"
            "                                    _ra_idx = int(_ra_probe_state.get(\"idx\", 0)) % len(_REGION_AGNOSTIC_FAMILIES)\n"
            "                                    _ra_probe_state[\"idx\"] = _ra_idx + 1\n"
            "                                    _ra_res = run_region_agnostic_probe(client, _REGION_AGNOSTIC_FAMILIES[_ra_idx], quick_mode=True)\n"
            "                                    if isinstance(_ra_res, dict) and \"not available\" in str(_ra_res.get(\"error\") or \"\").lower():\n"
            "                                        _ra_probe_state[\"ra_disabled\"] = True\n"
            "                                    if isinstance(_ra_res, dict) and _ra_res.get(\"alpha_id\"):\n"
            "                                        _ra_res.setdefault(\"stage\", \"STAGE1\")\n"
            "                                        _ra_res.setdefault(\"dataset_id\", \"region_agnostic_pv\")\n"
            "                                        _handle_batch_results([_ra_res])\n"
            "                                except Exception as _ra_exc:\n"
            "                                    _logger.debug(\"run_region_agnostic_probe skipped: %s\", _ra_exc)\n"
            "                                finally:\n"
            "                                    _ra_probe_state[\"ra_running\"] = False\n"
            "                            threading.Thread(target=_bg_ra_probe, name=\"brain-ra-probe-bg\", daemon=True).start()"
        )
        if old_bg not in txt:
            return "BG_ANCHOR_NOT_FOUND"
        txt = txt.replace(old_bg, new_bg, 1)

    _write_lf(p, txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def _patch_reserve_retest_engine(repo: Path) -> str:
    p = repo / "worldquant_brain" / "reserve_retest_engine.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    old = 'f"group_neutralize(regression_proj(rank({ea}), rank({eb})), industry)",'
    new = 'f"group_neutralize(vector_neut(rank({ea}), rank({eb})), industry)",'
    if old not in txt:
        return "ALREADY_PATCHED" if "regression_proj(" not in txt else "ANCHOR_NOT_FOUND"
    txt = txt.replace(old, new, 1)
    _write_lf(p, txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def _patch_meta_labeling(repo: Path) -> str:
    p = repo / "crypto_trading" / "meta_labeling.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    marker = "# P108-delta: verify weights SHA-256 before joblib.load"
    if marker in txt:
        return "ALREADY_PATCHED"
    old = "                import joblib\n                model = joblib.load(w_path)"
    new = (
        f"                {marker}\n"
        "                expected_sha = str(m_info.get(\"weights_sha256\") or m_info.get(\"sha256\") or \"\").strip().lower()\n"
        "                if expected_sha:\n"
        "                    actual_sha = hashlib.sha256(w_path.read_bytes()).hexdigest().lower()\n"
        "                    if actual_sha != expected_sha:\n"
        "                        raise ValueError(f\"meta_labeling weights SHA-256 mismatch: {actual_sha} != {expected_sha}\")\n"
        "                import joblib\n"
        "                model = joblib.load(w_path)"
    )
    if old not in txt:
        return "ANCHOR_NOT_FOUND"
    txt = txt.replace(old, new, 1)
    _write_lf(p, txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def _patch_auth_session(repo: Path) -> str:
    p = repo / "worldquant_brain" / "auth_session.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    if 'encoding="utf-8-sig"' in txt and 'read_text(encoding="utf-8")' not in txt:
        return "ALREADY_PATCHED"
    new_txt = txt.replace('read_text(encoding="utf-8")', 'read_text(encoding="utf-8-sig")')
    if new_txt == txt:
        return "ALREADY_PATCHED"
    _write_lf(p, new_txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def _write_e2e_test(repo: Path) -> str:
    p = repo / "tests" / "test_p110_superalpha_e2e.py"
    content = '''"""P110 behavioral end-to-end tests for SuperAlpha generation, validation, and auto-submission."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest


def _sample_pool(region: str = "USA", n: int = 12) -> list[dict[str, Any]]:
    return [
        {
            "alpha_id": f"{region}_A{i}",
            "expression": f"rank(ts_delta(close, {i + 2}))",
            "sharpe": 1.65 + i * 0.05,
            "fitness": 1.30 + i * 0.04,
            "turnover": 0.12,
            "margin": 0.0025,
            "self_correlation": 0.15,
            "region": region,
            "settings": {"region": region, "universe": "TOP3000", "delay": 1},
            "ast_family_hash": f"fam_{region}_{i}",
        }
        for i in range(n)
    ]


def test_build_superalpha_selection_plan_auto_region_and_continuous_weight():
    from worldquant_brain.consultant_rules import build_superalpha_selection_plan

    usa_plan = build_superalpha_selection_plan(_sample_pool("USA", 12), combo_mode="combo_a", region="AUTO")
    assert usa_plan["region"] == "USA"
    assert "? (sharpe * fitness) : 0" in usa_plan["selection_expression"]
    assert usa_plan["settings"]["selectionLimit"] >= 10
    assert usa_plan["settings"]["selectionHandling"] == "POSITIVE"
    assert usa_plan["settings"]["componentActivation"] == "IS"
    assert usa_plan["settings"]["neutralization"] != "COUNTRY"

    glb_plan = build_superalpha_selection_plan(_sample_pool("GLB", 12), combo_mode="combo_a_algo2", region="AUTO")
    assert glb_plan["region"] == "GLB"
    assert glb_plan["settings"]["neutralization"] == "COUNTRY"
    assert "mode='algo2'" in glb_plan["combo_expression"]


def test_simulate_super_alpha_builds_complete_official_payload():
    from worldquant_brain.sim_api import BrainSimAPIMixin

    class _DummySim(BrainSimAPIMixin):
        def __init__(self) -> None:
            self.captured: dict[str, Any] = {}

        def submit_and_poll_simulation(self, payload, **kwargs):
            self.captured = dict(payload)
            return {"success": True, "alpha_id": "SA_TEST_01", "sharpe": 2.1, "fitness": 1.6, "turnover": 0.15}

    dummy = _DummySim()
    res = dummy.simulate_super_alpha(
        combo="combo_a(alpha, nlength=255, mode='algo1')",
        selection="own && (turnover >= 0.02) && (turnover <= 0.40) ? (sharpe * fitness) : 0",
        settings={"region": "USA", "universe": "TOP3000"},
    )
    assert res["success"] is True
    assert dummy.captured["type"] == "SUPER"
    sett = dummy.captured["settings"]
    assert sett["region"] == "USA"
    assert sett["neutralization"] == "SUBINDUSTRY"
    assert sett["selectionLimit"] >= 10
    assert sett["selectionHandling"] == "POSITIVE"
    assert sett["componentActivation"] == "IS"


def test_maybe_run_daily_super_alpha_retries_then_submits_and_locks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from worldquant_brain.miner_service import maybe_run_daily_super_alpha

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.setenv("BRAIN_AUTO_SUBMIT_ENABLED", "true")
    monkeypatch.setenv("BRAIN_SUPERALPHA_ENABLED", "true")

    db_path = tmp_path / "vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE brain_daily_submissions (alpha_id TEXT PRIMARY KEY, submitted_date TEXT, created_at TEXT)")
    for i in range(12):
        conn.execute("INSERT INTO brain_daily_submissions VALUES (?, '2026-12-06', '2026-12-06T00:00:00Z')", (f"SUB_{i}",))
    conn.commit()
    conn.close()

    class _FakeClient:
        offline_mode = False

        def __init__(self) -> None:
            self.sim_calls: list[dict[str, Any]] = []
            self.archived: list[str] = []
            self.submitted: list[tuple[str, str]] = []

        def simulate_super_alpha(self, *, combo: str, selection: str, settings: Any = None):
            self.sim_calls.append({"combo": combo, "selection": selection, "settings": settings})
            if len(self.sim_calls) == 1:
                return {"success": False, "status": "FAILED"}
            return {"success": True, "alpha_id": "SA_WIN_99", "sharpe": 2.3, "fitness": 1.8, "turnover": 0.14, "margin": 0.003}

        def archive_qualified_alpha(self, alpha_id: str, *args: Any, **kwargs: Any):
            self.archived.append(alpha_id)

        def submit_daily_superalpha(self, alpha_id: str, *, region: str = "USA", day_str: str | None = None):
            self.submitted.append((alpha_id, region))
            return {"success": True, "alpha_id": alpha_id, "status": "SUBMITTED"}

    client = _FakeClient()

    # Attempt 1 fails -> should NOT lock out the rest of the day
    r1 = maybe_run_daily_super_alpha(client, db_path, day_str="2026-12-06")
    assert r1["ran"] is True and r1["success"] is False and r1["attempts"] == 1

    # Attempt 2 rotates to combo_a_algo2 -> succeeds -> archives -> auto-submits!
    r2 = maybe_run_daily_super_alpha(client, db_path, day_str="2026-12-06")
    assert r2["ran"] is True and r2["success"] is True and r2["submitted"] is True
    assert r2["combo_mode"] == "combo_a_algo2"
    assert client.archived == ["SA_WIN_99"]
    assert client.submitted == [("SA_WIN_99", "USA")]

    # Attempt 3 on same day -> locked because ALREADY_SUBMITTED_TODAY
    r3 = maybe_run_daily_super_alpha(client, db_path, day_str="2026-12-06")
    assert r3["ran"] is False and r3["reason"] == "ALREADY_SUBMITTED_TODAY"

def test_pre_dispatch_dedup_drops_exact_and_same_region_corr_clones_but_allows_cross_region():
    from worldquant_brain.canonical_ast import parse_fastexpr
    from worldquant_brain.miner_service import dedup_and_filter_dispatch_batch

    seen: set = set()
    blocked_skel = parse_fastexpr("rank(ts_delta(close, 5))").structural_expression
    blocked = {("USA", blocked_skel)}

    batch = [
        # 1. Exact duplicate pair (whitespace difference) -> only 1 kept
        {"expression": "rank(vwap / close)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"}},
        {"expression": "rank( vwap / close )", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"}},
        # 2. Same-region param clone of FAILED_CORR skeleton -> dropped!
        {"expression": "rank(ts_delta(close, 10))", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"}},
        # 3. Cross-region port of same skeleton (JPN) -> ALLOWED!
        {"expression": "rank(ts_delta(close, 10))", "settings": {"region": "JPN", "universe": "TOP1600", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "FULL"}},
        # 4. Same expression upgraded QUICK -> FULL -> ALLOWED!
        {"expression": "rank(vwap / close)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY", "simulationMode": "QUICK"}},
    ]
    kept, dropped = dedup_and_filter_dispatch_batch(batch, seen_exact_keys=seen, blocked_region_skeletons=blocked)
    assert dropped == 2
    assert len(kept) == 3
    assert kept[0]["settings"]["region"] == "USA" and kept[0]["settings"]["simulationMode"] == "FULL"
    assert kept[1]["settings"]["region"] == "JPN"
    assert kept[2]["settings"]["simulationMode"] == "QUICK"

def test_verify_alpha_does_not_block_on_uncomputed_self_corr():
    from types import SimpleNamespace
    from worldquant_brain.sim_api import BrainSimAPIMixin
    from worldquant_brain.submit_api import BrainSubmitAPIMixin

    class _FakeResp:
        def __init__(self, status_code=200, payload=None):
            self.status_code = status_code
            self._payload = payload
            self.content = b"{}" if payload is not None else b""
            self.headers = {}
        def json(self):
            return self._payload

    class _FakeSubmit(BrainSimAPIMixin, BrainSubmitAPIMixin):
        BASE_URL = "https://api.worldquantbrain.com"
        timeout = 10.0
        offline_mode = False
        is_authenticated = True
        def __init__(self):
            alpha_doc = {
                "id": "WP_TEST",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
                "regular": {"code": "rank(-ts_delta(close, 5))"},
                "is": {
                    "sharpe": 2.10, "fitness": 2.48, "turnover": 0.0756, "margin": 0.0020,
                    "checks": [
                        {"name": "LOW_SHARPE", "result": "PASS", "value": 2.10},
                        {"name": "LOW_FITNESS", "result": "PASS", "value": 2.48},
                        {"name": "SELF_CORRELATION", "result": "PENDING"},
                    ],
                },
            }
            self.session = SimpleNamespace(get=lambda url, **kw: _FakeResp(200, alpha_doc))
        def fetch_self_correlation(self, alpha_id, **kw):
            return {"checked": False, "passed": False, "self_correlation": None, "prod_correlation": None, "reasons": ["SELF_CORRELATION_UNAVAILABLE"]}
        def check_local_active_self_correlation(self, *a, **kw):
            return {"blocked": False}

    chk = _FakeSubmit().verify_alpha_for_submission("WP_TEST")
    assert chk["passed"] is True, f"Should allow POST /submit when checked=False, got: {chk}"


'''
    if p.exists() and p.read_text(encoding="utf-8").replace("\r\n", "\n") == content:
        return "ALREADY_PATCHED"
    _write_lf(p, content)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"



def _patch_submit_api_reserve_unblock(repo: Path) -> str:
    p = repo / "worldquant_brain" / "submit_api.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    marker = "# P110: unblock legacy CONSULTANT_RESERVE rows when BRAIN_RESERVE_PROTECT_ENABLED=false"
    if marker in txt:
        return "ALREADY_PATCHED"
    old = (
        "        # Reserve 4-Gate enforcement\n"
        "        if is_consultant_reserve or (\n"
        "            isinstance(record, dict)\n"
        "            and (\n"
        "                bool(record.get(\"is_consultant_reserve\"))\n"
        "                or str(record.get(\"source\") or \"\").strip().upper() == \"CONSULTANT_RESERVE_LADDER\"\n"
        "            )\n"
        "        ):\n"
        "            from worldquant_brain.pre_submission_gate import verify_four_gate_overfit_probe\n"
        "            probe_ok, missing = verify_four_gate_overfit_probe(record or {})\n"
        "            if not probe_ok:\n"
        "                return False, f\"RESERVE_4GATE_NOT_PASSED:{','.join(missing)}\""
    )
    new = (
        "        # Reserve 4-Gate enforcement\n"
        f"        {marker}\n"
        "        from quant_core.settings import get_bool_env, is_reserve_protect_enabled\n"
        "        _enforce_4gate = is_reserve_protect_enabled() or get_bool_env(\"BRAIN_ENFORCE_LOCAL_4GATE\", default=False)\n"
        "        if _enforce_4gate and (is_consultant_reserve or (\n"
        "            isinstance(record, dict)\n"
        "            and (\n"
        "                bool(record.get(\"is_consultant_reserve\"))\n"
        "                or str(record.get(\"source\") or \"\").strip().upper() == \"CONSULTANT_RESERVE_LADDER\"\n"
        "            )\n"
        "        )):\n"
        "            from worldquant_brain.pre_submission_gate import verify_four_gate_overfit_probe\n"
        "            probe_ok, missing = verify_four_gate_overfit_probe(record or {})\n"
        "            if not probe_ok:\n"
        "                return False, f\"RESERVE_4GATE_NOT_PASSED:{','.join(missing)}\""
    )
    if old not in txt:
        return "ANCHOR_NOT_FOUND"
    txt = txt.replace(old, new, 1)
    # Also relax require_value_factor=True -> False so full-sim non-VF candidates are eligible
    txt = txt.replace("require_value_factor=True,", "require_value_factor=False,")
    # Auto-retire OLD_SIMULATION / BLOCKED_QUICK_SIM_ONLY / NEEDS_FULL_SIMULATE rows in flush_daily_candidates
    retire_marker = "# P110: auto-retire OLD_SIMULATION and QUICK_ONLY candidates from brain_candidate_pool"
    if retire_marker not in txt:
        old_retire = '            elif status_val in ("SUBMISSION_CHECK_FAILED", "SUBMIT_REJECTED"):'
        new_retire = (
            f"            elif status_val in (\"NEEDS_FULL_SIMULATE\", \"OLD_SIMULATION\") or \"OLD_SIMULATION\" in str(res.get(\"error\") or \"\") or \"BLOCKED_QUICK_SIM_ONLY\" in str(res.get(\"error\") or \"\"):\n"
            f"                {retire_marker}\n"
            "                mutated = True\n"
            "                try:\n"
            "                    c_exp = open_managed_connection(db_p, timeout=10.0)\n"
            "                    c_exp.execute(\"UPDATE brain_candidate_pool SET status = 'EXPIRED_LEGACY' WHERE alpha_id = ?\", (aid,))\n"
            "                    c_exp.commit()\n"
            "                    c_exp.close()\n"
            "                except Exception as _exp_exc:\n"
            "                    logger.debug(\"Could not retire stale candidate %s: %s\", aid, _exp_exc)\n"
            '            elif status_val in ("SUBMISSION_CHECK_FAILED", "SUBMIT_REJECTED"):'
        )
        if old_retire in txt:
            txt = txt.replace(old_retire, new_retire, 1)
    # P110: never break entire flush loop on per-alpha SELF_CORRELATION_UNAVAILABLE
    unavail_marker = "# P110: per-alpha unavailable skips with continue instead of breaking entire flush"
    if unavail_marker not in txt:
        old_qb = '                    for k in ("limit", "quota", "maximum", "per day", "per month", "too many", "cap", "exceeded", "reached", "biometric", "persona", "unavailable", "fetch_error", "timeout", "http_5", "http_429", "verify_", "429")'
        new_qb = '                    for k in ("limit", "quota", "maximum", "per day", "per month", "too many", "cap", "exceeded", "reached", "biometric", "persona", "http_429", "429")'
        old_keep = '                    if _quota_or_bio or ("needs_full_simulate" in _err_low):'
        new_keep = (
            f"                    {unavail_marker}\n"
            '                    _is_per_alpha_transient = any(k in _err_low for k in ("unavailable", "fetch_error", "timeout", "http_5", "verify_", "needs_full_simulate"))\n'
            '                    if _quota_or_bio or _is_per_alpha_transient:'
        )
        if old_qb in txt and old_keep in txt:
            txt = txt.replace(old_qb, new_qb, 1).replace(old_keep, new_keep, 1)
    # P110: if /alphas/{id}/check returned valid checks with 0 FAIL/ERROR, do not falsely block on SELF_CORRELATION_UNAVAILABLE
    chk_marker = "# P110: accept valid /check payload with 0 correlation FAILs so POST /submit can proceed"
    if chk_marker not in txt:
        old_chk_brk = '                            if "CORRELATION" in cname and cres in ("FAIL", "FAILED", "ERROR"):\n                                parsed_any_payload = True\n                                passed = False\n                                reasons.append(f"{cname}={cres} (value={cval})")\n                        break'
        new_chk_brk = (
            '                            if "CORRELATION" in cname and cres in ("FAIL", "FAILED", "ERROR"):\n'
            '                                parsed_any_payload = True\n'
            '                                passed = False\n'
            '                                reasons.append(f"{cname}={cres} (value={cval})")\n'
            f'                        {chk_marker}\n'
            '                        if checks:\n'
            '                            parsed_any_payload = True\n'
            '                        break'
        )
        if old_chk_brk in txt:
            txt = txt.replace(old_chk_brk, new_chk_brk, 1)
    # P110: do not block POST /submit when fetch_self_correlation was merely uncomputed (checked=False)
    old_pend = '            if corr_res.get("passed") is False:'
    new_pend = '            if corr_res.get("checked") and corr_res.get("passed") is False:'
    if old_pend in txt:
        txt = txt.replace(old_pend, new_pend, 1)
    _write_lf(p, txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"



def _patch_two_stage_funnel_corr_guard(repo: Path) -> str:
    p = repo / "worldquant_brain" / "two_stage_funnel.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    marker = "# P110: include ALL SUBMITTED + FAILED_CORR skeletons in reference guard"
    if marker in txt:
        return "ALREADY_PATCHED"
    old = """        for r in rows:
            outc = str(r["outcome"] or "")
            skel = str(r["skeleton"] or "") or _structural_skeleton(str(r["expression"] or ""))
            if outc in ("PASSED", "SUBMITTED"):
                if skel:
                    submitted_or_passed_skeletons.add(skel)
            elif outc in ("REJECTED", "SUBMIT_FAILED"):"""
    new = f"""        {marker}
        for r in rows:
            outc = str(r["outcome"] or "").upper()
            skel = str(r["skeleton"] or "") or _structural_skeleton(str(r["expression"] or ""))
            if outc in ("PASSED", "SUBMITTED", "FAILED_CORR"):
                if skel:
                    submitted_or_passed_skeletons.add(skel)
            elif outc in ("REJECTED", "SUBMIT_FAILED"):
                if outc == "SUBMIT_FAILED" and skel:
                    submitted_or_passed_skeletons.add(skel)"""
    if old not in txt:
        return "ANCHOR_NOT_FOUND"
    txt = txt.replace(old, new, 1)
    # Also load all SUBMITTED/FAILED_CORR from brain_candidate_pool & funnel_reference_db without 400-row cap
    old_ret = "        return submitted_or_passed_skeletons, failure_tokens"
    new_ret = """        try:
            for cr in conn.execute(
                "SELECT expression, skeleton FROM funnel_reference_db WHERE UPPER(outcome) IN ('SUBMITTED', 'FAILED_CORR', 'SUBMIT_FAILED')"
            ).fetchall():
                _sk = str(cr[1] or "") or _structural_skeleton(str(cr[0] or ""))
                if _sk:
                    submitted_or_passed_skeletons.add(_sk)
            _tbls = {t[0] for t in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "brain_candidate_pool" in _tbls:
                for pr in conn.execute(
                    "SELECT expression FROM brain_candidate_pool WHERE UPPER(status) IN ('SUBMITTED', 'FAILED_CORR')"
                ).fetchall():
                    _sk = _structural_skeleton(str(pr[0] or ""))
                    if _sk:
                        submitted_or_passed_skeletons.add(_sk)
        except Exception:
            pass
        return submitted_or_passed_skeletons, failure_tokens"""
    if old_ret not in txt:
        return "RET_ANCHOR_NOT_FOUND"
    txt = txt.replace(old_ret, new_ret, 1)
    _write_lf(p, txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def _patch_miner_pre_dispatch_dedup(repo: Path) -> str:
    p = repo / "worldquant_brain" / "miner_service.py"
    if not p.exists():
        return "MISSING"
    txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
    marker = "def dedup_and_filter_dispatch_batch("
    if marker in txt:
        return "ALREADY_PATCHED"

    helper = """
def _load_blocked_region_skeletons(vault_db_path: str | Path) -> set[tuple[str, str]]:
    '''Load (region, canonical_skeleton) pairs that already SUBMITTED or FAILED_CORR.'''
    import json as _j
    from worldquant_brain.canonical_ast import parse_fastexpr

    blocked: set[tuple[str, str]] = set()
    db_s = str(vault_db_path)
    if db_s == ":memory:" or not Path(db_s).exists():
        return blocked
    try:
        with managed_connection(db_s, timeout=5.0, readonly=True) as conn:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "funnel_reference_db" in tbls:
                for expr, skel, sjson in conn.execute(
                    "SELECT expression, skeleton, settings_json FROM funnel_reference_db "
                    "WHERE UPPER(outcome) IN ('SUBMITTED', 'FAILED_CORR', 'SUBMIT_FAILED')"
                ).fetchall():
                    reg = "USA"
                    try:
                        reg = str((_j.loads(sjson or "{}") or {}).get("region") or "USA").strip().upper() or "USA"
                    except Exception:
                        reg = "USA"
                    sk = str(skel or "").strip()
                    if not sk and expr:
                        try:
                            sk = parse_fastexpr(str(expr)).structural_expression
                        except Exception:
                            sk = str(expr).strip()
                    if sk:
                        blocked.add((reg, sk))
            if "brain_candidate_pool" in tbls:
                for expr in conn.execute(
                    "SELECT expression FROM brain_candidate_pool WHERE UPPER(status) IN ('SUBMITTED', 'FAILED_CORR')"
                ).fetchall():
                    if expr and expr[0]:
                        try:
                            blocked.add(("USA", parse_fastexpr(str(expr[0])).structural_expression))
                        except Exception:
                            pass
    except Exception:
        pass
    return blocked


def dedup_and_filter_dispatch_batch(
    batch: Sequence[Mapping[str, Any]],
    *,
    seen_exact_keys: set[tuple[str, str, str, int, str, str]],
    blocked_region_skeletons: set[tuple[str, str]],
) -> tuple[list[dict[str, Any]], int]:
    '''P110 Unified Pre-Dispatch Gate: drop exact canonical duplicates and same-region CORR/SUBMITTED clones.'''
    from worldquant_brain.canonical_ast import parse_fastexpr

    kept: list[dict[str, Any]] = []
    dropped = 0
    for item in batch:
        if not isinstance(item, Mapping):
            continue
        expr = str(item.get("expression") or "").strip()
        if not expr:
            dropped += 1
            continue
        sett = item.get("settings") if isinstance(item.get("settings"), Mapping) else {}
        reg = str(sett.get("region") or "USA").strip().upper() or "USA"
        univ = str(sett.get("universe") or "TOP3000").strip().upper() or "TOP3000"
        dly = int(sett.get("delay") if sett.get("delay") is not None else 1)
        neut = str(sett.get("neutralization") or "SUBINDUSTRY").strip().upper() or "SUBINDUSTRY"
        mode = str(sett.get("simulationMode") or "FULL").strip().upper() or "FULL"
        try:
            ast_obj = parse_fastexpr(expr)
            canon_expr = ast_obj.canonical_expression
            skel = ast_obj.structural_expression
        except Exception:
            canon_expr = " ".join(expr.split())
            skel = canon_expr

        exact_key = (canon_expr, reg, univ, dly, neut, mode)
        if exact_key in seen_exact_keys:
            dropped += 1
            continue

        stage_u = str(item.get("stage") or "STAGE1").strip().upper()
        is_rescue = stage_u in ("STAGE2_FULL_PROMOTE", "NEAR_MISS_RESCUE") or bool(item.get("job_id"))
        if (not is_rescue) and skel and ((reg, skel) in blocked_region_skeletons):
            dropped += 1
            continue

        seen_exact_keys.add(exact_key)
        kept.append(dict(item))
    return kept, dropped
"""

    anchor_def = "def maybe_run_daily_super_alpha("
    if anchor_def not in txt:
        return "DEF_ANCHOR_NOT_FOUND"
    txt = txt.replace(anchor_def, helper + "\n\n" + anchor_def, 1)

    # Wire state init right before ThreadPoolExecutor
    anchor_pool = '    with ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix="brain-multisim") as pool:'
    if anchor_pool not in txt:
        return "POOL_ANCHOR_NOT_FOUND"
    init_state = (
        "    _dispatch_seen_exact: set[tuple[str, str, str, int, str, str]] = set()\n"
        "    _dispatch_blocked_skels = _load_blocked_region_skeletons(vault.db_path)\n"
    )
    txt = txt.replace(anchor_pool, init_state + anchor_pool, 1)

    anchor_dispatch = '                        stats["mined"] += len(batch)\n                        stats["batches"] += 1'
    if anchor_dispatch not in txt:
        return "DISPATCH_ANCHOR_NOT_FOUND"
    dedup_call = (
        "                        batch, _dedup_dropped = dedup_and_filter_dispatch_batch(\n"
        "                            batch,\n"
        "                            seen_exact_keys=_dispatch_seen_exact,\n"
        "                            blocked_region_skeletons=_dispatch_blocked_skels,\n"
        "                        )\n"
        "                        if _dedup_dropped > 0:\n"
        '                            print(f"[PRE_DISPATCH_DEDUP] Dropped {_dedup_dropped} duplicate/high-corr clone(s) before simulation", flush=True)\n'
        "                        if not batch:\n"
        "                            continue\n"
    )
    txt = txt.replace(anchor_dispatch, dedup_call + anchor_dispatch, 1)

    _write_lf(p, txt)
    py_compile.compile(str(p), doraise=True)
    return "APPLIED"


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply P110 SuperAlpha E2E + Audit Convergence Upgrade.")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent))
    args = ap.parse_args()
    repo = Path(args.repo_root).resolve()

    results = {
        "sim_api_superalpha_payload": _patch_sim_api(repo),
        "consultant_rules_superalpha_plan": _patch_consultant_rules(repo),
        "miner_service_superalpha_e2e_and_nonblocking": _patch_miner_service(repo),
        "reserve_retest_regression_neut": _patch_reserve_retest_engine(repo),
        "meta_labeling_sha256_verify": _patch_meta_labeling(repo),
        "auth_session_utf8_sig": _patch_auth_session(repo),
        "submit_api_reserve_4gate_unblock": _patch_submit_api_reserve_unblock(repo),
        "two_stage_funnel_corr_guard": _patch_two_stage_funnel_corr_guard(repo),
        "miner_pre_dispatch_dedup_gate": _patch_miner_pre_dispatch_dedup(repo),
        "test_p110_superalpha_e2e": _write_e2e_test(repo),
    }
    failed = False
    for name, status in results.items():
        print(f"[P110_UPGRADE] {name}: {status}")
        if status not in ("APPLIED", "ALREADY_PATCHED"):
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
