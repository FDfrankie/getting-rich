#!/usr/bin/env python3
"""P107 Final Convergence — Idempotent Surgical Patcher (Zero-BOM, Pure LF).

Run from repository root:
    python -B scripts/p107_apply_all_patches.py

Exits with code 0 when all patches are APPLIED or ALREADY_PATCHED and pass AST syntax check.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Callable


def _apply_patch(
    path: Path,
    patch_name: str,
    old: str,
    new: str,
    already_marker: str,
) -> tuple[str, str]:
    if not path.exists():
        return ("SKIP_MISSING", f"{path} ({patch_name})")
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    if already_marker in text:
        return ("ALREADY_PATCHED", f"{path} :: {patch_name}")
    if old not in text:
        return ("MISMATCH", f"{path} :: {patch_name}")
    updated = text.replace(old, new, 1)
    if path.suffix == ".py":
        ast.parse(updated, filename=str(path))
    path.write_bytes(updated.encode("utf-8"))
    return ("APPLIED", f"{path} :: {patch_name}")


def build_patches(root: Path) -> list[tuple[Path, str, str, str, str]]:
    return [
        # 1. worldquant_brain/miner_service.py
        (
            root / "worldquant_brain/miner_service.py",
            "superalpha_guard_or",
            "    if not basket.ok and len(pool) < 10:\n",
            "    if (not basket.ok) or len(pool) < 10:\n",
            "if (not basket.ok) or len(pool) < 10:",
        ),
        (
            root / "worldquant_brain/miner_service.py",
            "vault_save_alpha_region_universe_delay_decay",
            """            vault.save_alpha(
                name=f"BRAIN_{alpha_id}",
                expression=str(r.get("expression") or ""),
                sharpe=float(sharpe),
                fitness=float(fitness),
                turnover=float(turnover),
                margin=float(margin or 0.0),
                category="BRAIN_COMPLETE",
                notes=f"alpha_id={alpha_id} ({r.get('stage')}/{r.get('dataset_id')})",
                status_override="BRAIN_COMPLETE",
                brain_alpha_id=str(alpha_id),
                is_check_status="PASS",
            )""",
            """            _save_sett = r.get("settings") if isinstance(r.get("settings"), dict) else {}
            vault.save_alpha(
                name=f"BRAIN_{alpha_id}",
                expression=str(r.get("expression") or ""),
                sharpe=float(sharpe),
                fitness=float(fitness),
                turnover=float(turnover),
                margin=float(margin or 0.0),
                category="BRAIN_COMPLETE",
                region=str(_save_sett.get("region") or r.get("region") or "USA").upper(),
                universe=str(_save_sett.get("universe") or "TOP3000"),
                delay=int(_save_sett.get("delay") if _save_sett.get("delay") is not None else 1),
                decay=int(_save_sett.get("decay") if _save_sett.get("decay") is not None else 4),
                notes=f"alpha_id={alpha_id} ({r.get('stage')}/{r.get('dataset_id')})",
                status_override="BRAIN_COMPLETE",
                brain_alpha_id=str(alpha_id),
                is_check_status="PASS",
            )""",
            '_save_sett = r.get("settings") if isinstance(r.get("settings"), dict) else {}',
        ),
        (
            root / "worldquant_brain/miner_service.py",
            "dedup_quick_full_promote_dispatch",
            """                if reserve_retest_engine is not None and hasattr(reserve_retest_engine, "enqueue_job"):
                    try:
                        reserve_retest_engine.enqueue_job(
                            expression=str(r.get("expression") or ""),
                            settings=_full_sett,
                            job_type="STAGE2_FULL_PROMOTE",
                            priority=99.0,
                            source_alpha_id=str(alpha_id),
                        )
                    except Exception as _enq_exc:
                        _logger.debug("reserve_retest_engine.enqueue_job failed: %s", _enq_exc)
                stage2_full_promote_queue.append(
                    {
                        "expression": str(r.get("expression") or ""),
                        "settings": _full_sett,
                        "stage": "STAGE2_FULL_PROMOTE",
                        "dataset_id": str(r.get("dataset_id") or "quick_promote"),
                        "source_quick_alpha_id": str(alpha_id),
                    }
                )""",
            """                _persisted_promote = False
                if reserve_retest_engine is not None and hasattr(reserve_retest_engine, "enqueue_job"):
                    try:
                        reserve_retest_engine.enqueue_job(
                            expression=str(r.get("expression") or ""),
                            settings=_full_sett,
                            job_type="STAGE2_FULL_PROMOTE",
                            priority=99.0,
                            source_alpha_id=str(alpha_id),
                        )
                        _persisted_promote = True
                    except Exception as _enq_exc:
                        _logger.debug("reserve_retest_engine.enqueue_job failed: %s", _enq_exc)
                if not _persisted_promote:
                    stage2_full_promote_queue.append(
                        {
                            "expression": str(r.get("expression") or ""),
                            "settings": _full_sett,
                            "stage": "STAGE2_FULL_PROMOTE",
                            "dataset_id": str(r.get("dataset_id") or "quick_promote"),
                            "source_quick_alpha_id": str(alpha_id),
                        }
                    )""",
            "_persisted_promote = False",
        ),
        (
            root / "worldquant_brain/miner_service.py",
            "seed_full_reserve_pool_unbounded",
            """            if reserve_retest_engine.pending_count() == 0:
                _res_pool = reserve_retest_engine.load_reserve_pool()
                if _res_pool:
                    _seeded_n = reserve_retest_engine.seed_jobs(_res_pool)
                    print(f"[RESERVE_RETEST_ENGINE] Seeded {_seeded_n} persistent retest/10-region/ortho jobs from {len(_res_pool)} reserve alphas", flush=True)""",
            """            _res_pool = reserve_retest_engine.load_reserve_pool()
            if _res_pool:
                _seeded_n = reserve_retest_engine.seed_jobs(_res_pool, max_full_retest=None)
                if _seeded_n > 0:
                    print(f"[RESERVE_RETEST_ENGINE] Seeded {_seeded_n} persistent retest/10-region/ortho jobs from {len(_res_pool)} reserve alphas", flush=True)""",
            "seed_jobs(_res_pool, max_full_retest=None)",
        ),
        (
            root / "worldquant_brain/miner_service.py",
            "capture_region_agnostic_probe_and_cache_pool",
            """                                run_region_agnostic_probe(client, _REGION_AGNOSTIC_FAMILIES[_ra_idx], quick_mode=True)
                            except Exception as _ra_exc:
                                _logger.debug("run_region_agnostic_probe skipped: %s", _ra_exc)
                    _dyn_alloc: dict[str, Any] = {}
                    _explore_targets: list[dict[str, Any]] = []
                    _port_budget = dispatch_cap
                    if is_consultant_mode():
                        try:
                            from worldquant_brain.consultant_rules import compute_dynamic_slot_allocation, load_live_gold_catalog, sanitize_regional_sim_settings
                            _live_regs = load_live_gold_catalog().get("regions_unlocked") or ["USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN"]
                            _vault_rows = reserve_retest_engine.load_reserve_pool() if reserve_retest_engine is not None else []""",
            """                                _ra_res = run_region_agnostic_probe(client, _REGION_AGNOSTIC_FAMILIES[_ra_idx], quick_mode=True)
                                if isinstance(_ra_res, list) and _ra_res:
                                    _handle_batch_results(_ra_res)
                                elif isinstance(_ra_res, dict) and _ra_res.get("alpha_id"):
                                    _handle_batch_results([_ra_res])
                            except Exception as _ra_exc:
                                _logger.debug("run_region_agnostic_probe skipped: %s", _ra_exc)
                    _dyn_alloc: dict[str, Any] = {}
                    _explore_targets: list[dict[str, Any]] = []
                    _port_budget = dispatch_cap
                    if is_consultant_mode():
                        try:
                            from worldquant_brain.consultant_rules import compute_dynamic_slot_allocation, load_live_gold_catalog, sanitize_regional_sim_settings
                            _live_regs = load_live_gold_catalog().get("regions_unlocked") or ["USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN"]
                            _now_pool_ts = time.monotonic()
                            _cached_pool = getattr(reserve_retest_engine, "_p107_pool_cache", None)
                            if reserve_retest_engine is None:
                                _vault_rows = []
                            elif _cached_pool is not None and (_now_pool_ts - float(_cached_pool[0])) < 300.0:
                                _vault_rows = _cached_pool[1]
                            else:
                                _vault_rows = reserve_retest_engine.load_reserve_pool()
                                setattr(reserve_retest_engine, "_p107_pool_cache", (_now_pool_ts, _vault_rows))""",
            "_p107_pool_cache",
        ),
        # 2. worldquant_brain/reserve_retest_engine.py
        (
            root / "worldquant_brain/reserve_retest_engine.py",
            "unbounded_full_retest_balanced_strip_and_portable_filter",
            """        max_full_retest: int = 200,
        max_port_sources: int = 120,
        max_ortho_pairs: int = 60,
    ) -> int:
        \"\"\"Populate reserve_retest_queue with RESERVE_FULL_RETEST, RESERVE_10REGION_PORT, and RESERVE_ORTHO_EVOLVE jobs.\"\"\"
        regs = [
            str(r).strip().upper()
            for r in (unlocked_regions or GOLD_UNLOCKED_REGIONS_10)
            if str(r).strip().upper() not in GRAND_MASTER_LOCKED_REGIONS
        ]
        if not regs:
            regs = list(GOLD_UNLOCKED_REGIONS_10)

        now = datetime.now(timezone.utc).isoformat()
        jobs: list[tuple[str, str, str, str, str, str, str, float]] = []

        # (a) RESERVE_FULL_RETEST — original region FULL re-simulation with clean Consultant settings
        for r in list(reserve_alphas)[:max_full_retest]:
            expr = str(r.get("expression") or "").strip()
            if not expr:
                continue
            orig_reg = str(r.get("region") or (r.get("settings") or {}).get("region") or "USA").upper()
            if orig_reg in GRAND_MASTER_LOCKED_REGIONS:
                orig_reg = "USA"
            clean_expr = _strip_ts_backfill(expr)""",
            """        max_full_retest: int | None = None,
        max_port_sources: int = 400,
        max_ortho_pairs: int = 80,
    ) -> int:
        \"\"\"Populate reserve_retest_queue with RESERVE_FULL_RETEST, RESERVE_10REGION_PORT, and RESERVE_ORTHO_EVOLVE jobs.\"\"\"
        regs = [
            str(r).strip().upper()
            for r in (unlocked_regions or GOLD_UNLOCKED_REGIONS_10)
            if str(r).strip().upper() not in GRAND_MASTER_LOCKED_REGIONS
        ]
        if not regs:
            regs = list(GOLD_UNLOCKED_REGIONS_10)

        now = datetime.now(timezone.utc).isoformat()
        jobs: list[tuple[str, str, str, str, str, str, str, float]] = []

        # (a) RESERVE_FULL_RETEST — original region FULL re-simulation with clean Consultant settings
        _full_slice = list(reserve_alphas) if max_full_retest is None else list(reserve_alphas)[:max_full_retest]
        for r in _full_slice:
            expr = str(r.get("expression") or "").strip()
            if not expr:
                continue
            orig_reg = str(r.get("region") or (r.get("settings") or {}).get("region") or "USA").upper()
            if orig_reg in GRAND_MASTER_LOCKED_REGIONS:
                orig_reg = "USA"
            clean_expr = _strip_ts_backfill_balanced(expr)""",
            "_full_slice = list(reserve_alphas) if max_full_retest is None",
        ),
        (
            root / "worldquant_brain/reserve_retest_engine.py",
            "filter_us_only_fields_and_boost_nonus_priority",
            """        # (b) RESERVE_10REGION_PORT — port across all 9 non-origin unlocked Gold regions (QUICK probe -> FULL promote)
        for r in list(reserve_alphas)[:max_port_sources]:
            expr = str(r.get("expression") or "").strip()
            if not expr:
                continue
            orig_reg = str(r.get("region") or (r.get("settings") or {}).get("region") or "USA").upper()
            base_prio = float(r.get("fitness") or 0.0) * 1.2 + float(r.get("sharpe") or 0.0)
            for tgt in regs:
                if tgt == orig_reg or tgt in GRAND_MASTER_LOCKED_REGIONS:
                    continue
                sett = sanitize_regional_sim_settings(
                    {"region": tgt, "delay": 1, "simulationMode": "QUICK"},
                    consultant_mode=True,
                    quick_mode=True,
                )
                if tgt in ("JPN", "ASI"):
                    sett["maxTrade"] = "ON"
                if tgt in ("EUR", "ASI", "GLB"):
                    sett["neutralization"] = "COUNTRY"
                elif tgt == "CHN" and str(sett.get("neutralization") or "").upper() in ("COUNTRY", "STATISTICAL"):
                    sett["neutralization"] = "SUBINDUSTRY"
                sett["simulationMode"] = "QUICK"
                jid = _job_id("RESERVE_10REGION_PORT", tgt, expr, "QUICK")
                jobs.append((jid, "RESERVE_10REGION_PORT", str(r.get("alpha_id") or ""), tgt, "QUICK", expr, json.dumps(sett), round(base_prio + 5.0, 4)))""",
            """        # (b) RESERVE_10REGION_PORT — port ONLY cross-region portable expressions with non-US priority boost
        _us_only_re = re.compile(r"\\b(?:fnd6_|anl4_|nws12_|scl12_|snt1_|pv13_|opt\\d+_|mdl77_|shrt\\d+_|ins\\d+_)", re.I)
        for r in list(reserve_alphas)[:max_port_sources]:
            expr = _strip_ts_backfill_balanced(str(r.get("expression") or "").strip())
            if not expr or _us_only_re.search(expr):
                continue
            orig_reg = str(r.get("region") or (r.get("settings") or {}).get("region") or "USA").upper()
            base_prio = float(r.get("fitness") or 0.0) * 1.2 + float(r.get("sharpe") or 0.0)
            for _r_idx, tgt in enumerate(regs):
                if tgt == orig_reg or tgt in GRAND_MASTER_LOCKED_REGIONS:
                    continue
                sett = sanitize_regional_sim_settings(
                    {"region": tgt, "delay": 1, "simulationMode": "QUICK"},
                    consultant_mode=True,
                    quick_mode=True,
                )
                if tgt in ("JPN", "ASI"):
                    sett["maxTrade"] = "ON"
                if tgt in ("EUR", "ASI", "GLB"):
                    sett["neutralization"] = "COUNTRY"
                elif tgt == "CHN" and str(sett.get("neutralization") or "").upper() in ("COUNTRY", "STATISTICAL"):
                    sett["neutralization"] = "SUBINDUSTRY"
                sett["simulationMode"] = "QUICK"
                jid = _job_id("RESERVE_10REGION_PORT", tgt, expr, "QUICK")
                # Interleave priority above USA backlog so non-US 9 regions are never starved
                _port_prio = round(base_prio + 11.5 - (_r_idx * 0.05), 4)
                jobs.append((jid, "RESERVE_10REGION_PORT", str(r.get("alpha_id") or ""), tgt, "QUICK", expr, json.dumps(sett), _port_prio))""",
            "_us_only_re = re.compile(",
        ),
        (
            root / "worldquant_brain/reserve_retest_engine.py",
            "ortho_balanced_strip_and_residual",
            """                ea, eb = _strip_ts_backfill(str(a.get("expression") or "").strip()), _strip_ts_backfill(str(b.get("expression") or "").strip())
                if not ea or not eb or ea == eb:
                    continue
                reg = str(a.get("region") or "USA").upper()
                if reg in GRAND_MASTER_LOCKED_REGIONS:
                    reg = "USA"
                sett = sanitize_regional_sim_settings({"region": reg, "delay": 1, "simulationMode": "FULL"}, consultant_mode=True, quick_mode=False)
                sett["simulationMode"] = "FULL"
                prio = round((float(a.get("sharpe") or 0.0) + float(b.get("sharpe") or 0.0)) * 0.5 + 7.0, 4)
                for synth_expr in (
                    f"group_neutralize(vector_neut(rank({ea}), rank({eb})), subindustry)",
                    f"group_neutralize(regression_proj(rank({ea}), rank({eb})), industry)",
                    f"0.5 * group_rank({ea}, subindustry) + 0.5 * group_rank({eb}, subindustry)",
                ):""",
            """                ea, eb = _strip_ts_backfill_balanced(str(a.get("expression") or "").strip()), _strip_ts_backfill_balanced(str(b.get("expression") or "").strip())
                if not ea or not eb or ea == eb:
                    continue
                reg = str(a.get("region") or "USA").upper()
                if reg in GRAND_MASTER_LOCKED_REGIONS:
                    reg = "USA"
                sett = sanitize_regional_sim_settings({"region": reg, "delay": 1, "simulationMode": "FULL"}, consultant_mode=True, quick_mode=False)
                sett["simulationMode"] = "FULL"
                prio = round((float(a.get("sharpe") or 0.0) + float(b.get("sharpe") or 0.0)) * 0.5 + 7.0, 4)
                for synth_expr in (
                    f"group_neutralize(vector_neut(rank({ea}), rank({eb})), subindustry)",
                    f"group_neutralize(rank({ea}) - regression_proj(rank({ea}), rank({eb})), industry)",
                    f"0.5 * group_rank({ea}, subindustry) + 0.5 * group_rank({eb}, subindustry)",
                ):""",
            "rank({ea}) - regression_proj(rank({ea}), rank({eb}))",
        ),
        (
            root / "worldquant_brain/reserve_retest_engine.py",
            "enqueue_job_write_target_region_and_sim_mode",
            """        with managed_connection(self.db_path, immediate_write=True) as conn:
            conn.execute(
                \"\"\"INSERT OR IGNORE INTO reserve_retest_queue
                   (job_id, source_alpha_id, expression, settings_json, job_type, priority, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)\"\"\",
                (job_id, str(source_alpha_id), expr_clean, json.dumps(sett_dict, sort_keys=True), str(job_type), float(priority), now_iso, now_iso),
            )""",
            """        _tgt_reg = str(sett_dict.get("region") or "USA").strip().upper() or "USA"
        _sim_mode = str(sett_dict.get("simulationMode") or "FULL").strip().upper() or "FULL"
        with managed_connection(self.db_path, immediate_write=True) as conn:
            conn.execute(
                \"\"\"INSERT OR IGNORE INTO reserve_retest_queue
                   (job_id, source_alpha_id, target_region, simulation_mode, expression, settings_json, job_type, priority, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)\"\"\",
                (job_id, str(source_alpha_id), _tgt_reg, _sim_mode, expr_clean, json.dumps(sett_dict, sort_keys=True), str(job_type), float(priority), now_iso, now_iso),
            )""",
            "(job_id, source_alpha_id, target_region, simulation_mode, expression",
        ),
        # 3. worldquant_brain/submit_api.py
        (
            root / "worldquant_brain/submit_api.py",
            "preserve_cluster_ladder_dp_order",
            """                # Admit single best representative per skeleton in cluster_ladder flush
                _best_by_skel: dict[str, dict[str, Any]] = {}
                _skel_order: list[str] = []
                for _cand in _ordered:
                    _sk = extract_expression_skeleton(str(_cand.get("expression") or "")) or str(_cand.get("alpha_id") or "")
                    if _sk not in _best_by_skel:
                        _best_by_skel[_sk] = _cand
                        _skel_order.append(_sk)
                    else:
                        _prev = _best_by_skel[_sk]
                        if (safe_float(_cand.get("sharpe"), 0.0), safe_float(_cand.get("fitness"), 0.0)) > (
                            safe_float(_prev.get("sharpe"), 0.0), safe_float(_prev.get("fitness"), 0.0)
                        ):
                            _best_by_skel[_sk] = _cand
                eligible_rows = [_best_by_skel[_sk] for _sk in _skel_order]""",
            """                # P107: Preserve full low->high +10% Sharpe DP ladder from order_candidates_cluster_ladder
                eligible_rows = list(_ordered)""",
            "P107: Preserve full low->high +10% Sharpe DP ladder",
        ),
        (
            root / "worldquant_brain/submit_api.py",
            "normalize_power_pool_sub_type",
            '        _eff_sub_type = str(submission_type or os.getenv("BRAIN_SUBMISSION_MODE", "REGULAR") or "REGULAR").strip().upper()',
            """        _eff_sub_type = str(submission_type or os.getenv("BRAIN_SUBMISSION_MODE", "REGULAR") or "REGULAR").strip().upper()
        if _eff_sub_type == "POWER_POOL":
            _pp_scope_u = str(power_pool_scope or "").strip().upper()
            _eff_sub_type = "POWER_POOL_COMBINED" if _pp_scope_u == "COMBINED" else "POWER_POOL_PURE" """,
            '_eff_sub_type = "POWER_POOL_COMBINED" if _pp_scope_u == "COMBINED"',
        ),
        # 4. worldquant_brain/auth_session.py
        (
            root / "worldquant_brain/auth_session.py",
            "bom_tolerant_cookie_and_auth_state_read",
            'data = json.loads(cpath.read_text(encoding="utf-8"))',
            'data = json.loads(cpath.read_text(encoding="utf-8-sig"))',
            'cpath.read_text(encoding="utf-8-sig")',
        ),
        (
            root / "worldquant_brain/auth_session.py",
            "bom_tolerant_auth_state_read",
            'obj = json.loads(state_path.read_text(encoding="utf-8"))',
            'obj = json.loads(state_path.read_text(encoding="utf-8-sig"))',
            'state_path.read_text(encoding="utf-8-sig")',
        ),
        # 5. portfolio/risk_allocator.py
        (
            root / "portfolio/risk_allocator.py",
            "corr_discount_dust_filter",
            "        if other_u == sym_u or abs(p_f) <= 0.0:\n",
            "        if other_u == sym_u or abs(p_f) < DEFAULT_DUST_NOTIONAL_USDT:\n",
            "abs(p_f) < DEFAULT_DUST_NOTIONAL_USDT",
        ),
        # 6. crypto_trading/strategies/donchian_trend_4h_strategy.py
        (
            root / "crypto_trading/strategies/donchian_trend_4h_strategy.py",
            "remove_short_liq_flush_double_penalty",
            '                or (d == -1 and (q_i == "LIQ_FLUSH" or fr_arr[i] < -0.00025))\n',
            "                or (d == -1 and fr_arr[i] < -0.00025)\n",
            "or (d == -1 and fr_arr[i] < -0.00025)",
        ),
        # 7. crypto_trading/floating_profit_pyramider.py
        (
            root / "crypto_trading/floating_profit_pyramider.py",
            "preserve_triggered_addon_sl_before_reset",
            """        rq = min(state.addon_qty, total_qty)
        state.addon_qty = max(0.0, state.addon_qty - rq)
        state.latched_addon_sl = 0.0
        state.level = 0
        state.last_trigger_px = mark_px
        return {
            "action": "STOP_ADDON_ONLY",
            "delta_qty": rq,
            "addon_sl": state.latched_addon_sl,
            "base_sl": state.latched_base_sl,
        }""",
            """        rq = min(state.addon_qty, total_qty)
        triggered_addon_sl = float(state.latched_addon_sl)
        state.addon_qty = max(0.0, state.addon_qty - rq)
        state.latched_addon_sl = 0.0
        state.level = 0
        state.last_trigger_px = mark_px
        return {
            "action": "STOP_ADDON_ONLY",
            "delta_qty": rq,
            "addon_sl": triggered_addon_sl,
            "base_sl": state.latched_base_sl,
        }""",
            "triggered_addon_sl = float(state.latched_addon_sl)",
        ),
        # 8. crypto_trading/risk_manager.py
        (
            root / "crypto_trading/risk_manager.py",
            "exempt_above_principal_from_daily_pnl_halt",
            "        if self.daily_pnl < -self.current_capital * self.daily_loss_limit:\n",
            "        if (not _above_principal) and self.daily_pnl < -self.current_capital * self.daily_loss_limit:\n",
            "(not _above_principal) and self.daily_pnl < -self.current_capital",
        ),
        (
            root / "crypto_trading/risk_manager.py",
            "exempt_above_principal_from_live_daily_loss",
            "            if s_max_daily > 0 and self.daily_pnl < -s_max_daily:\n",
            "            if (not _above_principal) and s_max_daily > 0 and self.daily_pnl < -s_max_daily:\n",
            "(not _above_principal) and s_max_daily > 0",
        ),
        # 9. crypto_trading/meta_labeling.py
        (
            root / "crypto_trading/meta_labeling.py",
            "verify_sha256_before_joblib_load",
            """                import joblib
                model = joblib.load(w_path)
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(features_df[req_cols].fillna(0.0))[:, 1]
                    return pd.Series(np.clip(probs, 0.0, 1.0), index=features_df.index, dtype=float)
        except Exception:
            pass""",
            """                expected_sha = str(m_info.get("weights_sha256") or m_info.get("sha256") or "").strip().lower()
                actual_sha = hashlib.sha256(w_path.read_bytes()).hexdigest().lower()
                if not expected_sha or expected_sha != actual_sha:
                    raise ValueError(f"Model weight SHA-256 mismatch for {w_path.name}")
                import joblib
                model = joblib.load(w_path)
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(features_df[req_cols].fillna(0.0))[:, 1]
                    return pd.Series(np.clip(probs, 0.0, 1.0), index=features_df.index, dtype=float)
        except Exception as _ml_exc:
            import logging as _ml_log
            _ml_log.getLogger(__name__).warning("meta_labeling joblib load rejected/fallback: %s", _ml_exc)""",
            'expected_sha = str(m_info.get("weights_sha256")',
        ),
        # 10. crypto_trading/bot_runner.py
        (
            root / "crypto_trading/bot_runner.py",
            "oi_flush_for_pyramiding_strategy",
            '                elif getattr(self.strategy, "requires_derivatives", False) and not os.getenv("PYTEST_CURRENT_TEST"):\n',
            '                elif (getattr(self.strategy, "requires_derivatives", False) or getattr(self.strategy, "enable_pyramiding", False)) and not os.getenv("PYTEST_CURRENT_TEST"):\n',
            'getattr(self.strategy, "enable_pyramiding", False)) and not os.getenv',
        ),
        (
            root / "crypto_trading/bot_runner.py",
            "conservative_taker_exit_mode",
            '                exit_mode="maker",\n',
            '                exit_mode="taker",\n',
            'exit_mode="taker",',
        ),
        # 11. crypto_trading/multi_symbol_runner.py
        (
            root / "crypto_trading/multi_symbol_runner.py",
            "pass_free_balance_usdt_to_bot_step",
            "                    bot.step(max_notional_usdt=approved_notional, btc_df=btc_df)\n",
            "                    bot.step(max_notional_usdt=approved_notional, btc_df=btc_df, free_balance_usdt=float(getattr(bot, 'balance_usdt', 0.0) or 0.0))\n",
            "free_balance_usdt=float(getattr(bot, 'balance_usdt'",
        ),
        # 12. crypto_trading/position_lifecycle.py
        (
            root / "crypto_trading/position_lifecycle.py",
            "exclude_pyramiding_from_partial_tp_and_guard_zero_sl",
            """        if (
            partial_tp_mult > 0
            and not getattr(self, "partial_tp_taken", False)
            and atr > 0
            and self.position >= min_qty * 2
        ):""",
            """        if (
            partial_tp_mult > 0
            and not getattr(self, "partial_tp_taken", False)
            and not getattr(getattr(self, "strategy", None), "enable_pyramiding", False)
            and not bool(getattr(self, "pyramid_managed_stop", False))
            and atr > 0
            and self.position >= min_qty * 2
        ):""",
            'not getattr(getattr(self, "strategy", None), "enable_pyramiding", False)',
        ),
        (
            root / "crypto_trading/position_lifecycle.py",
            "guard_zero_active_stop_loss_short",
            """                    self.active_stop_loss = (
                        max(self.active_stop_loss, self.entry_price * 1.0016)
                        if is_long
                        else min(self.active_stop_loss, self.entry_price * 0.9984)
                    )""",
            """                    self.active_stop_loss = (
                        max(self.active_stop_loss, self.entry_price * 1.0016)
                        if is_long
                        else (min(self.active_stop_loss, self.entry_price * 0.9984) if self.active_stop_loss > 0 else self.entry_price * 0.9984)
                    )""",
            "if self.active_stop_loss > 0 else self.entry_price * 0.9984",
        ),
        # 13. web_ui/control_routes.py
        (
            root / "web_ui/control_routes.py",
            "partial_close_bitunix_live_branch_and_unknown_400",
            """                    return self._send_json_response({"success": False, "message": "目前無持倉可減倉"})

                raw_pos = float(getattr(bot, "position", 0.0) or 0.0)""",
            """                    return self._send_json_response({"success": False, "message": "目前無持倉可減倉"})

                if exec_mode == "BITUNIX_LIVE":
                    _bx = getattr(APP_STATE, "bitunix_client", None)
                    if _bx is None:
                        return self._send_json_response({"success": False, "message": "Bitunix client 未初始化"}, status=400)
                    positions = _bx.fetch_positions() or []
                    _target_sym = str(symbol or "").replace("/", "").upper()
                    for pos in positions:
                        _pos_sym = str(pos.get("symbol") or "").replace("/", "").upper()
                        if _target_sym and _pos_sym and _pos_sym != _target_sym:
                            continue
                        contracts = abs(float(pos.get("contracts") or pos.get("positionAmt") or 0.0))
                        if contracts > 0:
                            close_qty = round(contracts * pct, 4)
                            pos_side = str(pos.get("side") or "LONG").upper()
                            close_side = "SELL" if pos_side == "LONG" else "BUY"
                            res = _bx.create_order(
                                symbol=symbol, side=close_side, order_type="market", amount=close_qty, reduce_only=True
                            )
                            self._write_audit(
                                "crypto_order",
                                "partial_close",
                                "OK" if res.get("success") else "FAILED",
                                actor=actor,
                                entity_type="symbol",
                                entity_id=str(symbol),
                                details={"mode": exec_mode, "side": close_side, "qty": close_qty, "reduce_only": True},
                            )
                            return self._send_json_response(res)
                    return self._send_json_response({"success": False, "message": "目前無實盤持倉可減倉"})

                if exec_mode != "LOCAL_PAPER":
                    return self._send_json_response({"success": False, "message": f"不支援的執行模式: {exec_mode}"}, status=400)

                raw_pos = float(getattr(bot, "position", 0.0) or 0.0)""",
            'if exec_mode == "BITUNIX_LIVE":\n                    _bx = getattr(APP_STATE, "bitunix_client", None)',
        ),
    ]


def main(root_dir: str | None = None) -> int:
    root = Path(root_dir).resolve() if root_dir else Path(__file__).resolve().parent.parent
    patches = build_patches(root)
    counts = {"APPLIED": 0, "ALREADY_PATCHED": 0, "SKIP_MISSING": 0, "MISMATCH": 0}
    for path, name, old, new, marker in patches:
        status, msg = _apply_patch(path, name, old, new, marker)
        counts[status] += 1
        print(f"[{status}] {msg}")
    print(f"\nSUMMARY: {counts}")
    return 1 if counts["MISMATCH"] > 0 else 0


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    raise SystemExit(main(arg))
