#!/usr/bin/env python3
"""P114: Profit-Maximization Submission Upgrade.

Evidence-backed by WorldQuant BRAIN KB v165-v167:
1. Live Pyramid Multiplier EV family ranking + Two-Tier Value Factor priority + D0/Atom/Genius Tie-Breaker.
2. Async Retry-After polling for /correlations/prod & /correlations/power-pool.
3. Non-blocking background Top-8 prod_corr pre-fetcher persisted to brain_alpha_corr_cache (graceful fallback).
4. Instant local self_corr enrichment + AC-safe (<0.30) Power Pool auto-routing in flush_daily_candidates.
"""
from __future__ import annotations

from pathlib import Path
import py_compile
import sys

ROOT = Path(__file__).resolve().parent.parent


def patch_consultant_rules(repo_root: Path) -> bool:
    p = repo_root / "worldquant_brain" / "consultant_rules.py"
    src = p.read_text(encoding="utf-8")
    orig = src

    if "P114_PROFIT_MAX_LADDER" not in src:
        old_sig = (
            "def order_candidates_cluster_ladder(\n"
            "    candidates: Sequence[Mapping[str, Any]],\n"
            "    *,\n"
            "    skeleton_fn: Any = None,\n"
            "    sharpe_step_ratio: float = 1.10,\n"
            "    require_value_factor: bool = True,\n"
            "    interleave_families: bool = True,\n"
            ") -> list[dict[str, Any]]:"
        )
        new_sig = (
            "def order_candidates_cluster_ladder(\n"
            "    candidates: Sequence[Mapping[str, Any]],\n"
            "    *,\n"
            "    skeleton_fn: Any = None,\n"
            "    sharpe_step_ratio: float = 1.10,\n"
            "    require_value_factor: bool = True,\n"
            "    interleave_families: bool = True,\n"
            "    live_pyramid_multipliers: Mapping[tuple[str, int, str], float] | None = None,\n"
            "    prioritize_value_factor: bool = True,\n"
            ") -> list[dict[str, Any]]:\n"
            "    # P114_PROFIT_MAX_LADDER"
        )
        if old_sig not in src:
            raise RuntimeError("Could not find order_candidates_cluster_ladder signature in consultant_rules.py")
        src = src.replace(old_sig, new_sig, 1)

        old_rank = (
            "        peak_sharpe = max(sh_vals)\n"
            "        peak_dsr = max(safe_float(r.get(\"dsr_prob\"), 0.0) for r in asc)\n"
            "        peak_fitness = max(safe_float(r.get(\"fitness\"), 0.0) for r in asc)\n"
            "        family_ladders.append((peak_sharpe, peak_dsr, peak_fitness, ladder))\n"
            "\n"
            "    # Rank families best_first by peak Sharpe, DSR probability & Fitness\n"
            "    family_ladders.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)\n"
            "\n"
            "    if not interleave_families:\n"
            "        out: list[dict[str, Any]] = []\n"
            "        for _, _, _, lad in family_ladders:\n"
            "            out.extend(lad)\n"
            "        return out\n"
            "\n"
            "    # Round-robin across top families so daily 4-alpha quota diversifies across orthogonal families first\n"
            "    out = []\n"
            "    queues = [list(lad) for _, _, _, lad in family_ladders]"
        )
        new_rank = (
            "        peak_sharpe = max(sh_vals)\n"
            "        peak_dsr = max(safe_float(r.get(\"dsr_prob\"), 0.0) for r in asc)\n"
            "        peak_fitness = max(safe_float(r.get(\"fitness\"), 0.0) for r in asc)\n"
            "        # P114: Profit-max family scoring (D0 + Value Factor Tier + Live Pyramid EV + Genius field tie-breaker)\n"
            "        _use_ev_rank = (live_pyramid_multipliers is not None) or any(\n"
            "            r.get(\"prod_correlation\") is not None or r.get(\"pyramid_multiplier\") is not None\n"
            "            for r in ladder\n"
            "        )\n"
            "        _has_d0 = 0\n"
            "        _peak_vf = 0\n"
            "        _peak_ev = 0.0\n"
            "        _min_fields = 999\n"
            "        for _lr in ladder:\n"
            "            _sett = _lr.get(\"settings\") if isinstance(_lr.get(\"settings\"), Mapping) else {}\n"
            "            _reg = str(_lr.get(\"region\") or _sett.get(\"region\") or \"USA\").strip().upper() or \"USA\"\n"
            "            _dly = safe_int(_lr.get(\"delay\") if _lr.get(\"delay\") is not None else _sett.get(\"delay\"), 1)\n"
            "            if _dly == 0:\n"
            "                _has_d0 = 1\n"
            "            _vf_ok = 1 if evaluate_consultant_alpha_quality(_lr).get(\"passed_value_factor\") else 0\n"
            "            _peak_vf = max(_peak_vf, _vf_ok)\n"
            "            _cat = str(_lr.get(\"category\") or _infer_pyramid_category(_lr) or \"other\").strip().lower()\n"
            "            _pm = safe_float(_lr.get(\"pyramid_multiplier\"), 0.0)\n"
            "            if _pm <= 0.0 and live_pyramid_multipliers:\n"
            "                _pm = safe_float(live_pyramid_multipliers.get((_reg, _dly, _cat)), 1.0)\n"
            "            if _pm <= 0.0:\n"
            "                _pm = 1.0\n"
            "            _pcorr = _lr.get(\"prod_correlation\")\n"
            "            _scorr = _lr.get(\"local_self_correlation\") if _lr.get(\"local_self_correlation\") is not None else _lr.get(\"self_correlation\")\n"
            "            _eff_corr = safe_float(_pcorr, safe_float(_scorr, 0.45))\n"
            "            _expr = str(_lr.get(\"expression\") or \"\")\n"
            "            _tag = tag_special_alpha_programs(_expr, sharpe=safe_float(_lr.get(\"sharpe\"), 0.0), region=_reg, self_correlation=(safe_float(_scorr, 0.0) if _scorr is not None else None)) if _expr else {}\n"
            "            _pp_ac_safe = bool(_tag.get(\"power_pool_eligible\")) and (safe_float(_scorr, 0.0) < 0.30 if _scorr is not None else True)\n"
            "            _lr[\"p114_power_pool_ac_safe\"] = _pp_ac_safe\n"
            "            _lr[\"p114_vf_tier\"] = 1 if _vf_ok else 2\n"
            "            _is_atom = bool(_tag.get(\"atom_eligible\") or _tag.get(\"single_dataset\"))\n"
            "            _ev = compute_expected_alpha_value(\n"
            "                region=_reg,\n"
            "                fitness=max(0.01, safe_float(_lr.get(\"fitness\"), 0.0)),\n"
            "                prod_correlation=_eff_corr,\n"
            "                pyramid_multiplier=_pm,\n"
            "                is_power_pool_combined=_pp_ac_safe,\n"
            "            )\n"
            "            if _dly == 0:\n"
            "                _ev *= 1.25\n"
            "            if _is_atom:\n"
            "                _ev *= 1.10\n"
            "            _lr[\"p114_ev_score\"] = round(_ev, 6)\n"
            "            _peak_ev = max(_peak_ev, _ev)\n"
            "            _f_cnt = len(set(re.findall(r\"\\b[a-z][a-z0-9_]{2,}\\b\", _expr.lower()))) if _expr else 999\n"
            "            _min_fields = min(_min_fields, _f_cnt)\n"
            "        _sort_key = (\n"
            "            _has_d0 if _use_ev_rank else 0,\n"
            "            _peak_vf if prioritize_value_factor else 0,\n"
            "            round(_peak_ev, 6) if _use_ev_rank else 0.0,\n"
            "            peak_sharpe,\n"
            "            peak_dsr,\n"
            "            peak_fitness,\n"
            "            -_min_fields,\n"
            "        )\n"
            "        family_ladders.append((_sort_key, ladder))\n"
            "\n"
            "    # Rank families by P114 profit-max key (D0, VF tier, Live Pyramid EV, Sharpe, DSR, Fitness, -fields)\n"
            "    family_ladders.sort(key=lambda t: t[0], reverse=True)\n"
            "\n"
            "    if not interleave_families:\n"
            "        out: list[dict[str, Any]] = []\n"
            "        for _, lad in family_ladders:\n"
            "            out.extend(lad)\n"
            "        return out\n"
            "\n"
            "    # Round-robin across top families so daily 4-alpha quota diversifies across orthogonal families first\n"
            "    out = []\n"
            "    queues = [list(lad) for _, lad in family_ladders]"
        )
        if old_rank not in src:
            raise RuntimeError("Could not find family_ladders ranking block in consultant_rules.py")
        src = src.replace(old_rank, new_rank, 1)

        # Update type annotation for family_ladders
        src = src.replace(
            "family_ladders: list[tuple[float, float, float, list[dict[str, Any]]]] = []",
            "family_ladders: list[tuple[tuple[Any, ...], list[dict[str, Any]]]] = []",
            1,
        )

    if src != orig:
        p.write_text(src, encoding="utf-8")
        py_compile.compile(str(p), doraise=True)
        return True
    py_compile.compile(str(p), doraise=True)
    return False


def patch_submit_api(repo_root: Path) -> bool:
    p = repo_root / "worldquant_brain" / "submit_api.py"
    src = p.read_text(encoding="utf-8")
    orig = src

    # 1) Upgrade fetch_prod_correlation & fetch_power_pool_correlation with async Retry-After polling + cache helper
    if "P114_ASYNC_CORR_POLLING" not in src:
        old_corr_block = (
            "    # --- P108 Consultant Advanced BRAIN API Endpoints ---\n"
            "    def fetch_prod_correlation(self, alpha_id: str, timeout: float = 20.0) -> dict[str, Any]:\n"
            "        if getattr(self, \"offline_mode\", True) or not alpha_id:\n"
            "            return {\"ok\": False, \"max_corr\": None, \"reason\": \"OFFLINE_OR_EMPTY\"}\n"
            "        url = f\"{self.base_url}/alphas/{alpha_id}/correlations/prod\"\n"
            "        try:\n"
            "            resp = self.session.get(url, timeout=timeout)\n"
            "            if resp.status_code == 200:\n"
            "                data = resp.json() if resp.content else {}\n"
            "                return {\"ok\": True, \"max_corr\": data.get(\"max\"), \"min_corr\": data.get(\"min\"), \"raw\": data}\n"
            "            return {\"ok\": False, \"status_code\": resp.status_code, \"max_corr\": None}\n"
            "        except Exception as exc:\n"
            "            return {\"ok\": False, \"error\": str(exc), \"max_corr\": None}\n"
            "\n"
            "    def fetch_power_pool_correlation(self, alpha_id: str, timeout: float = 20.0) -> dict[str, Any]:\n"
            "        if getattr(self, \"offline_mode\", True) or not alpha_id:\n"
            "            return {\"ok\": False, \"max_corr\": None, \"reason\": \"OFFLINE_OR_EMPTY\"}\n"
            "        url = f\"{self.base_url}/alphas/{alpha_id}/correlations/power-pool\"\n"
            "        try:\n"
            "            resp = self.session.get(url, timeout=timeout)\n"
            "            if resp.status_code == 200:\n"
            "                data = resp.json() if resp.content else {}\n"
            "                return {\"ok\": True, \"max_corr\": data.get(\"max\"), \"min_corr\": data.get(\"min\"), \"raw\": data}\n"
            "            return {\"ok\": False, \"status_code\": resp.status_code, \"max_corr\": None}\n"
            "        except Exception as exc:\n"
            "            return {\"ok\": False, \"error\": str(exc), \"max_corr\": None}"
        )
        new_corr_block = (
            "    # --- P108/P114 Consultant Advanced BRAIN API Endpoints (Async Retry-After Polling) ---\n"
            "    # P114_ASYNC_CORR_POLLING\n"
            "    def _poll_async_correlation_endpoint(\n"
            "        self,\n"
            "        alpha_id: str,\n"
            "        kind: str,\n"
            "        *,\n"
            "        timeout: float = 20.0,\n"
            "        max_polls: int = 6,\n"
            "        max_wait_sec: float = 45.0,\n"
            "        sleep_fn: Any = None,\n"
            "    ) -> dict[str, Any]:\n"
            "        if getattr(self, \"offline_mode\", True) or not alpha_id:\n"
            "            return {\"ok\": False, \"max_corr\": None, \"reason\": \"OFFLINE_OR_EMPTY\"}\n"
            "        url = f\"{self.base_url}/alphas/{alpha_id}/correlations/{kind}\"\n"
            "        _sleep = sleep_fn or time.sleep\n"
            "        deadline = time.monotonic() + max(1.0, float(max_wait_sec))\n"
            "        polls = max(1, int(max_polls))\n"
            "        last_code = None\n"
            "        for attempt in range(polls):\n"
            "            try:\n"
            "                resp = self.session.get(url, timeout=timeout)\n"
            "                last_code = getattr(resp, \"status_code\", None)\n"
            "                if last_code == 200:\n"
            "                    raw_content = getattr(resp, \"content\", b\"\") or b\"\"\n"
            "                    if raw_content:\n"
            "                        data = resp.json()\n"
            "                        if isinstance(data, dict) and (data.get(\"max\") is not None or data.get(\"min\") is not None or data.get(\"records\")):\n"
            "                            mx = data.get(\"max\")\n"
            "                            if mx is None and isinstance(data.get(\"records\"), list) and data[\"records\"]:\n"
            "                                vals = [abs(safe_float(r[-1], 0.0)) for r in data[\"records\"] if isinstance(r, (list, tuple)) and r]\n"
            "                                mx = max(vals) if vals else None\n"
            "                            return {\"ok\": True, \"max_corr\": mx, \"min_corr\": data.get(\"min\"), \"raw\": data, \"polls\": attempt + 1}\n"
            "                    ra_hdr = getattr(resp, \"headers\", {}).get(\"Retry-After\")\n"
            "                    wait_s = min(15.0, max(1.0, safe_float(ra_hdr, 2.0)))\n"
            "                    if attempt + 1 < polls and time.monotonic() + wait_s <= deadline:\n"
            "                        _sleep(wait_s)\n"
            "                        continue\n"
            "                    return {\"ok\": False, \"max_corr\": None, \"status_code\": 200, \"reason\": \"ASYNC_PENDING\", \"polls\": attempt + 1}\n"
            "                if last_code == 429:\n"
            "                    ra_hdr = getattr(resp, \"headers\", {}).get(\"Retry-After\")\n"
            "                    wait_s = min(20.0, max(2.0, safe_float(ra_hdr, 4.0)))\n"
            "                    if attempt + 1 < polls and time.monotonic() + wait_s <= deadline:\n"
            "                        _sleep(wait_s)\n"
            "                        continue\n"
            "                return {\"ok\": False, \"status_code\": last_code, \"max_corr\": None, \"polls\": attempt + 1}\n"
            "            except Exception as exc:\n"
            "                return {\"ok\": False, \"error\": str(exc), \"max_corr\": None, \"polls\": attempt + 1}\n"
            "        return {\"ok\": False, \"status_code\": last_code, \"max_corr\": None, \"reason\": \"ASYNC_TIMEOUT\"}\n"
            "\n"
            "    def fetch_prod_correlation(\n"
            "        self,\n"
            "        alpha_id: str,\n"
            "        timeout: float = 20.0,\n"
            "        max_polls: int = 6,\n"
            "        max_wait_sec: float = 45.0,\n"
            "        sleep_fn: Any = None,\n"
            "    ) -> dict[str, Any]:\n"
            "        return self._poll_async_correlation_endpoint(\n"
            "            alpha_id, \"prod\", timeout=timeout, max_polls=max_polls, max_wait_sec=max_wait_sec, sleep_fn=sleep_fn\n"
            "        )\n"
            "\n"
            "    def fetch_power_pool_correlation(\n"
            "        self,\n"
            "        alpha_id: str,\n"
            "        timeout: float = 20.0,\n"
            "        max_polls: int = 6,\n"
            "        max_wait_sec: float = 45.0,\n"
            "        sleep_fn: Any = None,\n"
            "    ) -> dict[str, Any]:\n"
            "        return self._poll_async_correlation_endpoint(\n"
            "            alpha_id, \"power-pool\", timeout=timeout, max_polls=max_polls, max_wait_sec=max_wait_sec, sleep_fn=sleep_fn\n"
            "        )\n"
            "\n"
            "    def _ensure_alpha_corr_cache_table(self, conn: Any) -> None:\n"
            "        conn.execute(\n"
            "            \"CREATE TABLE IF NOT EXISTS brain_alpha_corr_cache (\"\n"
            "            \"alpha_id TEXT PRIMARY KEY, \"\n"
            "            \"prod_corr REAL, \"\n"
            "            \"power_pool_corr REAL, \"\n"
            "            \"local_self_corr REAL, \"\n"
            "            \"updated_at TEXT NOT NULL)\"\n"
            "        )\n"
            "\n"
            "    def _load_alpha_corr_cache_map(self, db_p: Path, alpha_ids: list[str]) -> dict[str, dict[str, float | None]]:\n"
            "        out: dict[str, dict[str, float | None]] = {}\n"
            "        if not alpha_ids or not db_p.exists():\n"
            "            return out\n"
            "        try:\n"
            "            conn = open_managed_connection(db_p, timeout=10.0)\n"
            "            try:\n"
            "                self._ensure_alpha_corr_cache_table(conn)\n"
            "                for r in conn.execute(\n"
            "                    \"SELECT alpha_id, prod_corr, power_pool_corr, local_self_corr FROM brain_alpha_corr_cache\"\n"
            "                ).fetchall():\n"
            "                    aid = str(r[0])\n"
            "                    if aid in alpha_ids:\n"
            "                        out[aid] = {\n"
            "                            \"prod_corr\": (float(r[1]) if r[1] is not None else None),\n"
            "                            \"power_pool_corr\": (float(r[2]) if r[2] is not None else None),\n"
            "                            \"local_self_corr\": (float(r[3]) if r[3] is not None else None),\n"
            "                        }\n"
            "            finally:\n"
            "                conn.close()\n"
            "        except Exception as _exc:\n"
            "            logger.debug(\"load_alpha_corr_cache_map skipped: %s\", _exc)\n"
            "        return out\n"
            "\n"
            "    def _upsert_alpha_corr_cache(\n"
            "        self,\n"
            "        db_p: Path,\n"
            "        alpha_id: str,\n"
            "        *,\n"
            "        prod_corr: float | None = None,\n"
            "        power_pool_corr: float | None = None,\n"
            "        local_self_corr: float | None = None,\n"
            "    ) -> None:\n"
            "        try:\n"
            "            conn = open_managed_connection(db_p, timeout=10.0)\n"
            "            try:\n"
            "                self._ensure_alpha_corr_cache_table(conn)\n"
            "                now_iso = datetime.now(timezone.utc).isoformat()\n"
            "                conn.execute(\n"
            "                    \"INSERT INTO brain_alpha_corr_cache (alpha_id, prod_corr, power_pool_corr, local_self_corr, updated_at) \"\n"
            "                    \"VALUES (?, ?, ?, ?, ?) \"\n"
            "                    \"ON CONFLICT(alpha_id) DO UPDATE SET \"\n"
            "                    \"prod_corr = COALESCE(excluded.prod_corr, brain_alpha_corr_cache.prod_corr), \"\n"
            "                    \"power_pool_corr = COALESCE(excluded.power_pool_corr, brain_alpha_corr_cache.power_pool_corr), \"\n"
            "                    \"local_self_corr = COALESCE(excluded.local_self_corr, brain_alpha_corr_cache.local_self_corr), \"\n"
            "                    \"updated_at = excluded.updated_at\",\n"
            "                    (str(alpha_id), prod_corr, power_pool_corr, local_self_corr, now_iso),\n"
            "                )\n"
            "                conn.commit()\n"
            "            finally:\n"
            "                conn.close()\n"
            "        except Exception as _exc:\n"
            "            logger.debug(\"upsert_alpha_corr_cache skipped for %s: %s\", alpha_id, _exc)\n"
            "\n"
            "    def prefetch_top_candidates_prod_corr_async(self, candidates: list[dict[str, Any]], *, max_items: int = 8) -> bool:\n"
            "        \"\"\"P114: Non-blocking daemon thread polling /correlations/prod for top candidates missing cached prod_corr.\"\"\"\n"
            "        if getattr(self, \"offline_mode\", True) or not candidates:\n"
            "            return False\n"
            "        if getattr(self, \"_p114_corr_prefetch_running\", False):\n"
            "            return False\n"
            "        db_p = Path(self._quota_db())\n"
            "        targets = [\n"
            "            (str(c.get(\"alpha_id\") or \"\"), bool(c.get(\"p114_power_pool_ac_safe\")))\n"
            "            for c in candidates\n"
            "            if c.get(\"alpha_id\") and c.get(\"prod_correlation\") is None\n"
            "        ][: max(1, int(max_items))]\n"
            "        if not targets:\n"
            "            return False\n"
            "        self._p114_corr_prefetch_running = True\n"
            "        import threading as _thr\n"
            "\n"
            "        def _worker() -> None:\n"
            "            try:\n"
            "                for aid, check_pp in targets:\n"
            "                    try:\n"
            "                        pr = self.fetch_prod_correlation(aid, timeout=20.0, max_polls=20, max_wait_sec=150.0)\n"
            "                        p_val = safe_float(pr.get(\"max_corr\"), None) if pr.get(\"ok\") and pr.get(\"max_corr\") is not None else None\n"
            "                        pp_val = None\n"
            "                        if check_pp:\n"
            "                            ppr = self.fetch_power_pool_correlation(aid, timeout=20.0, max_polls=10, max_wait_sec=60.0)\n"
            "                            if ppr.get(\"ok\") and ppr.get(\"max_corr\") is not None:\n"
            "                                pp_val = safe_float(ppr.get(\"max_corr\"), None)\n"
            "                        if p_val is not None or pp_val is not None:\n"
            "                            self._upsert_alpha_corr_cache(db_p, aid, prod_corr=p_val, power_pool_corr=pp_val)\n"
            "                    except Exception as _wexc:\n"
            "                        logger.debug(\"P114 bg prod_corr prefetch skipped for %s: %s\", aid, _wexc)\n"
            "            finally:\n"
            "                self._p114_corr_prefetch_running = False\n"
            "\n"
            "        _thr.Thread(target=_worker, name=\"brain-p114-prod-corr\", daemon=True).start()\n"
            "        return True"
        )
        if old_corr_block not in src:
            raise RuntimeError("Could not locate P108 fetch_prod_correlation block in submit_api.py")
        src = src.replace(old_corr_block, new_corr_block, 1)

    # 2) Wire Live Pyramid Multipliers + cached corr + local self_corr + background Top-8 prefetch into flush_daily_candidates
    if "P114_FLUSH_PROFIT_MAX" not in src:
        old_flush_order = (
            "                _ordered = order_candidates_cluster_ladder(\n"
            "                    _as_dicts,\n"
            "                    skeleton_fn=extract_expression_skeleton,\n"
            "                    sharpe_step_ratio=1.10,\n"
            "                    require_value_factor=False,\n"
            "                    interleave_families=True,\n"
            "                )\n"
            "                # Preserve full ascending +10% Sharpe DP ladder rungs per skeleton\n"
            "                eligible_rows = list(_ordered)"
        )
        new_flush_order = (
            "                # P114_FLUSH_PROFIT_MAX: enrich with live pyramid multipliers + cached prod_corr + local self_corr\n"
            "                _live_pyr_map: dict[tuple[str, int, str], float] = {}\n"
            "                if not getattr(self, \"offline_mode\", True) and hasattr(self, \"fetch_pyramid_live_state\"):\n"
            "                    try:\n"
            "                        _ps = self.fetch_pyramid_live_state(timeout=10.0)\n"
            "                        _mults = _ps.get(\"multipliers\") if isinstance(_ps, dict) else []\n"
            "                        if isinstance(_mults, dict):\n"
            "                            _mults = _mults.get(\"pyramids\") or _mults.get(\"results\") or []\n"
            "                        for _pm_item in (_mults or []):\n"
            "                            if isinstance(_pm_item, dict):\n"
            "                                _pr = str(_pm_item.get(\"region\") or \"USA\").strip().upper()\n"
            "                                _pd = safe_int(_pm_item.get(\"delay\"), 1)\n"
            "                                _pc_raw = _pm_item.get(\"category\")\n"
            "                                _pc = str(_pc_raw.get(\"id\") if isinstance(_pc_raw, dict) else (_pc_raw or \"other\")).strip().lower()\n"
            "                                _mv = safe_float(_pm_item.get(\"multiplier\"), 1.0)\n"
            "                                if _mv > 0.0:\n"
            "                                    _live_pyr_map[(_pr, _pd, _pc)] = _mv\n"
            "                    except Exception as _pyr_exc:\n"
            "                        logger.debug(\"P114 live pyramid fetch skipped: %s\", _pyr_exc)\n"
            "                _corr_cache = self._load_alpha_corr_cache_map(db_p, [str(x.get(\"alpha_id\") or \"\") for x in _as_dicts]) if hasattr(self, \"_load_alpha_corr_cache_map\") else {}\n"
            "                _enriched_dicts: list[dict[str, Any]] = []\n"
            "                for _d in _as_dicts:\n"
            "                    _aid_d = str(_d.get(\"alpha_id\") or \"\")\n"
            "                    _cc = _corr_cache.get(_aid_d) or {}\n"
            "                    if _cc.get(\"prod_corr\") is not None:\n"
            "                        _d[\"prod_correlation\"] = _cc[\"prod_corr\"]\n"
            "                        if float(_cc[\"prod_corr\"]) >= 0.70:\n"
            "                            continue  # Skip confirmed high prod_corr\n"
            "                    if _cc.get(\"power_pool_corr\") is not None:\n"
            "                        _d[\"power_pool_correlation\"] = _cc[\"power_pool_corr\"]\n"
            "                    if _cc.get(\"local_self_corr\") is not None:\n"
            "                        _d[\"local_self_correlation\"] = _cc[\"local_self_corr\"]\n"
            "                    elif hasattr(self, \"check_local_active_self_correlation\") and _aid_d:\n"
            "                        try:\n"
            "                            _reg_d = str((_d.get(\"settings\") or {}).get(\"region\") or \"USA\").strip().upper()\n"
            "                            _lsc = self.check_local_active_self_correlation(_aid_d, region=_reg_d, threshold=0.70)\n"
            "                            if isinstance(_lsc, dict) and _lsc.get(\"max_corr\") is not None:\n"
            "                                _d[\"local_self_correlation\"] = float(_lsc[\"max_corr\"])\n"
            "                                if hasattr(self, \"_upsert_alpha_corr_cache\"):\n"
            "                                    self._upsert_alpha_corr_cache(db_p, _aid_d, local_self_corr=float(_lsc[\"max_corr\"]))\n"
            "                        except Exception:\n"
            "                            pass\n"
            "                    _enriched_dicts.append(_d)\n"
            "                _ordered = order_candidates_cluster_ladder(\n"
            "                    _enriched_dicts,\n"
            "                    skeleton_fn=extract_expression_skeleton,\n"
            "                    sharpe_step_ratio=1.10,\n"
            "                    require_value_factor=False,\n"
            "                    interleave_families=True,\n"
            "                    live_pyramid_multipliers=(_live_pyr_map or None),\n"
            "                    prioritize_value_factor=True,\n"
            "                )\n"
            "                if hasattr(self, \"prefetch_top_candidates_prod_corr_async\") and _ordered:\n"
            "                    self.prefetch_top_candidates_prod_corr_async(_ordered, max_items=8)\n"
            "                # Preserve full ascending +10% Sharpe DP ladder rungs per skeleton\n"
            "                eligible_rows = list(_ordered)"
        )
        if old_flush_order not in src:
            raise RuntimeError("Could not locate order_candidates_cluster_ladder call in submit_api.py")
        src = src.replace(old_flush_order, new_flush_order, 1)

    # 3) Auto-route AC-safe (<0.30) Power Pool eligible alphas inside flush_daily_candidates submit_alpha call
    if "P114_POWER_POOL_AUTO_ROUTE" not in src:
        old_submit_call = (
            "            res = self.submit_alpha(\n"
            "                aid,\n"
            "                max_daily_submissions=limit,\n"
            "                enforce_checks=True,\n"
            "                day_str=day,\n"
            "                is_consultant_reserve=_is_res_row,\n"
            "                overfit_probes=_row_probes,\n"
            "            )"
        )
        new_submit_call = (
            "            # P114_POWER_POOL_AUTO_ROUTE: auto-tag AC-safe (<0.30) Power Pool gems when eligible\n"
            "            _pp_auto = bool(row.get(\"p114_power_pool_ac_safe\")) if isinstance(row, dict) else False\n"
            "            _pp_corr_cached = row.get(\"power_pool_correlation\") if isinstance(row, dict) else None\n"
            "            if _pp_auto and _pp_corr_cached is not None and float(_pp_corr_cached) >= 0.30:\n"
            "                _pp_auto = False\n"
            "            res = self.submit_alpha(\n"
            "                aid,\n"
            "                max_daily_submissions=limit,\n"
            "                enforce_checks=True,\n"
            "                day_str=day,\n"
            "                submission_type=(\"POWER_POOL_PURE\" if _pp_auto else \"\"),\n"
            "                power_pool_scope=(\"PURE\" if _pp_auto else \"\"),\n"
            "                is_consultant_reserve=_is_res_row,\n"
            "                overfit_probes=_row_probes,\n"
            "            )"
        )
        if old_submit_call not in src:
            raise RuntimeError("Could not locate submit_alpha call in flush_daily_candidates in submit_api.py")
        src = src.replace(old_submit_call, new_submit_call, 1)

    if src != orig:
        p.write_text(src, encoding="utf-8")
        py_compile.compile(str(p), doraise=True)
        return True
    py_compile.compile(str(p), doraise=True)
    return False


def write_p114_test(repo_root: Path) -> bool:
    tp = repo_root / "tests" / "test_p114_profit_max_submission.py"
    code = '''"""P114 behavioral tests: Live Pyramid EV ranking, VF two-tier, async prod_corr polling, Genius tie-breaker & Power Pool AC guard."""
from __future__ import annotations

from worldquant_brain.consultant_rules import order_candidates_cluster_ladder
from worldquant_brain.submit_api import BrainSubmitAPIMixin


def test_p114_live_pyramid_ev_and_value_factor_tier_ranking() -> None:
    cands = [
        # Crowded USA PV, high turnover (Tier 2 VF)
        {
            "alpha_id": "usa_hi_to",
            "expression": "rank(ts_delta(close, 5))",
            "sharpe": 2.30,
            "fitness": 1.40,
            "turnover": 0.55,
            "margin": 0.0008,
            "settings": {"region": "USA", "delay": 1},
            "category": "pv",
        },
        # Crowded USA PV, Tier 1 VF, low multiplier 0.8
        {
            "alpha_id": "usa_vf",
            "expression": "rank(ts_mean(volume, 20))",
            "sharpe": 2.10,
            "fitness": 1.35,
            "turnover": 0.18,
            "margin": 0.0012,
            "settings": {"region": "USA", "delay": 1},
            "category": "pv",
        },
        # Scarce EUR fundamental, Tier 1 VF, high multiplier 3.2
        {
            "alpha_id": "eur_vf_high_mult",
            "expression": "rank(assets / (liabilities + 1))",
            "sharpe": 1.95,
            "fitness": 1.35,
            "turnover": 0.15,
            "margin": 0.0015,
            "settings": {"region": "EUR", "delay": 1},
            "category": "fundamental",
        },
    ]
    live_mults = {("EUR", 1, "fundamental"): 3.2, ("USA", 1, "pv"): 0.8}
    ordered = order_candidates_cluster_ladder(
        cands,
        require_value_factor=False,
        live_pyramid_multipliers=live_mults,
        prioritize_value_factor=True,
    )
    ids = [r["alpha_id"] for r in ordered]
    assert ids[0] == "eur_vf_high_mult"
    assert ids[1] == "usa_vf"
    assert ids[2] == "usa_hi_to"


def test_p114_power_pool_ac_safe_and_genius_field_tie_breaker() -> None:
    cands = [
        {
            "alpha_id": "complex_many_fields",
            "expression": "group_neutralize(rank(assets / (liabilities + sales + ebitda + capex + 1)), subindustry)",
            "sharpe": 2.00,
            "fitness": 1.40,
            "turnover": 0.15,
            "margin": 0.0012,
            "settings": {"region": "USA", "delay": 1},
            "category": "fundamental",
            "local_self_correlation": 0.20,
        },
        {
            "alpha_id": "simple_pp_gem",
            "expression": "rank(assets / (liabilities + 1))",
            "sharpe": 2.00,
            "fitness": 1.40,
            "turnover": 0.15,
            "margin": 0.0012,
            "settings": {"region": "USA", "delay": 1},
            "category": "fundamental",
            "local_self_correlation": 0.18,
        },
    ]
    ordered = order_candidates_cluster_ladder(
        cands,
        require_value_factor=False,
        live_pyramid_multipliers={("USA", 1, "fundamental"): 1.5},
        prioritize_value_factor=True,
    )
    assert ordered[0]["alpha_id"] == "simple_pp_gem"
    assert ordered[0]["p114_power_pool_ac_safe"] is True


def test_p114_async_prod_corr_retry_after_polling() -> None:
    class _Resp:
        def __init__(self, code: int, body: bytes, ra: str | None = None, payload: dict | None = None):
            self.status_code = code
            self.content = body
            self.headers = {"Retry-After": ra} if ra else {}
            self._payload = payload or {}

        def json(self):
            return self._payload

    calls = {"n": 0}

    class _Sess:
        def get(self, url, timeout=20.0):
            calls["n"] += 1
            if calls["n"] < 3:
                return _Resp(200, b"", ra="1.0")
            return _Resp(200, b'{"max": 0.42, "min": -0.11}', payload={"max": 0.42, "min": -0.11})

    class _FakeSubmit(BrainSubmitAPIMixin):
        offline_mode = False
        base_url = "https://api.worldquantbrain.com"
        session = _Sess()

    res = _FakeSubmit().fetch_prod_correlation("abc123", max_polls=5, max_wait_sec=30.0, sleep_fn=lambda _: None)
    assert res["ok"] is True
    assert abs(float(res["max_corr"]) - 0.42) < 1e-9
    assert res["polls"] == 3
'''
    if not tp.exists() or tp.read_text(encoding="utf-8") != code:
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(code, encoding="utf-8")
        py_compile.compile(str(tp), doraise=True)
        return True
    return False


def main(repo_root: Path = ROOT) -> int:
    c_cr = patch_consultant_rules(repo_root)
    c_sa = patch_submit_api(repo_root)
    c_t = write_p114_test(repo_root)
    print(f"P114_APPLIED consultant_rules={c_cr} submit_api={c_sa} test={c_t}")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    raise SystemExit(main(target))
