#!/usr/bin/env python3
"""
P115 Power Pool End-to-End Submission & Mining Lane Upgrade
===========================================================
Idempotent surgical patcher enabling true Power Pool (Pure + Combined) Alpha
discovery, qualification, official 3-section description formatting, and
PowerPoolSelected tagging before submission:

1. worldquant_brain/submit_api.py:
   - Fix pre-submit description template to exact WorldQuant BRAIN headers:
       Idea: ...
       Rationale for data used: ...
       Rationale for operators used: ...
   - Upgrade patch_alpha_description() to support optional `tags` (adds
     "PowerPoolSelected" on Power Pool submissions via PATCH /alphas/{id}).
   - Upgrade verify_alpha_for_submission(..., is_power_pool=False) so Pure
     Power Pool alphas use official Power Pool rules (Sharpe >= 1.0, TO 1%-70%,
     <= 8 ops, <= 3 fields, exempt from Fitness / Prod Corr / IS Ladder /
     Regular Self-Corr, still strict on Quick-Sim / Sub-Universe / Weight).
   - Wire submit_alpha() to resolve Power Pool scope before verification and
     pass tags=["PowerPoolSelected"] on Power Pool submissions.
2. worldquant_brain/miner_service.py:
   - Add dedicated Pure Power Pool qualification & Stage-1->Stage-2 Full
     promotion lane in Consultant mode so valid Power Pool alphas (Sharpe >= 1.0,
     <= 8 ops, <= 3 fields, TO 1%-70%) are not dropped by Regular Sharpe/Fitness
     cutoffs.
3. tests/test_p115_power_pool_end_to_end.py:
   - Self-contained regression suite verifying all 3 upgrades.

Safe to run standalone OR after P113/P114. Does not touch .env or backups.
"""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _patch_submit_api(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    orig = src

    # 1) Add helper _format_brain_three_part_description + upgrade patch_alpha_description with optional tags
    if "P115_POWER_POOL_DESCRIPTION_AND_TAGS" not in src:
        old_patch_fn = (
            "    def patch_alpha_description(self, alpha_id: str, description: str) -> dict[str, Any]:\n"
            "        \"\"\"P103: Write >=100-char three-part Power Pool description via PATCH /alphas/{id}.\"\"\"\n"
            "        desc = str(description or \"\").strip()\n"
            "        if len(desc) < 100:\n"
            "            return {\"success\": False, \"status\": \"DESCRIPTION_TOO_SHORT\", \"length\": len(desc)}\n"
            "        if self.offline_mode:\n"
            "            return {\"success\": True, \"status\": \"OFFLINE_SKIPPED\", \"alpha_id\": alpha_id}\n"
            "        if not self.is_authenticated and not self.authenticate():\n"
            "            return {\"success\": False, \"status\": \"AUTH_FAILED\", \"alpha_id\": alpha_id}\n"
            "        try:\n"
            "            r = self.session.patch(\n"
            "                f\"{self.BASE_URL}/alphas/{alpha_id}\",\n"
            "                json={\"regular\": {\"description\": desc}},\n"
            "                timeout=min(self.timeout, 20.0),\n"
            "            )\n"
            "            return {\"success\": r.status_code in (200, 204), \"status_code\": r.status_code, \"alpha_id\": alpha_id}\n"
            "        except Exception as exc:\n"
            "            return {\"success\": False, \"status\": \"PATCH_ERROR\", \"error\": str(exc), \"alpha_id\": alpha_id}"
        )
        new_patch_fn = (
            "    @staticmethod\n"
            "    def format_official_alpha_description(\n"
            "        idea: str,\n"
            "        data_rationale: str,\n"
            "        operator_rationale: str,\n"
            "    ) -> str:\n"
            "        \"\"\"P115_POWER_POOL_DESCRIPTION_AND_TAGS: Official 3-section BRAIN description template.\"\"\"\n"
            "        i_txt = str(idea or \"\").strip()\n"
            "        d_txt = str(data_rationale or \"\").strip()\n"
            "        o_txt = str(operator_rationale or \"\").strip()\n"
            "        return (\n"
            "            f\"Idea: {i_txt}\\n\\n\"\n"
            "            f\"Rationale for data used: {d_txt}\\n\\n\"\n"
            "            f\"Rationale for operators used: {o_txt}\"\n"
            "        ).strip()\n\n"
            "    def patch_alpha_description(\n"
            "        self,\n"
            "        alpha_id: str,\n"
            "        description: str,\n"
            "        tags: list[str] | None = None,\n"
            "    ) -> dict[str, Any]:\n"
            "        \"\"\"P115: Write >=100-char official 3-part description (and optional tags like PowerPoolSelected) via PATCH /alphas/{id}.\"\"\"\n"
            "        desc = str(description or \"\").strip()\n"
            "        if len(desc) < 100:\n"
            "            return {\"success\": False, \"status\": \"DESCRIPTION_TOO_SHORT\", \"length\": len(desc)}\n"
            "        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]\n"
            "        if self.offline_mode:\n"
            "            return {\"success\": True, \"status\": \"OFFLINE_SKIPPED\", \"alpha_id\": alpha_id, \"tags\": clean_tags}\n"
            "        if not self.is_authenticated and not self.authenticate():\n"
            "            return {\"success\": False, \"status\": \"AUTH_FAILED\", \"alpha_id\": alpha_id}\n"
            "        payload: dict[str, Any] = {\"regular\": {\"description\": desc}}\n"
            "        if clean_tags:\n"
            "            payload[\"tags\"] = clean_tags\n"
            "        try:\n"
            "            r = self.session.patch(\n"
            "                f\"{self.BASE_URL}/alphas/{alpha_id}\",\n"
            "                json=payload,\n"
            "                timeout=min(self.timeout, 20.0),\n"
            "            )\n"
            "            return {\n"
            "                \"success\": r.status_code in (200, 204),\n"
            "                \"status_code\": r.status_code,\n"
            "                \"alpha_id\": alpha_id,\n"
            "                \"tags\": clean_tags,\n"
            "            }\n"
            "        except Exception as exc:\n"
            "            return {\"success\": False, \"status\": \"PATCH_ERROR\", \"error\": str(exc), \"alpha_id\": alpha_id}"
        )
        if old_patch_fn not in src:
            raise RuntimeError("Could not locate patch_alpha_description in submit_api.py")
        src = src.replace(old_patch_fn, new_patch_fn, 1)

    # 2) Fix description builder & tag patching inside submit_alpha()
    if "P115_OFFICIAL_DESC_HEADERS" not in src:
        old_desc_block = (
            "            if isinstance(_rat, dict):\n"
            "                _desc_text = (\n"
            "                    f\"Idea: {_rat.get('idea', '')} | \"\n"
            "                    f\"Data Rationale: {_rat.get('data_rationale', '')} | \"\n"
            "                    f\"Operator Rationale: {_rat.get('operator_rationale', '')}\"\n"
            "                )\n"
            "            elif _eff_expr:\n"
            "                _desc_text = (\n"
            "                    f\"Idea: Cross-sectional {_eff_region} D{_eff_delay} {_eff_cat or 'alpha'} signal capturing persistent mispricing. | \"\n"
            "                    f\"Data Rationale: Uses verified regional universe fields ({_eff_expr[:60]}) with strict coverage hygiene. | \"\n"
            "                    f\"Operator Rationale: Applies normalized cross-sectional ranking and decay to stabilize turnover and drawdowns.\"\n"
            "                )\n"
            "        if _desc_text and len(_desc_text) >= 100 and (description is not None or _eff_sub_type.startswith(\"POWER_POOL\") or _eff_expr):\n"
            "            try:\n"
            "                self.patch_alpha_description(str(alpha_id).strip(), _desc_text)\n"
            "            except Exception as _patch_exc:\n"
            "                logger.debug(\"Pre-submit patch_alpha_description skipped for %s: %s\", alpha_id, _patch_exc)"
        )
        new_desc_block = (
            "            # P115_OFFICIAL_DESC_HEADERS: Use exact official 3-section headers + PowerPoolSelected tag\n"
            "            if isinstance(_rat, dict):\n"
            "                _desc_text = self.format_official_alpha_description(\n"
            "                    _rat.get(\"idea\", \"\"),\n"
            "                    _rat.get(\"data_rationale\", \"\"),\n"
            "                    _rat.get(\"operator_rationale\", \"\"),\n"
            "                )\n"
            "            elif _eff_expr:\n"
            "                _desc_text = self.format_official_alpha_description(\n"
            "                    f\"Cross-sectional {_eff_region} D{_eff_delay} {_eff_cat or 'alpha'} signal capturing persistent mispricing.\",\n"
            "                    f\"Uses verified regional universe fields ({_eff_expr[:80]}) with strict coverage hygiene.\",\n"
            "                    \"Applies normalized cross-sectional ranking and decay to stabilize turnover and drawdowns.\",\n"
            "                )\n"
            "        _pp_tags = [\"PowerPoolSelected\"] if _eff_sub_type.startswith(\"POWER_POOL\") else None\n"
            "        if _desc_text and len(_desc_text) >= 100 and (description is not None or _eff_sub_type.startswith(\"POWER_POOL\") or _eff_expr):\n"
            "            try:\n"
            "                _patch_res = self.patch_alpha_description(str(alpha_id).strip(), _desc_text, tags=_pp_tags)\n"
            "                if _eff_sub_type.startswith(\"POWER_POOL\") and isinstance(_patch_res, dict) and not _patch_res.get(\"success\"):\n"
            "                    logger.warning(\"Power Pool description/tag patch failed for %s: %s\", alpha_id, _patch_res)\n"
            "            except Exception as _patch_exc:\n"
            "                logger.warning(\"Pre-submit patch_alpha_description failed for %s: %s\", alpha_id, _patch_exc)"
        )
        if old_desc_block not in src:
            raise RuntimeError("Could not locate pre-submit description builder block in submit_api.py")
        src = src.replace(old_desc_block, new_desc_block, 1)

    # 3) Upgrade verify_alpha_for_submission to support is_power_pool=True (Pure Power Pool exemptions)
    if "P115_VERIFY_POWER_POOL_MODE" not in src:
        old_sig = "    def verify_alpha_for_submission(self, alpha_id: str, _skip_verify: bool = False) -> dict[str, Any]:"
        new_sig = (
            "    def verify_alpha_for_submission(\n"
            "        self,\n"
            "        alpha_id: str,\n"
            "        _skip_verify: bool = False,\n"
            "        is_power_pool: bool = False,\n"
            "    ) -> dict[str, Any]:\n"
            "        # P115_VERIFY_POWER_POOL_MODE: Exempt Power Pool waived checks when is_power_pool=True"
        )
        if old_sig not in src:
            raise RuntimeError("Could not locate verify_alpha_for_submission signature in submit_api.py")
        src = src.replace(old_sig, new_sig, 1)

        old_chk_loop = (
            "                            if isinstance(chk, dict) and str(chk.get(\"result\") or \"\").upper() in (\"FAIL\", \"FAILED\", \"ERROR\"):\n"
            "                                cname = str(chk.get(\"name\") or \"UNKNOWN_CHECK\")\n"
            "                                cval = chk.get(\"value\")\n"
            "                                check_reasons.append(f\"{cname}={chk.get('result')} (value={cval})\")"
        )
        new_chk_loop = (
            "                            if isinstance(chk, dict) and str(chk.get(\"result\") or \"\").upper() in (\"FAIL\", \"FAILED\", \"ERROR\"):\n"
            "                                cname = str(chk.get(\"name\") or \"UNKNOWN_CHECK\").upper()\n"
            "                                cval = chk.get(\"value\")\n"
            "                                _pp_exempt_names = (\"LOW_FITNESS\", \"FITNESS\", \"PROD_CORRELATION\", \"SELF_CORRELATION\", \"IS_LADDER_SHARPE\", \"IS_LADDER\")\n"
            "                                if is_power_pool and (cname in _pp_exempt_names or (cname == \"LOW_SHARPE\" and safe_float(cval, 0.0) >= 1.0)):\n"
            "                                    continue\n"
            "                                check_reasons.append(f\"{cname}={chk.get('result')} (value={cval})\")"
        )
        if old_chk_loop not in src:
            raise RuntimeError("Could not locate /check failure loop in verify_alpha_for_submission")
        src = src.replace(old_chk_loop, new_chk_loop, 1)

        old_is_loop = (
            "                    if res_str in (\"FAIL\", \"FAILED\", \"ERROR\"):\n"
            "                        val_info = f\" (value={chk.get('value')}, limit={chk.get('limit')})\" if \"value\" in chk else \"\"\n"
            "                        failed_checks.append(f\"{name_str}={res_str}{val_info}\")"
        )
        new_is_loop = (
            "                    if res_str in (\"FAIL\", \"FAILED\", \"ERROR\"):\n"
            "                        _pp_exempt_is = (\"LOW_FITNESS\", \"FITNESS\", \"PROD_CORRELATION\", \"SELF_CORRELATION\", \"IS_LADDER_SHARPE\", \"IS_LADDER\")\n"
            "                        if is_power_pool and (name_str.upper() in _pp_exempt_is or (name_str.upper() == \"LOW_SHARPE\" and safe_float(chk.get(\"value\"), 0.0) >= 1.0)):\n"
            "                            continue\n"
            "                        val_info = f\" (value={chk.get('value')}, limit={chk.get('limit')})\" if \"value\" in chk else \"\"\n"
            "                        failed_checks.append(f\"{name_str}={res_str}{val_info}\")"
        )
        if old_is_loop not in src:
            raise RuntimeError("Could not locate is_block checks loop in verify_alpha_for_submission")
        src = src.replace(old_is_loop, new_is_loop, 1)

        old_thresh = (
            "        if sharpe is not None and sharpe < min_sharpe:\n"
            "            reasons.append(f\"Sharpe {sharpe:.2f} < {min_sharpe:.2f} (delay={delay_val})\")\n"
            "        if fitness is not None and fitness < min_fitness:\n"
            "            reasons.append(f\"Fitness {fitness:.2f} < {min_fitness:.2f} (delay={delay_val})\")\n"
            "        neut_val = str(settings_blk.get(\"neutralization\") or \"\").strip().upper()\n"
            "        reg_expr = str((data.get(\"regular\") or {}).get(\"code\") or data.get(\"expression\") or \"\").lower()\n"
            "        if neut_val == \"NONE\" and \"group_neutralize(\" not in reg_expr and \"group_normalize(\" not in reg_expr:\n"
            "            reasons.append(\"NEUTRALIZATION_NONE_WITHOUT_GROUP_NEUTRALIZE (Official BRAIN KB 13306223024151)\")"
        )
        new_thresh = (
            "        if is_power_pool:\n"
            "            min_sharpe = 1.00\n"
            "            max_to = 0.70\n"
            "        if sharpe is not None and sharpe < min_sharpe:\n"
            "            reasons.append(f\"Sharpe {sharpe:.2f} < {min_sharpe:.2f} (delay={delay_val})\")\n"
            "        if (not is_power_pool) and fitness is not None and fitness < min_fitness:\n"
            "            reasons.append(f\"Fitness {fitness:.2f} < {min_fitness:.2f} (delay={delay_val})\")\n"
            "        neut_val = str(settings_blk.get(\"neutralization\") or \"\").strip().upper()\n"
            "        reg_expr = str((data.get(\"regular\") or {}).get(\"code\") or data.get(\"expression\") or \"\").lower()\n"
            "        if (not is_power_pool) and neut_val == \"NONE\" and \"group_neutralize(\" not in reg_expr and \"group_normalize(\" not in reg_expr:\n"
            "            reasons.append(\"NEUTRALIZATION_NONE_WITHOUT_GROUP_NEUTRALIZE (Official BRAIN KB 13306223024151)\")\n"
            "        if is_power_pool and reg_expr:\n"
            "            try:\n"
            "                from worldquant_brain.consultant_rules import tag_special_alpha_programs\n"
            "                _pp_chk_tag = tag_special_alpha_programs(reg_expr, sharpe=safe_float(sharpe, 0.0), region=region_val)\n"
            "                if not _pp_chk_tag.get(\"power_pool_eligible\"):\n"
            "                    reasons.append(\n"
            "                        f\"POWER_POOL_STRUCTURE_INELIGIBLE (ops={_pp_chk_tag.get('operator_count')}, fields={_pp_chk_tag.get('unique_field_count')})\"\n"
            "                    )\n"
            "            except Exception as _pp_exc:\n"
            "                logger.debug(\"Power Pool structure check skipped: %s\", _pp_exc)"
        )
        if old_thresh not in src:
            raise RuntimeError("Could not locate Sharpe/Fitness threshold block in verify_alpha_for_submission")
        src = src.replace(old_thresh, new_thresh, 1)

        old_sc_line = "            if is_cons and _sub_mode == \"POWER_POOL\":"
        new_sc_line = "            if is_power_pool or (is_cons and _sub_mode == \"POWER_POOL\"):"
        if old_sc_line in src:
            src = src.replace(old_sc_line, new_sc_line, 1)

    # 4) Pass is_power_pool into verify_alpha_for_submission inside submit_alpha()
    if "P115_SUBMIT_PASS_IS_POWER_POOL" not in src:
        old_verify_call = (
            "        chk: dict[str, Any] = {}\n"
            "        if enforce_checks:\n"
            "            chk = self.verify_alpha_for_submission(str(alpha_id).strip())"
        )
        new_verify_call = (
            "        # P115_SUBMIT_PASS_IS_POWER_POOL\n"
            "        _pre_sub_type = str(submission_type or os.getenv(\"BRAIN_SUBMISSION_MODE\", \"REGULAR\") or \"REGULAR\").strip().upper()\n"
            "        _pre_pp_scope = str(power_pool_scope or \"\").strip().upper()\n"
            "        _is_pure_pp_verify = (_pre_sub_type in (\"POWER_POOL\", \"POWER_POOL_PURE\") or _pre_pp_scope == \"PURE\") and _pre_pp_scope != \"COMBINED\" and _pre_sub_type != \"POWER_POOL_COMBINED\"\n"
            "        chk: dict[str, Any] = {}\n"
            "        if enforce_checks:\n"
            "            chk = self.verify_alpha_for_submission(str(alpha_id).strip(), is_power_pool=_is_pure_pp_verify)"
        )
        if old_verify_call not in src:
            raise RuntimeError("Could not locate verify_alpha_for_submission call in submit_alpha")
        src = src.replace(old_verify_call, new_verify_call, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_miner_service(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    orig = src

    if "P115_POWER_POOL_MINING_LANE" not in src:
        old_qual = (
            "            qualified = (\n"
            "                verdict == \"PASSED\"\n"
            "                and fwer_ok\n"
            "                and (norm_margin is None or norm_margin >= min_margin)\n"
            "                and vault.passes_qualification(float(sharpe), float(fitness), float(turnover))\n"
            "            )\n"
            "            if not qualified:\n"
            "                continue"
        )
        new_qual = (
            "            qualified = (\n"
            "                verdict == \"PASSED\"\n"
            "                and fwer_ok\n"
            "                and (norm_margin is None or norm_margin >= min_margin)\n"
            "                and vault.passes_qualification(float(sharpe), float(fitness), float(turnover))\n"
            "            )\n"
            "            # P115_POWER_POOL_MINING_LANE: Dedicated Pure Power Pool lane (Sharpe>=1.0, <=8 ops, <=3 fields, TO 1%-70%)\n"
            "            _is_pure_pp_lane = False\n"
            "            if not qualified and is_consultant_mode():\n"
            "                try:\n"
            "                    _pp_to_raw = float(turnover or 0.0)\n"
            "                    _pp_to = _pp_to_raw / 100.0 if 2.0 < _pp_to_raw <= 100.0 else _pp_to_raw\n"
            "                    _pp_expr = str(r.get(\"expression\") or \"\").strip()\n"
            "                    _pp_reg = str((r.get(\"settings\") or {}).get(\"region\") or \"USA\").strip().upper() or \"USA\"\n"
            "                    if _pp_expr and float(sharpe) >= 1.0 and (0.01 <= _pp_to <= 0.70):\n"
            "                        from worldquant_brain.consultant_rules import tag_special_alpha_programs\n"
            "                        _pp_lane_tag = tag_special_alpha_programs(_pp_expr, sharpe=float(sharpe), region=_pp_reg)\n"
            "                        if _pp_lane_tag.get(\"power_pool_eligible\"):\n"
            "                            _is_pure_pp_lane = True\n"
            "                except Exception as _pp_lane_exc:\n"
            "                    _logger.debug(\"Power Pool mining lane check skipped: %s\", _pp_lane_exc)\n"
            "            if not qualified and not _is_pure_pp_lane:\n"
            "                continue"
        )
        if old_qual not in src:
            raise RuntimeError("Could not locate qualification gate in miner_service.py")
        src = src.replace(old_qual, new_qual, 1)

        old_save_cat = (
            "                category=\"BRAIN_COMPLETE\",\n"
            "                notes=f\"alpha_id={alpha_id} ({r.get('stage')}/{r.get('dataset_id')})\","
        )
        new_save_cat = (
            "                category=(\"POWER_POOL_CANDIDATE\" if _is_pure_pp_lane else \"BRAIN_COMPLETE\"),\n"
            "                notes=f\"alpha_id={alpha_id} ({r.get('stage')}/{r.get('dataset_id')}){' [POWER_POOL_PURE]' if _is_pure_pp_lane else ''}\","
        )
        if old_save_cat in src:
            src = src.replace(old_save_cat, new_save_cat, 1)

        old_q_gate = (
            "                if _q_sh < 1.85 or _q_fit < 1.10 or not (0.01 <= _q_to <= 0.30):\n"
            "                    print(f\"[STAGE2_QUICK_FILTERED_LOW_RETENTION] Skipped {alpha_id} (Sharpe={_q_sh:.2f}, Fitness={_q_fit:.2f}, TO={_q_to:.4f})\", flush=True)\n"
            "                    continue"
        )
        new_q_gate = (
            "                if _is_pure_pp_lane:\n"
            "                    if _q_sh < 1.15 or not (0.01 <= _q_to <= 0.70):\n"
            "                        print(f\"[STAGE2_PP_QUICK_FILTERED] Skipped {alpha_id} (Sharpe={_q_sh:.2f}, TO={_q_to:.4f})\", flush=True)\n"
            "                        continue\n"
            "                elif _q_sh < 1.85 or _q_fit < 1.10 or not (0.01 <= _q_to <= 0.30):\n"
            "                    print(f\"[STAGE2_QUICK_FILTERED_LOW_RETENTION] Skipped {alpha_id} (Sharpe={_q_sh:.2f}, Fitness={_q_fit:.2f}, TO={_q_to:.4f})\", flush=True)\n"
            "                    continue"
        )
        if old_q_gate not in src:
            raise RuntimeError("Could not locate Stage-2 Quick retention gate in miner_service.py")
        src = src.replace(old_q_gate, new_q_gate, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


TEST_CONTENT = '''"""P115 regression tests: official 3-section description, PowerPoolSelected tag, and Pure Power Pool lane."""
from __future__ import annotations

from unittest.mock import MagicMock

from worldquant_brain.submit_api import BrainSubmitAPIMixin


def test_p115_official_three_section_description_format() -> None:
    desc = BrainSubmitAPIMixin.format_official_alpha_description(
        "Captures cross-sectional mispricing from analyst revisions.",
        "Uses eps_estimate field reflecting forward earnings expectations.",
        "Applies rank() and ts_backfill() to normalize scale and handle missing data.",
    )
    assert "Idea: " in desc
    assert "\\n\\nRationale for data used: " in desc
    assert "\\n\\nRationale for operators used: " in desc
    assert len(desc) >= 100


def test_p115_patch_alpha_description_sends_power_pool_tag() -> None:
    client = BrainSubmitAPIMixin.__new__(BrainSubmitAPIMixin)
    client.offline_mode = False
    client.is_authenticated = True
    client.timeout = 10.0
    client.BASE_URL = "https://api.worldquantbrain.com"
    client.session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    client.session.patch.return_value = resp

    desc = BrainSubmitAPIMixin.format_official_alpha_description(
        "Short-term mean reversion in liquid equities.",
        "Uses close and volume fields from price-volume dataset.",
        "Uses rank and ts_zscore to neutralize scale and outliers.",
    )
    out = client.patch_alpha_description("abc123", desc, tags=["PowerPoolSelected"])
    assert out["success"] is True
    assert out["tags"] == ["PowerPoolSelected"]
    _, kwargs = client.session.patch.call_args
    assert kwargs["json"]["regular"]["description"] == desc
    assert kwargs["json"]["tags"] == ["PowerPoolSelected"]


def test_p115_verify_alpha_pure_power_pool_exemptions() -> None:
    client = BrainSubmitAPIMixin.__new__(BrainSubmitAPIMixin)
    client.offline_mode = True
    client.is_authenticated = True
    client.timeout = 10.0
    client.BASE_URL = "https://api.worldquantbrain.com"
    client._number = staticmethod(lambda blk, k: float(blk[k]) if isinstance(blk, dict) and blk.get(k) is not None else None)
    client.session = MagicMock()

    alpha_resp = MagicMock()
    alpha_resp.status_code = 200
    alpha_resp.content = b"{}"
    alpha_resp.json.return_value = {
        "regular": {"code": "rank(ts_delta(close, 5))"},
        "settings": {"region": "USA", "delay": 1, "neutralization": "NONE"},
        "is": {
            "sharpe": 1.22,
            "fitness": 0.72,
            "turnover": 0.42,
            "margin": 0.0012,
            "checks": [
                {"name": "LOW_SHARPE", "result": "FAIL", "value": 1.22, "limit": 1.58},
                {"name": "LOW_FITNESS", "result": "FAIL", "value": 0.72, "limit": 1.0},
                {"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.75, "limit": 0.70},
                {"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "PASS", "value": 0.95},
            ],
        },
    }
    chk_resp = MagicMock()
    chk_resp.status_code = 200
    chk_resp.content = b"{}"
    chk_resp.headers = {}
    chk_resp.json.return_value = {"is": {"checks": alpha_resp.json.return_value["is"]["checks"]}}
    client.session.get.side_effect = [alpha_resp, chk_resp]

    res_pp = client.verify_alpha_for_submission("pp_001", is_power_pool=True)
    assert res_pp["passed"] is True, f"Expected Pure Power Pool pass, got: {res_pp}"

    client.session.get.side_effect = [alpha_resp, chk_resp]
    res_reg = client.verify_alpha_for_submission("pp_001", is_power_pool=False)
    assert res_reg["passed"] is False
'''


def main() -> int:
    changed_submit = _patch_submit_api(ROOT / "worldquant_brain" / "submit_api.py")
    changed_miner = _patch_miner_service(ROOT / "worldquant_brain" / "miner_service.py")

    test_path = ROOT / "tests" / "test_p115_power_pool_end_to_end.py"
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text(TEST_CONTENT, encoding="utf-8")
    py_compile.compile(str(test_path), doraise=True)

    print(
        f"[P115] OK: submit_api_changed={changed_submit}, "
        f"miner_service_changed={changed_miner}, test={test_path.name}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
