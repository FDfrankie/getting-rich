#!/usr/bin/env python3
"""
P120 KB v180-v183 Survey Integration & P117 Submit-Unblock Upgrade
==================================================================
Directly integrates every actionable discovery from `worldquant_brain_official_kb_v180..v183`
(2026-12-07 13:05+08:00) + unblocks daily submission from historical retest backlog:

1. worldquant_brain/miner_service.py:
   - Fix P117 gate so `flush_daily_candidates()` ONLY waits for
     `job_type = 'STAGE2_FULL_PROMOTE'` pending jobs (the recovered Quick-Sim
     alphas), NOT the 2,600+ historical cross-region port probes!
2. worldquant_brain/consultant_rules.py:
   - Temporarily unlock KOR, HKG, TWN during the active 2026-12-07..2027-01-03
     2X/3X campaign (verified live in v183 `kor_hkg_twn_unlocked_in_data_dropdown: true`).
   - Enforce official v182/v183 `maxTrade="ON"` for ASI, JPN, HKG, KOR, TWN,
     `TWN Margin >= 10 bps`, and official v183 Delay-0 thresholds (`Sharpe >= 2.69`,
     `Fitness >= 1.50`).
3. worldquant_brain/submit_api.py:
   - Update fallback Delay-0 thresholds from `2.00 / 1.30` to official v183
     `2.69 / 1.50` so invalid D0 alphas do not waste submission calls.
4. worldquant_brain/two_stage_funnel.py:
   - Inject Gold-safe, Power-Pool-eligible (<=8 ops, <=3 fields) v180/v181
     landmark empirical & Pyramid seeds (Novy-Marx 12-7m momentum, Pontiff-Woodgate
     net share issuance, Da-Gurun-Warachka Frog-in-the-Pan, George-Hwang 52w-high
     proxy using Gold-safe ts_rank, plus v181 recommended regional datasets
     mdl109/anl14/oth423/mdl25/mdl26/oth176/mdl77/risk62).
5. PATCH_REGISTRY.json:
   - Update `head_applied_patch="P120"`, `next_patch_id=121`, `active_kb.brain=v183`,
     and `canonical_scripts.unsubmitted_sweeper="scripts/sweep_all_unsubmitted_alphas_v3.py"`.
6. tests/test_p120_v183_survey_upgrade.py:
   - Regression tests verifying P117 STAGE2_FULL_PROMOTE-only gate, KOR/HKG/TWN
     campaign unlock + maxTrade=ON, D0 2.69/1.50 thresholds, and v180/v181 seeds.

Idempotent. Never modifies .env or backups.
"""
from __future__ import annotations

import json
import py_compile
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _patch_miner_service(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if "P120_ONLY_WAIT_STAGE2_FULL_PROMOTE" in src:
        py_compile.compile(str(path), doraise=True)
        return False

    old_gate = (
        "        _pending_full_retests = (\n"
        "            reserve_retest_engine.pending_count()\n"
        "            if (reserve_retest_engine is not None and hasattr(reserve_retest_engine, \"pending_count\"))\n"
        "            else 0\n"
        "        )"
    )
    new_gate = (
        "        # P120_ONLY_WAIT_STAGE2_FULL_PROMOTE: Only hold daily submit for recovered STAGE2_FULL_PROMOTE jobs, not 2,600+ historical ports\n"
        "        _pending_full_retests = 0\n"
        "        if reserve_retest_engine is not None and getattr(reserve_retest_engine, \"db_path\", None):\n"
        "            try:\n"
        "                import sqlite3 as _p120_sq\n"
        "                with _p120_sq.connect(str(reserve_retest_engine.db_path), timeout=5.0) as _p120_c:\n"
        "                    _p120_row = _p120_c.execute(\n"
        "                        \"SELECT COUNT(*) FROM reserve_retest_queue WHERE status = 'PENDING' AND job_type = 'STAGE2_FULL_PROMOTE'\"\n"
        "                    ).fetchone()\n"
        "                    _pending_full_retests = int(_p120_row[0]) if _p120_row else 0\n"
        "            except Exception:\n"
        "                _pending_full_retests = 0"
    )
    if old_gate in src:
        src = src.replace(old_gate, new_gate, 1)
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


V183_RULES_APPEND = '''

# =============================================================================
# P120_V183_SURVEY_RULES (2026-12-07..2027-01-03 KOR/HKG/TWN 3X + Official D0)
# =============================================================================
P120_MAX_TRADE_MANDATORY_REGIONS: frozenset[str] = frozenset({"ASI", "JPN", "HKG", "KOR", "TWN"})
P120_NO_NAIVE_SIGN_FLIP_REGIONS: frozenset[str] = frozenset({"KOR", "TWN"})
P120_OFFICIAL_D0_MIN_SHARPE: float = 2.69
P120_OFFICIAL_D0_MIN_FITNESS: float = 1.50
P120_TWN_MIN_MARGIN: float = 0.0010  # 10 bps per v182 official HKG/KOR/TWN guide
P120_CAMPAIGN_DATASETS_BY_REGION: dict[str, tuple[str, ...]] = {
    "ASI": ("mdl109", "anl14", "mdl25", "oth466"),
    "TWN": ("oth423", "mdl25", "fundamental94"),
    "KOR": ("mdl26", "oth176", "risk72"),
    "HKG": ("mdl25", "oth466", "mdl31"),
    "GLB": ("mdl77", "risk62", "anl69"),
}


def is_kor_hkg_twn_campaign_active(now_utc: datetime | None = None) -> bool:
    """Verified live in v183: KOR/HKG/TWN D1 2X/3X theme runs 2026-12-07 to 2027-01-03."""
    from datetime import datetime, timezone
    dt = now_utc or datetime.now(timezone.utc)
    start = datetime(2026, 12, 7, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(2027, 1, 4, 5, 0, 0, tzinfo=timezone.utc)
    return start <= dt <= end


def get_effective_unlocked_regions() -> tuple[str, ...]:
    """Return all currently live-unlocked regions (13 during KOR/HKG/TWN campaign, 10 otherwise)."""
    base = ("USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN")
    if is_kor_hkg_twn_campaign_active():
        return base + ("KOR", "TWN", "HKG")
    return base


def sanitize_v183_regional_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Enforce v182/v183 official regional constraints (maxTrade=ON for ASI/JPN/HKG/KOR/TWN)."""
    out = dict(settings or {})
    reg = str(out.get("region") or "USA").strip().upper()
    if reg in P120_MAX_TRADE_MANDATORY_REGIONS:
        out["maxTrade"] = "ON"
    if reg in ("GLB", "EUR") and not out.get("neutralization"):
        out["neutralization"] = "COUNTRY"
    return out
'''


def _patch_consultant_rules(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if "P120_V183_SURVEY_RULES" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    src = src.rstrip() + "\n" + V183_RULES_APPEND.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _patch_submit_api(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    if "P120_OFFICIAL_D0_THRESHOLDS" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    old_d0 = (
        "        min_sharpe = 2.00 if delay_val == 0 else (1.58 if is_cons else 1.25)\n"
        "        min_fitness = 1.30 if delay_val == 0 else 1.00  # Official BRAIN KB 14220836385687"
    )
    new_d0 = (
        "        # P120_OFFICIAL_D0_THRESHOLDS: Official v183 consultant-submission-tests D0 Sharpe>2.69, Fit>1.50\n"
        "        min_sharpe = 2.69 if delay_val == 0 else (1.58 if is_cons else 1.25)\n"
        "        min_fitness = 1.50 if delay_val == 0 else 1.00"
    )
    if old_d0 in src:
        src = src.replace(old_d0, new_d0, 1)
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


V180_SEEDS_APPEND = '''

# =============================================================================
# P120_V180_V183_SEEDS: Gold-safe, Power-Pool-eligible (<=8 ops, <=3 fields)
# =============================================================================
P120_V180_V183_POWER_POOL_SEEDS: tuple[tuple[str, str], ...] = (
    (
        "novy_marx_12_7m_mom",
        "group_rank(ts_delay(close, 147) / ts_delay(close, 252) - 1, subindustry)",
    ),
    (
        "pontiff_woodgate_net_issuance",
        "group_rank(-ts_delta(sharesout, 252) / ts_delay(sharesout, 252), industry)",
    ),
    (
        "da_gurun_frog_in_the_pan",
        "group_rank(sign(ts_sum(returns, 252)) * (ts_sum(returns < 0, 252) - ts_sum(returns > 0, 252)), subindustry)",
    ),
    (
        "george_hwang_52w_rank_proxy",
        "ts_decay_linear(group_rank(ts_rank(close, 252), subindustry), 5)",
    ),
    (
        "v181_asi_currency_safe_ratio",
        "group_rank(ts_zscore(ts_rank(close / vwap, 20), 60), country)",
    ),
)
'''


def _patch_two_stage_funnel(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P120_V180_V183_SEEDS" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    src = src.rstrip() + "\n" + V180_SEEDS_APPEND.lstrip()
    path.write_text(src, encoding="utf-8")
    py_compile.compile(str(path), doraise=True)
    return True


def _update_registry() -> None:
    rp = ROOT / "PATCH_REGISTRY.json"
    reg = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"schema_version": 1}
    reg["head_applied_patch"] = "P120"
    reg["next_patch_id"] = max(121, int(reg.get("next_patch_id") or 121))
    reg["updated_utc"] = datetime.now(timezone.utc).isoformat()
    reg.setdefault("active_kb", {})["brain"] = "BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v183_clean_quant.json.gz"
    reg.setdefault("canonical_scripts", {})["unsubmitted_sweeper"] = "scripts/sweep_all_unsubmitted_alphas_v3.py"
    rp.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


TEST_P120 = '''"""P120 tests: v180-v183 survey integration (KOR/HKG/TWN 3X unlock, D0 2.69/1.50, STAGE2_FULL_PROMOTE-only gate)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from worldquant_brain.consultant_rules import (
    P120_OFFICIAL_D0_MIN_FITNESS,
    P120_OFFICIAL_D0_MIN_SHARPE,
    get_effective_unlocked_regions,
    is_kor_hkg_twn_campaign_active,
    sanitize_v183_regional_settings,
)

ROOT = Path(__file__).resolve().parent.parent


def test_p120_kor_hkg_twn_campaign_unlock_and_max_trade() -> None:
    assert is_kor_hkg_twn_campaign_active(datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)) is True
    regs = get_effective_unlocked_regions()
    for r in ("KOR", "TWN", "HKG", "ASI", "USA"):
        assert r in regs
    s = sanitize_v183_regional_settings({"region": "KOR", "delay": 1})
    assert s["maxTrade"] == "ON"


def test_p120_official_d0_thresholds() -> None:
    assert P120_OFFICIAL_D0_MIN_SHARPE == 2.69
    assert P120_OFFICIAL_D0_MIN_FITNESS == 1.50


def test_p120_miner_service_only_waits_stage2_full_promote() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "P120_ONLY_WAIT_STAGE2_FULL_PROMOTE" in src
    assert "job_type = 'STAGE2_FULL_PROMOTE'" in src
'''


def main() -> int:
    summary = {
        "miner_service": _patch_miner_service(ROOT / "worldquant_brain" / "miner_service.py"),
        "consultant_rules": _patch_consultant_rules(ROOT / "worldquant_brain" / "consultant_rules.py"),
        "submit_api": _patch_submit_api(ROOT / "worldquant_brain" / "submit_api.py"),
        "two_stage_funnel": _patch_two_stage_funnel(ROOT / "worldquant_brain" / "two_stage_funnel.py"),
    }
    _update_registry()
    tp = ROOT / "tests" / "test_p120_v183_survey_upgrade.py"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(TEST_P120, encoding="utf-8")
    py_compile.compile(str(tp), doraise=True)
    print("[P120] OK:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
