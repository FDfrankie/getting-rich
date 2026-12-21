from __future__ import annotations

import gzip
import json
import sqlite3
from pathlib import Path

from crypto_trading.multi_symbol_runner import _normalize_usdt_symbol
from crypto_trading.risk_manager import load_crypto_kb_runtime_rules
from crypto_trading.strategies.cross_sectional_crypto_alpha import (
    CrossSectionalCryptoAlpha,
    CrossSectionalStatArbRunner,
)
from worldquant_brain.ai_tuned_pool_loader import load_ai_tuned_pool_batch
from worldquant_brain.alpha_factory_v2 import (
    SCARCE_DATASET_TEMPLATES,
    SINGLE_FIELD_ARCHETYPES,
    USA_D0_FUND_TEMPLATES,
    USA_D0_PV_TEMPLATES,
    load_kb_runtime_seeds,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.shared_constants import get_effective_gold_operators, is_tail_unlocked
from worldquant_brain.survey_sync import consolidate_drive_survey_duplicates


def test_consolidate_drive_survey_duplicates_promotes_latest_and_cleans_orphans(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir(parents=True)
    primary = kb_dir / "survey_consolidated_latest.json.gz"
    dup1 = kb_dir / "survey_consolidated_latest (1).json.gz"
    dup2 = kb_dir / "survey_consolidated_latest (2).json.gz"
    orphan = kb_dir / ".alphas.tmp.xlsx"
    orphan.write_bytes(b"")

    with gzip.open(primary, "wb") as gz:
        gz.write(json.dumps({"entries": [{"title": "old"}]}).encode("utf-8"))
    with gzip.open(dup1, "wb") as gz:
        gz.write(json.dumps({"entries": [{"title": "mid"}]}).encode("utf-8"))
    with gzip.open(dup2, "wb") as gz:
        gz.write(json.dumps({"entries": [{"title": "newest"}, {"title": "extra"}]}).encode("utf-8"))

    removed = consolidate_drive_survey_duplicates(kb_dir)
    assert primary.exists()
    assert not dup1.exists()
    assert not dup2.exists()
    assert not orphan.exists()
    assert ".alphas.tmp.xlsx" in removed
    assert "survey_consolidated_latest (2).json.gz" in removed
    with gzip.open(primary, "rb") as gz:
        loaded = json.loads(gz.read().decode("utf-8"))
    assert len(loaded["entries"]) == 2
    assert loaded["entries"][0]["title"] == "newest"


def test_tail_gate_and_vec_sum_templates_and_fe22_field_guards(monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_UNLOCK_TAIL", "false")
    assert is_tail_unlocked() is False
    assert "tail" not in get_effective_gold_operators()

    for _ds, tmpls in SCARCE_DATASET_TEMPLATES.items():
        for _tid, expr in tmpls:
            assert "tail(" not in expr.lower()
            res = lint_fastexpr(expr, settings={"region": "GBR", "delay": 1}, consultant_mode=True)
            assert res["ok"] is True, f"{_tid}: {res['errors']}"

    for _tid, expr in USA_D0_PV_TEMPLATES + USA_D0_FUND_TEMPLATES:
        assert "tail(" not in expr.lower()
        if "{x}" not in expr:
            res = lint_fastexpr(expr, settings={"region": "USA", "delay": 0}, consultant_mode=True)
            assert res["ok"] is True, f"{_tid}: {res['errors']}"

    arch_map = dict(SINGLE_FIELD_ARCHETYPES)
    assert "A26_vec_sum_orth" in arch_map
    vec_expr, _ = arch_map["A26_vec_sum_orth"]("vec_avg(nws12_prez_4l)", "subindustry", 40, "USA")
    assert "vec_sum(" in vec_expr

    bad_bonus = lint_fastexpr("group_rank(bonus_share_rate, industry)", settings={"region": "USA", "delay": 1}, consultant_mode=True)
    assert bad_bonus["ok"] is False and "FE22" in bad_bonus["rules_triggered"]

    ok_bonus_chn = lint_fastexpr("group_rank(bonus_share_rate, industry)", settings={"region": "CHN", "delay": 1}, consultant_mode=True)
    assert ok_bonus_chn["ok"] is True

    bad_bvps_d0 = lint_fastexpr("group_rank(bookvalue_ps, industry)", settings={"region": "USA", "delay": 0}, consultant_mode=True)
    assert bad_bvps_d0["ok"] is False and "FE22" in bad_bvps_d0["rules_triggered"]

    bad_fnd6_ebit = lint_fastexpr("group_rank(fnd6_ebit, industry)", consultant_mode=True)
    assert bad_fnd6_ebit["ok"] is False and "FE22" in bad_fnd6_ebit["rules_triggered"]


def test_runtime_seeds_and_crypto_kb_rules_loaded_and_wired(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    seeds_path = root / "data_persistence" / "kb_runtime_seeds.json"
    raw = json.loads(seeds_path.read_text(encoding="utf-8"))
    assert raw["total_seeds"] >= 3750
    assert raw["usa_d0_seed_count"] >= 15
    assert len(raw.get("region_counts") or {}) >= 8
    loaded = load_kb_runtime_seeds(root=root, limit=30)
    assert len(loaded) == 30

    fake_root = tmp_path / "fake_root"
    fake_seeds_dir = fake_root / "data_persistence"
    fake_seeds_dir.mkdir(parents=True, exist_ok=True)
    (fake_seeds_dir / "kb_runtime_seeds.json").write_text(
        json.dumps({"seeds": [{"region": "USA", "delay": 0, "expression": "rank(ts_delta(close, 5))"}]}),
        encoding="utf-8",
    )
    fallback_loaded = load_kb_runtime_seeds(root=fake_root, limit=5)
    assert len(fallback_loaded) == 1 and fallback_loaded[0]["op_count"] == 2

    ck = load_crypto_kb_runtime_rules(root=root)
    assert ck["actionable_rules_count"] >= 6000
    assert ck["survey_crypto_rules_count"] >= 4000
    alpha_eng = CrossSectionalCryptoAlpha()
    assert abs(alpha_eng.target_ann_vol - float(ck["target_ann_vol"])) < 1e-6
    runner = CrossSectionalStatArbRunner(state_path=tmp_path / "sa.json")
    assert runner.max_leg_notional_pct <= 0.25


def test_ai_tuned_pool_quarantine_fe22_and_asi_cap(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_UNLOCK_TAIL", "false")
    db_path = tmp_path / "vault.db"
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir(parents=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE afv2_quarantine (field_name TEXT PRIMARY KEY, reason TEXT, created_at TEXT)")
        conn.execute("INSERT INTO afv2_quarantine VALUES ('fld:IND:bad_quar_fld', 'unknown', '2026-12-17T00:00:00+00:00')")
        conn.commit()

    cands = [
        {"expression": "rank(bad_quar_fld)", "settings": {"region": "IND", "universe": "TOP500", "delay": 1}, "priority": 100},
        {"expression": "rank(bonus_share_rate)", "settings": {"region": "IND", "universe": "TOP500", "delay": 1}, "priority": 100},
        {"expression": "tail(rank(close), lower=0.3, upper=0.7, newval=0)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1}, "priority": 100},
    ]
    for i in range(8):
        cands.append({
            "expression": f"winsorize(group_rank(ts_zscore(close, {10 + i}), subindustry), std=3.0)",
            "settings": {"region": "ASI", "universe": "MINVOL1M", "delay": 1},
            "priority": 90,
        })
    (pool_dir / "ai_tuned_batch_20261217_2350.json").write_text(json.dumps({"candidates": cands}), encoding="utf-8")

    batch = load_ai_tuned_pool_batch(db_path, limit=10, pool_dir=pool_dir)
    assert len(batch) <= 5
    assert all(j["settings"]["region"] == "ASI" for j in batch)
    assert all("bad_quar_fld" not in j["expression"] and "bonus_share_rate" not in j["expression"] and "tail(" not in j["expression"] for j in batch)
    assert CrossSectionalStatArbRunner._norm_sym("AVAX/USDT:USDT") == "AVAX/USDT"
    assert _normalize_usdt_symbol("AVAX/USDT") == "AVAX/USDT"
