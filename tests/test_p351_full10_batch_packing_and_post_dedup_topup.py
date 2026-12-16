from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_p351_alpha_factory_has_stage1_overflow_dataset_pass() -> None:
    src = (ROOT / "worldquant_brain" / "alpha_factory_v2.py").read_text(encoding="utf-8")
    assert "_overflow_ds = [" in src
    assert "_ov_max_arch = max(3, lim // 2)" in src


def test_p351_miner_service_tops_up_afv2_managed_batches_after_dedup() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert 'elif _is_afv2_managed and batch and len(batch) < eff_batch and _afv2_holder.get("engine") is not None' in src
    assert "_af_eng_tu._top_up_quick_batch(list(batch), _af_cat_tu, _target_lim)" in src
    assert "_af_eng_tu._top_up_full_batch(list(batch), _af_cat_tu, _target_lim)" in src
