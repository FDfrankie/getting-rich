from __future__ import annotations

from pathlib import Path


def test_p329_crowded_dataset_filter_and_pre_corr_park_present() -> None:
    root = Path(__file__).resolve().parents[1]
    ms_src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    sa_src = (root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert "_P328_CROWDED_DS" in ms_src
    assert "_P328_LOW_CORR_REGS" in ms_src
    assert "_p329_pre_ge70" in sa_src
    assert "[P329_PRE_CORR_PARK]" in sa_src
