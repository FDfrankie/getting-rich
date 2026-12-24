from __future__ import annotations

from worldquant_brain.consultant_rules import get_region_profile
from worldquant_brain.near_miss_rescuer import (
    _pick_distinct_2x_neut,
    build_near_miss_rescue_mutations,
)


def test_pick_distinct_2x_neut_never_returns_unsupported_neutralization() -> None:
    for reg in ("USA", "EUR", "GLB", "ASI", "JPN", "CHN", "IND", "GBR", "DEU", "AMR"):
        unsupported = set(get_region_profile(reg).unsupported_neutralizations)
        for cur in ("SECTOR", "SUBINDUSTRY", "CROWDING", "STATISTICAL", "MARKET"):
            picked = _pick_distinct_2x_neut("STATISTICAL", cur, reg)
            assert picked not in unsupported
            assert picked != cur or reg == "CHN"


def test_near_miss_corr_breaker_vneut_rotates_neutralization_on_corr_fail() -> None:
    muts = build_near_miss_rescue_mutations(
        "winsorize(zscore(ts_rank(volume, 20)), std=3.0)",
        sharpe=2.55,
        fitness=2.27,
        turnover=0.25,
        fail_reason="PROD_CORRELATION=FAIL (value=0.8931)",
        region="CHN",
        current_neutralization="SECTOR",
    )
    cb = [m for m in muts if m.get("strategy") == "corr_breaker_vneut"]
    assert len(cb) == 1
    unsupported = set(get_region_profile("CHN").unsupported_neutralizations)
    assert cb[0].get("neutralization")
    assert cb[0]["neutralization"] != "SECTOR"
    assert cb[0]["neutralization"] not in unsupported


def test_max_hold_maker_close_does_not_wipe_sl_while_resting() -> None:
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "crypto_trading" / "bot_runner.py").read_text(encoding="utf-8")
    anchor = 'reason=f"持倉超時平倉 ({self._bars_held}/{_max_hold} bars)"'
    idx = src.find(anchor)
    assert idx != -1
    snippet = src[idx : idx + 320]
    assert 'if self.position_side == "FLAT":' in snippet
    assert "self._record_close_state(_closed_side)" in snippet
