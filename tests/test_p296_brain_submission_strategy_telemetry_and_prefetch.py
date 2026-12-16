from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.account_telemetry import (
    compute_telemetry_submission_bonus,
    load_cached_brain_account_telemetry,
)


def test_telemetry_submission_bonus_pyramid_osmosis_and_post_bw5():
    tel = {
        "pyramid_missing_themes": ["ASI D1 model", "EUR D1 fundamental"],
        "next_goal": {"need_regions": 2},
    }
    res_hit = compute_telemetry_submission_bonus(
        region="ASI",
        delay=1,
        category="model",
        telemetry=tel,
        live_pyr_map={("ASI", 1, "model"): 1.8},
        reg_submitted_count=1,
        bw5_active=False,
    )
    assert res_hit["pyramid_gap_hit"] is True
    assert res_hit["osmosis_gap_hit"] is True
    assert res_hit["promote_tier0"] is True
    assert res_hit["shortlist_bonus"] >= 1.8
    assert res_hit["track_bonus"] >= 50.0

    res_plain = compute_telemetry_submission_bonus(
        region="USA",
        delay=1,
        category="pv",
        telemetry=tel,
        live_pyr_map={},
        reg_submitted_count=10,
        bw5_active=True,
    )
    assert res_plain["pyramid_gap_hit"] is False
    assert res_plain["osmosis_gap_hit"] is False
    assert res_plain["promote_tier0"] is False
    assert res_plain["shortlist_bonus"] == 0.0


def test_load_cached_telemetry_and_submit_api_prefetch_enabled(tmp_path: Path):
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_account_telemetry.json").write_text(
        json.dumps({"ok": True, "level": "GOLD", "pyramid_missing_themes": ["GLB D1 analyst"]}),
        encoding="utf-8",
    )
    loaded = load_cached_brain_account_telemetry(root=tmp_path, state_dir=tmp_path)
    assert loaded["level"] == "GOLD"

    repo_root = Path(__file__).resolve().parent.parent
    sa_src = (repo_root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert 'if False and hasattr(self, "prefetch_top_candidates_prod_corr_async")' not in sa_src
    assert "BRAIN_PREFETCH_PROD_CORR_ENABLED" in sa_src
    assert "compute_telemetry_submission_bonus" in sa_src
