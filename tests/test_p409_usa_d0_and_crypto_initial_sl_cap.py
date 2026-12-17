from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from crypto_trading.floating_profit_pyramider import PyramidState
from scripts.headless_crypto_bot import restore_paper_state_from_heartbeat
from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2, _usa_d0_deficit_active
from worldquant_brain.shared_constants import UNLOCKED_CONSULTANT_REGIONS


def test_p409_usa_d0_deficit_detection_and_seed(tmp_path: Path, monkeypatch) -> None:
    assert "AMR" in UNLOCKED_CONSULTANT_REGIONS
    assert len(UNLOCKED_CONSULTANT_REGIONS) == 10

    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "pyramid_coverage": {
                    "missing_targets": [
                        {"region": "USA", "delay": 0, "category": "pv", "have": 0, "target": 3, "deficit": 3},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("BRAIN_FORCE_USA_D0", raising=False)
    assert _usa_d0_deficit_active(root=tmp_path) is True

    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "pyramid_coverage": {
                    "missing_targets": [
                        {"region": "USA", "delay": 1, "category": "pv", "have": 0, "target": 3, "deficit": 3},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert _usa_d0_deficit_active(root=tmp_path) is False

    db_path = tmp_path / "alpha_vault.db"
    factory = AlphaFactoryV2(db_path=db_path)
    added = factory.seed_daily_fast_start()
    assert added > 0
    with sqlite3.connect(db_path) as conn:
        d0_rows = conn.execute(
            "SELECT region, delay, dataset_id, status FROM afv2_queue WHERE region='USA' AND delay=0"
        ).fetchall()
    assert len(d0_rows) >= 6
    assert any(r[2] == "pv1" for r in d0_rows)
    assert any(r[2] == "fundamental6" for r in d0_rows)


def test_p409_restore_heartbeat_clamps_level0_initial_sl(tmp_path: Path) -> None:
    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_path.write_text(
        json.dumps(
            {
                "initial_equity_usdt": 5000.0,
                "symbols": [
                    {
                        "symbol": "SOL/USDT",
                        "position_side": "SHORT",
                        "position": 50.0,
                        "entry_price": 100.0,
                        "balance_usdt": 5000.0,
                        "active_stop_loss": 104.5,
                        "active_take_profit": 0.0,
                        "pyramid_level": 0,
                        "addon_qty": 0.0,
                        "latched_base_sl": 110.9,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    bot = SimpleNamespace(
        balance_usdt=5000.0,
        position_side="FLAT",
        position=0.0,
        entry_price=0.0,
        active_stop_loss=0.0,
        active_take_profit=0.0,
        entry_fee_usdt=0.0,
        partial_tp_taken=False,
        pyramided=False,
        _bars_held=0,
        _post_exit_cooldown=0,
        _locked_dir_until_reset=0,
        _pyramid_state=PyramidState(),
    )
    mgr = SimpleNamespace(bots={"SOL/USDT": bot})
    init_eq = restore_paper_state_from_heartbeat(mgr, hb_path, "LOCAL_PAPER")
    assert init_eq == 5000.0
    assert bot.active_stop_loss <= 101.5 + 1e-9
    assert bot.active_stop_loss > 100.0


def test_p409_append_ai_delta_is_idempotent_and_capped(tmp_path: Path) -> None:
    from quant_core.ai_delta import append_ai_delta

    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "PATCH_REGISTRY.json").write_text(
        json.dumps({"head_applied_patch": "P409", "next_patch_id": 410}),
        encoding="utf-8",
    )
    for i in range(1, 13):
        append_ai_delta(tmp_path, patch_id=f"P{400 + i}", scope="Test", summary=f"Item {i}", max_entries=10)
    out = append_ai_delta(tmp_path, patch_id="P412", scope="Test", summary="Updated 12", max_entries=10)
    text = out.read_text(encoding="utf-8")
    rows = [ln for ln in text.splitlines() if ln.startswith("| P")]
    assert len(rows) == 10
    assert rows[0].startswith("| P412 ")
    assert "Updated 12" in rows[0]

