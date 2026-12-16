from __future__ import annotations

import gc
from pathlib import Path

from worldquant_brain.alpha_factory_v2 import AlphaFactoryV2


def test_p313_windows_safe_tmp_path_afv2_usa_d0(tmp_path: Path) -> None:
    db_p = tmp_path / "afv2_p313.db"
    af = AlphaFactoryV2(db_path=db_p, batch_size=2)
    try:
        af._dispatch_counter = 0
        batch = af._build_stage1_discovery_batch(
            "USA",
            {"fundamental6": ["assets", "liabilities"]},
            batch_size=2,
        )
        assert len(batch) > 0
        assert all(int(item["settings"]["delay"]) == 0 for item in batch)
    finally:
        del af
        gc.collect()
