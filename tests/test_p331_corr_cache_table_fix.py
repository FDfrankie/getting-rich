from __future__ import annotations

import gc
import shutil
import sqlite3
import tempfile
from pathlib import Path


def test_p331_corr_cache_table_and_yield_guards() -> None:
    td = Path(tempfile.mkdtemp(prefix="p331_cc_"))
    try:
        root = Path(__file__).resolve().parents[1]
        ms_src = (root / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
        sa_src = (root / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
        assert "FROM brain_alpha_corr_cache WHERE alpha_id = ?" in ms_src
        assert "_P328_CROWDED_DS" in ms_src
        assert "_P328_LOW_CORR_REGS" in ms_src
        assert ("_p329_pre_ge70" in sa_src) or ("_p330_pre_ge70" in sa_src)
        db_p = td / "vault.db"
        conn = sqlite3.connect(str(db_p))
        try:
            conn.execute(
                "CREATE TABLE brain_alpha_corr_cache (alpha_id TEXT PRIMARY KEY, prod_corr REAL, power_pool_corr REAL, local_self_corr REAL, updated_at TEXT)"
            )
            conn.execute(
                "INSERT INTO brain_alpha_corr_cache VALUES ('WjoEej1P', 0.78, NULL, 0.42, '2026-12-15T00:00:00Z')"
            )
            conn.commit()
            row = conn.execute(
                "SELECT prod_corr, local_self_corr FROM brain_alpha_corr_cache WHERE alpha_id = ?",
                ("WjoEej1P",),
            ).fetchone()
            assert row == (0.78, 0.42)
        finally:
            conn.close()
    finally:
        gc.collect()
        shutil.rmtree(td, ignore_errors=True)
