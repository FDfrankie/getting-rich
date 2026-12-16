from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data_persistence.env_loader import _load_dotenv_fallback
from data_persistence.repositories import SQLiteRepository
from quant_core.cross_domain_signals import (
    hump_deadband_weights,
    ts_rank_series,
    winsorize_series,
)
from quant_core.io_utils import atomic_write_bytes
from quant_core.shared_factors import signed_amihud


class P288SafetyTests(unittest.TestCase):
    def test_io_utils_handles_bool_and_inf_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.bin"
            atomic_write_bytes(p, b"abc", max_retries=float("inf"))  # type: ignore[arg-type]
            self.assertEqual(p.read_bytes(), b"abc")

    def test_shared_factors_dirty_series_and_bool_window(self) -> None:
        c = pd.Series(["100.0", "bad", "102.0", "103.0"])
        v = pd.Series(["10", "20", "bad", "30"])
        out = signed_amihud(c, v, window=True)  # type: ignore[arg-type]
        self.assertEqual(len(out), 4)

    def test_cross_domain_signals_rejects_bool_params(self) -> None:
        s = pd.Series([1.0, 2.0, 100.0, 3.0])
        w = winsorize_series(s, std=True)  # type: ignore[arg-type]
        self.assertEqual(len(w), 4)
        r = ts_rank_series(s, window=True)  # type: ignore[arg-type]
        self.assertEqual(len(r), 4)
        hw = hump_deadband_weights([0.1, True, 0.12, 0.5], hump=True)  # type: ignore[list-item, arg-type]
        self.assertEqual(hw[1], 0.1)

    def test_env_loader_strips_utf8_bom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_p = Path(tmp) / ".env"
            env_p.write_bytes(b"\xef\xbb\xbfP288_BOM_TEST_KEY=hello_p288\n")
            os.environ.pop("P288_BOM_TEST_KEY", None)
            _load_dotenv_fallback(env_p, override=True)
            self.assertEqual(os.environ.pop("P288_BOM_TEST_KEY", None), "hello_p288")

    def test_repositories_guards_bool_and_inf_ttl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteRepository(Path(tmp) / "repo.db")
            ok = repo.acquire_advisory_lock("ns", "k", "owner1", ttl_seconds=float("inf"))  # type: ignore[arg-type]
            self.assertTrue(ok)
            ok_bool = repo.acquire_advisory_lock("ns", "k2", "owner2", ttl_seconds=True)  # type: ignore[arg-type]
            self.assertTrue(ok_bool)


if __name__ == "__main__":
    unittest.main()
