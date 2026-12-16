from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_p323_auth_and_state_persistence_hardening import (
    TestP323AuthAndStatePersistenceHardening,
)


class TestP326FixP323WinTests(unittest.TestCase):
    def test_p323_suite_passes_even_with_quant_local_state_dir_set(self) -> None:
        old_val = os.environ.get("QUANT_LOCAL_STATE_DIR")
        os.environ["QUANT_LOCAL_STATE_DIR"] = str(ROOT / "_tmp_p326_env_check")
        try:
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(
                TestP323AuthAndStatePersistenceHardening
            )
            result = unittest.TextTestRunner(verbosity=0).run(suite)
            self.assertTrue(result.wasSuccessful(), msg=f"failures={result.failures} errors={result.errors}")
        finally:
            if old_val is None:
                os.environ.pop("QUANT_LOCAL_STATE_DIR", None)
            else:
                os.environ["QUANT_LOCAL_STATE_DIR"] = old_val


if __name__ == "__main__":
    unittest.main()
