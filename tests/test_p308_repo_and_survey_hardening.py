from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_persistence.repositories import SQLiteRepository, _sanitize_json_payload
from worldquant_brain.data_survey import FieldProfile, rank_fields, score_field


class TestP308RepoAndSurveyHardening(unittest.TestCase):
    def test_sanitize_json_payload_handles_numpy_nan_and_sets(self) -> None:
        cleaned = _sanitize_json_payload({"x": np.float32("nan"), "y": np.int64(5), "tags": {"a"}})
        self.assertIsNone(cleaned["x"])
        self.assertEqual(cleaned["y"], 5)
        self.assertEqual(cleaned["tags"], ["a"])

    def test_upsert_alpha_sanitizes_nan_and_bool_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteRepository(Path(tmp) / "repo.db")
            row = repo.upsert_alpha(
                {
                    "alpha_id": "A_TEST",
                    "expression": "rank(close)",
                    "sharpe": float("nan"),
                    "fitness": True,
                    "turnover": 0.15,
                    "utility_components": {"raw": np.float32("inf")},
                }
            )
            self.assertIsNone(row["sharpe"])
            self.assertIsNone(row["fitness"])
            self.assertEqual(row["turnover"], 0.15)
            self.assertIn("null", row["utility_components_json"])

    def test_data_survey_handles_nan_and_forwards_domain_gaps(self) -> None:
        f_bad = FieldProfile(
            field_id="f_nan",
            dataset_id="ds1",
            category="FUNDAMENTAL",
            coverage=float("nan"),
            freshness=float("inf"),
            interpretability=True,
            pit_confidence=None,
        )
        h = f_bad.metadata_hash()
        self.assertEqual(len(h), 64)
        sc = score_field(f_bad, set())
        self.assertTrue(math.isfinite(sc.score))

        f_pv = FieldProfile(field_id="f_pv", dataset_id="ds2", category="PRICE_VOLUME")
        f_opt = FieldProfile(field_id="f_opt", dataset_id="ds3", category="OPTIONS")
        ranked = rank_fields([f_pv, f_opt], set(), domain_gaps={"OPTIONS"})
        self.assertEqual(ranked[0].field.field_id, "f_opt")


if __name__ == "__main__":
    unittest.main()
