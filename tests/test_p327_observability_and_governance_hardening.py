from __future__ import annotations

import gc
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_governance.governance import (
    ArtifactRegistry,
    ModelManifest,
    sha256_file,
    validate_model_manifest,
)
from observability.telemetry import (
    _validate_active_model_and_profile_artifacts,
    build_platform_observability_report,
)


class TestP327ObservabilityAndGovernanceHardening(unittest.TestCase):
    def test_observability_report_handles_nan_bool_and_invalid_ints(self) -> None:
        rep = build_platform_observability_report(
            brain_metrics={
                "queue_depth": "bad",
                "running_workers": True,
                "candidate_inventory": math.nan,
                "submitted_count": math.inf,
                "unknown_submission_count": False,
            },
            model_metrics={
                "manifest_validity": True,
                "rolling_rank_ic": True,
                "rolling_sharpe": math.nan,
                "shadow_pnl": False,
            },
            trading_metrics={
                "unknown_orders": "nope",
                "duplicate_orders": None,
                "position_mismatch": True,
            },
            taiwan_metrics={
                "universe_size": "250",
                "fundamental_lag_violations": False,
            },
        )
        self.assertEqual(rep["overall_status"], "HEALTHY")
        self.assertEqual(rep["domains"]["brain"]["queue_depth"], 0)
        self.assertEqual(rep["domains"]["brain"]["running_workers"], 1)
        self.assertEqual(rep["domains"]["brain"]["unknown_submission_count"], 0)
        self.assertIsNone(rep["domains"]["models"]["rolling_rank_ic"])
        self.assertEqual(rep["domains"]["models"]["shadow_pnl"], 0.0)
        self.assertEqual(rep["domains"]["taiwan"]["universe_size"], 250)

    def test_governance_rejects_empty_manifest_fields_and_directory_path(self) -> None:
        with self.assertRaises(ValueError):
            ModelManifest.from_dict({"model_name": "  ", "version": "1.0", "weights_sha256": "abc"})
        with self.assertRaises(TypeError):
            ModelManifest.from_dict(
                {"model_name": "m", "version": "1.0", "weights_sha256": "abc", "weights_only": "true"}
            )

        td = tempfile.mkdtemp(prefix="p327_gov_")
        try:
            root = Path(td)
            dec_dir = validate_model_manifest(root)
            self.assertFalse(dec_dir.allowed)
            self.assertEqual(dec_dir.status, "MODEL_MISSING")

            dec_empty = validate_model_manifest("   ")
            self.assertFalse(dec_empty.allowed)
            self.assertEqual(dec_empty.status, "MODEL_MISSING")

            art = root / "model.bin"
            art.write_bytes(b"weights-ok")
            mf = root / "model_manifest.json"
            mf.write_text(
                json.dumps({"model_name": "  ", "version": "1.0", "weights_sha256": sha256_file(art)}),
                encoding="utf-8",
            )
            reg = ArtifactRegistry(str(root / "reg"))
            ok, status = reg.verify_and_quarantine_if_untrusted(str(art), str(mf), quarantine_move=False)
            self.assertFalse(ok)
            self.assertTrue(status.startswith("INVALID_MANIFEST_QUARANTINED_TO_"))

            models_dir = root / "data" / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            lgbm = models_dir / "crypto_lgbm_weights.joblib"
            lgbm.write_bytes(b"lgbm-bytes")
            lgbm_mf = models_dir / "crypto_lgbm_manifest.json"
            lgbm_mf.write_text(
                json.dumps(
                    {
                        "deployment_stage": "PRODUCTION",
                        "approved_for_inference": True,
                        "weights_sha256": f"  {sha256_file(lgbm).upper()}  ",
                    }
                ),
                encoding="utf-8",
            )
            res = _validate_active_model_and_profile_artifacts(root / "data")
            self.assertTrue(res["manifest_valid"])
            self.assertIn("crypto_lgbm_weights.joblib", res["verified_artifacts"])
        finally:
            gc.collect()
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
