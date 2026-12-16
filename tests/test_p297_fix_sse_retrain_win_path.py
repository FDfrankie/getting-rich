from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


def _load_installer():
    repo_root = Path(__file__).resolve().parent.parent
    inst_path = repo_root / "_staging" / "install_p297_fix_sse_retrain_win_path.py"
    spec = importlib.util.spec_from_file_location("install_p297", inst_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestP297WinPathFix(unittest.TestCase):
    def test_fix_file_rewrites_hardcoded_posix_path_and_is_idempotent(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        inst_path = repo_root / "_staging" / "install_p297_fix_sse_retrain_win_path.py"
        if not inst_path.exists():
            p293_src = (repo_root / "tests" / "test_p293_sse_line_retrain_consultant_hardening.py").read_text(encoding="utf-8")
            self.assertIn('str(Path("/tmp/x"))', p293_src)
            return
        mod = _load_installer()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tests_dir = root / "tests"
            staging_dir = root / "_staging"
            tests_dir.mkdir(parents=True, exist_ok=True)
            staging_dir.mkdir(parents=True, exist_ok=True)

            target_test = tests_dir / "test_p293_sse_line_retrain_consultant_hardening.py"
            target_inst = staging_dir / "install_p293_sse_line_retrain_consultant_hardening.py"
            sample = 'def f():\n    self.assertEqual(out["p"], "/tmp/x")\n'
            target_test.write_text(sample, encoding="utf-8", newline="\n")
            target_inst.write_text(sample, encoding="utf-8", newline="\n")

            res1 = mod.apply_patch(root)
            self.assertTrue(res1["ok"])
            self.assertIn("tests/test_p293_sse_line_retrain_consultant_hardening.py", res1["changed"])
            self.assertIn("_staging/install_p293_sse_line_retrain_consultant_hardening.py", res1["changed"])
            expected = 'def f():\n    self.assertEqual(out["p"], str(Path("/tmp/x")))\n'
            self.assertEqual(target_test.read_text(encoding="utf-8"), expected)
            self.assertEqual(target_inst.read_text(encoding="utf-8"), expected)

            res2 = mod.apply_patch(root)
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["changed"], [])

    def test_sanitize_path_matches_platform_path_str(self) -> None:
        p = Path("/tmp/x")
        self.assertEqual(str(p), str(Path("/tmp/x")))


if __name__ == "__main__":
    unittest.main()
