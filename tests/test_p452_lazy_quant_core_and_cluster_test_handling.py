from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_quant_core_import_does_not_eagerly_load_pandas() -> None:
    code = (
        "import sys; "
        "import quant_core; "
        "from quant_core.io_utils import atomic_write_bytes; "
        "assert 'pandas' not in sys.modules, 'pandas should stay lazy'; "
        "assert 'hump_deadband' in dir(quant_core); "
        "assert callable(quant_core.ts_decay_linear)"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (proc.stdout or "") + "\n" + (proc.stderr or "")


def test_submit_api_routes_cluster_test_error_and_fail_properly() -> None:
    src = (ROOT / "worldquant_brain" / "submit_api.py").read_text(encoding="utf-8")
    assert '"CLUSTER_TEST=ERROR" in str(res.get("error") or "").upper()' in src
    assert '("CLUSTER_TEST=FAIL" in err_txt)' in src
