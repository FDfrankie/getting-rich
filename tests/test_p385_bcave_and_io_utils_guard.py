from __future__ import annotations

from pathlib import Path

from quant_core.bcave_detector import BCaveChangePointDetector
from quant_core.io_utils import atomic_write_bytes, atomic_write_json, atomic_write_text


def test_p385_bcave_detector_window_cap_and_overflow_guard() -> None:
    det = BCaveChangePointDetector(window=10**9, threshold_z=2.0, drift=0.5)
    assert det.window == 10000
    for val in [1.0, 1.0, 1.0, 1.0, 1.0, 1e300]:
        out = det.update(val)
        assert isinstance(out["z"], float)
    out2 = det.update(1e300)
    assert -10.0 <= out2["z"] <= 10.0
    assert det.update(None)["alarm"] is False


def test_p385_io_utils_handles_none_text_and_str_bytes(tmp_path: Path) -> None:
    p1 = tmp_path / "a.txt"
    atomic_write_text(p1, None)
    assert p1.read_bytes() == b""
    p2 = tmp_path / "b.bin"
    atomic_write_bytes(p2, "hello")
    assert p2.read_bytes() == b"hello"
    p3 = tmp_path / "c.json"
    atomic_write_json(p3, {"ok": True})
    assert p3.read_text(encoding="utf-8").endswith("\n")
