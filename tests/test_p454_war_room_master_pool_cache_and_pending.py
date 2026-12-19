from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web_ui.telemetry_reader import TelemetryReader


def test_p454_pool_file_count_cache_hits_and_invalidates(tmp_path: Path, monkeypatch) -> None:
    reader = TelemetryReader.__new__(TelemetryReader)
    mf = tmp_path / "ai_tuned_batch_master.json"
    mf.write_text(json.dumps({"candidates": [{"expression": "rank(close)"}] * 40}), encoding="utf-8")

    read_calls = {"n": 0}
    orig_read_text = Path.read_text

    def _counting_read_text(self: Path, *args, **kwargs):
        if self.resolve() == mf.resolve():
            read_calls["n"] += 1
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _counting_read_text)
    assert reader._count_ai_pool_file_cached(mf) == 40
    assert reader._count_ai_pool_file_cached(mf) == 40
    assert read_calls["n"] == 1

    mf.write_text(json.dumps({"candidates": [{"expression": "rank(open)"}] * 55}), encoding="utf-8")
    st = mf.stat()
    os.utime(mf, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
    assert reader._count_ai_pool_file_cached(mf) == 55
    assert read_calls["n"] == 2


def test_p454_war_room_source_uses_master_pending_formula_without_extrapolation() -> None:
    src = (ROOT / "web_ui" / "telemetry_reader.py").read_text(encoding="utf-8")
    assert "avg_per_file * batch_files" not in src
    assert "dispatched_since_master" in src
    assert '"master_total": master_total' in src
