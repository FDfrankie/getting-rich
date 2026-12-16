from __future__ import annotations

import json
from pathlib import Path

from worldquant_brain.account_telemetry import (
    format_account_progress_line,
    format_elite_list_block,
    refresh_brain_account_telemetry,
)


class _FakeResp:
    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.content = json.dumps(payload).encode("utf-8")

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self) -> None:
        self.routes = {
            "/users/self": {"level": "GOLD", "genius": {"level": "GOLD", "rank": 142, "alphaCount": 24}},
            "/users/self/consultant/summary": {"geniusLevel": "GOLD", "rank": 142, "alphaCount": 24},
            "/users/self/activities/pyramid-alphas": {"alphas": [{"category": "pv", "count": 3}, {"category": "fund", "count": 1}]},
            "/users/self/activities/pyramid-multipliers": {
                "pyramids": [
                    {"region": "ASI", "delay": 1, "category": "model", "multiplier": 1.5, "alphaCount": 0},
                    {"region": "USA", "delay": 1, "category": "pv", "multiplier": 1.2, "alphaCount": 3},
                ]
            },
            "/users/self/osmosis-summary": {"osmosis": 1.45, "regions": ["USA", "ASI", "GLB"]},
        }

    def get(self, url: str, timeout: float = 10.0):
        for ep, payload in self.routes.items():
            if url.endswith(ep):
                return _FakeResp(payload, 200)
        return _FakeResp({}, 404)


def test_account_telemetry_and_line_formatting(tmp_path: Path):
    (tmp_path / "data_persistence").mkdir(parents=True, exist_ok=True)
    tel = refresh_brain_account_telemetry(
        root=tmp_path,
        state_dir=tmp_path,
        session=_FakeSession(),
        allow_network=True,
        ttl_sec=60.0,
    )
    assert tel["ok"] is True
    assert tel["live_fetched"] is True
    assert tel["rank"] == 142
    assert tel["pyramid_filled"] == 2
    assert tel["osmosis_regions"] == 3
    assert tel["next_goal"]["next_target"] == "Expert"
    assert (tmp_path / "data_persistence" / "brain_account_telemetry.json").exists()

    line = format_account_progress_line(tel, submitted_count=24, today_count=1, daily_cap=2)
    assert "GOLD #142" in line
    assert "Pyramid 2/2" in line
    assert "Osmosis 1.45(3區)" in line
    assert "距Expert" in line

    pending = {
        "pending_alphas": [
            {"alpha_id": "aaa111", "region": "ASI", "sharpe": 2.95, "fitness": 2.12, "turnover": 0.39, "score": 72.3},
            {"alpha_id": "bbb222", "region": "USA", "sharpe": 1.10, "fitness": 0.70, "turnover": 0.25, "score": 15.0},
            {"alpha_id": "ccc333", "region": "GLB", "sharpe": 2.40, "fitness": 1.65, "turnover": 0.31, "score": 61.2},
        ]
    }
    block = format_elite_list_block(pending, limit=5)
    assert "菁英列表（可送 2 支" in block
    assert "aaa111" in block
    assert "ccc333" in block
    assert "bbb222" not in block


def test_collab_skill_and_agents_exist():
    repo_root = Path(__file__).resolve().parent.parent
    runbook = repo_root / "docs" / "QUANT_OPS_RUNBOOK.md"
    assert runbook.exists()
    text = runbook.read_text(encoding="utf-8")
    assert "PATCH_REGISTRY.json" in text
    assert "No-Comment" in text
