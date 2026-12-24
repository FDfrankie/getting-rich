import sqlite3

from worldquant_brain.brain_client import BrainClient
from worldquant_brain.pre_submission_gate import is_quick_simulation


class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.content = b"{}"

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, payload: dict):
        self._payload = payload

    def get(self, url: str, params=None, timeout=15.0):
        return _FakeResp(200, self._payload)


def test_p529_is_quick_simulation_detects_non_zero_test_period():
    assert is_quick_simulation({"settings": {"testPeriod": "P2Y0M"}}) is True
    assert is_quick_simulation({"settings": {"testPeriod": "P1Y"}}) is True
    assert is_quick_simulation({"testPeriod": "P1Y6M"}) is True
    assert is_quick_simulation({"settings": {"simulationMode": "QUICK"}}) is True
    assert is_quick_simulation({"settings": {"testPeriod": "P0Y0M"}}) is False
    assert is_quick_simulation({"settings": {"testPeriod": "P0Y"}}) is False
    assert is_quick_simulation({"settings": {"delay": 1}}) is False


def test_p529_stage_and_harvest_block_quick_sim_from_pending(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_DB_PATH", str(tmp_path / "vault.db"))
    monkeypatch.setenv("BRAIN_RESERVE_MIN_SHARPE", "99")
    monkeypatch.setenv("BRAIN_RESERVE_MIN_FITNESS", "99")
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")

    sess = _FakeSession(
        {
            "results": [
                {
                    "id": "QUICK_TP_01",
                    "settings": {"region": "USA", "delay": 1, "testPeriod": "P2Y0M"},
                    "regular": {"code": "group_neutralize(rank(close / adv20), subindustry)"},
                    "is": {"sharpe": 2.45, "fitness": 1.80, "turnover": 0.15, "margin": 0.002, "checks": []},
                },
                {
                    "id": "FULL_IS_01",
                    "settings": {"region": "USA", "delay": 1, "testPeriod": "P0Y0M"},
                    "regular": {"code": "group_neutralize(rank(liabilities / assets), subindustry)"},
                    "is": {"sharpe": 2.10, "fitness": 1.40, "turnover": 0.12, "margin": 0.002, "checks": []},
                },
            ]
        }
    )
    client = BrainClient(email="a@b.com", password="pw", session=sess)
    client.authenticated = True
    client._quota_db = lambda: str(tmp_path / "vault.db")

    direct_st = client.stage_candidate_for_daily_selection(
        "QUICK_DIRECT_01",
        "rank(close)",
        2.30,
        1.50,
        0.15,
        0.002,
        day_str="2026-12-21",
        settings={"region": "USA", "delay": 1, "testPeriod": "P1Y"},
    )
    assert direct_st == "QUICK_SIM_ONLY"

    staged = client.harvest_unsubmitted_candidates(limit=20, day_str="2026-12-21")
    assert staged == 1

    conn = sqlite3.connect(tmp_path / "vault.db")
    pending_ids = {r[0] for r in conn.execute("SELECT alpha_id FROM brain_candidate_pool WHERE status='PENDING'").fetchall()}
    conn.close()
    assert pending_ids == {"FULL_IS_01"}
