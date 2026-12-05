"""P80 Watchdog Crash-Loop Backoff, Biometrics/Persona Breaker, Dynamic 30-Pyramid 5:3 Allocator, and Rollout Guard tests.

100% offline/mocked; ZERO live /authentication calls.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


class _MockResponse:
    def __init__(self, status_code: int, payload: object = None, text: str = "", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else (json.dumps(payload) if payload is not None else "")
        self.headers = headers or {"Content-Type": "application/json"}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text}")


class _MockSession:
    def __init__(self, status_code: int, text: str = "", headers: dict[str, str] | None = None):
        self.cookies: dict[str, str] = {}
        self.headers: dict[str, str] = {}
        self.status_code = status_code
        self.text = text
        self.resp_headers = headers or {}
        self.post_calls: list[str] = []

    def get(self, url: str, **kwargs):
        return _MockResponse(401, {})

    def post(self, url: str, **kwargs):
        self.post_calls.append(url)
        return _MockResponse(self.status_code, text=self.text, headers=self.resp_headers)


def _run_watchdog_dry(tmp_path: Path, env_extra: dict[str, str]) -> tuple[int, str]:
    root = Path(__file__).resolve().parent.parent
    script = root / "scripts" / "watchdog_check.ps1"
    env = os.environ.copy()
    env.update(env_extra)
    env["QUANT_WATCHDOG_DRY_RUN"] = "1"
    env["QUANT_FORCE_ZERO_MINERS"] = "1"
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-DryRun"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    audit_log = Path(env_extra["QUANT_WATCHDOG_AUDIT_LOG"])
    text = audit_log.read_text(encoding="utf-8") if audit_log.exists() else ""
    return proc.returncode, text


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell required")
def test_watchdog_skips_restart_when_auth_cooldown_or_biometrics_active(tmp_path: Path):
    auth_file = tmp_path / "brain_auth_state.json"
    wd_file = tmp_path / "watchdog_restart_state.json"
    audit_file = tmp_path / "watchdog_audit.log"

    future_iso = (datetime.now(timezone.utc) + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    auth_file.write_text(
        json.dumps({"auth_429_blocked_until_utc": future_iso, "biometrics_required": False}),
        encoding="utf-8",
    )
    rc, log_txt = _run_watchdog_dry(
        tmp_path,
        {
            "QUANT_AUTH_STATE_PATH": str(auth_file),
            "QUANT_WATCHDOG_STATE_PATH": str(wd_file),
            "QUANT_WATCHDOG_AUDIT_LOG": str(audit_file),
        },
    )
    assert rc == 0
    assert "SKIPPED Quant_BrainMiner (AUTH_COOLDOWN_ACTIVE)" in log_txt
    assert "STARTED Quant_BrainMiner" not in log_txt

    # Also test expired timestamp + biometrics_required == True
    audit_file.unlink(missing_ok=True)
    past_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    auth_file.write_text(
        json.dumps({"auth_429_blocked_until_utc": past_iso, "biometrics_required": True}),
        encoding="utf-8",
    )
    rc2, log_txt2 = _run_watchdog_dry(
        tmp_path,
        {
            "QUANT_AUTH_STATE_PATH": str(auth_file),
            "QUANT_WATCHDOG_STATE_PATH": str(wd_file),
            "QUANT_WATCHDOG_AUDIT_LOG": str(audit_file),
        },
    )
    assert rc2 == 0
    assert "SKIPPED Quant_BrainMiner (AUTH_COOLDOWN_ACTIVE)" in log_txt2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell required")
def test_watchdog_crash_loop_exponential_backoff_30m_60m_120m(tmp_path: Path):
    auth_file = tmp_path / "missing_auth.json"
    wd_file = tmp_path / "watchdog_restart_state.json"
    audit_file = tmp_path / "watchdog_audit.log"

    now_utc = datetime.now(timezone.utc)
    recent_3 = [
        (now_utc - timedelta(minutes=12)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        (now_utc - timedelta(minutes=8)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        (now_utc - timedelta(minutes=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
    ]
    wd_file.write_text(
        json.dumps({"restart_timestamps_utc": recent_3, "backoff_until_utc": None, "crash_loop_count": 0}),
        encoding="utf-8",
    )
    rc, log_txt = _run_watchdog_dry(
        tmp_path,
        {
            "QUANT_AUTH_STATE_PATH": str(auth_file),
            "QUANT_WATCHDOG_STATE_PATH": str(wd_file),
            "QUANT_WATCHDOG_AUDIT_LOG": str(audit_file),
        },
    )
    assert rc == 0
    assert "BACKOFF Quant_BrainMiner (crash_loop_count=1" in log_txt
    st1 = json.loads(wd_file.read_text(encoding="utf-8"))
    assert st1["crash_loop_count"] == 1
    dt1 = datetime.fromisoformat(st1["backoff_until_utc"].replace("Z", "+00:00"))
    assert 28 * 60 <= (dt1 - now_utc).total_seconds() <= 32 * 60

    # Simulate expiry of 1st backoff while 3 rapid timestamps still in window -> 60m backoff
    st1["backoff_until_utc"] = (now_utc - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    wd_file.write_text(json.dumps(st1), encoding="utf-8")
    _run_watchdog_dry(
        tmp_path,
        {
            "QUANT_AUTH_STATE_PATH": str(auth_file),
            "QUANT_WATCHDOG_STATE_PATH": str(wd_file),
            "QUANT_WATCHDOG_AUDIT_LOG": str(audit_file),
        },
    )
    st2 = json.loads(wd_file.read_text(encoding="utf-8"))
    assert st2["crash_loop_count"] == 2
    dt2 = datetime.fromisoformat(st2["backoff_until_utc"].replace("Z", "+00:00"))
    assert 58 * 60 <= (dt2 - now_utc).total_seconds() <= 62 * 60

    # Simulate expiry of 2nd backoff -> 120m backoff
    st2["backoff_until_utc"] = (now_utc - timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    wd_file.write_text(json.dumps(st2), encoding="utf-8")
    _run_watchdog_dry(
        tmp_path,
        {
            "QUANT_AUTH_STATE_PATH": str(auth_file),
            "QUANT_WATCHDOG_STATE_PATH": str(wd_file),
            "QUANT_WATCHDOG_AUDIT_LOG": str(audit_file),
        },
    )
    st3 = json.loads(wd_file.read_text(encoding="utf-8"))
    assert st3["crash_loop_count"] == 3
    dt3 = datetime.fromisoformat(st3["backoff_until_utc"].replace("Z", "+00:00"))
    assert 118 * 60 <= (dt3 - now_utc).total_seconds() <= 122 * 60


def test_brain_client_trips_circuit_breaker_on_persona_and_biometrics_throttled(tmp_path: Path, monkeypatch):
    from worldquant_brain.brain_client import AuthDailyLimitError, BrainClient

    monkeypatch.setenv("BRAIN_MIN_AUTH_COOLDOWN_SEC", "0")
    # Case 1: 429 BIOMETRICS_THROTTLED
    auth1 = tmp_path / "auth1.json"
    c1 = BrainClient(
        "u@e.com",
        "pw",
        session=_MockSession(429, text='{"detail":"BIOMETRICS_THROTTLED"}'),
        cookie_file=tmp_path / "c1.json",
        auth_state_file=auth1,
    )
    with pytest.raises(AuthDailyLimitError) as e1:
        c1.authenticate()
    assert e1.value.biometrics_required is True
    assert json.loads(auth1.read_text(encoding="utf-8"))["biometrics_required"] is True

    # Case 2: 401 WWW-Authenticate: persona
    auth2 = tmp_path / "auth2.json"
    sess2 = _MockSession(401, text="Unauthorized", headers={"WWW-Authenticate": "persona"})
    c2 = BrainClient(
        "u@e.com",
        "pw",
        session=sess2,
        cookie_file=tmp_path / "c2.json",
        auth_state_file=auth2,
    )
    with pytest.raises(AuthDailyLimitError) as e2:
        c2.authenticate()
    assert e2.value.biometrics_required is True
    assert e2.value.reason == "BIOMETRICS_PERSONA_REQUIRED"
    assert len(sess2.post_calls) == 1
    assert c2.get_auth_blocked_until_utc() is not None


def test_dynamic_pyramid_5_3_slot_allocator_prefers_low_crowding_gaps():
    from worldquant_brain.consultant_rules import compute_dynamic_slot_allocation

    # Pretend USA D1 fundamental already filled; other low-crowding regions empty
    submitted = [{"region": "USA", "delay": 1, "category": "fundamental"}]
    alloc = compute_dynamic_slot_allocation(
        submitted,
        unlocked_regions=("USA", "GLB", "EUR", "ASI", "IND", "TWN", "KOR"),
        total_slots=8,
    )
    assert alloc["total_slots"] == 8
    assert alloc["exploration_slot_count"] == 5
    assert alloc["refinement_and_port_slot_count"] == 3
    assert len(alloc["exploration_slots"]) == 5
    assert len(alloc["refinement_and_port_slots"]) == 3
    # Top slot must favor low-crowding non-USA region over saturated USA
    assert alloc["exploration_slots"][0]["region"] != "USA"


def test_assemble_superalpha_candidate_basket_orthogonality_and_diversity(tmp_path: Path):
    from worldquant_brain.consultant_rules import assemble_superalpha_candidate_basket

    cands = [
        {"alpha_id": "A1", "region": "USA", "category": "fundamental", "sharpe": 2.4, "fitness": 2.2, "turnover": 0.14, "margin": 0.0012, "expression": "rank(cashflow_op / cap)"},
        {"alpha_id": "A2_CORR", "region": "EUR", "category": "analyst", "sharpe": 2.3, "fitness": 1.9, "turnover": 0.12, "margin": 0.0015, "expression": "rank(est_eps / close)", "pairwise_corr": {"A1": 0.62}},
        {"alpha_id": "A3_ORTHO", "region": "EUR", "category": "analyst", "sharpe": 2.1, "fitness": 1.5, "turnover": 0.16, "margin": 0.0011, "expression": "group_rank(est_eps / cap, country)", "pairwise_corr": {"A1": 0.18}},
        {"alpha_id": "A4_ASI", "region": "ASI", "category": "model", "sharpe": 1.95, "fitness": 1.4, "turnover": 0.19, "margin": 0.0010, "settings": {"maxTrade": "ON"}, "expression": "group_rank(fscore_bfl_total, country)", "pairwise_corr": {"A1": 0.12, "A3_ORTHO": 0.21}},
    ]
    out_file = tmp_path / "superalpha_basket_plan.json"
    basket = assemble_superalpha_candidate_basket(cands, max_alphas=10, max_pairwise_corr=0.45, output_path=out_file)
    ids = [b["alpha_id"] for b in basket["basket"]]
    assert "A1" in ids
    assert "A2_CORR" not in ids  # Rejected because corr 0.62 >= 0.45 vs A1
    assert "A3_ORTHO" in ids
    assert "A4_ASI" in ids
    assert len(basket["regions_represented"]) >= 3
    assert out_file.exists()


def test_rollout_daily_cap_and_4gate_overfit_pre_flight(monkeypatch):
    from worldquant_brain.pre_submission_gate import (
        GateVerdict,
        consultant_submission_policy,
        evaluate_pre_submission,
        resolve_effective_daily_submission_cap,
    )

    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    monkeypatch.delenv("BRAIN_MAX_DAILY_SUBMISSIONS", raising=False)
    monkeypatch.delenv("BRAIN_ROLLOUT_DAILY_CAP", raising=False)
    assert resolve_effective_daily_submission_cap() == 4

    monkeypatch.setenv("BRAIN_ROLLOUT_DAILY_CAP", "2")
    assert resolve_effective_daily_submission_cap() == 2

    monkeypatch.setenv("BRAIN_ROLLOUT_DAILY_CAP", "1")
    assert resolve_effective_daily_submission_cap() == 1

    # Reserve candidate missing 4-gate overfit probes must be blocked
    base_rec = {
        "brain_alpha_id": "RES_1",
        "official_simulation_id": "SIM_1",
        "metrics_source": "WORLDQUANT_BRAIN",
        "sharpe": 2.1,
        "fitness": 1.6,
        "turnover": 0.15,
        "margin": 0.0012,
        "self_correlation": 0.25,
        "is_checks_passed": True,
        "is_consultant_reserve": True,
    }
    pol = consultant_submission_policy("USA")
    res_block = evaluate_pre_submission(base_rec, policy=pol)
    assert res_block.verdict == GateVerdict.BLOCK
    assert any("OVERFIT_4GATE_PROBE_NOT_PASSED" in r for r in res_block.reasons)

    # Providing all 4 passing overfit probe gates clears the pre-flight gate
    passed_rec = dict(
        base_rec,
        overfit_probes={
            "sub_universe_robustness": True,
            "delay_stability": True,
            "neutralization_invariance": True,
            "parameter_perturbation": True,
        },
    )
    res_ok = evaluate_pre_submission(passed_rec, policy=pol)
    assert res_ok.verdict == GateVerdict.PASS
