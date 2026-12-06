"""P85 Wave 1 Gate: Pytest isolation, BRAIN engine, Watchdog, Funnel, Booster, Linter & IQC fixes (100% mocked)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_p85_wave1_brain_client_recursion_auth_lock_and_fail_closed(tmp_path: Path):
    from worldquant_brain.brain_client import BrainClient

    sess = MagicMock()
    sess.cookies = {}
    sess.headers = {}
    sess.get.return_value = SimpleNamespace(status_code=404, text="{}", headers={}, json=lambda: {})

    bc = BrainClient(
        "test@example.com",
        "pw",
        session=sess,
        cookie_file=tmp_path / "cookies.json",
        auth_state_file=tmp_path / "auth_state.json",
    )
    bc.authenticated = True
    # 1. fetch_self_correlation fail-closed when payload cannot be parsed
    corr_fail = bc.fetch_self_correlation("ALPHA_123")
    assert corr_fail["passed"] is False
    assert corr_fail["self_correlation"] is None

    # 2. Mutual recursion guard (_skip_verify=True does not loop infinitely)
    bc.verify_alpha_for_submission("ALPHA_123", _skip_verify=True)

    # 3. _record_auth_429_block resets auth_attempts_today across UTC rollover
    auth_file = tmp_path / "auth_state.json"
    auth_file.write_text(json.dumps({"utc_date": "1999-01-01", "auth_attempts_today": 99}), encoding="utf-8")
    bc._record_auth_429_block("BIOMETRICS_THROTTLED", biometrics_required=True)
    saved = json.loads(auth_file.read_text(encoding="utf-8"))
    assert saved["auth_attempts_today"] == 1
    assert saved["biometrics_required"] is True

    # 4. submit_alpha must NOT prune on in-progress 200 or 5xx
    sess.post.return_value = SimpleNamespace(
        status_code=200,
        text='{"status":"PENDING","progress":0.5}',
        headers={},
        json=lambda: {"status": "PENDING", "progress": 0.5},
    )
    sub_res = bc.submit_alpha("ALPHA_INPROG")
    assert sub_res.get("status") != "SUBMITTED"
    assert sub_res.get("transient") is True or sub_res.get("retryable") is True or sub_res.get("status") != "SUBMIT_REJECTED"


def test_p85_wave1_job_queue_warning_and_submission_pipeline(tmp_path: Path):
    from worldquant_brain.brain_job_queue import BrainJobQueue, BrainJobStatus
    from worldquant_brain.submission_pipeline import BrainAutoSubmitGate, SubmitAllAvailablePolicy

    # 1. SubmitAllAvailablePolicy.connect() closes connection cleanly
    pol = SubmitAllAvailablePolicy(db_path=str(tmp_path / "pol.db"), score_tracker=MagicMock(), enabled=False)
    with pol.connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS t(x INT)")

    # 2. BrainAutoSubmitGate only burns quota on SUBMITTED
    gate = BrainAutoSubmitGate(daily_quota=1)
    gate.record_submission("A1", "key_rej", status="SUBMIT_REJECTED")
    assert gate._submitted_today == 0
    gate.record_submission("A2", "key_ok", status="SUBMITTED")
    assert gate._submitted_today == 1

    # 3. JobQueue WARNING with alpha metrics completes cleanly instead of failing
    mock_sess = MagicMock()
    mock_sess.post.return_value = SimpleNamespace(
        status_code=201,
        headers={"Location": "https://api.worldquantbrain.com/simulations/SIM_WARN_1"},
        content=b"{}",
        json=lambda: {},
        raise_for_status=lambda: None,
    )
    mock_sess.get.side_effect = [
        SimpleNamespace(
            status_code=200,
            headers={},
            content=b'{"status":"WARNING","alpha":"A_WARN_1"}',
            json=lambda: {"status": "WARNING", "alpha": "A_WARN_1"},
            raise_for_status=lambda: None,
        ),
        SimpleNamespace(
            status_code=200,
            headers={},
            content=b'{"id":"A_WARN_1","is":{"sharpe":1.8,"fitness":1.3,"turnover":0.2,"margin":0.001}}',
            json=lambda: {"id": "A_WARN_1", "is": {"sharpe": 1.8, "fitness": 1.3, "turnover": 0.2, "margin": 0.001}},
            raise_for_status=lambda: None,
        ),
    ]
    from worldquant_brain.brain_client import BrainClient
    fake_client = SimpleNamespace(
        BASE_URL="https://api.worldquantbrain.com",
        timeout=5.0,
        offline_mode=False,
        authenticated=True,
        authenticate=lambda: True,
        session=mock_sess,
        _number=BrainClient._number,
    )
    jq = BrainJobQueue(brain_client=fake_client, db_path=str(tmp_path / "jq.db"), autostart=False)
    job, _ = jq.create_job("rank(close - open)")
    jq._execute_job(job)
    assert job.status == BrainJobStatus.COMPLETED
    assert job.alpha_id == "A_WARN_1"


def test_p85_wave1_rules_linter_booster_iqc_and_scripts():
    from worldquant_brain.alpha_yield_booster import _flip_expression_sign, _replace_rank_with_winsorize_zscore, evaluate_overfitting_robustness
    from worldquant_brain.consultant_rules import evaluate_consultant_alpha_quality
    from worldquant_brain.fastexpr_linter import lint_fastexpr
    from worldquant_brain.iqc_scoring import (
        IQCCandidateInput,
        IQCCandidateReport,
        IQCHardGates,
        IQCScoreComponents,
        IQCPenalties,
        IQCTimingComponents,
        compute_submission_utility,
        plan_daily_submissions,
    )
    from worldquant_brain.kb_v154_alpha_seeds import V154_KB_SURVEY_ALPHA_SEEDS

    # 1. delay=0 requires D0 fitness >= 1.30
    q_d0_fail = evaluate_consultant_alpha_quality(
        {"sharpe": 2.2, "fitness": 1.15, "turnover": 0.2, "margin": 0.001, "delay": 0, "region": "USA"}
    )
    assert q_d0_fail["passed_value_factor"] is False

    # 2. explicit consultant_mode=False respected & FE04 vec_*(...) allowed
    res_bronze = lint_fastexpr("ts_skewness(returns, 20)", consultant_mode=False)
    assert res_bronze["ok"] is False
    res_vec = lint_fastexpr("group_rank(vec_stddev(anl4_afv4_eps_mean), sector)", consultant_mode=True)
    assert res_vec["ok"] is True

    # 3. Booster paren-safe replacement, sign flip, and negative Sharpe guard
    flipped = _flip_expression_sign("rank(a) + rank(b)")
    assert flipped.startswith("-1 * (") or flipped.startswith("-(")
    replaced = _replace_rank_with_winsorize_zscore("rank(ts_mean(a, 5)) + rank(b)")
    assert "winsorize(" in replaced and "rank(a" not in replaced
    rob_neg = evaluate_overfitting_robustness(is_sharpe=-1.5, test_period_sharpe=-0.8)
    assert rob_neg["robust"] is False

    # 4. IQC self_correlation=0.0 not treated as falsy & daily plan not capped at 3
    inp0 = IQCCandidateInput(
        alpha_id="A_ZERO",
        expression="rank(close)",
        metrics_source="BRAIN_OFFICIAL_API",
        official_simulation_id="SIM_0",
        brain_alpha_id="A_ZERO",
        sharpe=2.2,
        fitness=1.5,
        turnover=0.2,
        margin=0.001,
        self_correlation=0.0,
        bias_test_passed=True,
        weight_test_passed=True,
        sub_universe_passed=True,
        idea_family="FAM_0",
    )
    from dataclasses import replace
    assert compute_submission_utility(inp0, 0.8) > compute_submission_utility(
        replace(inp0, self_correlation=0.55), 0.8
    )
    hard_ok = IQCHardGates(**{f: True for f in IQCHardGates.__dataclass_fields__})
    cands = [
        IQCCandidateReport(
            alpha_id=f"A{i}",
            idea_family=f"FAM_{i}",
            dataset_category="FUNDAMENTAL",
            universe="TOP3000",
            delay=1,
            hard_gates=hard_ok,
            components=IQCScoreComponents(
                official_quality=24.0, os_robustness=18.0, merged_contribution=14.0,
                correlation_uniqueness=11.0, return_drawdown=9.0, turnover_efficiency=7.0,
                dataset_idea_diversity=6.0, delay_universe_value=4.0, dataset_pyramid_value=3.0, simplicity=2.0,
            ),
            penalties=IQCPenalties(),
            timing=IQCTimingComponents(4.0, 4.0, 4.0, 4.0, 2.0),
            submission_utility=0.9 - i * 0.05,
            os_promotion_score=90.0,
            relative_competition_estimate=0.5,
            policy_version="p85",
            input_snapshot_hash=f"h{i}",
            calculated_at="2026-12-04T00:00:00Z",
        )
        for i in range(6)
    ]
    plan = plan_daily_submissions(cands, max_daily=5)
    assert len(plan) >= 4

    # 5. Seeds validity check
    for s in V154_KB_SURVEY_ALPHA_SEEDS:
        assert "book_value" not in s["expression"] and "sga_expense" not in s["expression"]

    # 6. Watchdog & headless script invariants
    wd = (ROOT / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "scripts[\\\\/]headless_brain_miner\\.py" in wd
    assert "-ErrorAction Stop" in wd
    assert "crash_loop_count = 0" in wd

    hm = (ROOT / "scripts" / "headless_brain_miner.py").read_text(encoding="utf-8") + "\n" + (
        ROOT / "worldquant_brain" / "miner_service.py"
    ).read_text(encoding="utf-8")
    assert "MINER_AUTO_SUBMIT_OFF" in hm
