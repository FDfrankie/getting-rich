from pathlib import Path


def test_p517_multi_sim_client_enforces_progress_stall_guard_and_bounded_hard_cap():
    src = Path("worldquant_brain/multi_sim_client.py").read_text(encoding="utf-8")
    assert "_hard_cap = _poll_started + min(float(max_wait_seconds) + 180.0, float(max_wait_seconds) * 2.0)" in src
    assert "_last_progress_ts = _poll_started" in src
    assert "(_now_m - _last_progress_ts) <= _stall_grace_sec" in src
    assert "deadline = min(_hard_cap, _now_m + 60.0)" in src
    assert "_grace_count < 2" not in src


def test_p517_miner_service_syncs_status_before_entering_standby():
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert 'stats["last_batch_error"] = "AUTH_STANDBY_WAITING_RESET"' in src
    assert 'stats["last_batch_error"] = f"DAILY_SIM_LIMIT_STANDBY(rem={_rem_g})"' in src
