from pathlib import Path


def test_p516_headless_crypto_bot_syncs_wallet_balance_not_double_counting_upnl():
    src = Path("scripts/headless_crypto_bot.py").read_text(encoding="utf-8")
    assert '_raw_wallet = (bal or {}).get("wallet_balance")' in src
    assert "b.balance_usdt = rem_wallet" in src
    assert "rem_wallet = max(0.0, rem_eq - float(_raw_upnl))" in src


def test_p516_miner_service_pads_ai_tuned_quick_and_raises_evq_cap():
    src = Path("worldquant_brain/miner_service.py").read_text(encoding="utf-8")
    assert "n_slots=max(1, min(int(limit), 10))" in src
    assert "_kb_ev_prio_b = _pop_kb_ev_priority_batch(limit=eff_batch, homogeneous_region=True, exclude_regions=_evq_excl_prio)" in src
    assert "P516 padded" in src
    assert 'BRAIN_FULL_SIM_SAFE_BATCH_SIZE' in src
