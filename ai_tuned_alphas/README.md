MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md

# AI Tuned Alphas Drop-In Pool (`ai_tuned_alphas/`)

1. Before generating any tuning batch (`ai_tuned_batch_*.json`), read [`docs/QUANT_OPS_RUNBOOK.md`](../docs/QUANT_OPS_RUNBOOK.md) and inspect [`data_persistence/failed_checks_feedback.json`](../data_persistence/failed_checks_feedback.json) + [`data_persistence/brain_pending_status.json`](../data_persistence/brain_pending_status.json).
2. Batches placed here are consumed every cycle by [`worldquant_brain/ai_tuned_pool_loader.py`](../worldquant_brain/ai_tuned_pool_loader.py) and dispatched at Priority `0.5` (`AI_TUNED_RESCUE`, FULL 10Y Multi-Sim) in [`worldquant_brain/miner_service.py`](../worldquant_brain/miner_service.py).
3. Enforce Gold-safe FastExpr (no Expert+ locked operators on Gold, no scientific notation like `1e-6` — use `0.000001`), set `maxTrade="ON"` for `ASI / CHN / JPN / HKG / KOR / TWN`, and prioritize `Power Pool` (`<= 8` ops, `<= 3` fields) plus empty `pyramid_coverage` targets.
