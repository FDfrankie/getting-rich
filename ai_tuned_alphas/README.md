MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md

# AI Tuned Alphas Drop-In Pool (`ai_tuned_alphas/`)

1. Before generating any tuning batch (`ai_tuned_batch_*.json`), read [`docs/QUANT_OPS_RUNBOOK.md`](../docs/QUANT_OPS_RUNBOOK.md) and inspect [`data_persistence/failed_checks_feedback.json`](../data_persistence/failed_checks_feedback.json) + [`data_persistence/brain_pending_status.json`](../data_persistence/brain_pending_status.json).
2. Batches placed here are consumed every cycle by [`worldquant_brain/ai_tuned_pool_loader.py`](../worldquant_brain/ai_tuned_pool_loader.py) and dispatched at Priority `0.5` (`AI_TUNED_RESCUE`, adaptive `QUICK`/`FULL` Multi-Sim via `P423` with `P420` `USA D0` priority: bulk `>60` / `v3_w*` / `cross_ds_ortho` batches run `QUICK` screening with automatic `STAGE2_FULL_PROMOTE`; `USA D0`, `POWER_POOL`, and `<=60` curated batches run `FULL` directly; explicit `"simulationMode": "QUICK"` or `BRAIN_AI_TUNED_SIM_MODE=QUICK|FULL` is always honored) in [`worldquant_brain/miner_service.py`](../worldquant_brain/miner_service.py).
3. **Operator & Field Guardrails**:
   - Enforce live GOLD capabilities (`consultant_platform_capabilities.json`): `tail`, `pasteurize`, and `regression_neut` are capability-gated OFF on Gold (`FJ10089`) unless explicitly unlocked; use `winsorize(..., std=3.0)` and `vector_neut(...)` instead, and NEVER use scientific notation (`1e-6` -> `0.000001`).
   - Avoid `Unit[Universe:1]` fields (`univ*`, `in_universe`, `top_*_grouping_*_clusters`) (`FE21`) and `(region, delay)` invalid fields (`bonus_share_rate` CHN D1 only; `bookvalue_ps` invalid in D0 and CHN/IND/GBR/DEU/AMR) (`FE22`).
   - Set `maxTrade="ON"` for `ASI / CHN / JPN / HKG / KOR / TWN` (batches for `ASI / JPN` are capped at `<= 5` items per Multi-Sim POST to prevent `progress=0.35` timeouts). Prioritize `Power Pool` (`<= 8` ops, `<= 3` fields) plus empty `pyramid_coverage` targets.
