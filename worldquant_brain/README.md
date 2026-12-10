# WorldQuant BRAIN Alpha Research & Submission Engine (`worldquant_brain/`)

Automated 24/7 WorldQuant BRAIN **Research Consultant (Gold)** discovery, local cross-sectional pre-screening, Multi-Sim batch execution, Near-Miss rescue, and pre-submission gatekeeper.

## Active Universe & Throughput
- **13 Live-Unlocked Regions**: 10 Gold base regions (`USA, JPN, AMR, GBR, EUR, DEU, ASI, IND, GLB, CHN`) + 3 campaign-unlocked Grand Master regions (`KOR, HKG, TWN`, live `2026-12-07`–`2027-01-03`).
- **Concurrency**: `8` concurrent Multi-Sim slots × `10` alphas/batch = `80` max concurrent simulations (`multi_sim_client.py`).
- **Official Rules SSOT**: [`../docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`](../docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md) and [`../docs/AI_QUANT_HOT_INDEX.md`](../docs/AI_QUANT_HOT_INDEX.md).

## Key Modules
- **Mining & Pipeline**: `miner_service.py`, `two_stage_funnel.py`, `multi_sim_client.py`, `scripts/headless_brain_miner.py`
- **Local Screening & Filtering**: `local_alpha_prescreener.py`, `local_cs_screener.py`, `fastexpr_linter.py` (FE01–FE16 Gold 85-op checks)
- **Measured Optimization & Rescue**: `near_miss_rescuer.py` (`tvr_*`, `check_*`, `corr_neut_ortho`, `corr_neut_risk_theme` for 2X Risk-Handled `FAST`/`SLOW_AND_FAST`/`REVERSION_AND_MOMENTUM`), `reserve_retest_engine.py`, `multi_param_optimizer.py`
- **Consultant Rules & Submission Gate**: `consultant_rules.py` (13 region profiles, `maxTrade=ON` in `ASI/JPN/HKG/KOR/TWN`, Value Factor scoring, CAC 2026 priority), `pre_submission_gate.py`, `submit_api.py`
- **State & Persistence**: `alpha_vault.py` (`C:\quant_envs\state\alpha_vault.db`), `auth_session.py` (4h Biometrics cookie persistence + hot-wakeup)

## Quick References
- Operators Cheatsheet: [`operators_cheatsheet.md`](operators_cheatsheet.md)
- Data Fields Guide: [`data_fields_guide.md`](data_fields_guide.md)
- Seed Templates: [`alpha_templates/`](alpha_templates/)
- Query Full Compiled KB (`v348` + `60,679` FTS5 docs): `python scripts/query_kb_index.py --q "<keywords>" --kb brain --top 8`
