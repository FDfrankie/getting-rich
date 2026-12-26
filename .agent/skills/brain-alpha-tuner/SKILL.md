---
name: brain-alpha-tuner
description: Design, rescue, validate, and upload Gold Consultant and Power Pool WorldQuant BRAIN Alpha batches to Google Drive ai_tuned_alphas. Use whenever the user asks to tune BRAIN alphas, fix failed IS checks (PROD_CORRELATION, IS_LADDER_SHARPE, LOW_SUB_UNIVERSE_SHARPE, HIGH_TURNOVER, CONCENTRATED_WEIGHT), fill today's BRAIN submission quota, or generate new orthogonalized alpha batches for Quant_BrainMiner. Do NOT trigger for Python infrastructure patches (use quant-patch-engineer) or pure crypto trading strategy edits.
---
# brain-alpha-tuner

Produce high-pass-rate, Gold-Consultant-compliant WorldQuant BRAIN Alpha batches (`ai_tuned_batch_YYYYMMDD_HHMM.json`) verified against the live `ai_tuned_pool_loader.py` validator and save them to `ai_tuned_alphas/` for Priority 0.5 ingestion by `Quant_BrainMiner`.

## When to Use

- Today's BRAIN submission count is below quota (for example `0/2`) or pending elite count is zero.
- The user asks to diagnose or rescue failed candidates in `data_persistence/failed_checks_feedback.json`.
- The user asks for a new batch of Gold Consultant or Power Pool alphas across USA, EUR, GLB, ASI, or other active regions.

## Steps

1. Ground in live platform status and official KB rules first.
   - Read `docs/AI_DELTA.md` (last 10 code/rule changes), `data_persistence/failed_checks_feedback.json`, `data_persistence/brain_pending_status.json`, and `worldquant_brain/ai_tuned_pool_loader.py`.
   - When researching unfamiliar datasets, fields, or operators, query the local KB index (`python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`) or check the latest official knowledge base in `BRAIN_官方知識庫與研究紀錄/` before assuming field availability.
   - Identify the exact failure modes blocking submissions (such as `PROD_CORRELATION >= 0.70`, `IS_LADDER_SHARPE`, `LOW_SUB_UNIVERSE_SHARPE`, `HIGH_TURNOVER`, or `CONCENTRATED_WEIGHT`).
   - Current priority: 10 unlocked regions (`USA/EUR/GBR/GLB/IND/DEU/ASI/JPN/CHN/AMR`; only `HKG/KOR/TWN` locked); prioritize `USA delay=0` (`pv`, `fundamental`, `60` verified templates in `d0_and_ast_engine.py`) for Expert promotion gaps alongside `underutilized_free_track.py` (`2,757` clean fields) and low-crowding regions (`EUR/IND/GLB/GBR/AMR`).

2. Construct compliant, orthogonalized alpha candidates.
   - Use homogeneous `region` / `universe` / `delay` settings verified against live platform universes (for example `USA/TOP3000/D1`, `EUR/TOP2500/D1`, `GLB/TOP3000/D1`).
   - Apply `vec_avg(...)` on vector or event fields and NaN-safe handling on sparse/step fields to maintain high coverage and avoid `CONCENTRATED_WEIGHT` and `LOW_SUB_UNIVERSE_SHARPE`.
   - Apply two-factor orthogonalization (`vector_neut(...)`) plus cross-sectional peer ranking (`group_rank(..., subindustry)`) to suppress `PROD_CORRELATION` below `0.70`.
   - Control turnover with `hump(..., hump=0.002)` or appropriate decay and cap single-stock weight with `truncation` around `0.04` to `0.05` (and `0.08` max for Power Pool where required).
   - Permanently avoid known doomed dataset families: EUR `fnd17`/`anl8`, ASI `mdl68`/`anl4`, and JPN `fnd109`.

3. Enforce strict Gold-safe FASTEXPR syntax rules.
   - Never use scientific notation such as `1e-4` (always write `0.0001`).
   - Never use locked-above-Gold operators rejected by `ai_tuned_pool_loader.py`: `regression_neut`, `ts_ir`, `ts_max`, `ts_min`, `clamp`, `keep`, `convert`, `scale_down`, `ts_kurtosis`, `ts_theilsen`, `ts_vector_neut`, `ts_vector_proj`, `group_sum`.
   - Ensure balanced parentheses, valid operator arity, and explicit neutralization settings (`SUBINDUSTRY`, `INDUSTRY`, `SECTOR`, or `MARKET`).

4. Validate 100% locally against the real loader before staging.
   - Save the batch JSON as `ai_tuned_batch_YYYYMMDD_HHMM.json`.
   - Run the live `worldquant_brain/ai_tuned_pool_loader.py` against the generated batch in Python and assert that 100% of items load with zero rejections or syntax errors.

5. Place into `ai_tuned_alphas/` and summarize concisely.
   - Upload or write the verified JSON into `炒幣/ai_tuned_alphas/`.
   - Lead the reply with the direct link and a brief breakdown of candidate count, regions, Power Pool vs. Regular split, and targeted IS-check fixes.

## Gotchas

- `Quant_BrainMiner` batches candidates by matching settings; mixing many incompatible regions or delays in a tiny batch slows down multi-simulation throughput. Prefer clean homogeneous groups.
- BRAIN Labs `brain.simulate()` creates anonymous non-submittable alphas; always transpile Labs winners into Gold-safe FASTEXPR JSON batches for `ai_tuned_alphas/` so `Quant_BrainMiner` simulates and submits them on the real Consultant account.
- Never alter `BRAIN_AUTO_SUBMIT_ENABLED`, delete/prune unique candidates in `ai_tuned_alphas/` (Zero Pruning), or delete existing pending/reserve databases when uploading new batches. Validate against `FE01`–`FE23` (`consultant_mode=True`).
