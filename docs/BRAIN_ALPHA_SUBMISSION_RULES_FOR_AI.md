# WorldQuant BRAIN Consultant — Universal Alpha Submission Rules (For AI)

> **Single Source of Truth** for Antigravity (`agy`) and all collaborating AIs.
> Code enforcement lives in `worldquant_brain/consultant_rules.py` (`classify_alpha_submission_track`, `build_formula_aware_description`), `worldquant_brain/submit_api.py` (`verify_alpha_for_submission`, `patch_alpha_description`, `flush_daily_candidates`, `submit_alpha`), and `worldquant_brain/miner_service.py` (Pure Power Pool mining lane).

## 1. The 5 Official Alpha Submission Tracks (Priority Order)

| Priority | Track (`submission_type`) | Qualification Criteria | Official Exemptions & Traps | Pre-Submit `PATCH /alphas/{id}` | Quota Consumption |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1 (Best)** | `POWER_POOL_COMBINED` (`power_pool_scope="COMBINED"`) | Passes **BOTH** Regular (`Sharpe >= region D1/D0`, `Fitness >= 1.0/1.3`, `TO 1%-max_to`, `Margin >= 5 bps`, `Self-Corr < 0.70`, `Prod-Corr < 0.70`) **AND** Power Pool (`<= 8` counted ops, `<= 3` unique fields, `PP Corr < 0.50`, AC-safe `< 0.30` preferred) | **EXEMPT** from Pure Power Pool 1/day & 10/month cap! Must still pass FULL 10Y Regular IS checks. | 3-section English description (`>= 100` chars) + `"tags": ["PowerPoolSelected"]` | Regular `4/day` cap; **0** Pure PP quota |
| **2** | `POWER_POOL_PURE` (`power_pool_scope="PURE"`) | Fails Regular cutoffs, **BUT** passes `Sharpe >= 1.0`, `TO 1%-70%`, `<= 8` counted ops (excl. `ts_backfill`/`group_backfill`), `<= 3` unique fields (excl. grouping fields), `PP Corr < 0.50`, Sub-Universe PASS, matches an **Active Power Pool Theme** | **EXEMPT** from `Fitness`, `Prod Corr`, `IS Ladder`, Regular `Self-Corr`, and mandatory neutralization (unless theme requires). **NEVER** exempt from `Quick Simulate` (must be FULL 10Y) or `Sub-Universe` / `Concentrated Weight`. | 3-section English description (`>= 100` chars) + `"tags": ["PowerPoolSelected"]` | **1/day & 10/month** (after 3 months since first submission) |
| **3** | `REGULAR` (ATOM-tagged) | Passes Regular thresholds + single dataset / non-`pv1` ATOM + 2Y Sharpe pass | **TRAP**: `inst_pnl()` and `convert()` count as `pv1` and silently break non-`pv1` ATOM eligibility! | 3-section English description (`>= 100` chars) | Regular `4/day` cap |
| **4** | `REGULAR` (Standard D1 / D0) | Region-specific D1/D0 Sharpe (`USA 1.58/2.0`, `CHN 2.08/3.50`, etc.), `Fitness >= 1.0/1.3`, `TO 1%-30%` (`IND 40%`), `Margin >= 5 bps`, `Self-Corr < 0.70` (or +10% Sharpe override), `Prod-Corr < 0.70` | `NEUTRALIZATION=NONE` requires `group_neutralize()` or `group_normalize()`. FULL 10Y sim only. | 3-section English description (`>= 100` chars) | Regular `4/day` cap (D0 tracked separately) |
| **5** | `SUPER` (SuperAlpha) | `ACTIVE` alphas only, `Selection Limit >= 10`, total op cap `8,000` (keep `<= 200`) | **Gold Account Trap**: Without SuperAlpha permission, API returns HTTP 400 `"Not permissioned for super simulations"` — must auto-skip cleanly. | `selection_description` (`>= 100` chars) + `combo_description` (`>= 100` chars) | Separate `1/day` SuperAlpha cap (when permissioned) |

## 2. Mandatory 3-Section Description Format

Before `POST /alphas/{id}/submit`, **always** `PATCH /alphas/{id}` with `{"regular": {"description": ...}}` (and `"tags": ["PowerPoolSelected"]` for Combined & Pure Power Pool). Exact English headers required on separate paragraphs (`>= 100` chars total, formula-specific — never generic copy-paste):

```text
Idea: <economic hypothesis / market inefficiency captured by this specific formula>

Rationale for data used: <meaning of the exact data fields and grouping fields used>

Rationale for operators used: <functional purpose of each operator in the expression>
```

## 3. Hard Platform & Account Constraints (Gold Consultant)

1. **Unlocked Regions (10)**: `USA` (D1 & D0), `JPN`, `AMR`, `GBR`, `EUR`, `DEU`, `ASI`, `IND`, `GLB`, `CHN`.
2. **Locked Regions (3, Grand Master)**: `HKG`, `KOR`, `TWN`. **Never** submit `region="ALL"` on `type="REGULAR"` (HTTP 400).
3. **Allowed Power Pool Grouping Fields (excluded from 3-field limit)**: `country`, `industry`, `subindustry`, `currency`, `market`, `sector`, `exchange`.
4. **Excluded Power Pool Operators (excluded from 8-op limit)**: `ts_backfill`, `group_backfill`.
5. **FastExpr Syntax & Gold Operator Rules**:
   - **NO scientific notation** (`1e-6` -> `0.000001`).
   - Named arguments required for `winsorize(x, std=4)`; 3-arg `group_mean(x, weight, group)`.
   - UI `RAM` neutralization = API `REVERSION_AND_MOMENTUM`.
   - **16 Expert+-locked operators blacklisted on Gold** (e.g., `regression_neut` -> use `vector_neut`, `ts_ir`, `ts_max`, `ts_min`, `clamp`, `keep`, `convert`, `scale_down`).
6. **Self-Correlation Pool Warning**: Once an Alpha is tagged `PowerPoolSelected`, it stays in your Power Pool self-correlation pool permanently even if you untag it later. Always prefer AC-safe (`< 0.30`) or strictly `< 0.50` Power Pool correlation before tagging.
