# Antigravity Quant — AI Hot Index (Compiled from `worldquant_brain_official_kb_v201_clean_quant.json.gz`)

> **STOP! Do NOT open raw 22+ MB KB `.json.gz` files (`~7,891,894` tokens).**
> Read this single file (~3K tokens, **99.95% token reduction**) + `PATCH_REGISTRY.json` + `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`.
> Runtime executable seeds are auto-compiled to `data_persistence/kb_runtime_seeds.json` (`6948` Gold-safe formulas; `6813` Power-Pool-eligible).

## 1. KB Completeness & Hygiene Audit (`worldquant_brain_official_kb_v201_clean_quant.json.gz`)
- Raw uncompressed size: **`22.58 MB`** (`268` heterogeneous keys)
- Placeholder stubs (`See Mechanism`): **`7,121`** (auto-stripped by compiler)
- Scientific notation traps (`1e-6`): **`2,302`** (auto-scrubbed to `0.000001` in runtime seeds)
- Executable Gold-safe runtime seeds compiled: **`6948`** (Power Pool `<= 8` ops: **`6813`**)

## 2. Active Live Campaigns & Highest-EV Rules (2026-12)
- **KOR/HKG/TWN D1 Theme (`2026-12-07`–`2027-01-03`)**: **2X** general, **3X** ATOM + underutilized field; `KOR/HKG/TWN` live-unlocked! Mandatory `maxTrade="ON"`, `TWN Margin >= 10 bps`, NEVER naive `(-1)*Alpha` in `KOR/TWN`.
- **2X Risk-Handled Theme Neutralization (must set in simulation `settings`)**:
  - `GLB`: **`FAST`** (median Sharpe `4.15`, DD `1.59%`) or `CROWDING`
  - `ASI`: **`CROWDING`** (Margin `13.35 bps`) or `REVERSION_AND_MOMENTUM`
  - `USA` / `EUR`: **`CROWDING`** (fast, high Margin) or **`SLOW_AND_FAST`** (breaks self-corr `r=0.67`)
- **Official Consultant Thresholds**: D1 `Sharpe > 1.58, Fit > 1.0`; D0 `Sharpe > 2.69, Fit > 1.50`; Power Pool `Sharpe >= 1.0, <= 8 ops, <= 3 fields, TO 1%-70%`; `[PP+Regular]` / `[PP+ATOM]` **exempt** from Pure PP 1/day & 10/month quota.
- **Value Factor `0.50 -> 0.99` Priority**: Region `ASI > USA > TWN > EUR > GLB > JPN=CHN=HKG > KOR > AMR`; Dataset `model > pv > analyst=fundamental > other > option`; single-dataset cap `<= 20%`; target `Fitness >= 2.0`, `Margin >= 10 bps`, `<= 5` ops (sweet spot `3-4`).
- **Session & Quota Safety**: Persona biometric limit ~25/day; session ~4h (reuse cookie/session, never spam auth); `Alphas=0` unused fields get unlimited free simulations.

## 3. Top Compiled Gold-Safe Power-Pool Runtime Seeds (Sample 25 of 6813)
- `group_backfill(anl69_aeps_best_eeps_cur_yr, industry, 60)`
- `group_backfill(anl69_aeps_best_eeps_nxt_yr, industry, 60)`
- `group_backfill(net_dir + 1.5 * net_exec, industry, 60)`
- `group_backfill(ts_backfill(fnd28_a_value_08326, 120), subindustry, 60)`
- `group_backfill(ts_backfill(fnd28_annperf_value_09304, 120), subindustry, 60)`
- `group_backfill(ts_backfill(rel_ret_comp, 5), industry, 20, std=4.0)`
- `ts_backfill(a, 2)`
- `ts_backfill(a, 2/60)`
- `ts_backfill(a, 60)`
- `ts_backfill(actual_eps_value_quarterly, 90)`
- `ts_backfill(anl4_afv4_eps_mean, 60)`
- `ts_backfill(annual_common_equity, 252)`
- `ts_backfill(annual_debt_to_total_capital, 252)`
- `ts_backfill(annual_ebitda_amount, 252)`
- `ts_backfill(avg_buy_shares - avg_sell_shares, 60)`
- `ts_backfill(avg_top_buy_shares - avg_top_sell_shares, 60)`
- `ts_backfill(debt, 5)`
- `ts_backfill(debt_lt, 120) / (ts_backfill(assets, 120) + 0.01)`
- `ts_backfill(dividend, 120/252)`
- `ts_backfill(field, 20)`
- `ts_backfill(fnd28_a_value_08326, 120)`
- `ts_backfill(fnd28_a_value_08326, 126)`
- `ts_backfill(fnd28_a_value_08371, 120)`
- `ts_backfill(fnd6_acqgdwl, 63) / ts_backfill(sales, 63)`
- `ts_backfill(fnd6_cptrfr, 24)`
