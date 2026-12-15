MANDATORY FIRST READ: docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md

# Antigravity Quant — Unified AI Hot Index (`worldquant_brain_official_kb_v755_clean_quant.json.gz` + `crypto_quant_kb_v67.json.gz`)

> **STOP! Never open raw `.json.gz` KBs (`~31,009,984` combined tokens).**
> 1. Read this single file (~2.5K tokens, **99.97% token reduction**) + `PATCH_REGISTRY.json` + `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`.
>    Hourly auto-audit patch format & KB retention rules: [`docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md`](docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md).
> 2. To search **100%** of all `83,953` indexed BRAIN + Crypto records in `< 50 ms`, run:
>    `python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`
> 3. Runtime artifacts auto-loaded by code:
>    - BRAIN clean seeds: `data_persistence/kb_runtime_seeds.json` (`3,893` Gold-safe; `3,781` Power-Pool)
>    - Crypto rules: `data_persistence/crypto_kb_runtime_rules.json` (`2,105` actionable rules from `10,589` papers)
>    - Full catalog map: `data_persistence/kb_catalog_summary.json`

## 1. Unified Knowledge Hygiene & Index Coverage
- **BRAIN KB (`worldquant_brain_official_kb_v755_clean_quant.json.gz`)**: `81.39 MB` (`658` keys) -> `73,364` searchable docs + **`3,893`** verified placeholder-free FastExpr seeds (`3,781` Power Pool `<= 8` ops). Auto-dropped `7,121` `See Mechanism` stubs, scrubbed `2,381` `1e-6` traps, and filtered `5,300` doc-template/invalid snippets.
- **Crypto KB (`crypto_quant_kb_v67.json.gz`)**: `7.33 MB` (`10,589` papers across 8 pillars) -> `10,589` searchable docs + **`2,105`** explicit implementation rules.
- **Local FTS5 Index**: `C:\quant_envs\state\kb_search_index.sqlite` (strictly local disk per `AGENTS.md` Rule 2).

## 2. WorldQuant BRAIN Consultant Rules & Active Campaigns (2026-12)
- **KOR/HKG/TWN D1 Theme (`2026-12-07`–`2027-01-03`)**: **2X** general, **3X** ATOM + underutilized field; `KOR/HKG/TWN` live-unlocked! Mandatory `maxTrade="ON"` for `ASI/JPN/HKG/KOR/TWN`, `TWN Margin >= 10 bps`, NEVER naive `(-1)*Alpha` in `KOR/TWN`.
- **2X Risk-Handled Theme Neutralization (set in simulation `settings`)**:
  - `GLB`: **`FAST`** (median Sharpe `4.15`, DD `1.59%`) or `CROWDING`
  - `ASI`: **`CROWDING`** (Margin `13.35 bps`) or `REVERSION_AND_MOMENTUM`
  - `USA` / `EUR`: **`CROWDING`** or **`SLOW_AND_FAST`** (breaks self-corr)
- **Official Consultant Thresholds**: D1 `Sharpe > 1.58, Fit > 1.0`; D0 `Sharpe > 2.69, Fit > 1.50`; Power Pool `Sharpe >= 1.0, <= 8 ops, <= 3 fields, TO 1%-70%`; `[PP+Regular]` / `[PP+ATOM]` **exempt** from Pure PP 1/day & 10/month cap.
- **Value Factor `0.50 -> 0.99` Priority**: Region `ASI > USA > TWN > EUR > GLB > JPN=CHN=HKG > KOR > AMR`; Dataset `model > pv > analyst=fundamental > other > option`; single-dataset cap `<= 20%`; target `Fitness >= 2.0`, `Margin >= 10 bps`, `<= 5` ops.
- **Session & Quota Safety**: Persona biometric limit ~25/day; session ~4h (reuse cookie/session); `Alphas=0` unused fields get unlimited free simulations.

## 3. Crypto Quant KB (`crypto_quant_kb_v67.json.gz`) Pillar Map & Top Actionable Rules
- `general_quant_and_other`: **8,051** papers
- `defi_mev_and_stablecoin`: **733** papers
- `fee_slippage_and_execution`: **529** papers
- `crash_regime_and_trend`: **299** papers
- `order_flow_and_microstructure`: **267** papers
- `funding_basis_and_carry`: **230** papers
- `ml_fdr_and_validation`: **225** papers
- `volatility_and_tail_risk`: **164** papers

### Sample Actionable Implementation Rules (Query more via `scripts/kb_pipeline.py query --kb crypto`)
- **[order_flow_and_microstructure]** Never deploy unvalidated technical rules; require out-of-sample post-cost selection and combine orthogonal rules rather than single indicator triggers.
- **[order_flow_and_microstructure]** Focus 1m/3m execution on highest-liquidity USDT-M pairs (BTCUSDT, ETHUSDT, SOLUSDT) and enforce explicit per-pair fee gates.
- **[crash_regime_and_trend]** Condition candlestick patterns (wick sweep / pin bar / engulfing) on higher-timeframe trend state rather than trading isolated candles.
- **[order_flow_and_microstructure]** Filter 1m/3m noise bars with a volatility-scaled CUSUM / structural-candle trigger and label conditional probabilities via Triple-Barrier (TP hit before SL within vertical time limit).
- **[crash_regime_and_trend]** Strictly shift resampled 15m/1h higher-timeframe indicators by 1 completed bar before merging onto 1m/3m execution bars; normalize all features price-level-agnostically (ratios/ATR/z-scores).
- **[crash_regime_and_trend]** Scale position size inversely with realized volatility regime and separate high-vol vs. normal-vol conditional probability posteriors.
- **[crash_regime_and_trend]** Prioritize time-series trend/reversion on liquid majors (BTCUSDT, ETHUSDT, SOLUSDT) with fixed initial hard stops and conservative leverage.
- **[crash_regime_and_trend]** Apply conformal / tail-risk position scaling and hard stop-loss caps to prevent left-tail liquidation.
- **[funding_basis_and_carry]** Model Binance 0.05% funding clamp deadband explicitly in quote skewing and disable mean-reversion basis inside zero-penalty zone.
- **[order_flow_and_microstructure]** Replace fixed-pip pattern definitions with volatility-normalized 21-bar average-range inequalities across BTC/ETH/SOL.
- **[order_flow_and_microstructure]** Test contrarian polarity inversion alongside standard Engulfing rules and apply multi-bar holding windows.
- **[cross_sectional_and_alt_alpha]** Subject candidate crypto technical factors to SPA and Lucky Factors screening, prioritizing short-horizon log-MA ratios.

## 4. Top Verified Placeholder-Free Power-Pool Runtime Seeds (Sample 20 of 3,781)
- `group_neutralize(returns,subindustry)`
- `group_rank((intangibles / (amortization + 0.001)) / (enterprise_value / ebitda), subindustry)`
- `group_rank((rd_expense / sales) * (cash / assets), subindustry)`
- `group_rank((sales-cogs)/assets, subindustry)`
- `group_rank(0.5 * (implied_volatility_call_30 + implied_volatility_put_30) - implied_volatility_mean_30, industry)`
- `group_rank(fnd2_ebitdm, industry)`
- `group_rank(implied_volatility_put_60 - implied_volatility_call_60, subindustry)`
- `group_rank(rd_expense / cap, industry)`
- `group_rank(rd_expense/cap, subindustry)`
- `group_rank(ts_backfill(industry_relative_valuation_score, 60), industry)`
- `group_rank(ts_backfill(rd_expense,252)/cap,subindustry)`
- `group_rank(ts_backfill(snt1_d1_netearningsrevision, 20), subindustry)`
- `group_rank(ts_backfill(star_val_fwd5_eps_cagr, 60), industry)`
- `group_zscore((capex / assets) * (ebitda / (assets - cash)), subindustry)`
- `group_zscore((intangibles / assets) * (operating_income / sales), subindustry)`
- `group_zscore(-est_rec, industry)`
- `group_zscore(ebit / interest_expense, country)`
- `group_zscore(returns, subindustry)`
- `hump(fnd6_aqi)`
- `rank((capex - cashflow_op) / assets)`
