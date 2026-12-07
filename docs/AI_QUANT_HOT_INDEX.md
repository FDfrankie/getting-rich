# Antigravity Quant — Unified AI Hot Index (`worldquant_brain_official_kb_v203_clean_quant.json.gz` + `crypto_quant_kb_v67.json.gz`)

> **STOP! Never open raw `.json.gz` KBs (`~10,494,477` combined tokens).**
> 1. Read this single file (~2.5K tokens, **99.97% token reduction**) + `PATCH_REGISTRY.json` + `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`.
> 2. To search **100%** of all `13,567` indexed BRAIN + Crypto records in `< 50 ms`, run:
>    `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`
> 3. Runtime artifacts auto-loaded by code:
>    - BRAIN clean seeds: `data_persistence/kb_runtime_seeds.json` (`6,540` Gold-safe; `6,406` Power-Pool)
>    - Crypto rules: `data_persistence/crypto_kb_runtime_rules.json` (`16` actionable rules from `10,589` papers)
>    - Full catalog map: `data_persistence/kb_catalog_summary.json`

## 1. Unified Knowledge Hygiene & Index Coverage
- **BRAIN KB (`worldquant_brain_official_kb_v203_clean_quant.json.gz`)**: `22.7 MB` (`270` keys) -> `2,978` searchable docs + **`6,540`** verified placeholder-free FastExpr seeds (`6,406` Power Pool `<= 8` ops). Auto-dropped `7,121` `See Mechanism` stubs, scrubbed `2,302` `1e-6` traps, and filtered `1,818` doc-template/invalid snippets.
- **Crypto KB (`crypto_quant_kb_v67.json.gz`)**: `7.33 MB` (`10,589` papers across 8 pillars) -> `10,589` searchable docs + **`16`** explicit implementation rules.
- **Local FTS5 Index**: `C:\Users\mis\.antigravity_quant_state\kb_search_index.sqlite` (strictly local disk per `AGENTS.md` Rule 2).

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

### Sample Actionable Implementation Rules (Query more via `query_kb_index.py --kb crypto`)
- **[order_flow_and_microstructure]** Never deploy unvalidated technical rules; require out-of-sample post-cost selection and combine orthogonal rules rather than single indicator triggers.
- **[order_flow_and_microstructure]** Focus 1m/3m execution on highest-liquidity USDT-M pairs (BTCUSDT, ETHUSDT, SOLUSDT) and enforce explicit per-pair fee gates.
- **[crash_regime_and_trend]** Condition candlestick patterns (wick sweep / pin bar / engulfing) on higher-timeframe trend state rather than trading isolated candles.
- **[order_flow_and_microstructure]** Filter 1m/3m noise bars with a volatility-scaled CUSUM / structural-candle trigger and label conditional probabilities via Triple-Barrier (TP hit before SL within vertical time limit).
- **[crash_regime_and_trend]** Strictly shift resampled 15m/1h higher-timeframe indicators by 1 completed bar before merging onto 1m/3m execution bars; normalize all features price-level-agnostically (ratios/ATR/z-scores).
- **[crash_regime_and_trend]** Scale position size inversely with realized volatility regime and separate high-vol vs. normal-vol conditional probability posteriors.
- **[crash_regime_and_trend]** Prioritize time-series trend/reversion on liquid majors (BTCUSDT, ETHUSDT, SOLUSDT) with fixed initial hard stops and conservative leverage.
- **[crash_regime_and_trend]** Apply conformal / tail-risk position scaling and hard stop-loss caps to prevent left-tail liquidation.
- **[crash_regime_and_trend]** Maintain volatility-scaled trend sizing on 4h Donchian CTA.
- **[order_flow_and_microstructure]** Size-segment execution venue routing and fee modeling.
- **[crash_regime_and_trend]** Keep portfolio risk overlay strictly variance-minimizing.
- **[crash_regime_and_trend]** Use DAR funding-rate forecast to time perpetual entry/exit and carry cost.

## 4. Top Verified Placeholder-Free Power-Pool Runtime Seeds (Sample 20 of 6,406)
- `group_backfill(quantile(Margrabe), market, 20)`
- `group_neutralize(-1 * rival_tender_shock, industry)`
- `group_neutralize(-f_proxy, subindustry)`
- `group_neutralize(-m_proxy, subindustry)`
- `group_neutralize(0.4 * val_leg + 0.3 * short_leg + 0.3 * skew_leg, pv13_hierarchy_min22_sector)`
- `group_neutralize(0.5 * def_leg + 0.5 * trend_leg, sector)`
- `group_neutralize(STR/Turn20, cap_bucket)`
- `group_neutralize(peer_abnormal_flow, supply_chain_cluster)`
- `group_neutralize(sales/assets, my_group)`
- `group_neutralize(signal_mean / (signal_dispersion + 0.0001), industry)`
- `group_neutralize(ts_backfill(rel_ret_comp, 5) - returns, industry)`
- `group_neutralize(yield_to_call - fitted_ytc, rating_group)`
- `group_rank((deferred_tax_liab - deferred_tax_asset) / market_cap, industry)`
- `group_rank((intangibles / (amortization + 0.001)) / (enterprise_value / ebitda), subindustry)`
- `group_rank((rd_expense / sales) * (cash / assets), subindustry)`
- `group_rank(0.5 * (implied_volatility_call_30 + implied_volatility_put_30) - implied_volatility_mean_30, industry)`
- `group_rank(fn_assets_fair_val_a,industry)`
- `group_rank(gov_spending_exposure, market)`
- `group_rank(implied_volatility_put_60 - implied_volatility_call_60, subindustry)`
- `group_rank(rd_expense / cap, industry)`
