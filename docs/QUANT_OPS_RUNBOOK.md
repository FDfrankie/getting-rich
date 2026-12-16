MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md

# Antigravity Quant — Unified Operations, Yield & Governance Runbook (SSOT)

> **Single Source of Truth** consolidating alpha yield playbook, BRAIN submission rules, Multi-AI collaboration contract, hourly audit protocol, survey lifecycle registry, and the compiled KB Hot Index (`UTF-8 No BOM + LF`).

---

## 1. Safety Red Lines (Non-Negotiable)
1. **`.env` Protection**: Workspace `.env` and `c:\quant_envs\secrets\.env` MAY be read and updated locally, but NEVER deleted, printed/logged in plaintext, or committed/pushed to Git.
2. **State DB & Active KB Protection**: NEVER delete `C:\quant_envs\state\*.db` (`alpha_vault.db`, `crypto_testnet.db`, `system_state.db`, `kb_search_index.sqlite`) or active KBs (`v230` Vol-1 + newest `v###` + `crypto_quant_kb_v67.json.gz` + latest `survey_consolidated_latest.json.gz`). Keep SQLite DBs off Google Drive.
3. **Automation Flags**: NEVER set `BRAIN_AUTO_SUBMIT_ENABLED=false`; NEVER set `live_order_entry_approved=true` without explicit owner approval.
4. **Windows Task Scheduler Single-Instance Restart**: Before restarting `Quant_BrainMiner`, `Quant_CryptoBot`, `Quant_LineWebhook`, or `Quant_LineTunnel`, query `Get-CimInstance Win32_Process` filtered by `CommandLine` and terminate all lingering `python.exe` child processes first.
5. **No-Comment & Explicit-Staging Rules**: ZERO `#` comments in ANY new or modified `.py` files (keep docstrings concise when needed). Write all `.py`/`.json`/`.md` files as BOM-free UTF-8 + LF (`\n`). NEVER run `git add -A` or `git add .`; always stage explicit paths.

---

## 2. Five Iron Laws of Alpha Yield & Tuning
1. **Never Tune Blindly — Read `data_persistence/failed_checks_feedback.json` First**:
   - `CONCENTRATED_WEIGHT`: tighten `truncation` to `0.03~0.05`; wrap with `rank(...)`, `group_rank(..., subindustry|industry)`, `winsorize(..., std=3|4)`, or `tail(...)` anti-crowding dispersion.
   - `HIGH_TURNOVER`: raise `decay` to `4~12` and add `hump(..., hump=0.002~0.005)`, `ts_decay_linear(..., 5~10)`, or `trade_when(...)`.
   - `LOW_2Y_SHARPE`: shorten lookback windows (`126/252` -> `20/40/63`) and avoid crowded pure-PV reversal templates.
   - `LOW_SUB_UNIVERSE_SHARPE` / `LOW_ROBUST_UNIVERSE_SHARPE`: switch to higher-coverage fundamental/analyst/model fields with `SUBINDUSTRY`/`INDUSTRY` or 2X risk-handled neutralizations.
   - `FAILED_CORR` / `PROD_CORRELATION` / `SELF_CORRELATION` (>= `0.70`): switch dataset/region or apply `vector_neut` / `SLOW_AND_FAST` / `CROWDING` / `REVERSION_AND_MOMENTUM` (`RAM`); do NOT resubmit micro-tweaks of saturated skeletons.
2. **Prioritize Power Pool (`POWER_POOL_COMBINED` > `POWER_POOL_PURE`)**:
   - Strict limits: `<= 8` counted operators (excluding `ts_backfill`, `group_backfill`), `<= 3` unique data fields (excluding grouping fields), `PP Corr < 0.50` (`< 0.30` AC-safe), `Sharpe >= 1.00`, `Turnover 1%-70%`, `simulationMode="FULL"`.
3. **Fill Empty `pyramid_coverage` Slots & `USA D0` Promotion Gaps**:
   - Read `data_persistence/brain_pending_status.json` (`pyramid_coverage.missing_targets`) and prioritize scarce datasets (`option8/9`, `news12/18`, `socialmedia12`, `shortinterest2/3`, `model51/77/110`, `other455`) and `USA TOP3000 delay=0` (`pv`, `fundamental`). Mandatory `maxTrade="ON"` for `ASI`, `JPN`, `HKG`, `KOR`, `TWN` (+ `CHN`).
4. **Gold-Safe Zero-Waste Guardrails**:
   - Forbid scientific notation (`1e-6` -> `0.000001`). Gate Expert+-locked operators (`regression_neut`, `ts_ir`, `ts_max`, `ts_min`, `clamp`, `keep`, `convert`, `scale_down`, `ts_kurtosis`, `ts_theilsen`, `ts_vector_neut`, `ts_vector_proj`) behind `BRAIN_UNLOCK_EXPERT`, falling back to `vector_neut`/`regression_proj` on Gold accounts.
   - Keep `AI_TUNED_RESCUE` inside `is_rescue` and `_has_protected_job` whitelists in `worldquant_brain/miner_service.py`.
5. **Submission Hygiene & Full-KB Utilization**:
   - Triage `PENDING > 48h` entries cleanly and query the full FTS5 index via `python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`.

---

## 3. WorldQuant BRAIN 5 Submission Tracks & 3-Section Description
| Priority | Track (`submission_type`) | Criteria & Exemptions | Pre-Submit `PATCH` | Quota |
| :--- | :--- | :--- | :--- | :--- |
| **1 (Best)** | `POWER_POOL_COMBINED` | Passes BOTH Regular + Power Pool (`<=8` ops, `<=3` fields, `PP Corr < 0.50`). Exempt from Pure PP 1/day cap. | 3-section desc (`>=100` chars) + `"tags": ["PowerPoolSelected"]` | Regular `4/day` |
| **2** | `POWER_POOL_PURE` | Active PP theme, `Sharpe >= 1.0`, `TO 1%-70%`, `<=8` ops, `<=3` fields, `PP Corr < 0.50`, Sub-Universe PASS. | 3-section desc + `"tags": ["PowerPoolSelected"]` | `1/day & 10/month` |
| **3** | `REGULAR` (ATOM) | Regular cutoffs + single dataset / non-`pv1` ATOM (`inst_pnl`/`convert` count as `pv1`). | 3-section desc | Regular `4/day` |
| **4** | `REGULAR` (D1 / D0) | Regional D1/D0 cutoffs (`USA 1.58/2.69`, `TWN Margin >= 10 bps`, no naive `-1*Alpha` in `KOR/TWN`). | 3-section desc | Regular `4/day` (`D0` 5/mo) |
| **5** | `SUPER` | `ACTIVE` alphas only, `Selection Limit >= 10`; skip cleanly if HTTP 400 non-permissioned. | `selection_description` + `combo_description` | `1/day` (if enabled) |

Mandatory `PATCH /alphas/{id}` paragraph format before `POST /alphas/{id}/submit`:
```text
Idea: <economic hypothesis / market inefficiency captured by this specific formula>

Rationale for data used: <meaning of the exact data fields and grouping fields used>

Rationale for operators used: <functional purpose of each operator in the expression>
```

---

## 4. Multi-AI Collaboration, `_staging/` & Hourly Audit Protocol
1. **Patch Numbering Lock**: Inspect root `PATCH_REGISTRY.json` (`next_patch_id`) AND `_staging/install_p*.py`; use `max(next_patch_id, max_staging + 1)`. Canonical registry is ALWAYS root `PATCH_REGISTRY.json`.
2. **Batch-Applying `_staging/PATCH_P###_AUTO_*.md` or `install_p*.py`**:
   - Sort ascending by `P###`; read only Code Fixes + Cleanup sections; apply missing fixes idempotently (accept `--root`, byte-identical second run, no nested `pytest` subprocesses inside installer `main()`).
   - **Delete-After-Apply**: Immediately delete applied scripts/markdown patches from `_staging/` after verification passes (`_staging/README.md` stays).
3. **CLI Consolidation (`P378`+)**:
   - Unified KB CLI: `scripts/kb_pipeline.py` (`compile` / `index` / `query`)
   - Unified LINE Ops CLI: `scripts/line_ops_cli.py` (`tunnel` / `rich-menu` / `biometrics`)
   - Unified Project Ops CLI: `scripts/quant_ops_cli.py` (`manifest` / `verify` / `package` / `inspect-sims` / `survey-sync`)

---

## 5. Survey Priority (`P0 -> P4`) & Protected Permanent Anchors
- **P0 Governance & Truth**: `AGENTS.md`, `PATCH_REGISTRY.json`, `PROJECT_MANIFEST.json`, `docs/QUANT_OPS_RUNBOOK.md`.
- **P1 Domain & KB Search**: `python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`, `data_persistence/kb_runtime_seeds.json`, `data_persistence/crypto_kb_runtime_rules.json`, `data_persistence/kb_catalog_summary.json`.
- **P2 Core Engines**: `worldquant_brain/`, `crypto_trading/`, `portfolio/`, `quant_core/`.
- **P3 Platform & CI**: `web_ui/`, `observability/`, `notifications/`, `data_persistence/`, `model_governance/`, `taiwan_stock/`, `us_stock/`, `scripts/`, `.github/workflows/`.
- **P4 Verification Gate**:
  ```powershell
  python -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
  python -B scripts/quant_ops_cli.py manifest --check
  python -B scripts/quant_ops_cli.py verify
  ```
- **Permanent Anchors (NEVER delete)**: `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `README.md`, `PATCH_REGISTRY.json`, `PROJECT_MANIFEST.json`, `docs/QUANT_OPS_RUNBOOK.md`, `_staging/README.md`, `.env`, active KBs (`v230` Vol-1 + newest `v###` + `crypto_quant_kb_v67.json.gz` + `survey_consolidated_latest.json.gz`), and compiled runtime JSON artifacts under `data_persistence/`.

<!-- KB_HOT_INDEX_START -->
## Unified KB Hot Index (`worldquant_brain_official_kb_v759_clean_quant.json.gz` + `crypto_quant_kb_v67.json.gz`)

> **STOP! Never open raw `.json.gz` KBs (`~23,429,897` combined tokens).**
> Search **100%** of all `96,495` indexed BRAIN + Crypto + Survey records in `< 50 ms`:
> `python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`
> Runtime artifacts: `data_persistence/kb_runtime_seeds.json` (`3,893` Gold-safe; `3,781` Power-Pool) | `data_persistence/crypto_kb_runtime_rules.json` (`2,105` rules / `10,589` papers) | `data_persistence/kb_catalog_summary.json`.

### 1. Unified Knowledge Hygiene & Index Coverage
- **BRAIN KB (`worldquant_brain_official_kb_v759_clean_quant.json.gz`)**: `59.71 MB` (`559` keys incl. Survey) -> `82,689` searchable docs + **`3,893`** verified placeholder-free FastExpr seeds (`3,781` Power Pool `<= 8` ops). Dropped `7,121` `See Mechanism` stubs, scrubbed `2,376` `1e-6` traps, and filtered `5,260` invalid snippets.
- **Crypto KB (`crypto_quant_kb_v67.json.gz`)**: `7.33 MB` (`10,589` papers across pillars) -> `13,806` searchable docs + **`2,105`** explicit implementation rules.
- **Local FTS5 Index**: `C:\quant_envs\state\kb_search_index.sqlite` (local disk only per `AGENTS.md`).

### 2. WorldQuant BRAIN Consultant Rules & Active Campaigns
- **KOR/HKG/TWN D1 Theme**: **2X** general, **3X** ATOM + underutilized field; `maxTrade="ON"` mandatory for `ASI/JPN/HKG/KOR/TWN` (+ `CHN`), `TWN Margin >= 10 bps`, NEVER naive `(-1)*Alpha` in `KOR/TWN`.
- **2X Risk-Handled Theme Neutralization**: `GLB -> FAST / CROWDING`, `ASI -> CROWDING / REVERSION_AND_MOMENTUM`, `USA / EUR -> CROWDING / SLOW_AND_FAST`.
- **Thresholds & Value Factor**: D1 `Sharpe >= 1.58, Fit >= 1.0`; D0 `Sharpe >= 2.69, Fit >= 1.50`; Power Pool `Sharpe >= 1.0, <= 8 ops, <= 3 fields, TO 1%-70%` (`[PP+Regular]`/`[PP+ATOM]` exempt from Pure PP cap).

### 3. Crypto Quant KB (`crypto_quant_kb_v67.json.gz`) Pillar Map & Top Rules
- `general_quant_and_other`: **8,051** papers
- `defi_mev_and_stablecoin`: **733** papers
- `fee_slippage_and_execution`: **529** papers
- `crash_regime_and_trend`: **299** papers
- `order_flow_and_microstructure`: **267** papers
- `funding_basis_and_carry`: **230** papers
- `ml_fdr_and_validation`: **225** papers
- `volatility_and_tail_risk`: **164** papers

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

### 4. Sample Power-Pool Runtime Seeds (20 of 3,781)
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
<!-- KB_HOT_INDEX_END -->
