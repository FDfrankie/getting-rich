MANDATORY FIRST READ: AGENTS.md | docs/AI_DELTA.md | docs/SURVEY_DIGEST.md

# Antigravity Quant — Lossless Survey Digest & Exact Lookup Map (P579)

> **0% Precision Loss / 95%+ Token Saver**: Programmatically audited **70,094** records (`survey_consolidated_latest.json.gz` **55,900** + `crypto_quant_kb_v67.json.gz` **10,589** + `brain_quant_kb_ai_digest.json` **3,605** items). Full lossless audit written to [`data_persistence/survey_full_audit_p579.json`](../data_persistence/survey_full_audit_p579.json); raw `.json.gz` archives and 3 semantic shards are preserved untouched.
> Exact verbatim lookup: `C:\Users\mis\miniconda3\python.exe -B scripts/kb_pipeline.py query --theme <THEME> --q "<keywords>" --verbatim --top 5`

## P579 Full-Corpus Audit Summary (`70,094` records)
| Classification | Count | Share | Notes |
| :--- | ---: | ---: | :--- |
| `IMPLEMENTED_VERIFIED` | **30,526** | 43.55% | Mapped to live `crypto_trading/`, `portfolio/`, and `worldquant_brain/` modules |
| `HIGH_VALUE_ACTIONABLE` | **1,083** | 1.55% | Candidate rules for empirical Keep-or-Revert validation (VPIN/OFI, HRP/CSCV, Regime/CSD, USA D0 ortho) |
| `REFERENCE_OR_REJECTED` | **38,485** | 54.90% | Background literature, out-of-scope DeFi/MEV/ESG, and empirically falsified low-SNR (PPO/Meta-Labeling) |

## P579 Actionable Conversions (Keep-or-Revert)
- **Action #1 — Sleeve C Funding-Carry Tilt (`BLEND_BC_market_neutral_1d`, `1,502d`, 2x fee + slip)**: **REVERTED (`lam=0.0` kept)**. `lam=0.0 -> 0.15` nudged Sharpe `0.8081 -> 0.8324` (`carry +1.742% -> +3.999%`), but worsened MaxDD (`18.274% -> 18.417%`), turnover (`0.2423 -> 0.2512`), and hit `CSCV PBO = 0.7571 > 0.25`.
- **Action #2 — 6 `USA D0` Fundamental/PV Orthogonal Templates (`d0_and_ast_engine.py`, total `60`)**: **KEPT (`6/6` pass `validate_usa_d0_expression` + Gold `FE01–FE23`)**. Covers gross profitability, cash flow yield, operating leverage, intraday-vs-range PV, volume-delta correlation, and VWAP-range ratio (`decay <= 4`, `vector_neut`, `hump`, `winsorize`).

## Live Runtime Rule Map (10 Canonical Themes)
| Canonical Theme | Status | Live Runtime Implementation / Rule |
| :--- | :---: | :--- |
| `CRYPTO_ORDERBOOK_EXEC` | `[WIRED]` | `maker_execution_engine.py` GTX post-only microprice Maker-First (`14/0` Maker/Taker post-P557, `2.0 bps`) + `2.8*ATR` soft unwind |
| `CRYPTO_FUNDING_BASIS` | `[WIRED]` | Real funding carry in `leg3_shadow_observer.py` (`+1.742%`) + `VolSqueezeFundingStrategy` + `crypto_kb_runtime_rules.json` |
| `CRYPTO_STATARB_UNLOCKS` | `[WIRED]` | `BLEND_BC_market_neutral_1d` (`Sh_2x=0.8951`, `PBO=0.0857`, `corr=0.2117`) live-netted on `BINANCE_TESTNET` via `C_ac_r` |
| `CRYPTO_VOL_RISK_KELLY` | `[WIRED]` | `portfolio/regime_risk_allocator.py` (ER/CSD/vol + Ledoit-Wolf shrinkage cov) + `1.5%` hard SL floor + `VolTargetTSMOMStrategy` |
| `CRYPTO_PERPDEX_ONCHAIN` | `[LABS/RES]` | Deferred on-chain LVR / DEX liquidation cascade research |
| `BRAIN_OPTIONS_IV_SHORT` | `[WIRED]` | `option8/9` + `shortinterest2/3` scarce templates + `AlphaFactoryV2` UCB priority |
| `BRAIN_SUPERALPHA_ORTHO` | `[WIRED]` | `vector_neut` + `CROWDING`/`SLOW_AND_FAST`/`RAM` + purged OOF `CorrModel` (`local_alpha_prescreener.py`) |
| `BRAIN_SUPPLYCHAIN_ALT` | `[WIRED]` | `news12/18` + `socialmedia12` + `model51/77/110` + `underutilized_free_track.py` (`2,757` clean fields) |
| `BRAIN_NONUS_DELAY0` | `[WIRED]` | `d0_and_ast_engine.py` (`60` `USA D0` templates, `decay <= 4`) + `FE22` region/delay guards + `AMR` unlocked |
| `BRAIN_MACRO_ML` | `[LABS/RES]` | Regime priors & macro conditioning; avoid overfit lookbacks and falsified PPO/Meta-Labeling |
