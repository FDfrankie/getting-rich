MANDATORY FIRST READ: AGENTS.md | docs/AI_DELTA.md | docs/SURVEY_DIGEST.md

# Antigravity Quant — Lossless Survey Digest & Exact Lookup Map

> **0% Precision Loss / 95%+ Token Saver**: Normalized **16,974** verbatim Survey entries into 10 canonical FTS5 themes (`246,151` total indexed docs). Pull exact verbatim primary text anytime via:
> `C:\Users\mis\miniconda3\python.exe -B scripts/kb_pipeline.py query --theme <THEME> --q "<keywords>" --verbatim --top 5`

| Canonical Theme | Count | Status | Live Runtime Implementation / Rule |
| :--- | ---: | :---: | :--- |
| `CRYPTO_ORDERBOOK_EXEC` | 3,440 | [WIRED] | Strict GTX post-only maker on non-reduce opens + KB spread/edge cost barrier in `bot_runner` & `CrossSectionalStatArbRunner` |
| `CRYPTO_FUNDING_BASIS` | 3,107 | [WIRED] | Dead-band funding z-score + OI + basis carry in `CrossSectionalCryptoAlpha` + `evaluate_kb_crowding_filter` |
| `BRAIN_OPTIONS_IV_SHORT` | 2,252 | [WIRED] | `option8/9` + `shortinterest2/3` scarce dataset templates + `AlphaFactoryV2` UCB priority |
| `BRAIN_SUPERALPHA_ORTHO` | 1,783 | [WIRED] | `vector_neut` + `REVERSION_AND_MOMENTUM`/`CROWDING` + AST family dedup + hot-corr field blacklist |
| `BRAIN_SUPPLYCHAIN_ALT` | 1,379 | [WIRED] | `news12/18` + `socialmedia12` + `model51/77/110` templates with `vec_avg`/`ts_backfill` |
| `BRAIN_MACRO_ML` | 1,258 | [LABS/RES] | Macro regime conditioning & cross-asset ML priors; avoid overfit lookbacks (`<=63`d / `120`d) |
| `CRYPTO_PERPDEX_ONCHAIN` | 1,140 | [LABS/RES] | On-chain LVR, perp DEX OI/liquidation cascade analytics (monitoring & future signals) |
| `CRYPTO_STATARB_UNLOCKS` | 1,126 | [WIRED] | IC-IR stability gate + 24h rebalance + `$8` max leg loss / `2.5%` SL + altcoin vol-scaled weights |
| `CRYPTO_VOL_VRP_KELLY` | 1,045 | [WIRED] | KL-shrunk Kelly + EWMA/GARCH vol scaling + 45% single-coin notional / 1.2% risk cap + 1.5% level-0 initial SL |
| `BRAIN_NONUS_DELAY0` | 444 | [WIRED] | `USA D0` pv/fundamental fast-start seed + 3/4 deficit cadence + `AMR` unlocked + `FE22` region/delay guards |
