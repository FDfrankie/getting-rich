# Antigravity Quant

Dual-track 24/7 quantitative research & trading engine governed by [`AGENTS.md`](AGENTS.md) and [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json):

1. **WorldQuant BRAIN (`worldquant_brain/`)**: Research Consultant (Gold), 10 Gold base regions (`USA, JPN, AMR, GBR, EUR, DEU, ASI, IND, GLB, CHN`) + 3 campaign-unlocked Grand Master regions (`KOR, HKG, TWN`, live `2026-12-07`–`2027-01-03`) = 13 live-unlocked regions, `8 × 10 = 80` max concurrent Multi-Sim capacity, Two-Stage Funnel + Near-Miss Rescuer (`corr_neut_risk_theme`, `tvr_*`, `vol_regime_gate`), and automated Submission Pipeline.
2. **Crypto USDT-M (`crypto_trading/`, `portfolio/`)**: Multi-engine USDT-M perpetual runner (`scripts/headless_crypto_bot.py`) supporting `LOCAL_PAPER`, `BINANCE_TESTNET` (`BinanceTestnetClient`), and `BITUNIX_LIVE` (`BitunixClient`), running `DonchianTrend4hStrategy` (`4h`), `FibCondProbKLineStrategy` (`3m`/`5m`), `ConditionalProbRLStrategy`, `CrossSectionalCryptoAlpha` (6-leg StatArb), `FloatingProfitPyramider`, and exact exchange `InstrumentSpec` precision (`crypto_trading/instrument_registry.py`).
3. **LINE Automation & Observability (`notifications/`, `web_ui/`)**: 24/7 LINE Bot webhook (`scripts/line_webhook_server.py`) + Cloudflare Quick-Tunnel watcher (`scripts/line_tunnel_runner.py`), 4h BRAIN Biometrics hot-wakeup + auto-resume (`scripts/line_biometrics_reminder.py`), and FastAPI WebUI (`web_ui/`).

## AI Quickstart
1. Read [`AGENTS.md`](AGENTS.md), [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json), and [`docs/AI_QUANT_HOT_INDEX.md`](docs/AI_QUANT_HOT_INDEX.md) (compiled against `v348` BRAIN KB + `v67` Crypto KB -> `60,679` FTS5 docs across 5 namespaces).
2. Query full KBs without opening raw `.json.gz` files:
   `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`
3. Follow [`docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md`](docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md) and [`docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`](docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md).

## Verification Gate
```powershell
python -B -m pytest tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
python -B scripts/generate_project_manifest.py --check
python -B scripts/verify_bundle_and_readiness.py
```
