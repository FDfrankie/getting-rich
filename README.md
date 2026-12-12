MANDATORY FIRST READ: docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md

# Antigravity Quant

Dual-track 24/7 quantitative research & trading engine governed by [`AGENTS.md`](AGENTS.md) (Master Control Contract & AI Resource Map) and [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json):

1. **WorldQuant BRAIN (`worldquant_brain/`)**: Research Consultant (`headless_brain_miner.py`, `alpha_factory_v2.py`, `submit_api.py`) across active Consultant regions with Two-Stage Funnel + Near-Miss Rescuer and 15-minute `ai_tuned_alphas/` Priority-0.5 rescue bridge (`ai_tuned_pool_loader.py`).
2. **Crypto USDT-M (`crypto_trading/`, `portfolio/`)**: Multi-engine USDT-M perpetual runner (`scripts/headless_crypto_bot.py`) supporting `LOCAL_PAPER`, `BINANCE_TESTNET`, and `BITUNIX_LIVE` (`DonchianTrend4hStrategy`, `FibCondProbKLineStrategy`, `ConditionalProbRLStrategy`, `CrossSectionalCryptoAlpha`, `FloatingProfitPyramider`).
3. **LINE Automation & Observability (`notifications/`, `web_ui/`)**: 24/7 LINE Bot webhook (`scripts/line_webhook_server.py`) + Cloudflare tunnel monitor (`scripts/line_tunnel_runner.py`), Rich Menu (`scripts/setup_line_rich_menu.py`), 4h Biometrics reminder, and WebUI (`web_ui/`).

## AI Quickstart
1. Start from [`AGENTS.md`](AGENTS.md) for the complete AI Resource Map and safety red lines.
2. Read [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json), [`docs/AI_QUANT_HOT_INDEX.md`](docs/AI_QUANT_HOT_INDEX.md), and [`docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md`](docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md).
3. Query full KBs (`v454` base + latest incremental `v###` + `crypto_quant_kb_v67.json.gz`) in `< 50 ms` without opening raw `.json.gz`:
   `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`

## Verification Gate
```powershell
python -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
python -B scripts/generate_project_manifest.py --check
python -B scripts/verify_bundle_and_readiness.py
```
