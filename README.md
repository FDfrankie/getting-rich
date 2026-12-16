MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md

# Antigravity Quant

Dual-track 24/7 quantitative research & trading engine governed by [`AGENTS.md`](AGENTS.md) (Master Control Contract & AI Resource Map), [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md), and [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json):

1. **WorldQuant BRAIN (`worldquant_brain/`)**: Research Consultant (`headless_brain_miner.py`, `alpha_factory_v2.py`, `submit_api.py`) across active Consultant regions with Two-Stage Funnel + Near-Miss Rescuer and 15-minute `ai_tuned_alphas/` Priority-0.5 rescue bridge (`ai_tuned_pool_loader.py`).
2. **Crypto USDT-M (`crypto_trading/`, `portfolio/`)**: Multi-engine USDT-M perpetual runner (`scripts/headless_crypto_bot.py`) supporting `LOCAL_PAPER`, `BINANCE_TESTNET`, and `BITUNIX_LIVE` (`DonchianTrend4hStrategy`, `FibCondProbKLineStrategy`, `ConditionalProbRLStrategy`, `CrossSectionalCryptoAlpha`, `FloatingProfitPyramider`).
3. **LINE Automation & Observability (`notifications/`, `web_ui/`)**: 24/7 LINE Bot webhook (`scripts/line_webhook_server.py`), unified LINE ops CLI (`scripts/line_ops_cli.py`: `tunnel`, `rich-menu`, `biometrics`), unified ops CLI (`scripts/quant_ops_cli.py`), and WebUI (`web_ui/`).

## AI Quickstart
1. Start from [`AGENTS.md`](AGENTS.md) and [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md).
2. Query full KBs in `< 50 ms` without opening raw `.json.gz`:
   `python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`

## Verification Gate
```powershell
python -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
python -B scripts/quant_ops_cli.py manifest --check
python -B scripts/quant_ops_cli.py verify
```
