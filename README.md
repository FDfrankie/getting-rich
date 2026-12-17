MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md

# Antigravity Quant

Dual-track 24/7 quantitative research & trading engine governed by [`AGENTS.md`](AGENTS.md) (Master Control Contract & AI Resource Map), [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md), and [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json):

1. **WorldQuant BRAIN (`worldquant_brain/`)**: Research Consultant (`headless_brain_miner.py`, `alpha_factory_v2.py`, `submit_api.py`) across active Consultant regions with Two-Stage Funnel + Near-Miss Rescuer and 15-minute `ai_tuned_alphas/` Priority-0.5 rescue bridge (`ai_tuned_pool_loader.py`).
2. **Crypto USDT-M (`crypto_trading/`, `portfolio/`)**: Multi-engine USDT-M perpetual runner (`scripts/headless_crypto_bot.py`) supporting `LOCAL_PAPER`, `BINANCE_TESTNET`, and `BITUNIX_LIVE` (`DonchianTrend4hStrategy`, `FibCondProbKLineStrategy`, `ConditionalProbRLStrategy`, `CrossSectionalCryptoAlpha`, `FloatingProfitPyramider`).
3. **LINE Automation & Observability (`notifications/`, `web_ui/`)**: 24/7 LINE Bot webhook (`scripts/line_webhook_server.py`), unified LINE ops CLI (`scripts/line_ops_cli.py`: `tunnel`, `rich-menu`, `biometrics`), unified ops CLI (`scripts/quant_ops_cli.py`), and WebUI (`web_ui/`).

## AI Quickstart
1. Start from [`AGENTS.md`](AGENTS.md) and [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md) (use `C:\Users\mis\miniconda3\python.exe` on Windows).
2. Query all 5 indexed namespaces (`brain`, `crypto`, `catalog`, `vault`, `reports`) in `< 50 ms` without opening raw `.json.gz`:
   ```powershell
   C:\Users\mis\miniconda3\python.exe scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8
   ```
3. Rebuild runtime KB seeds/rules + FTS5 index whenever KBs or `survey_consolidated_latest.json.gz` update:
   ```powershell
   C:\Users\mis\miniconda3\python.exe -B scripts/kb_pipeline.py compile
   ```

## Repository Map
- `worldquant_brain/`: BRAIN miner, `AlphaFactoryV2`, `TwoStageAlphaFunnel`, `NearMissRescuer`, `fastexpr_linter` (`FE01`–`FE22`), `ai_tuned_pool_loader`, `multi_sim_client`, `submit_api`.
- `crypto_trading/` & `portfolio/`: `BINANCE_TESTNET` runner (`bot_runner.py`, `multi_symbol_runner.py`), `CrossSectionalCryptoAlpha`, `PositionLifecycleMixin` (`1.5%` hard SL cap), `RiskManager`, `execution_cost_filter`, `risk_allocator`.
- `notifications/` & `web_ui/`: LINE Bot webhook (`line_bot_handler.py`), Cloudflared tunnel/ops (`scripts/line_ops_cli.py`), FastAPI/SSE dashboard (`web_ui/`).
- `data_persistence/`: Runtime compiled JSON artifacts (`kb_runtime_seeds.json`, `crypto_kb_runtime_rules.json`, `kb_catalog_summary.json`, `failed_checks_feedback.json`). Operational SQLite DBs reside strictly in `C:\quant_envs\state\`.

## Verification Gate
```powershell
C:\Users\mis\miniconda3\python.exe -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py manifest --check
C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py verify
```
