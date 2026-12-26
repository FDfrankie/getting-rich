MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md

# Antigravity Quant

Dual-track 24/7 quantitative research & trading engine governed by [`AGENTS.md`](AGENTS.md) (Master Control Contract & AI Resource Map), [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md), and [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json):

1. **WorldQuant BRAIN (`worldquant_brain/`)**: Gold Research Consultant (`headless_brain_miner.py`, `alpha_factory_v2.py`, `underutilized_free_track.py`, `d0_and_ast_engine.py`, `submit_api.py`) across 10 unlocked regions with Two-Stage Funnel, `FE01`–`FE23` linting, `60` verified `USA D0` templates, post-Persona cooldown reset, and Zero-Pruning `ai_tuned_alphas/` Priority-0.5 bridge (`ai_tuned_pool_loader.py`).
2. **Crypto USDT-M (`crypto_trading/`, `portfolio/`, `observability/`)**: `BINANCE_TESTNET` multi-sleeve engine (`scripts/headless_crypto_bot.py`, `live_order_entry_approved=false`) combining `VolTargetTSMOMStrategy`, `VolSqueezeFundingStrategy`, and live-netted `BLEND_BC_market_neutral_1d` Sleeve C (`portfolio/regime_risk_allocator.py` `C_ac_r`), Maker-First GTX execution (`maker_execution_engine.py`, `14/0` Maker/Taker post-P557), `1.5%` hard SL floor, and 5-factor additive PnL attribution (`observability/pnl_attribution.py`).
3. **LINE Automation (`notifications/`)**: 24/7 LINE Bot webhook (`scripts/line_webhook_server.py`), unified LINE ops CLI (`scripts/line_ops_cli.py`), and unified project ops CLI (`scripts/quant_ops_cli.py`). `Quant_WebUI` is permanently disabled by owner policy.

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
- `worldquant_brain/`: BRAIN miner, `AlphaFactoryV2`, `UnderutilizedFreeTrackProducer`, `d0_and_ast_engine` (`60` `USA D0` templates), `fastexpr_linter` (`FE01`–`FE23`), `local_alpha_prescreener`, `ai_tuned_pool_loader` (Zero Pruning), `multi_sim_client`, `auth_session`, `submit_api`.
- `crypto_trading/`, `portfolio/` & `observability/`: `BINANCE_TESTNET` runner (`bot_runner.py`, `multi_symbol_runner.py`), `maker_execution_engine`, `leg3_shadow_observer` (`BLEND_BC_market_neutral_1d`), `regime_risk_allocator`, `pnl_attribution`, `PositionLifecycleMixin` (`1.5%` hard SL cap), `RiskManager`.
- `notifications/`: LINE Bot webhook (`line_bot_handler.py`), Cloudflared tunnel/ops (`scripts/line_ops_cli.py`), post-Persona cooldown reset. (`web_ui/` retained as code/tests only; permanently disabled at runtime.)
- `data_persistence/`: Runtime compiled JSON artifacts (`kb_runtime_seeds.json`, `crypto_kb_runtime_rules.json`, `survey_full_audit_p579.json`, `kb_catalog_summary.json`, `failed_checks_feedback.json`). Operational SQLite DBs reside strictly in `C:\quant_envs\state\`.

## Verification Gate
```powershell
C:\Users\mis\miniconda3\python.exe -B -m pytest -o cache_dir=C:\quant_envs\runtime\pytest_cache tests -m "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e" -q
C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py manifest --check
C:\Users\mis\miniconda3\python.exe -B scripts/quant_ops_cli.py verify
```
