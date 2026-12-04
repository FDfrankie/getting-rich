# P50 Crypto USDT Settlement, Fee-Aware Execution & Strategy Audit Report

- **Generated**: 2026-11-26 (Taipei)
- **Target Repo**: `G:\我的雲端硬碟\炒幣` (`FDfrankie/getting-rich`)
- **Knowledge Base Grounding**: KB v92 (`v92_clean_quant`, 15,007 total entries) + Binance USD-M Futures 2026 VIP 0 Fee Schedule

## 1. Root-Cause Audit of Prior Crypto Performance (-$148.03 USDT Realized, 15.38% Win Rate)

| # | Defect Located | Exact Source | Impact | P50 Fix |
|---|---|---|---|---|
| 1 | Default settlement hardcoded to `USDC` | `crypto_trading/settings.py:L142`, `.github/workflows/crypto_and_taiwan_cron.yml:L57` | Forced orders to `BTC/USDC:USDC` instead of unified `USDT` | Switched `DEFAULT_SETTLEMENT_CURRENCY = "USDT"` and cron workflow to `settlement="USDT"` |
| 2 | 100% `MARKET` order execution on USDT-M | `crypto_trading/bot_runner.py:L174,L332`, `testnet_client.py:L392` | VIP0 USDT-M Taker costs **0.05% per side (10 bps RT)** vs **0.02% Maker (4 bps RT)** — 60% avoidable fee bleed; exchange close `pnl` omitted fee deduction | Maker-first (`LIMIT` + `post_only`) for entries & signal/TP exits; `MARKET` reserved strictly for emergency stop-loss; net-of-fee PnL accounting |
| 3 | Default strategy on `5m` bars (`ConditionalProbTechStrategy`) | `crypto_trading/bot_runner.py:L41,L67-68` | 5m noise cannot clear 10–15 bps USDT round-trip cost; bypassed `NativeCryptoEnsembleStrategy` | Defaulted to `NativeCryptoEnsembleStrategy` V2 on `1h` (`preferred_timeframe`) |
| 4 | Dynamic ATR widened stop-loss during crashes | `crypto_trading/bot_runner.py:L495,L515` | On 2026-11-21 BTC short pumped from 58,733 → 67,272 (-14.54%, -$170.77) as expanding ATR pushed stop-loss outward | Anchored initial stop at entry, capped at `3.5%` (`max_stop_loss_pct`), and ratcheted strictly in favorable direction |
| 5 | No anti-churn holding floor or carry crash gate | `strategies/native_ensemble_strategy.py` | Adjacent 1h flips caused fee drag; crowded long funding regimes unblocked | Added `min_holding_bars=4`, `evaluate_usdt_cost_barrier()`, conformal IQR tail scaling, and extreme funding carry crash gate |
| 6 | `TradingMode` enum bug & stale cloud snapshot | `scripts/export_crypto_pnl_to_drive.py:L354`, `scripts/watchdog_check.ps1` | `str(TradingMode.LOCAL_PAPER)` produced `"TradingMode.LOCAL_PAPER"`, breaking exchange balance queries; dashboard stopped refreshing after 14:52 | Unwrapped `.value`, USDT-only balance reporting, added `total_fees_usdt`, and wired 5-minute throttled refresh in `watchdog_check.ps1` |

## 2. KB v92 Quantitative Literature Grounding
1. **He, Manela, Ross & von Wachter (2026)**, *Fundamentals of Perpetual Futures* ([arXiv:2212.06888](https://arxiv.org/abs/2212.06888)) — No-arbitrage perpetual funding bounds & transaction-cost arbitrage bands.
2. **Schmeling, Schrimpf & Todorov (2026)**, *Crypto Carry* ([Management Science](https://pubsonline.informs.org/doi/10.1287/mnsc.2024.05069)) — Extreme positive carry predicts subsequent crypto crashes (implemented as `crowded_long_crash` gate).
3. **Detzel, Novy-Marx & Velikov (2023)**, *Model Comparison with Transaction Costs* ([Journal of Finance](https://ideas.repec.org/a/bla/jfinan/v78y2023i3p1743-1775.html)) — Net-of-cost Sharpe dominance of low-turnover strategies over gross high-turnover signals.
4. **Tsang, Sit & Wong (2022)**, *Adaptive Robust Online Portfolio Selection* ([arXiv:2206.01064](https://arxiv.org/abs/2206.01064)) — Proportional transaction-cost no-trade bands (`min_holding_bars` hysteresis).
5. **Wood, Roberts & Zohren (2022)**, *Slow Momentum with Fast Reversion* ([arXiv:2105.13727](https://arxiv.org/abs/2105.13727)) — Regime-aware momentum with fast shock exit.
6. **Ryan (2026)**, *Conformal Kelly* ([arXiv:2608.01494](https://arxiv.org/abs/2608.01494)) — Rolling quantile interval width scaling for tail-risk control.
