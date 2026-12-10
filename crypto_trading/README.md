# Crypto Quantitative Trading Subsystem (`crypto_trading/`)

Multi-strategy, cost-aware **USDT-M Perpetual Futures** engine supporting `LOCAL_PAPER`, `BINANCE_TESTNET` (`testnet_client.py`), and `BITUNIX_LIVE` (`bitunix_client.py`), driven by `scripts/headless_crypto_bot.py` and `crypto_trading/bot_runner.py`.

---

## Core Architecture

### 1. Active Production Strategies (`crypto_trading/strategies/`)
- **`DonchianTrend4hStrategy`** (`donchian_trend_4h_strategy.py`): 4h CTA Donchian breakout + resting Maker pullback limit entry + Chandelier ATR trailing stop.
- **`FibCondProbKLineStrategy`** (`fib_condprob_kline_strategy.py`): Multi-timeframe (`1h`/`4h` strictly `.shift(1)` causal via `mtf_structure.py`) Fibonacci Golden Pocket (`0.618`/`0.786`) & Shallow Pullback (`0.382`) Maker ambush + expanding-window Beta-Binomial K-line posterior + BTC relative-strength rotation.
- **`CrossSectionalCryptoAlpha`** (`cross_sectional_crypto_alpha.py`): Beta-neutral cross-sectional residual momentum + funding/OI crowding factor engine (`CrossSectionalStatArbRunner` across `BTC`, `ETH`, `SOL`, `BNB`, `AVAX`, `XRP`, `DOGE`, `LINK`, `APT`, etc.).
- **`ConditionalProbRLStrategy`** (`conditional_prob_rl_strategy.py`): Causal Bayesian conditional probability + contextual RL policy + fee-aware barrier.

> **Quarantined (`ARCHIVED = True`)**: `InstitutionalAlphaRouter`, `BrainAlphaCryptoStrategy`, `PerpCarryBasisStrategy`, `NativeCryptoEnsembleStrategy`, `RegimeAdaptiveRouter`, `StatisticalArbitrageStrategy`, `MLAlphaStrategy`, and `RLAlphaStrategy` remain in `crypto_trading/strategies/` solely for research/regression coverage and are excluded from `ACTIVE_STRATEGIES`.

### 2. Execution, Cost Gate & Risk Protection
- **No-Trade Cost Barrier (`execution_cost_filter.py`)**: Enforces `evaluate_usdt_cost_barrier` across Binance (`2 bps` Maker / `5 bps` Taker) and Bitunix (`2 bps` Maker / `6 bps` Taker) fees + spread/slippage/funding before order placement.
- **Exchange Precision & Rules (`instrument_registry.py`)**: Exact `tick_size`, `step_size`, `min_qty`, `min_notional`, `max_qty`, `max_leverage`, and `maint_margin_rate` for Binance Futures and Bitunix USDT-M perpetuals.
- **Centralized Risk & Pyramiding (`risk_manager.py`, `floating_profit_pyramider.py`, `portfolio/risk_allocator.py`)**: Principal drawdown halt vs. floating-profit separation, equity-aware isolated-margin sizing (`liquidation_safety_factor >= 3.0`), and break-even-locked pyramiding.
- **Timeout-Safe Order FSM & Reconciliation (`execution_cost_filter.py`, `reconciliation_service.py`, `order_manager.py`)**: Routes `-1007` timeouts to `UNKNOWN -> RECONCILING` to forbid duplicate orders.
- **Multi-Fold Validation (`prejudge_gate.py`, `scripts/crypto_strategy_prejudge.py`, `scripts/backtest_crypto_usdt_walkforward.py`)**: Chronological OOS replay outputting `data_persistence/approved_crypto_profiles.json` (`PROMOTE` / `PAPER_ONLY` / `REJECT`).

---

## Common Commands

```powershell
# Walk-forward profitability & pre-judge gate
python -B scripts/backtest_crypto_usdt_walkforward.py
python -B scripts/crypto_strategy_prejudge.py

# Headless Crypto bot (paper / Binance Testnet / Bitunix Live controlled by .env)
python -B scripts/headless_crypto_bot.py
```
