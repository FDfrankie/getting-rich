import { apiGet, apiPost, clearEl, createEl, drawCandlestickCanvas, setText, showToast } from './api.js';

let isBotRunning = false;
let currentChartSymbol = 'BTC/USDT';
let currentChartInterval = '1m';
let currentOrderType = 'market';
let lastKnownPrice = 0;
let lastFreeBalance = 0;
let chartPollingTimer = null;

export function renderTradingSnapshot(s) {
  const account = s.account || {};
  const market = s.market || {};
  const positions = Array.isArray(s.positions) ? s.positions : [];
  const curr = 'USDT';

  const eqText = account.equity === null || account.equity === undefined ? 'N/A' : `${account.equity} ${curr}`;
  const walText = account.wallet_balance === null || account.wallet_balance === undefined ? 'N/A' : `${account.wallet_balance} ${curr}`;
  const pnlText = account.unrealized_pnl === null || account.unrealized_pnl === undefined ? 'N/A' : `${account.unrealized_pnl} ${curr}`;
  const posText = positions.length > 0 ? `${positions.length} 筆合約持倉` : 'FLAT (0)';
  const priceText = market.mark_price === null || market.mark_price === undefined ? 'N/A' : `${market.mark_price} ${curr}`;
  const modeText = `${s.context?.requested_mode || 'UNKNOWN'} -> ${s.context?.effective_mode || 'UNKNOWN'}`;

  setText('cryptoEquity', eqText);
  setText('cryptoPrice', priceText);
  setText('cryptoPosition', posText);
  setText('cryptoPnL', pnlText);
  setText('cryptoModeBadge', s.context?.degraded ? `DEGRADED (${modeText})` : modeText);
  setText('availBalanceLabel', walText);

  const safeForNewPositions = s.status === 'HEALTHY' && s.risk?.trading_enabled === true;
  document.querySelectorAll('[data-opens-position="true"]').forEach((button) => {
    button.disabled = !safeForNewPositions;
    button.title = safeForNewPositions ? '' : `Trading blocked: ${(s.errors || s.risk?.reasons || []).join(', ')}`;
  });
}

export async function fetchCryptoData() {
  try {
    const d = await apiGet('/api/crypto/account');
    if (!d.success) return;

    const eqEl = document.getElementById('cryptoEquity');
    if (eqEl) {
      eqEl.textContent =
        d.total_equity !== undefined && d.total_equity !== null
          ? `${Number(d.total_equity).toLocaleString()} USDT`
          : 'unavailable';
    }
    if (d.current_price) lastKnownPrice = Number(d.current_price);
    if (d.free_balance !== undefined && d.free_balance !== null) {
      lastFreeBalance = Number(d.free_balance);
      setText('availBalanceLabel', lastFreeBalance.toLocaleString(undefined, { maximumFractionDigits: 2 }));
    }
    const prcEl = document.getElementById('cryptoPrice');
    if (prcEl) {
      prcEl.textContent =
        d.current_price !== undefined && d.current_price !== null
          ? `${Number(d.current_price).toLocaleString()} USDT`
          : 'unavailable';
    }
    const pnlEl = document.getElementById('cryptoPnL');
    if (pnlEl) {
      if (d.unrealized_pnl !== undefined && d.unrealized_pnl !== null) {
        const pnlVal = parseFloat(d.unrealized_pnl);
        const sign = pnlVal > 0 ? '+' : '';
        pnlEl.className = `stat-value ${pnlVal > 0 ? 'text-emerald' : pnlVal < 0 ? 'text-rose' : 'text-muted'}`;
        pnlEl.textContent = `${sign}${pnlVal.toFixed(2)} USDT`;
      } else {
        pnlEl.className = 'stat-value text-muted';
        pnlEl.textContent = 'unavailable';
      }
    }

    const pBadge = document.getElementById('cryptoModeBadge');
    if (pBadge) {
      if (d.mode === 'PAPER_SANDBOX') {
        pBadge.className = 'badge badge-emerald';
        pBadge.textContent = '本地沙盒模擬 (PAPER_SANDBOX)';
        setText('cryptoPosition', `${d.position_side} (${d.position_amount})`);
      } else {
        pBadge.className = 'badge badge-amber';
        pBadge.textContent = d.mode || 'BINANCE_TESTNET';
        const posCount = Array.isArray(d.positions) ? d.positions.length : 0;
        setText('cryptoPosition', posCount > 0 ? `${posCount} 筆合約持倉` : 'FLAT (無持倉)');
      }
    }

    isBotRunning = Boolean(d.bot_running);
    const btnBot = document.getElementById('btnToggleBot');
    if (btnBot) {
      btnBot.className = isBotRunning ? 'btn btn-rose' : 'btn btn-primary';
      btnBot.textContent = isBotRunning ? '暫停操盤 Bot' : '啟動操盤 Bot';
    }

    if (Array.isArray(d.logs) && d.logs.length > 0) {
      const logBox = document.getElementById('cryptoLogs');
      if (logBox) {
        clearEl(logBox);
        d.logs.forEach((line) => {
          logBox.appendChild(createEl('div', { text: line }));
        });
        logBox.scrollTop = logBox.scrollHeight;
      }
    }

    const g = d.guardrails || {};
    setText('cryptoGuardrailMode', g.trading_mode || d.mode || 'BINANCE_TESTNET');
    const slPct = g.hard_sl_floor_pct !== undefined && g.hard_sl_floor_pct !== null ? Number(g.hard_sl_floor_pct).toFixed(1) : '1.5';
    setText('guardrailSlFloor', `${slPct}%`);
    const maxLev = g.max_total_leverage !== undefined && g.max_total_leverage !== null ? Number(g.max_total_leverage).toFixed(1) : '2.5';
    const curLev = g.current_leverage !== undefined && g.current_leverage !== null ? `${Number(g.current_leverage).toFixed(2)}x` : '--';
    setText('guardrailLeverage', `${curLev} / ${maxLev}x`);
    setText(
      'guardrailFunding8h',
      g.funding_rate_8h_bps !== undefined && g.funding_rate_8h_bps !== null
        ? `${Number(g.funding_rate_8h_bps).toFixed(2)} bps`
        : 'N/A'
    );
    const ncEl = document.getElementById('guardrailNetCarry');
    if (ncEl) {
      if (g.net_carry_usdt !== undefined && g.net_carry_usdt !== null) {
        const ncVal = Number(g.net_carry_usdt);
        ncEl.textContent = `${ncVal > 0 ? '+' : ''}${ncVal.toFixed(4)} USDT`;
        ncEl.className = ncVal > 0 ? 'text-emerald' : ncVal < 0 ? 'text-rose' : 'text-muted';
      } else {
        ncEl.textContent = 'N/A USDT';
        ncEl.className = 'text-muted';
      }
    }
    const stratBox = document.getElementById('cryptoStrategyStatusList');
    const strats = Array.isArray(d.active_strategies) ? d.active_strategies : Array.isArray(g.active_strategies) ? g.active_strategies : [];
    if (stratBox && strats.length > 0) {
      clearEl(stratBox);
      strats.forEach((sName) => {
        stratBox.appendChild(createEl('span', { className: 'guardrail-chip is-safe', text: String(sName) }));
      });
    }
    loadCryptoPortfolioOverview();
  } catch (err) {
    console.error('[CRYPTO_ACCOUNT]', err);
  }
}

export async function loadCryptoPortfolioOverview() {
  try {
    const d = await apiGet('/api/crypto/portfolio_overview');
    if (!d || !d.success) return;
    const rec = d.reconciliation || {};
    const reconciledCnt = Number(rec.reconciled_partial_fills_count ?? 0);
    const badge = document.getElementById('cryptoReconBadge');
    if (badge) {
      const ok = Boolean(rec.in_sync);
      badge.className = ok ? 'badge badge-emerald' : 'badge badge-amber';
      badge.textContent = ok
        ? (reconciledCnt > 0 ? `對帳正常 (0 差異 / 已核銷 ${reconciledCnt} 筆)` : '對帳正常 (0 差異)')
        : `差異 ${rec.partial_fill_qty_mismatches ?? 0} 筆`;
    }
    setText(
      'cryptoReconSummary',
      `SQLite 已實現: ${rec.sqlite_realized_usdt ?? 'N/A'} USDT (手續費 ${rec.sqlite_fees_usdt ?? 'N/A'}) | 已核銷部分成交: ${reconciledCnt} 筆 | 已補記資費: ${rec.booked_funding_usdt ?? 0} USDT | EX 近 ${rec.exchange_window ?? 0} 筆淨額: ${rec.exchange_net_usdt ?? 'N/A'} USDT | live_entry_approved=${Boolean(d.live_order_entry_approved)}`
    );
    const wlBox = document.getElementById('cryptoWhitelistList');
    if (wlBox) {
      clearEl(wlBox);
      const profs = Array.isArray(d.whitelist_profiles) ? d.whitelist_profiles : [];
      if (profs.length === 0) {
        wlBox.appendChild(createEl('div', { className: 'text-muted', text: '白名單為空。' }));
      } else {
        profs.forEach((p) => {
          wlBox.appendChild(createEl('div', {
            className: p.verdict === 'PROMOTE' ? 'text-emerald' : 'text-amber',
            text: `${p.symbol} ${p.timeframe} ${p.strategy_name} | ${p.verdict} Net=${Number(p.full_net_return_pct ?? 0).toFixed(2)}% Sh=${Number(p.full_sharpe ?? 0).toFixed(2)} DD=${Number(p.full_max_drawdown_pct ?? 0).toFixed(2)}% F=${p.folds_positive}/${p.folds_total}`,
          }));
        });
      }
    }
    const corrBox = document.getElementById('cryptoCorrSummary');
    if (corrBox) {
      clearEl(corrBox);
      const ps = d.portfolio_summary || {};
      if (ps.avg_sharpe !== undefined) {
        corrBox.appendChild(createEl('div', {
          className: 'text-sky mb-1',
          text: `通過 ${d.whitelist_count ?? 0} 組 | Avg Sh=${ps.avg_sharpe} Net=${ps.avg_net_return_pct}% DD=${ps.avg_max_dd_pct}% PF=${ps.avg_pf}`,
        }));
      }
      const mat = d.pairwise_correlation || {};
      const keys = Object.keys(mat);
      if (keys.length === 0) {
        corrBox.appendChild(createEl('div', { className: 'text-muted', text: '尚未產生策略相關係數矩陣。' }));
      } else {
        keys.forEach((k) => {
          const vals = Object.entries(mat[k] || {}).map(([k2, v]) => `${k2}=${Number(v).toFixed(2)}`).join(' · ');
          corrBox.appendChild(createEl('div', { text: `${k}: ${vals}` }));
        });
      }
      const fb = d.continuous_feedback || {};
      const hrp = fb.hrp_weights || {};
      const hrpKeys = Object.keys(hrp);
      if (hrpKeys.length > 0) {
        const hrpStr = hrpKeys.map((k) => `${k}=${(Number(hrp[k]) * 100).toFixed(1)}%`).join(' · ');
        const vr = fb.vol_regime_scale !== undefined && fb.vol_regime_scale !== null ? Number(fb.vol_regime_scale).toFixed(2) : '--';
        const sh2x = fb.portfolio_sharpe_2x !== undefined && fb.portfolio_sharpe_2x !== null ? ` · Sh2x=${Number(fb.portfolio_sharpe_2x).toFixed(3)}` : '';
        corrBox.appendChild(createEl('div', { className: 'text-sky mt-1', text: `HRP: ${hrpStr} · VolRegime=${vr}x${sh2x}` }));
      }
      const creb = Array.isArray(d.continuous_rebalance) ? d.continuous_rebalance : [];
      creb.forEach((cr) => {
        corrBox.appendChild(createEl('div', {
          className: 'text-emerald mt-1',
          text: `Continuous ${cr.symbol}: cur=${cr.current_weight ?? '--'} tgt=${cr.target_weight ?? '--'} Δ=${cr.delta_weight ?? '--'} act=${cr.last_rebalance_action || '--'}`,
        }));
      });
      const ed = d.execution_drift || {};
      if (Number(ed.matched_orders || 0) > 0 || Number(ed.total_exec_drag_bps || 0) > 0) {
        corrBox.appendChild(createEl('div', {
          className: (ed.alerts || []).length > 0 ? 'text-amber mt-1' : 'text-muted mt-1',
          text: `執行滑價: n=${ed.matched_orders ?? 0} fee=${Number(ed.avg_fee_bps ?? 0).toFixed(1)}bps IS=${Number(ed.is_mean_bps ?? 0).toFixed(1)}bps drag=${Number(ed.total_exec_drag_bps ?? 0).toFixed(1)}bps`,
        }));
      }
      const orp = d.orphan_positions || {};
      if (Number(orp.orphan_count || 0) > 0) {
        corrBox.appendChild(createEl('div', {
          className: 'text-amber mt-1',
          text: `⚠️ 未託管孤兒倉位 ${orp.orphan_count} 筆 (${(orp.orphan_symbols || []).join(', ')}) 約 ${orp.orphan_notional_usdt ?? 0} USDT`,
        }));
      }
      const mults = fb.symbol_risk_multipliers || {};
      const activeMults = Object.entries(mults)
        .filter(([, v]) => Math.abs(Number(v) - 1.0) > 1e-4)
        .map(([k, v]) => `${k}=${Number(v).toFixed(2)}x`);
      if (activeMults.length > 0) {
        corrBox.appendChild(createEl('div', {
          className: 'text-emerald mt-1',
          text: `Feedback 風控乘數: ${activeMults.join(' · ')}`,
        }));
      }
    }
  } catch (err) {
    console.error('[CRYPTO_PORTFOLIO_OVERVIEW]', err);
  }
}

export async function loadChartData() {
  const loading = document.getElementById('chartLoading');
  if (loading) loading.classList.remove('hidden');
  try {
    const d = await apiGet(`/api/crypto/klines?symbol=${encodeURIComponent(currentChartSymbol)}&interval=${encodeURIComponent(currentChartInterval)}`);
    if (d.success && Array.isArray(d.candles) && d.candles.length > 0) {
      const canvas = document.getElementById('cryptoChartCanvas');
      drawCandlestickCanvas(canvas, d.candles, d.overlay || {}, { twColors: false });
      const lastC = d.candles[d.candles.length - 1];
      setText('legendOpen', Number(lastC.open).toFixed(2));
      setText('legendHigh', Number(lastC.high).toFixed(2));
      setText('legendLow', Number(lastC.low).toFixed(2));
      setText('legendClose', Number(lastC.close).toFixed(2));
      setText('legendVolume', Number(lastC.volume || 0).toLocaleString());
      if (d.overlay?.ma5?.length) setText('legendMA5', Number(d.overlay.ma5[d.overlay.ma5.length - 1].value).toFixed(2));
      if (d.overlay?.ma20?.length) setText('legendMA20', Number(d.overlay.ma20[d.overlay.ma20.length - 1].value).toFixed(2));
      if (d.overlay?.ma60?.length) setText('legendMA60', Number(d.overlay.ma60[d.overlay.ma60.length - 1].value).toFixed(2));
      setText('chartSymbolTitle', `${currentChartSymbol} 永續`);
    }
  } catch (err) {
    console.error('[CRYPTO_KLINES]', err);
  } finally {
    if (loading) loading.classList.add('hidden');
  }
}

export function startCryptoChartPolling(isActiveFn) {
  if (chartPollingTimer) window.clearInterval(chartPollingTimer);
  loadChartData();
  chartPollingTimer = window.setInterval(() => {
    if (isActiveFn()) loadChartData();
  }, 5000);
}

export function stopCryptoChartPolling() {
  if (chartPollingTimer) {
    window.clearInterval(chartPollingTimer);
    chartPollingTimer = null;
  }
}

function setOrderType(t) {
  currentOrderType = t;
  const mBtn = document.getElementById('tabOrderMarket');
  const lBtn = document.getElementById('tabOrderLimit');
  const box = document.getElementById('limitPriceBox');
  if (t === 'limit') {
    if (lBtn) lBtn.className = 'btn btn-amber btn-sm';
    if (mBtn) mBtn.className = 'btn btn-sm';
    if (box) box.classList.remove('hidden');
    const lp = document.getElementById('orderLimitPrice');
    if (lp && lastKnownPrice > 0) lp.value = lastKnownPrice.toFixed(1);
  } else {
    if (mBtn) mBtn.className = 'btn btn-amber btn-sm';
    if (lBtn) lBtn.className = 'btn btn-sm';
    if (box) box.classList.add('hidden');
  }
}

export function appendLiveLog(message) {
  const logBox = document.getElementById('cryptoLogs');
  if (!logBox || !message) return;
  logBox.appendChild(createEl('div', { text: message }));
  while (logBox.children.length > 120) {
    logBox.removeChild(logBox.firstChild);
  }
  logBox.scrollTop = logBox.scrollHeight;
}

export function initCryptoPanel(isActiveFn) {
  document.getElementById('modeSelect')?.addEventListener('change', async (ev) => {
    try {
      await apiPost('/api/crypto/switch_mode', { mode: ev.target.value });
      await fetchCryptoData();
    } catch (err) {
      showToast(`切換模式失敗: ${err.message}`);
    }
  });

  document.getElementById('btnToggleBot')?.addEventListener('click', async () => {
    try {
      const action = isBotRunning ? 'stop' : 'start';
      const strategy = document.getElementById('strategySelect')?.value || 'brain_alpha';
      await apiPost('/api/crypto/bot_control', { action, strategy });
      await fetchCryptoData();
    } catch (err) {
      showToast(`控制機器人失敗: ${err.message}`);
    }
  });

  document.getElementById('chartSymbolSelect')?.addEventListener('change', (ev) => {
    currentChartSymbol = ev.target.value;
    setText('orderSymbolLabel', currentChartSymbol);
    setText('orderAssetUnit', currentChartSymbol.split('/')[0].split('.')[0]);
    loadChartData();
  });

  document.querySelectorAll('[data-chart-interval]').forEach((btn) => {
    btn.addEventListener('click', () => {
      currentChartInterval = btn.dataset.chartInterval;
      document.querySelectorAll('[data-chart-interval]').forEach((b) => {
        b.className = b.dataset.chartInterval === currentChartInterval ? 'btn btn-primary btn-sm' : 'btn btn-sm';
      });
      setText('chartTimeframeBadge', currentChartInterval);
      loadChartData();
    });
  });

  document.getElementById('tabOrderMarket')?.addEventListener('click', () => setOrderType('market'));
  document.getElementById('tabOrderLimit')?.addEventListener('click', () => setOrderType('limit'));

  document.getElementById('btnFillBestPrice')?.addEventListener('click', () => {
    const el = document.getElementById('orderLimitPrice');
    if (el && lastKnownPrice > 0) el.value = lastKnownPrice.toFixed(1);
  });

  document.querySelectorAll('[data-order-pct]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const pct = parseFloat(btn.dataset.orderPct || '0.25');
      const lev = parseFloat(document.getElementById('leverageSelect')?.value || '1');
      const refPrice = (currentOrderType === 'limit' ? parseFloat(document.getElementById('orderLimitPrice')?.value || '0') : 0) || lastKnownPrice;
      if (refPrice > 0 && lastFreeBalance > 0) {
        const qty = (lastFreeBalance * lev * pct * 0.98) / refPrice;
        const amtEl = document.getElementById('orderAmount');
        if (amtEl) amtEl.value = Math.max(0.001, Math.floor(qty * 1000) / 1000).toFixed(3);
      }
    });
  });

  document.querySelectorAll('[data-order-side]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const side = btn.dataset.orderSide;
      const amount = parseFloat(document.getElementById('orderAmount')?.value || '0.01') || 0.01;
      const slRaw = document.getElementById('inputSL')?.value;
      const tpRaw = document.getElementById('inputTP')?.value;
      try {
        const d = await apiPost('/api/crypto/order', {
          side,
          amount,
          symbol: currentChartSymbol,
          manual_override: Boolean(document.getElementById('manualOverrideCheckbox')?.checked),
          order_type: currentOrderType,
          price: currentOrderType === 'limit' ? parseFloat(document.getElementById('orderLimitPrice')?.value || '0') : null,
          leverage: parseInt(document.getElementById('leverageSelect')?.value || '2', 10),
          reduce_only: Boolean(document.getElementById('reduceOnlyCheckbox')?.checked),
          stop_loss: slRaw ? parseFloat(slRaw) : null,
          take_profit: tpRaw ? parseFloat(tpRaw) : null,
        });
        showToast(d.message || (d.success ? '下單成功' : '下單失敗'));
        await fetchCryptoData();
      } catch (err) {
        showToast(`下單失敗: ${err.message}`);
      }
    });
  });

  document.getElementById('btnPartialClose')?.addEventListener('click', async () => {
    try {
      const d = await apiPost('/api/crypto/order', {
        action: 'partial_close',
        pct: 0.5,
        symbol: currentChartSymbol,
      });
      showToast(d.message || '部分減倉指令已送出');
      await fetchCryptoData();
    } catch (err) {
      showToast(`部分減倉失敗: ${err.message}`);
    }
  });

  document.getElementById('btnCloseAll')?.addEventListener('click', async () => {
    if (!window.confirm('確定要一鍵全數平倉嗎？')) return;
    try {
      const d = await apiPost('/api/crypto/close_all', {});
      showToast(d.message || '一鍵全平倉指令已送出');
      await fetchCryptoData();
    } catch (err) {
      showToast(`全平倉失敗: ${err.message}`);
    }
  });

  startCryptoChartPolling(isActiveFn);
}

// P108: Sync mode & strategy dropdowns with backend truth on refresh
export function syncCryptoSelectors(d) {
  const modeSel = document.getElementById('modeSelect');
  if (modeSel && d && d.mode && modeSel.value !== d.mode) modeSel.value = d.mode;
  const stratSel = document.getElementById('strategySelect');
  if (stratSel && d && d.strategy && stratSel.value !== d.strategy) stratSel.value = d.strategy;
}
