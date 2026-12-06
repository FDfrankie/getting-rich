import { apiGet, apiPost, clearEl, createEl, drawCandlestickCanvas, setText, showToast } from './api.js';

let currentTwSymbol = '2330.TW';
let currentTwInterval = '1d';
let currentTwLotMode = 'WHOLE';
let twUniverseLoaded = false;
let lastTwProvenance = {};
let currentHmPalette = (typeof localStorage !== 'undefined' && localStorage.getItem('ag_hm_palette')) || 'TW_RED_UP';

export function renderSandboxedReportHtml(container, htmlContent) {
  if (!container) return;
  clearEl(container);
  const iframe = document.createElement('iframe');
  iframe.setAttribute('sandbox', '');
  iframe.setAttribute('referrerpolicy', 'no-referrer');
  iframe.className = 'sandbox-frame';
  iframe.srcdoc = String(htmlContent || '');
  container.appendChild(iframe);
}

function updateTwLotEstimate() {
  const el = document.getElementById('twLotCostEstimate');
  if (!el) return;
  if (currentTwLotMode === 'WHOLE') {
    el.textContent = lastTwProvenance.whole_lot_cost_twd
      ? `1張成本 ≈ NT$${Number(lastTwProvenance.whole_lot_cost_twd).toLocaleString()}`
      : '預估門檻: --';
  } else {
    el.textContent = lastTwProvenance.odd_lot_100_cost_twd
      ? `100股零股 ≈ NT$${Number(lastTwProvenance.odd_lot_100_cost_twd).toLocaleString()}`
      : '預估門檻: --';
  }
}

function hmTileClass(val) {
  if (currentHmPalette === 'GLOBAL_GREEN_UP') {
    if (val > 2) return 'hm-tile green-up-strong';
    if (val > 0) return 'hm-tile green-up';
    if (val < -2) return 'hm-tile up-strong';
    if (val < 0) return 'hm-tile up';
    return 'hm-tile';
  }
  if (currentHmPalette === 'COLORBLIND_SAFE') {
    if (val > 2) return 'hm-tile cb-up-strong';
    if (val > 0) return 'hm-tile cb-up';
    if (val < -2) return 'hm-tile cb-down-strong';
    if (val < 0) return 'hm-tile cb-down';
    return 'hm-tile';
  }
  if (val > 2) return 'hm-tile up-strong';
  if (val > 0) return 'hm-tile up';
  if (val < -2) return 'hm-tile down-strong';
  if (val < 0) return 'hm-tile down';
  return 'hm-tile';
}

export async function fetchTaiwanMarket() {
  try {
    const d = await apiGet('/api/taiwan/market');
    if (!d.success || !d.data) return;
    const m = d.data;
    setText('twClose', m.latest_close ? Number(m.latest_close).toFixed(2) : 'N/A');
    setText('twScore', `${m.score || 50} / 100`);
    setText('twMA20', m.ma20 ? Number(m.ma20).toFixed(2) : 'N/A');
    setText('twVol', `${m.volatility_20d || 0}%`);
    setText('marketRegimeBadge', m.regime || '觀望震盪');
  } catch (err) {
    console.error('[TW_MARKET]', err);
  }
}

export async function fetchTaiwanReport() {
  try {
    const d = await apiGet('/api/taiwan/report');
    if (!d.success) return;
    setText('taiwanReportView', d.content || '');
    const htmlView = document.getElementById('taiwanReportHtmlView');
    if (htmlView) {
      if (d.html_content) {
        renderSandboxedReportHtml(htmlView, d.html_content);
      } else {
        htmlView.textContent = d.content || '';
      }
    }
  } catch (err) {
    console.error('[TW_REPORT]', err);
  }
}

export async function fetchYuantaQuotePanel(sym) {
  try {
    const d = await apiGet(`/api/taiwan/quote?symbol=${encodeURIComponent(sym)}`);
    if (!d.success || !d.data || !d.data.available) return;
    const q = d.data;
    const isUp = q.change >= 0;
    const colorCls = isUp ? 'text-rose' : 'text-emerald';
    setText('yuantaStockName', `${q.name} (${q.symbol})`);
    setText('yuantaIndustryBadge', q.industry || '台股');
    setText('yuantaPocPrice', `$${q.volume_profile?.poc_price ?? '--'}`);
    setText('yuantaStopLoss', `$${q.indicators?.suggested_stop_loss ?? '--'}`);

    const lp = document.getElementById('yuantaLastPrice');
    if (lp) {
      lp.className = `stat-value ${colorCls}`;
      lp.textContent = `$${q.last_close}`;
    }
    const cp = document.getElementById('yuantaChangePct');
    if (cp) {
      cp.className = `text-xs mono ${colorCls}`;
      cp.textContent = `${isUp ? '+' : ''}${q.change} (${isUp ? '+' : ''}${q.change_pct}%)`;
    }

    const ob = q.order_book || {};
    const bidPct = ob.buy_pressure_pct ?? 50;
    const askPct = (100 - bidPct).toFixed(1);
    setText('yuantaBidPct', `${bidPct}%`);
    setText('yuantaAskPct', `${askPct}%`);
    const bar = document.getElementById('yuantaPressureBar');
    if (bar) bar.style.width = `${bidPct}%`;

    const obBox = document.getElementById('yuantaOrderBookRows');
    if (obBox) {
      clearEl(obBox);
      const bidsCol = createEl('div', { className: 'stat-card' });
      const asksCol = createEl('div', { className: 'stat-card' });
      (ob.bids || []).forEach((b) => {
        bidsCol.appendChild(
          createEl('div', { className: 'row-between text-xs mono' }, [
            createEl('span', { className: 'text-muted', text: `${b.volume}張` }),
            createEl('span', { className: 'text-rose', text: Number(b.price).toFixed(2) }),
          ])
        );
      });
      (ob.asks || []).forEach((a) => {
        asksCol.appendChild(
          createEl('div', { className: 'row-between text-xs mono' }, [
            createEl('span', { className: 'text-emerald', text: Number(a.price).toFixed(2) }),
            createEl('span', { className: 'text-muted', text: `${a.volume}張` }),
          ])
        );
      });
      obBox.appendChild(bidsCol);
      obBox.appendChild(asksCol);
    }

    const ind = q.indicators || {};
    setText('yuantaKD', `${ind.k9}/${ind.d9}`);
    setText('yuantaRSI', `${ind.rsi14}`);
    setText('yuantaMACD', `${ind.macd_hist}`);
    const sigs = (q.bull_signals || []).slice(0, 2).join(' · ') || (q.bear_signals || []).slice(0, 2).join(' · ');
    setText('yuantaSignalsList', sigs || '指標中性整理');

    const f = q.fundamentals || {};
    const fmtVal = (v, suffix = '') => (v === null || v === undefined ? '--' : `${v}${suffix}`);
    setText('valTrailingPE', fmtVal(f.trailing_pe, 'x'));
    setText('valForwardPE', fmtVal(f.forward_pe, 'x'));
    setText('valTrailingEPS', fmtVal(f.trailing_eps, '元'));
    setText('valForwardEPS', fmtVal(f.forward_eps, '元'));
    setText('valPB', fmtVal(f.price_to_book, 'x'));
    setText('valYield', fmtVal(f.dividend_yield_pct, '%'));
    setText('valROE', fmtVal(f.roe_pct, '%'));
    setText(
      'valRevGrowth',
      f.revenue_growth_pct === null || f.revenue_growth_pct === undefined
        ? '--'
        : `${f.revenue_growth_pct >= 0 ? '+' : ''}${f.revenue_growth_pct}%`
    );

    const s = q.suitability || {};
    setText('yuantaOverallScore', s.overall_score ?? '--');
    setText('yuantaFundScore', s.fundamental_score !== null && s.fundamental_score !== undefined ? `${s.fundamental_score}/100` : '無財報數據');
    setText('yuantaTechScore', s.technical_score !== null && s.technical_score !== undefined ? `${s.technical_score}/100` : '--');
    setText('yuantaSuitabilityBadge', s.verdict || '評估完成');

    const reasonsEl = document.getElementById('yuantaBuyReasons');
    if (reasonsEl) {
      clearEl(reasonsEl);
      (s.reasons || ['指標中性整理']).forEach((r) => reasonsEl.appendChild(createEl('li', { text: r })));
    }
    const risksEl = document.getElementById('yuantaRiskNotes');
    if (risksEl) {
      clearEl(risksEl);
      (s.risk_notes || ['請嚴設停損紀律']).forEach((r) => risksEl.appendChild(createEl('li', { text: r })));
    }

    const im = q.institutional_and_margin || {};
    const fmtSigned = (v) => (v === null || v === undefined ? '-- 張' : `${v >= 0 ? '+' : ''}${v} 張`);
    setText('twInstForeign', fmtSigned(im.foreign_net_lots));
    setText('twInstTrust', fmtSigned(im.investment_trust_net_lots));
    setText('twInstDealer', fmtSigned(im.dealer_net_lots));
    setText('twMarginLots', im.margin_balance_lots !== undefined ? `${im.margin_balance_lots} 張` : '-- 張');
    setText('twShortMarginRatio', im.short_margin_ratio_pct !== undefined ? `${im.short_margin_ratio_pct}%` : '--%');
    setText('twWarningBadge', im.warning_status || 'NORMAL');

    const prov = q.provenance || {};
    lastTwProvenance = prov;
    setText('twProvSource', prov.source || 'TWSE_TPEX_OFFICIAL');
    setText('twProvDate', prov.market_date || '--');
    setText('twProvMode', `${prov.data_mode || 'DELAYED_SNAPSHOT'} (非即時報價)`);
    setText('twProvPit', prov.is_point_in_time ? 'TRUE (VERIFIED)' : 'FALSE');
    updateTwLotEstimate();
  } catch (err) {
    console.error('[TW_QUOTE]', err);
  }
}

export async function loadTwChartData() {
  const loading = document.getElementById('twChartLoading');
  if (loading) loading.classList.remove('hidden');
  try {
    const d = await apiGet(`/api/crypto/klines?symbol=${encodeURIComponent(currentTwSymbol)}&interval=${encodeURIComponent(currentTwInterval)}`);
    if (d.success && Array.isArray(d.candles) && d.candles.length > 0) {
      const canvas = document.getElementById('twChartCanvas');
      drawCandlestickCanvas(canvas, d.candles, d.overlay || {}, { twColors: true });
      const lastC = d.candles[d.candles.length - 1];
      setText('twLegendSymbol', currentTwSymbol);
      setText('twLegendOpen', Number(lastC.open).toFixed(2));
      setText('twLegendHigh', Number(lastC.high).toFixed(2));
      setText('twLegendLow', Number(lastC.low).toFixed(2));
      setText('twLegendClose', Number(lastC.close).toFixed(2));
      if (d.overlay?.ma5?.length) setText('twLegendMA5', Number(d.overlay.ma5[d.overlay.ma5.length - 1].value).toFixed(2));
      if (d.overlay?.ma20?.length) setText('twLegendMA20', Number(d.overlay.ma20[d.overlay.ma20.length - 1].value).toFixed(2));
      if (d.overlay?.ma60?.length) setText('twLegendMA60', Number(d.overlay.ma60[d.overlay.ma60.length - 1].value).toFixed(2));
    }
    fetchYuantaQuotePanel(currentTwSymbol);
  } catch (err) {
    console.error('[TW_KLINES]', err);
  } finally {
    if (loading) loading.classList.add('hidden');
  }
}

export function selectTaiwanStock(sym, switchTabFn) {
  currentTwSymbol = sym;
  const idxSel = document.getElementById('twIndexSelect');
  const sel = document.getElementById('twChartSymbolSelect');
  if (sym.startsWith('^') && idxSel) {
    if (Array.from(idxSel.options).some((o) => o.value === sym)) idxSel.value = sym;
  } else if (sel) {
    if (!Array.from(sel.options).some((o) => o.value === sym)) {
      sel.appendChild(createEl('option', { value: sym, text: sym }));
    }
    sel.value = sym;
  }
  if (switchTabFn) switchTabFn('taiwan');
  loadTwChartData();
}

export async function loadTaiwanHeatmap(switchTabFn) {
  try {
    const sz = document.getElementById('hmSizeBy')?.value || 'turnover';
    const cb = document.getElementById('hmColorBy')?.value || 'change_1d';
    const d = await apiGet(`/api/taiwan/heatmap?size_by=${encodeURIComponent(sz)}&color_by=${encodeURIComponent(cb)}`);
    const grid = document.getElementById('twSectorHeatmapGrid');
    if (!grid || !d.success || !Array.isArray(d.sectors)) return;
    setText('twHeatmapCoverageBadge', `已繪製:${d.rendered_count} | 有報價:${d.priced_count} | 正式母體:${d.official_count} | Snap:${String(d.snapshot_id || '').slice(0, 6)}`);
    clearEl(grid);
    d.sectors.forEach((sec) => {
      const card = createEl('div', { className: 'stat-card' });
      const twRet = Number(sec.turnover_weighted_return || 0);
      card.appendChild(
        createEl('div', { className: 'row-between mb-2' }, [
          createEl('span', { className: 'text-xs', text: sec.industry }),
          createEl('span', {
            className: 'text-xs mono text-muted',
            text: `量權:${twRet >= 0 ? '+' : ''}${twRet}%`,
          }),
        ])
      );
      const tilesWrap = createEl('div', { className: 'grid-2' });
      (sec.items || []).forEach((it) => {
        const chg = Number(it.change_pct || 0);
        const btn = createEl(
          'button',
          { type: 'button', className: hmTileClass(chg), dataset: { symbol: it.symbol } },
          [
            createEl('div', { className: 'text-xs', text: it.name }),
            createEl('div', { className: 'text-xs mono text-muted', text: `${it.code} ${chg >= 0 ? '+' : ''}${chg.toFixed(1)}%` }),
          ]
        );
        btn.addEventListener('click', () => selectTaiwanStock(it.symbol, switchTabFn));
        tilesWrap.appendChild(btn);
      });
      card.appendChild(tilesWrap);
      grid.appendChild(card);
    });
  } catch (err) {
    console.error('[TW_HEATMAP]', err);
  }
}

export async function filterTwUniverse(industry = 'ALL', autoSelect = true, switchTabFn = null) {
  try {
    const qParam = industry === 'ALL' ? '' : industry;
    const d = await apiGet(`/api/taiwan/universe?limit=300&industry=${encodeURIComponent(qParam)}`);
    if (!d.success) return;
    twUniverseLoaded = true;
    setText('twUniverseCountBadge', `目前顯示 ${d.count || (d.items ? d.items.length : 0)} 檔 (依熱門度排序)`);
    if (d.universe_mode) {
      setText('twUniverseModePill', `${d.universe_mode} (${d.is_full_universe ? '全市場' : '熱門觀察池'})`);
    }
    if (Array.isArray(d.indices) && d.indices.length > 0) {
      const idxSel = document.getElementById('twIndexSelect');
      if (idxSel) {
        const cur = idxSel.value;
        clearEl(idxSel);
        d.indices.forEach((ix) => {
          idxSel.appendChild(createEl('option', { value: ix.symbol, text: `${ix.symbol} (${ix.name} - ${ix.tag})` }));
        });
        if (cur) idxSel.value = cur;
      }
    }
    if (Array.isArray(d.industries) && d.industries.length > 0) {
      const indSel = document.getElementById('twIndustrySelect');
      if (indSel) {
        clearEl(indSel);
        indSel.appendChild(createEl('option', { value: 'ALL', text: '全部產業與ETF (依熱門度排序)' }));
        d.industries.forEach((x) => {
          indSel.appendChild(createEl('option', { value: x.industry, text: `${x.industry} (${Number(x.count || 0)})` }));
        });
        indSel.value = industry || 'ALL';
      }
    }
    if (Array.isArray(d.items) && d.items.length > 0) {
      const sel = document.getElementById('twChartSymbolSelect');
      if (sel) {
        const prev = sel.value;
        clearEl(sel);
        d.items.forEach((it, idx) => {
          sel.appendChild(createEl('option', { value: it.symbol, text: `#${idx + 1} ${it.symbol} (${it.name} - ${it.industry})` }));
        });
        if (autoSelect) selectTaiwanStock(d.items[0].symbol, switchTabFn);
        else if (prev && Array.from(sel.options).some((o) => o.value === prev)) sel.value = prev;
      }
    }
  } catch (err) {
    console.error('[TW_UNIVERSE]', err);
  }
}

export async function fetchTaiwanScreener(switchTabFn) {
  const list = document.getElementById('screenerList');
  if (!list) return;
  clearEl(list);
  list.appendChild(createEl('div', { className: 'text-xs text-muted', text: '正在計算技術指標與 ML 排序...' }));
  try {
    const d = await apiGet('/api/taiwan/screener');
    clearEl(list);
    if (!d.success) {
      list.appendChild(createEl('div', { className: 'text-xs text-muted', text: '今日篩選池中無標的符合突破條件，建議保守觀望。' }));
      return;
    }
    list.appendChild(
      createEl('div', {
        className: 'stat-card text-xs mb-2',
        text: `已掃描 ${Number(d.scanned_count || 15)} 檔 | 符合突破門檻: ${Number(d.qualified_count || 0)} 檔`,
      })
    );
    const items = d.picks && d.picks.length > 0 ? d.picks : d.near_picks || [];
    items.forEach((p) => {
      const row = createEl('button', { type: 'button', className: 'hm-tile mb-2' }, [
        createEl('div', { className: 'row-between' }, [
          createEl('span', { className: 'text-sm', text: `${p.symbol} $${p.close} (${Number(p.change_pct) > 0 ? '+' : ''}${p.change_pct}%)` }),
          createEl('span', { className: 'badge badge-emerald', text: `評分 ${p.score}` }),
        ]),
        createEl('div', {
          className: 'text-xs text-muted mt-1',
          text: `${Array.isArray(p.signals) ? p.signals.join(', ') : '突破均線'} | 停損: $${p.stop_loss ?? '--'}`,
        }),
      ]);
      row.addEventListener('click', () => selectTaiwanStock(p.symbol, switchTabFn));
      list.appendChild(row);
    });
  } catch (err) {
    clearEl(list);
    list.appendChild(createEl('div', { className: 'text-xs text-rose', text: '載入選股失敗，請稍後重試。' }));
  }
}

export function initTaiwanPanel(switchTabFn) {
  document.getElementById('btnGenerateReport')?.addEventListener('click', async () => {
    setText('taiwanReportView', '⏳ 正在獲取最新加權指數與選股資料並生成晨報...');
    try {
      const d = await apiPost('/api/taiwan/generate_report', {});
      if (d.success) {
        setText('taiwanReportView', d.content || '');
        const htmlView = document.getElementById('taiwanReportHtmlView');
        if (htmlView) {
          if (d.html_content) renderSandboxedReportHtml(htmlView, d.html_content);
          else htmlView.textContent = d.content || '';
        }
        fetchTaiwanMarket();
      }
    } catch (err) {
      setText('taiwanReportView', `生成失敗: ${err.message}`);
    }
  });

  document.getElementById('btnSyncTwUniverse')?.addEventListener('click', async () => {
    try {
      const d = await apiPost('/api/taiwan/universe/sync', {});
      if (d.success) {
        const info = d.sync_info || {};
        showToast(`已同步證交所/櫃買代碼庫，共 ${info.total_symbols || 'N/A'} 檔`);
        filterTwUniverse('ALL', false, switchTabFn);
      }
    } catch (err) {
      showToast(`同步失敗: ${err.message}`);
    }
  });

  document.getElementById('btnTwScreener')?.addEventListener('click', () => fetchTaiwanScreener(switchTabFn));
  document.getElementById('btnTwRefreshHeatmap')?.addEventListener('click', () => loadTaiwanHeatmap(switchTabFn));
  document.getElementById('hmSizeBy')?.addEventListener('change', () => loadTaiwanHeatmap(switchTabFn));
  document.getElementById('hmColorBy')?.addEventListener('change', () => loadTaiwanHeatmap(switchTabFn));
  document.getElementById('hmColorPalette')?.addEventListener('change', (ev) => {
    currentHmPalette = ev.target.value;
    try {
      localStorage.setItem('ag_hm_palette', currentHmPalette);
    } catch (_) {}
    loadTaiwanHeatmap(switchTabFn);
  });

  document.getElementById('twIndustrySelect')?.addEventListener('change', (ev) => {
    filterTwUniverse(ev.target.value || 'ALL', true, switchTabFn);
  });
  document.querySelectorAll('[data-tw-industry]').forEach((btn) => {
    btn.addEventListener('click', () => filterTwUniverse(btn.dataset.twIndustry, true, switchTabFn));
  });

  document.getElementById('twChartSymbolSelect')?.addEventListener('change', (ev) => selectTaiwanStock(ev.target.value, switchTabFn));
  document.getElementById('twIndexSelect')?.addEventListener('change', (ev) => {
    if (ev.target.value) selectTaiwanStock(ev.target.value, switchTabFn);
  });
  document.querySelectorAll('[data-tw-symbol]').forEach((btn) => {
    btn.addEventListener('click', () => selectTaiwanStock(btn.dataset.twSymbol, switchTabFn));
  });
  document.getElementById('btnTwCustomLookup')?.addEventListener('click', () => {
    const v = (document.getElementById('twCustomSymbolInput')?.value || '').trim().toUpperCase();
    if (v) selectTaiwanStock(v, switchTabFn);
  });
  document.querySelectorAll('[data-tw-interval]').forEach((btn) => {
    btn.addEventListener('click', () => {
      currentTwInterval = btn.dataset.twInterval;
      document.querySelectorAll('[data-tw-interval]').forEach((b) => {
        b.className = b.dataset.twInterval === currentTwInterval ? 'btn btn-rose btn-sm' : 'btn btn-sm';
      });
      setText('twChartTimeframeBadge', currentTwInterval);
      loadTwChartData();
    });
  });

  document.getElementById('btnTwModeSimple')?.addEventListener('click', () => {
    document.getElementById('twProInstitutionalBox')?.classList.add('hidden');
    document.getElementById('yuantaOrderBookRows')?.classList.add('hidden');
  });
  document.getElementById('btnTwModePro')?.addEventListener('click', () => {
    document.getElementById('twProInstitutionalBox')?.classList.remove('hidden');
    document.getElementById('yuantaOrderBookRows')?.classList.remove('hidden');
  });
  document.getElementById('btnTwLotWhole')?.addEventListener('click', () => {
    currentTwLotMode = 'WHOLE';
    updateTwLotEstimate();
  });
  document.getElementById('btnTwLotOdd')?.addEventListener('click', () => {
    currentTwLotMode = 'ODD';
    updateTwLotEstimate();
  });

  document.getElementById('btnReportHtml')?.addEventListener('click', () => {
    document.getElementById('taiwanReportHtmlContainer')?.classList.remove('hidden');
    document.getElementById('taiwanReportView')?.classList.add('hidden');
  });
  document.getElementById('btnReportRaw')?.addEventListener('click', () => {
    document.getElementById('taiwanReportHtmlContainer')?.classList.add('hidden');
    document.getElementById('taiwanReportView')?.classList.remove('hidden');
  });
}

export function refreshTaiwanIfNeeded(switchTabFn) {
  if (!twUniverseLoaded) {
    filterTwUniverse('ALL', false, switchTabFn);
    loadTaiwanHeatmap(switchTabFn);
  }
  fetchTaiwanMarket();
  fetchTaiwanReport();
}
