import { apiGet, ensureSession, setText } from './api.js';
import { fetchAlphas, initBrainPanel } from './brain_panel.js';
import { appendLiveLog, fetchCryptoData, initCryptoPanel, renderTradingSnapshot, startCryptoChartPolling, stopCryptoChartPolling } from './crypto_panel.js';
import { checkSystemHealthAndObservability, refreshObservability, updateSubsystemStatusBar } from './obs_panel.js';
import { connectSSE, onSseEvent } from './sse.js';
import { fetchTaiwanMarket, fetchTaiwanReport, initTaiwanPanel, refreshTaiwanIfNeeded } from './taiwan_panel.js';

let currentTab = 'crypto';
let truthRefreshInFlight = false;

export function switchTab(tabId) {
  currentTab = tabId;
  const tabs = ['crypto', 'taiwan', 'brain', 'cloud', 'guide', 'handbook'];
  tabs.forEach((t) => {
    const content = document.getElementById(`tab-content-${t}`);
    const deskBtn = document.getElementById(`desk-tab-${t}`);
    const mobBtn = document.getElementById(`mob-tab-${t}`);
    if (t === tabId) {
      content?.classList.remove('hidden');
      if (deskBtn) deskBtn.className = 'tab-btn active';
      if (mobBtn) mobBtn.className = 'mob-tab-btn active';
    } else {
      content?.classList.add('hidden');
      if (deskBtn) deskBtn.className = 'tab-btn';
      if (mobBtn) mobBtn.className = 'mob-tab-btn';
    }
  });

  if (tabId === 'crypto') startCryptoChartPolling(() => currentTab === 'crypto');
  else stopCryptoChartPolling();

  refreshCurrentTab();
}

function refreshCurrentTab() {
  if (currentTab === 'crypto') fetchCryptoData();
  if (currentTab === 'taiwan') refreshTaiwanIfNeeded(switchTab);
  if (currentTab === 'brain') fetchAlphas();
  if (currentTab === 'cloud') refreshObservability();
}

async function refreshAllTruthStatus() {
  if (truthRefreshInFlight) return;
  truthRefreshInFlight = true;
  let snap = null;
  let brainConn = null;
  let sysHealth = null;
  try {
    snap = await apiGet('/api/trading/snapshot');
    renderTradingSnapshot(snap);
  } catch (err) {
    ['cryptoEquity', 'cryptoPrice', 'cryptoPosition', 'cryptoPnL'].forEach((id) => setText(id, 'N/A'));
    document.querySelectorAll('[data-opens-position="true"]').forEach((btn) => {
      btn.disabled = true;
    });
    console.error('[TRADING_SNAPSHOT]', err);
  }
  try {
    brainConn = await apiGet('/api/brain/connectivity');
  } catch (_) {}
  sysHealth = await checkSystemHealthAndObservability();
  updateSubsystemStatusBar(snap, brainConn, sysHealth);
  truthRefreshInFlight = false;
}

function wireNavigation() {
  document.querySelectorAll('[data-tab-target]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tabTarget));
  });
  document.getElementById('btnRefreshActiveTab')?.addEventListener('click', () => {
    refreshCurrentTab();
    refreshAllTruthStatus();
    refreshObservability();
  });
  document.getElementById('btnPrintHandbook')?.addEventListener('click', () => {
    const frame = document.getElementById('handbookIframe');
    if (frame && frame.contentWindow) frame.contentWindow.print();
  });
  document.getElementById('btnRefreshObservability')?.addEventListener('click', refreshObservability);
}

window.addEventListener('DOMContentLoaded', async () => {
  wireNavigation();
  initCryptoPanel(() => currentTab === 'crypto');
  initTaiwanPanel(switchTab);
  initBrainPanel();

  onSseEvent('log', (data) => {
    if (data && data.message) appendLiveLog(data.message);
  });
  onSseEvent('crypto.mode', () => fetchCryptoData());
  onSseEvent('crypto.bot', () => fetchCryptoData());
  onSseEvent('taiwan.report', () => fetchTaiwanReport());
  connectSSE();

  try {
    await ensureSession(false);
  } catch (err) {
    console.warn('[AUTH_BOOTSTRAP]', err);
  }

  refreshAllTruthStatus();
  fetchCryptoData();
  fetchTaiwanMarket();
  fetchTaiwanReport();
  fetchAlphas();
  refreshObservability();

  window.setInterval(() => {
    if (currentTab === 'crypto') fetchCryptoData();
    refreshAllTruthStatus();
  }, 4000);
});
