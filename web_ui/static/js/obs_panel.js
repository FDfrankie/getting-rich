import { apiGet, clearEl, createEl, setText } from './api.js';

export function updateSubsystemStatusBar(snap, brainConn, sysHealth) {
  const bar = document.getElementById('subsystemStatusBar');
  if (!bar) return;
  clearEl(bar);
  const degraded = Boolean(snap?.context?.degraded);
  const status = snap?.status || 'UNAVAILABLE';
  const pills = [
    ['Bot', sysHealth?.watchdog?.trading_bot || 'UNKNOWN', sysHealth?.watchdog?.trading_bot === 'OK'],
    ['Mode', `${snap?.context?.requested_mode || '?'} -> ${snap?.context?.effective_mode || '?'}`, !degraded],
    ['Market', snap?.market?.data_source || 'N/A', status === 'HEALTHY'],
    ['Account', snap?.connection?.authenticated ? 'AUTH' : (snap?.connection?.error_code || 'LOCAL'), Boolean(snap?.connection?.authenticated)],
    ['Reconcile', snap?.reconciliation?.status || 'UNKNOWN', snap?.reconciliation?.status === 'OK'],
    ['BRAIN Auth', brainConn?.authenticated ? 'OK' : (brainConn?.safe_error_code || 'OFFLINE'), Boolean(brainConn?.authenticated)],
    ['BRAIN Queue', String(brainConn?.queue_depth ?? 0), Boolean(brainConn?.brain_worker_alive)],
  ];
  pills.forEach(([k, v, ok]) => {
    bar.appendChild(
      createEl('span', { className: ok ? 'sub-pill ok' : 'sub-pill warn' }, [
        createEl('strong', { text: `${k}: ` }),
        String(v),
      ])
    );
  });
}

export function renderObservabilityDomains(obs) {
  const container = document.getElementById('obsDomainsGrid');
  if (!container || !obs || !obs.domains) return;
  clearEl(container);
  const order = ['brain', 'models', 'trading', 'taiwan', 'risk', 'execution', 'notifications'];
  order.forEach((key) => {
    const domain = obs.domains[key];
    if (!domain) return;
    const card = createEl('div', { className: 'stat-card' });
    card.appendChild(createEl('div', { className: 'badge mb-2', text: key.toUpperCase() }));
    Object.entries(domain).forEach(([dk, dv]) => {
      if (Array.isArray(dv)) {
        card.appendChild(createEl('div', { className: 'text-xs text-muted mono', text: `${dk}: ${dv.length} items` }));
      } else {
        card.appendChild(createEl('div', { className: 'text-xs text-muted mono', text: `${dk}: ${dv === null ? 'null' : String(dv)}` }));
      }
    });
    container.appendChild(card);
  });
  setText('obsOverallBadge', obs.overall_status || 'UNKNOWN');
}

export async function checkSystemHealthAndObservability() {
  const pill = document.getElementById('headerStatusPill');
  try {
    const d = await apiGet('/api/status');
    if (d && d.status === 'online') {
      const wd = d.watchdog || {};
      const lagKeys = Object.entries(wd)
        .filter(([, v]) => v === 'LAGGING')
        .map(([k]) => k);
      if (lagKeys.length > 0) {
        setText('headerStatus', `系統延遲 (${lagKeys.join(', ')})`);
        if (pill) pill.className = 'status-pill is-warn';
      } else {
        setText('headerStatus', '系統在線 (ONLINE)');
        if (pill) pill.className = 'status-pill';
      }
    } else {
      setText('headerStatus', '連線異常 (OFFLINE)');
      if (pill) pill.className = 'status-pill is-bad';
    }
    return d;
  } catch (_) {
    setText('headerStatus', '核心離線 (OFFLINE)');
    if (pill) pill.className = 'status-pill is-bad';
    return null;
  }
}

export async function refreshObservability() {
  try {
    const res = await apiGet('/api/observability');
    if (res.success && res.data) {
      renderObservabilityDomains(res.data);
    }
  } catch (err) {
    console.error('[OBSERVABILITY]', err);
  }
}
