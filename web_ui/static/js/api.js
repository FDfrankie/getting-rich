// Shared authenticated API client + safe DOM utilities (textContent & createElement only).

let cachedCsrfToken = null;
let sessionPromise = null;

export function setText(id, value) {
  const el = document.getElementById(id);
  if (el) {
    el.textContent = value === null || value === undefined ? 'N/A' : String(value);
  }
}

export function clearEl(node) {
  if (node) {
    node.replaceChildren();
  }
}

export function createEl(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined && options.text !== null) node.textContent = String(options.text);
  if (options.type) node.type = options.type;
  if (options.value !== undefined) node.value = String(options.value);
  if (options.title) node.title = String(options.title);
  if (options.dataset) {
    Object.entries(options.dataset).forEach(([k, v]) => {
      node.dataset[k] = String(v);
    });
  }
  if (options.attrs) {
    Object.entries(options.attrs).forEach(([k, v]) => {
      node.setAttribute(k, String(v));
    });
  }
  children.forEach((child) => {
    if (child === null || child === undefined) return;
    if (typeof child === 'string' || typeof child === 'number') {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  });
  return node;
}

export function showToast(message) {
  let banner = document.getElementById('toastBanner');
  if (!banner) {
    banner = createEl('div', { attrs: { id: 'toastBanner' }, className: 'toast-banner' });
    document.body.appendChild(banner);
  }
  banner.textContent = String(message || '');
  banner.classList.remove('hidden');
  window.clearTimeout(banner._hideTimer);
  banner._hideTimer = window.setTimeout(() => {
    banner.classList.add('hidden');
  }, 4500);
}

export async function ensureSession(forceRefresh = false) {
  if (!forceRefresh && cachedCsrfToken) {
    return cachedCsrfToken;
  }
  if (!forceRefresh && sessionPromise) {
    return sessionPromise;
  }
  sessionPromise = (async () => {
    try {
      if (!forceRefresh) {
        const meResp = await fetch('/api/auth/me', {
          method: 'GET',
          cache: 'no-store',
          credentials: 'same-origin',
        });
        if (meResp.ok) {
          const meData = await meResp.json();
          if (meData.authenticated && meData.csrf_token) {
            cachedCsrfToken = meData.csrf_token;
            return cachedCsrfToken;
          }
        }
      }
      const sessResp = await fetch('/api/auth/session', {
        method: 'POST',
        cache: 'no-store',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const sessData = await sessResp.json();
      if (!sessResp.ok || !sessData.csrf_token) {
        throw new Error(sessData?.error?.message || `AUTH_SESSION_FAILED_${sessResp.status}`);
      }
      cachedCsrfToken = sessData.csrf_token;
      return cachedCsrfToken;
    } finally {
      sessionPromise = null;
    }
  })();
  return sessionPromise;
}

export async function apiGet(url) {
  const response = await fetch(url, {
    method: 'GET',
    cache: 'no-store',
    credentials: 'same-origin',
  });
  const text = await response.text();
  let data = null;
  if (text.trim()) {
    try {
      data = JSON.parse(text);
    } catch (_) {
      throw new Error(`NON_JSON_RESPONSE http=${response.status} endpoint=${url}`);
    }
  }
  if (!data) {
    throw new Error(`EMPTY_RESPONSE http=${response.status} endpoint=${url}`);
  }
  if (!response.ok) {
    const errMsg = data?.error?.message || data?.safe_error || data?.error || `HTTP_${response.status}`;
    const err = new Error(errMsg);
    err.status = response.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export async function apiPost(url, payload = {}) {
  let csrf = await ensureSession(false);
  const doReq = async (token) => {
    const resp = await fetch(url, {
      method: 'POST',
      cache: 'no-store',
      credentials: 'same-origin',
      headers: {
        'Content-Type': 'application/json',
        'X-CSRF-Token': token || '',
      },
      body: JSON.stringify(payload ?? {}),
    });
    const text = await resp.text();
    let data = {};
    if (text.trim()) {
      try {
        data = JSON.parse(text);
      } catch (_) {
        data = { ok: false, error: { code: 'NON_JSON', message: text.slice(0, 200) } };
      }
    }
    return { resp, data };
  };

  let { resp, data } = await doReq(csrf);
  if (resp.status === 401 || resp.status === 403) {
    csrf = await ensureSession(true);
    ({ resp, data } = await doReq(csrf));
  }
  if (!resp.ok) {
    const err = new Error(data?.error?.message || data?.message || `HTTP_${resp.status}`);
    err.status = resp.status;
    err.payload = data;
    throw err;
  }
  return data;
}

export function drawCandlestickCanvas(canvas, candles, overlay = {}, options = {}) {
  if (!canvas || !Array.isArray(candles) || candles.length === 0) return;
  const rect = canvas.parentElement ? canvas.parentElement.getBoundingClientRect() : { width: 800, height: 360 };
  const width = Math.max(300, Math.floor(rect.width || 800));
  const height = Math.max(240, Math.floor(rect.height || 360));
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.fillStyle = '#050914';
  ctx.fillRect(0, 0, width, height);

  const visible = candles.slice(-90);
  const padL = 12;
  const padR = 56;
  const padT = 16;
  const padB = 26;
  const plotW = Math.max(50, width - padL - padR);
  const plotH = Math.max(50, height - padT - padB);

  let minP = Infinity;
  let maxP = -Infinity;
  visible.forEach((c) => {
    minP = Math.min(minP, Number(c.low));
    maxP = Math.max(maxP, Number(c.high));
  });
  if (!Number.isFinite(minP) || !Number.isFinite(maxP) || maxP <= minP) {
    minP = Number(visible[0].close || 1) * 0.99;
    maxP = Number(visible[0].close || 1) * 1.01;
  }
  const rangeP = maxP - minP;
  const yFor = (p) => padT + ((maxP - p) / rangeP) * plotH;

  ctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(width - padR, y);
    ctx.stroke();
    const labelPrice = maxP - (rangeP * i) / 4;
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px monospace';
    ctx.fillText(labelPrice.toFixed(2), width - padR + 4, y + 3);
  }

  const upColor = options.twColors ? '#ef4444' : '#10b981';
  const downColor = options.twColors ? '#10b981' : '#f43f5e';
  const stepX = plotW / visible.length;
  const bodyW = Math.max(2, Math.floor(stepX * 0.6));

  visible.forEach((c, idx) => {
    const xCenter = padL + idx * stepX + stepX * 0.5;
    const isUp = Number(c.close) >= Number(c.open);
    const col = isUp ? upColor : downColor;
    ctx.strokeStyle = col;
    ctx.fillStyle = col;

    ctx.beginPath();
    ctx.moveTo(xCenter, yFor(Number(c.high)));
    ctx.lineTo(xCenter, yFor(Number(c.low)));
    ctx.stroke();

    const yOpen = yFor(Number(c.open));
    const yClose = yFor(Number(c.close));
    const topY = Math.min(yOpen, yClose);
    const h = Math.max(1.5, Math.abs(yClose - yOpen));
    ctx.fillRect(xCenter - bodyW / 2, topY, bodyW, h);
  });

  const drawOverlayLine = (pts, color) => {
    if (!Array.isArray(pts) || pts.length === 0) return;
    const tail = pts.slice(-visible.length);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    tail.forEach((pt, idx) => {
      const x = padL + idx * stepX + stepX * 0.5;
      const y = yFor(Number(pt.value));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  drawOverlayLine(overlay?.ma5, '#facc15');
  drawOverlayLine(overlay?.ma20, '#38bdf8');
  drawOverlayLine(overlay?.ma60, '#c084fc');
}

export function showAuthModal() {
  const modal = document.getElementById("authModal");
  if (!modal) return;
  modal.classList.remove("hidden");
  const input = document.getElementById("authTokenInput");
  const errEl = document.getElementById("authModalError");
  const submitBtn = document.getElementById("authModalSubmit");
  const cancelBtn = document.getElementById("authModalCancel");
  if (errEl) { errEl.textContent = ""; errEl.classList.add("hidden"); }
  if (cancelBtn && !cancelBtn.dataset.bound) {
    cancelBtn.dataset.bound = "1";
    cancelBtn.addEventListener("click", () => modal.classList.add("hidden"));
  }
  if (submitBtn && !submitBtn.dataset.bound) {
    submitBtn.dataset.bound = "1";
    submitBtn.addEventListener("click", async () => {
      const token = input ? input.value.trim() : "";
      if (!token) return;
      try {
        const res = await fetch("/api/auth/session", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ token }),
          credentials: "same-origin",
        });
        if (res.ok) {
          try {
            const sessData = await res.json();
            if (sessData && sessData.csrf_token) {
              cachedCsrfToken = sessData.csrf_token;
            }
          } catch (_) {}
          modal.classList.add("hidden");
          if (input) input.value = "";
          window.dispatchEvent(new CustomEvent("ag:authenticated"));
        } else if (errEl) {
          errEl.textContent = "Token 驗證失敗";
          errEl.classList.remove("hidden");
        }
      } catch (e) {
        if (errEl) {
          errEl.textContent = "連線失敗";
          errEl.classList.remove("hidden");
        }
      }
    });
  }
}
