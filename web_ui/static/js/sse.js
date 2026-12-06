// Server-Sent Events client for /api/events/stream (Last-Event-ID auto-resumed by EventSource).

const listeners = new Map();
const boundEvents = new Set();
let source = null;

export function onSseEvent(eventName, handler) {
  if (!listeners.has(eventName)) {
    listeners.set(eventName, new Set());
  }
  listeners.get(eventName).add(handler);
  if (source && !boundEvents.has(eventName)) {
    boundEvents.add(eventName);
    source.addEventListener(eventName, (ev) => dispatch(eventName, ev));
  }
}

function dispatch(eventName, ev) {
  const set = listeners.get(eventName);
  if (!set || set.size === 0) return;
  let parsed = ev.data;
  try {
    parsed = JSON.parse(ev.data);
  } catch (_) {}
  set.forEach((fn) => {
    try {
      fn(parsed, ev);
    } catch (err) {
      console.error('[SSE listener]', eventName, err);
    }
  });
}

export function connectSSE() {
  if (typeof window === 'undefined' || typeof window.EventSource === 'undefined') {
    return null;
  }
  if (source) {
    return source;
  }
  source = new EventSource('/api/events/stream', { withCredentials: true });
  listeners.forEach((_, eventName) => {
    source.addEventListener(eventName, (ev) => dispatch(eventName, ev));
  });
  source.onerror = () => {
    // EventSource handles exponential retry & Last-Event-ID automatically.
  };
  return source;
}

export function disconnectSSE() {
  if (source) {
    source.close();
    source = null;
  }
}
