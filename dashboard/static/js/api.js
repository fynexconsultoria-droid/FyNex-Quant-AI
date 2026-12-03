/**
 * Cliente HTTP Padronizado com Timeout, Deduplicação, Backoff e CSRF (FyNex Quant AI v2)
 * Estável em PCs locais e servidores remotos (VPS / Railway / Render)
 */

import { csrfHeaders } from "./utils.js";

const inFlightGets = new Map();
let consecutiveServerFailures = 0;

export function reportServerReachability(ok, reason = "") {
  const banner = document.getElementById("serverReconnectBanner");
  const msgEl = document.getElementById("serverReconnectMsg");

  if (ok) {
    consecutiveServerFailures = 0;
    if (banner) banner.classList.remove("visible");
    return;
  }

  consecutiveServerFailures += 1;
  if (consecutiveServerFailures >= 2 && banner) {
    banner.classList.add("visible");
    if (msgEl) {
      msgEl.textContent = reason
        ? `Conexão instável com o servidor (${reason}) — tentando reconectar automaticamente...`
        : "Conexão instável com o servidor API — tentando reconectar automaticamente...";
    }
  }
}

export function getServerBackoffMs(baseMs = 5000) {
  if (consecutiveServerFailures <= 0) return baseMs;
  const factor = Math.min(6, Math.pow(2, consecutiveServerFailures - 1));
  return Math.min(30000, baseMs * factor);
}

export function resetServerBackoff() {
  consecutiveServerFailures = 0;
  const banner = document.getElementById("serverReconnectBanner");
  if (banner) banner.classList.remove("visible");
}

export async function fetchWithTimeout(url, opts = {}, timeoutMs = 12000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...opts, signal: controller.signal });
    return res;
  } finally {
    clearTimeout(timer);
  }
}

export async function apiGet(url, timeoutMs = 12000) {
  if (inFlightGets.has(url)) {
    return inFlightGets.get(url);
  }
  const promise = (async () => {
    try {
      const res = await fetchWithTimeout(url, {}, timeoutMs);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (res.status >= 502) reportServerReachability(false, `HTTP ${res.status}`);
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      reportServerReachability(true);
      return data;
    } catch (err) {
      if (err && (err.name === "AbortError" || err.name === "TypeError")) {
        reportServerReachability(false, err.name === "AbortError" ? "Timeout" : "Offline");
      }
      throw err;
    } finally {
      inFlightGets.delete(url);
    }
  })();

  inFlightGets.set(url, promise);
  return promise;
}

export async function apiPost(url, body = null, timeoutMs = 20000) {
  const opts = {
    method: "POST",
    headers: body !== null ? csrfHeaders({ "Content-Type": "application/json" }) : csrfHeaders(),
  };
  if (body !== null) {
    opts.body = JSON.stringify(body);
  }
  const res = await fetchWithTimeout(url, opts, timeoutMs);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || `HTTP ${res.status}`);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  reportServerReachability(true);
  return data;
}
