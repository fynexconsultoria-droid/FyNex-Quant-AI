/**
 * Cliente HTTP Padronizado com CSRF e Tratamento de Erros (FyNex Quant AI)
 */

import { csrfHeaders } from "./utils.js";

export async function apiGet(url) {
  const res = await fetch(url);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

export async function apiPost(url, body = null) {
  const opts = {
    method: "POST",
    headers: body !== null ? csrfHeaders({ "Content-Type": "application/json" }) : csrfHeaders(),
  };
  if (body !== null) {
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || `HTTP ${res.status}`);
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data;
}
