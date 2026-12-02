/**
 * Modal de Configuração e Troca de Conta MetaTrader 5 (Exness)
 * Integra com GET /api/broker/config, POST /api/broker/test e POST /api/broker/save.
 */

import { fetchBinanceBalanceAuto, fetchBinanceHealth } from "./terminal.js";
import { csrfHeaders, escapeHtml, showToast } from "./utils.js";

let _isDemoSelected = true;

function getOverlay() {
  return document.getElementById("brokerModalOverlay");
}

function setEnvToggle(isDemo) {
  _isDemoSelected = Boolean(isDemo);
  const btnDemo = document.getElementById("btnBrokerEnvDemo");
  const btnReal = document.getElementById("btnBrokerEnvReal");
  if (btnDemo) btnDemo.classList.toggle("active", _isDemoSelected);
  if (btnReal) btnReal.classList.toggle("active", !_isDemoSelected);
}

function getSelectedTradingMode() {
  const checked = document.querySelector('input[name="brokerTradingMode"]:checked');
  return checked ? checked.value : "demo";
}

function setSelectedTradingMode(mode) {
  const clean = mode === "live" ? "live" : mode === "paper" ? "paper" : "demo";
  const radio = document.querySelector(`input[name="brokerTradingMode"][value="${clean}"]`);
  if (radio) radio.checked = true;
  if (clean === "demo") setEnvToggle(true);
  if (clean === "live") setEnvToggle(false);
}

function updateTopbarBrokerButton(cfg, connected = null) {
  const dot = document.getElementById("binanceBadgeDot");
  const text = document.getElementById("binanceBtnText");
  if (!cfg) return;

  if (text) {
    if (cfg.has_credentials && cfg.server) {
      const tag = cfg.is_demo ? "DEMO" : "REAL";
      text.textContent = `MT5 ${tag}`;
    } else {
      text.textContent = "Corretora MT5";
    }
  }
  if (dot) {
    dot.classList.remove("connected", "testnet");
    if (connected === true) {
      dot.classList.add(cfg.is_demo ? "testnet" : "connected");
    } else if (cfg.has_credentials) {
      dot.classList.add(cfg.is_demo ? "testnet" : "connected");
    }
  }
}

function renderBanner(cfg) {
  const banner = document.getElementById("brokerStatusBanner");
  const icon = document.getElementById("brokerBannerIcon");
  const title = document.getElementById("brokerBannerTitle");
  const desc = document.getElementById("brokerBannerDesc");
  if (!banner || !cfg) return;

  banner.classList.remove("connected", "testnet", "disconnected");
  if (cfg.has_credentials) {
    banner.classList.add(cfg.is_demo ? "testnet" : "connected");
    if (icon) icon.textContent = cfg.is_demo ? "🧪" : "💎";
    if (title) {
      title.textContent = `Conta configurada: ${cfg.login} • ${cfg.server} (${cfg.is_demo ? "DEMO" : "REAL"})`;
    }
    if (desc) {
      desc.textContent = `Modo: ${String(cfg.trading_mode || "demo").toUpperCase()} • Lote padrão: ${cfg.default_lot || 0.01}. Altere os campos abaixo para trocar de conta.`;
    }
  } else {
    banner.classList.add("disconnected");
    if (icon) icon.textContent = "🔌";
    if (title) title.textContent = "Nenhuma conta MetaTrader 5 configurada";
    if (desc) desc.textContent = "Preencha Login, Senha de negociação e Servidor da Exness para conectar.";
  }
}

function renderTestResult(res) {
  const box = document.getElementById("brokerTestResultBox");
  const title = document.getElementById("brokerTestResultTitle");
  const msg = document.getElementById("brokerTestResultMsg");
  const grid = document.getElementById("brokerTestResultGrid");
  if (!box || !res) return;

  const ok = Boolean(res.success && res.connected);
  box.style.display = "flex";
  box.classList.toggle("error", !ok);

  if (title) {
    title.textContent = ok
      ? `✅ Conectado à ${res.broker || "MT5"} (${res.account_type || (res.is_demo ? "DEMO" : "REAL")})`
      : "❌ Falha na conexão com o MetaTrader 5";
  }
  if (msg) {
    msg.textContent = res.message || (ok ? "Conexão validada com sucesso." : "Verifique Login, Senha, Servidor e se o MT5 está aberto.");
  }
  if (grid) {
    if (ok) {
      const bal = Number(res.balance || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      const eq = Number(res.equity || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
      const algo = res.trade_allowed ? "Liberado ✅" : "Bloqueado ❌";
      grid.innerHTML = `
        <div class="test-balance-item"><span class="asset-name">Servidor</span><span class="asset-val">${escapeHtml(res.server || "--")}</span></div>
        <div class="test-balance-item"><span class="asset-name">Saldo</span><span class="asset-val">${escapeHtml(res.currency || "USD")} ${escapeHtml(bal)}</span></div>
        <div class="test-balance-item"><span class="asset-name">Equity</span><span class="asset-val">${escapeHtml(res.currency || "USD")} ${escapeHtml(eq)}</span></div>
        <div class="test-balance-item"><span class="asset-name">Algo Trading</span><span class="asset-val">${algo}</span></div>
      `;
    } else {
      grid.innerHTML = "";
    }
  }
}

export async function loadBrokerConfig() {
  try {
    const res = await fetch("/api/broker/config");
    if (!res.ok) return null;
    const cfg = await res.json();

    const loginInp = document.getElementById("brokerLoginInput");
    const pwdInp = document.getElementById("brokerPasswordInput");
    const pwdHint = document.getElementById("brokerPasswordHint");
    const srvInp = document.getElementById("brokerServerInput");
    const sufInp = document.getElementById("brokerSuffixInput");
    const lotInp = document.getElementById("brokerLotInput");
    const pathInp = document.getElementById("brokerTerminalPathInput");

    if (loginInp) loginInp.value = cfg.login || "";
    if (pwdInp) {
      pwdInp.value = "";
      pwdInp.placeholder = cfg.password_masked
        ? `Senha salva (${cfg.password_masked}) — digite nova para trocar`
        : "Senha de negociação da conta MT5";
    }
    if (pwdHint) {
      pwdHint.textContent = cfg.password_masked ? "Deixe vazio p/ manter atual" : "Obrigatória";
    }
    if (srvInp) srvInp.value = cfg.server || "";
    if (sufInp) sufInp.value = cfg.symbol_suffix || "";
    if (lotInp) lotInp.value = String(cfg.default_lot || 0.01);
    if (pathInp) pathInp.value = cfg.terminal_path || "";

    setEnvToggle(cfg.is_demo !== false);
    setSelectedTradingMode(cfg.trading_mode || "demo");
    renderBanner(cfg);
    updateTopbarBrokerButton(cfg);
    return cfg;
  } catch (_) {
    return null;
  }
}

export async function openBrokerModal() {
  const overlay = getOverlay();
  if (!overlay) return;
  const resultBox = document.getElementById("brokerTestResultBox");
  if (resultBox) resultBox.style.display = "none";
  overlay.classList.add("active");
  await loadBrokerConfig();
}

export function closeBrokerModal() {
  const overlay = getOverlay();
  if (overlay) overlay.classList.remove("active");
}

function collectPayload() {
  const login = (document.getElementById("brokerLoginInput")?.value || "").trim();
  const password = (document.getElementById("brokerPasswordInput")?.value || "").trim();
  const server = (document.getElementById("brokerServerInput")?.value || "").trim();
  const symbol_suffix = (document.getElementById("brokerSuffixInput")?.value || "").trim();
  const terminal_path = (document.getElementById("brokerTerminalPathInput")?.value || "").trim();
  const lotRaw = parseFloat(document.getElementById("brokerLotInput")?.value || "0.01");
  const default_lot = Number.isFinite(lotRaw) && lotRaw > 0 ? Math.min(50, Math.max(0.01, lotRaw)) : 0.01;
  const trading_mode = getSelectedTradingMode();
  const is_demo = trading_mode === "demo" ? true : trading_mode === "live" ? false : _isDemoSelected;
  return { login, password, server, is_demo, trading_mode, default_lot, terminal_path, symbol_suffix };
}

async function handleTestConnection() {
  const btn = document.getElementById("btnTestBrokerConn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "⏳ Testando...";
  }
  try {
    const p = collectPayload();
    const body = {
      login: p.login || null,
      password: p.password || null,
      server: p.server || null,
      terminal_path: p.terminal_path || null,
    };
    const res = await fetch("/api/broker/test", {
      method: "POST",
      headers: csrfHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(body),
    });
    const data = await res.json();
    renderTestResult(data);
    if (data.success && data.connected) {
      showToast("✅ Conexão com MetaTrader 5 validada!", "success");
    } else {
      showToast(data.message || "Falha ao conectar no MT5.", "error");
    }
  } catch (err) {
    showToast(`Erro ao testar conexão MT5: ${err}`, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "🩺 Testar Conexão";
    }
  }
}

async function handleSaveConfig() {
  const btn = document.getElementById("btnSaveBrokerConfig");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "⏳ Salvando...";
  }
  try {
    const payload = collectPayload();
    const res = await fetch("/api/broker/save", {
      method: "POST",
      headers: csrfHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      const detail = data?.detail || "Não foi possível salvar as credenciais MT5.";
      showToast(`Erro: ${detail}`, "error");
      return;
    }

    if (data.test_result) {
      renderTestResult(data.test_result);
    }
    const updatedCfg = await loadBrokerConfig();
    if (updatedCfg && data.test_result) {
      updateTopbarBrokerButton(updatedCfg, Boolean(data.test_result.connected));
    }
    fetchBinanceHealth(true);
    fetchBinanceBalanceAuto(true);

    if (data.test_result && data.test_result.connected) {
      showToast(`✅ ${data.message || "Conta MT5 salva e conectada!"}`, "success");
    } else {
      showToast(data.message || "Credenciais salvas. Verifique o resultado do teste.", "warning");
    }
  } catch (err) {
    showToast(`Erro ao salvar configuração MT5: ${err}`, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = "💾 Salvar e Conectar";
    }
  }
}

export function initBrokerModal() {
  const on = (id, evt, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener(evt, fn);
  };

  on("btnCloseBrokerModal", "click", closeBrokerModal);
  on("btnCancelBrokerModal", "click", closeBrokerModal);
  on("btnTestBrokerConn", "click", handleTestConnection);
  on("btnSaveBrokerConfig", "click", handleSaveConfig);

  const overlay = getOverlay();
  if (overlay) {
    overlay.addEventListener("click", (e) => {
      if (e.target === overlay) closeBrokerModal();
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && overlay && overlay.classList.contains("active")) {
      closeBrokerModal();
    }
  });

  on("btnBrokerEnvDemo", "click", () => {
    setEnvToggle(true);
    if (getSelectedTradingMode() === "live") setSelectedTradingMode("demo");
  });
  on("btnBrokerEnvReal", "click", () => {
    setEnvToggle(false);
    if (getSelectedTradingMode() === "demo") setSelectedTradingMode("live");
  });

  document.querySelectorAll('input[name="brokerTradingMode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      if (radio.value === "demo") setEnvToggle(true);
      if (radio.value === "live") setEnvToggle(false);
    });
  });

  on("btnToggleBrokerPwd", "click", () => {
    const inp = document.getElementById("brokerPasswordInput");
    const btn = document.getElementById("btnToggleBrokerPwd");
    if (!inp || !btn) return;
    const showing = inp.type === "text";
    inp.type = showing ? "password" : "text";
    btn.textContent = showing ? "Mostrar" : "Ocultar";
  });

  document.querySelectorAll("[data-broker-lot]").forEach((b) => {
    b.addEventListener("click", () => {
      const lotInp = document.getElementById("brokerLotInput");
      if (lotInp) lotInp.value = b.dataset.brokerLot || "0.01";
    });
  });

  loadBrokerConfig();
}
