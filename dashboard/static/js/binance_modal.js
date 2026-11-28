/**
 * Controlador do Modal de Conexão com Corretora Internacional MetaTrader 5 (FyNex Quant AI)
 * Consome `/api/broker/config`, `/api/broker/save` e `/api/broker/test`.
 */

import { apiGet, apiPost } from "./api.js";
import { hooks } from "./state.js";
import { escapeHtml, showToast } from "./utils.js";

let currentSelectedIsDemo = true;
let presetsBound = false;

export function updateBinanceStatusUI(broker) {
  const btnText = document.getElementById("binanceBtnText");
  const badgeDot = document.getElementById("binanceBadgeDot");
  const tag = document.getElementById("binanceStatusTag");

  if (!btnText || !badgeDot) return;

  const hasCreds = Boolean(broker && (broker.has_credentials || broker.has_keys));
  const isDemo = Boolean(broker && (broker.is_demo !== undefined ? broker.is_demo : broker.testnet));
  const modeUpper = ((broker && broker.trading_mode) || "paper").toUpperCase();

  if (hasCreds) {
    if (isDemo) {
      btnText.textContent = "MT5 Demo";
      badgeDot.className = "binance-badge-dot testnet";
      if (tag) {
        tag.textContent = `MT5 Demo (${modeUpper})`;
        tag.className = "binance-status-tag testnet";
      }
    } else {
      btnText.textContent = "MT5 Conectada";
      badgeDot.className = "binance-badge-dot connected";
      if (tag) {
        tag.textContent = `MT5 Real (${modeUpper})`;
        tag.className = "binance-status-tag connected";
      }
    }
  } else {
    btnText.textContent = "Corretora MT5";
    badgeDot.className = "binance-badge-dot";
    if (tag) {
      tag.textContent = "Desconectada";
      tag.className = "binance-status-tag disconnected";
    }
  }
}

export async function openBinanceModal() {
  const modal = document.getElementById("binanceModalOverlay");
  if (modal) {
    modal.classList.add("active");
    bindBrokerPresetButtons();
    await loadBrokerModalData();
  }
}

export function closeBinanceModal() {
  const modal = document.getElementById("binanceModalOverlay");
  if (modal) modal.classList.remove("active");
}

export function closeBinanceModalOnOutsideClick(e) {
  if (e.target && e.target.id === "binanceModalOverlay") {
    closeBinanceModal();
  }
}

export function selectEnvironment(isDemo) {
  currentSelectedIsDemo = Boolean(isDemo);
  const btnDemo = document.getElementById("segTestnet");
  const btnLive = document.getElementById("segLive");
  if (btnDemo && btnLive) {
    btnDemo.classList.toggle("active", currentSelectedIsDemo);
    btnLive.classList.toggle("active", !currentSelectedIsDemo);
  }

  const checked = document.querySelector('input[name="tradingMode"]:checked');
  if (
    checked &&
    ((checked.value === "testnet" && !currentSelectedIsDemo) || (checked.value === "live" && currentSelectedIsDemo))
  ) {
    const paper = document.getElementById("modePaper");
    if (paper) paper.checked = true;
  }
}

export function bindTradingModeListener() {
  document.addEventListener("change", (e) => {
    if (e.target && e.target.name === "tradingMode") {
      if (e.target.value === "testnet") selectEnvironment(true);
      if (e.target.value === "live") selectEnvironment(false);
    }
  });
}

function bindBrokerPresetButtons() {
  if (presetsBound) return;
  presetsBound = true;
  document.querySelectorAll("#mt5BrokerPresets [data-mt5-server]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const srv = document.getElementById("inputMt5Server");
      if (srv) {
        srv.value = btn.dataset.mt5Server || "";
        selectEnvironment(true);
        showToast(`🌐 Servidor selecionado: ${srv.value}`, "info");
      }
    });
  });
}

export async function pasteApiKey() {
  try {
    const text = await navigator.clipboard.readText();
    const inp = document.getElementById("inputApiKey");
    if (text && inp) {
      inp.value = text.trim();
      showToast("📋 Login MT5 colado da área de transferência.", "info");
    }
  } catch (_) {
    showToast("Não foi possível ler a área de transferência. Cole manualmente com Ctrl+V.", "error");
  }
}

export function toggleSecretVisibility() {
  const secretInput = document.getElementById("inputApiSecret");
  const btn = document.getElementById("btnToggleSecret");
  if (!secretInput || !btn) return;
  if (secretInput.type === "password") {
    secretInput.type = "text";
    btn.textContent = "🔒";
  } else {
    secretInput.type = "password";
    btn.textContent = "👁️";
  }
}

export function setQuickAmount(val) {
  const amountInput = document.getElementById("inputTradeAmount");
  if (amountInput) amountInput.value = Number(val).toFixed(2);
}

async function loadBrokerModalData() {
  const resultBox = document.getElementById("testResultBox");
  if (resultBox) {
    resultBox.style.display = "none";
    resultBox.innerHTML = "";
  }

  try {
    const cfg = await apiGet("/api/broker/config");

    selectEnvironment(Boolean(cfg.is_demo));

    const modeVal = cfg.trading_mode === "demo" ? "testnet" : cfg.trading_mode || "paper";
    const modeRadio = document.querySelector(`input[name="tradingMode"][value="${modeVal}"]`);
    if (modeRadio) modeRadio.checked = true;

    const loginInp = document.getElementById("inputApiKey");
    const pwdInp = document.getElementById("inputApiSecret");
    const srvInp = document.getElementById("inputMt5Server");
    const termInp = document.getElementById("inputMt5TerminalPath");
    const lotInp = document.getElementById("inputTradeAmount");

    if (loginInp) loginInp.value = cfg.login || "";
    if (pwdInp) pwdInp.value = "";
    if (srvInp) srvInp.value = cfg.server || "";
    if (termInp) termInp.value = cfg.terminal_path || "";
    if (lotInp) lotInp.value = Number(cfg.default_lot || 0.01).toFixed(2);

    const loginHint = document.getElementById("apiKeyStatusHint");
    const pwdHint = document.getElementById("apiSecretStatusHint");
    if (cfg.has_credentials) {
      if (loginHint) {
        loginHint.textContent = `✓ Conta #${cfg.login}`;
        loginHint.className = "label-hint saved";
      }
      if (pwdHint) {
        pwdHint.textContent = "✓ Senha salva (deixe vazio p/ manter)";
        pwdHint.className = "label-hint saved";
      }
      if (pwdInp) pwdInp.placeholder = "•••••••••••••••• (mantém senha salva)";
      updateModalBanner(
        cfg.is_demo ? "testnet" : "connected",
        cfg.is_demo ? "🧪" : "✅",
        cfg.is_demo ? `Conta Demo MT5 Configurada (${cfg.server})` : `Conta Real MT5 Configurada (${cfg.server})`,
        `Conta #${cfg.login} • Modo: ${String(cfg.trading_mode || "demo").toUpperCase()} • Lote padrão: ${Number(cfg.default_lot || 0.01).toFixed(2)}`
      );
    } else {
      if (loginHint) loginHint.textContent = "";
      if (pwdHint) pwdHint.textContent = "";
      if (pwdInp) pwdInp.placeholder = "Senha da conta MT5";
      updateModalBanner(
        "disconnected",
        "🌐",
        "Nenhuma Conta MT5 Conectada",
        "Informe Login, Senha e Servidor da sua conta Demo ou Real gratuita no MetaTrader 5."
      );
    }
  } catch (e) {
    console.error("Erro ao carregar config MT5:", e);
  }
}

function updateModalBanner(stateClass, icon, title, desc) {
  const banner = document.getElementById("modalConnectionBanner");
  const iconEl = document.getElementById("modalBannerIcon");
  const titleEl = document.getElementById("modalBannerTitle");
  const descEl = document.getElementById("modalBannerDesc");
  if (!banner) return;
  banner.className = `binance-status-banner ${stateClass}`;
  if (iconEl) iconEl.textContent = icon;
  if (titleEl) titleEl.textContent = title;
  if (descEl) descEl.textContent = desc;
}

function renderTestResult(res) {
  const box = document.getElementById("testResultBox");
  if (!box) return;
  box.style.display = "block";

  if (res && res.success) {
    const typeLabel = res.account_type === "REAL" ? "CONTA REAL" : "CONTA DEMO GRÁTIS";
    box.className = "test-result-box success";
    box.innerHTML = `
      <div class="test-res-header">
        <strong>✅ ${escapeHtml(res.broker || "MetaTrader 5")} (${escapeHtml(typeLabel)})</strong>
        <span class="test-perm-badge">${escapeHtml(String(res.latency_ms || 0))} ms</span>
      </div>
      <div class="test-res-msg">${escapeHtml(res.message || "Conexão MT5 validada com sucesso!")}</div>
      <div class="test-balances-grid">
        <div class="bal-chip"><span class="bal-asset">Saldo</span><span class="bal-val">${escapeHtml(res.currency || "USD")} ${Number(res.balance || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</span></div>
        <div class="bal-chip"><span class="bal-asset">Equity</span><span class="bal-val">${escapeHtml(res.currency || "USD")} ${Number(res.equity || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</span></div>
        <div class="bal-chip"><span class="bal-asset">Alavancagem</span><span class="bal-val">1:${escapeHtml(String(res.leverage || 0))}</span></div>
        <div class="bal-chip"><span class="bal-asset">Ativos</span><span class="bal-val">${escapeHtml(String(res.symbols_count || 0))} pares</span></div>
      </div>
    `;
  } else {
    box.className = "test-result-box error";
    box.innerHTML = `
      <div class="test-res-header">
        <strong>❌ Falha ao conectar ao MetaTrader 5</strong>
      </div>
      <div class="test-res-msg">${escapeHtml((res && res.message) || "Verifique se o terminal MetaTrader 5 está aberto no Windows.")}</div>
    `;
  }
}

export async function testBinanceConnectionModal() {
  const spinner = document.getElementById("modalTestSpinner");
  const btnText = document.getElementById("btnModalTestText");
  const btn = document.getElementById("btnModalTest");

  if (spinner) spinner.style.display = "inline-block";
  if (btnText) btnText.textContent = "Testando MT5...";
  if (btn) btn.disabled = true;

  try {
    const login = (document.getElementById("inputApiKey")?.value || "").trim() || null;
    const password = (document.getElementById("inputApiSecret")?.value || "").trim() || null;
    const server = (document.getElementById("inputMt5Server")?.value || "").trim() || null;
    const terminalPath = (document.getElementById("inputMt5TerminalPath")?.value || "").trim() || null;

    const data = await apiPost("/api/broker/test", {
      login,
      password,
      server,
      terminal_path: terminalPath,
    });
    renderTestResult(data);
    if (data.success) {
      showToast("✅ Conexão MetaTrader 5 validada com sucesso!", "success");
    } else {
      showToast(data.message || "Falha ao conectar no MT5.", "error");
    }
  } catch (e) {
    renderTestResult({ success: false, message: e.message || `Erro ao testar MT5: ${e}` });
    showToast("Erro ao testar conexão MT5.", "error");
  } finally {
    if (spinner) spinner.style.display = "none";
    if (btnText) btnText.textContent = "🔍 Testar Conexão MT5";
    if (btn) btn.disabled = false;
  }
}

export async function saveBinanceConnectionModal() {
  const btn = document.getElementById("btnModalSave");
  const btnText = document.getElementById("btnModalSaveText");

  const login = (document.getElementById("inputApiKey")?.value || "").trim();
  const password = (document.getElementById("inputApiSecret")?.value || "").trim();
  const server = (document.getElementById("inputMt5Server")?.value || "").trim();
  const terminalPath = (document.getElementById("inputMt5TerminalPath")?.value || "").trim();
  const defaultLot = parseFloat(document.getElementById("inputTradeAmount")?.value || "0.01") || 0.01;
  const rawMode = document.querySelector('input[name="tradingMode"]:checked')?.value || "paper";
  const tradingMode = rawMode === "testnet" ? "demo" : rawMode;

  if (tradingMode === "live") {
    const ok = confirm(
      "⚠️ ATENÇÃO: Você selecionou o modo MT5 CONTA REAL!\n\n" +
        "Ordens reais serão enviadas na sua corretora MetaTrader 5.\n" +
        "Deseja confirmar e salvar essas configurações?"
    );
    if (!ok) return;
  }

  if (btn) btn.disabled = true;
  if (btnText) btnText.textContent = "⏳ Salvando...";

  try {
    const data = await apiPost("/api/broker/save", {
      login,
      password,
      server,
      is_demo: currentSelectedIsDemo,
      trading_mode: tradingMode,
      default_lot: defaultLot,
      terminal_path: terminalPath,
    });

    showToast(data.message || "Configurações MT5 salvas!", "success");
    if (data.test_result) renderTestResult(data.test_result);
    await loadBrokerModalData();
    if (typeof hooks.onRefreshStatus === "function") await hooks.onRefreshStatus();
  } catch (e) {
    showToast(e.message || `Erro ao salvar configurações MT5: ${e}`, "error");
  } finally {
    if (btn) btn.disabled = false;
    if (btnText) btnText.textContent = "💾 Salvar e Conectar";
  }
}
