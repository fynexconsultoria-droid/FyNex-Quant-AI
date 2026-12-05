/**
 * Divisão de Contas Estilo Corretora Internacional (Conta Demo / Treino IA vs Conta Real / Live)
 * Gerencia alternância de contas (/demo e /live), tema visual, controle paralelo de robôs,
 * governança de promoção do Modelo Campeão e checklist de prontidão para dinheiro real.
 */

import { setFinanceSource } from "./finance.js";
import { hooks, state } from "./state.js";
import { csrfHeaders, escapeHtml, fmtUsd, isActiveForex, setText, showToast } from "./utils.js";

const STORAGE_KEY = "fynex_active_account";

export function detectInitialAccount() {
  const path = (window.location.pathname || "").toLowerCase();
  if (path === "/live" || path.startsWith("/live/")) return "live";
  if (path === "/demo" || path.startsWith("/demo/")) return "demo";
  const meta = document.querySelector('meta[name="initial-account"]');
  if (meta && (meta.content === "live" || meta.content === "demo")) {
    return meta.content;
  }
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === "live" || saved === "demo") return saved;
  } catch (_) {
    // silencioso
  }
  return "demo";
}

export function applyAccountTheme(account) {
  const acc = account === "live" ? "live" : "demo";
  state.activeAccount = acc;
  document.body.dataset.account = acc;

  document.title =
    acc === "live"
      ? "FyNex Quant AI — CONTA REAL (Dinheiro Real • Binance Spot)"
      : "FyNex Quant AI — CONTA DEMO (Treinamento & Simulação IA)";

  const btnDemo = document.getElementById("btnSwitchDemo");
  const btnLive = document.getElementById("btnSwitchLive");
  if (btnDemo) btnDemo.classList.toggle("active", acc === "demo");
  if (btnLive) btnLive.classList.toggle("active", acc === "live");

  const pill = document.getElementById("accBannerPill");
  const title = document.getElementById("accBannerTitle");
  const desc = document.getElementById("accBannerDesc");
  const btnQuickSwitch = document.getElementById("btnQuickSwitchAccount");

  if (acc === "live") {
    if (pill) {
      pill.textContent = "💎 CONTA REAL (LIVE)";
      pill.className = "acc-banner-pill live";
    }
    if (title) title.textContent = "Ambiente de Operação Real — Binance Spot (Dinheiro Real)";
    if (desc) {
      desc.textContent =
        "Modo Sniper (só alto potencial ≥78 pts) em gráficos 1h+, pesquisa pré-ordem (Bolsas + Notícias), Demo treinando 24/7 e execução automática com notificação imediata de abertura.";
    }
    if (btnQuickSwitch) {
      btnQuickSwitch.textContent = "🧪 Ir para Conta Demo (Treino)";
      btnQuickSwitch.className = "btn btn-secondary";
    }
  } else {
    if (pill) {
      pill.textContent = "🧪 CONTA DEMO • TREINO IA";
      pill.className = "acc-banner-pill demo";
    }
    if (title) title.textContent = "Laboratório de Treinamento & Simulação Realista da IA";
    if (desc) {
      desc.textContent =
        "Simula entradas reais com taxas, slippage, SL/TP e auto-análise de erros. Promova o melhor modelo para a Conta Real quando estiver pronto.";
    }
    if (btnQuickSwitch) {
      btnQuickSwitch.textContent = "💎 Ir para Conta Real →";
      btnQuickSwitch.className = "btn btn-acc-gold";
    }
  }

  // Atualiza títulos sensíveis à conta
  const capTitle = document.getElementById("kpiCapitalTitle");
  if (capTitle) {
    capTitle.textContent = acc === "live" ? "Capital Real (Exness MT5)" : "Patrimônio Simulado (Demo)";
  }
  const finSub = document.getElementById("financeAccountPill");
  if (finSub) {
    finSub.textContent = acc === "live" ? "💎 CONTA REAL (DINHEIRO REAL)" : "🧪 CONTA DEMO (SIMULAÇÃO IA)";
    finSub.className = `acc-banner-pill ${acc}`;
  }
  const xtbSrcBtn = document.querySelector('#financeSourceFilters .fin-pill[data-source="xtb"]');
  if (xtbSrcBtn) {
    xtbSrcBtn.style.display = acc === "live" ? "none" : "";
    if (acc === "live" && xtbSrcBtn.classList.contains("active")) {
      xtbSrcBtn.classList.remove("active");
      const botSrcBtn = document.querySelector('#financeSourceFilters .fin-pill[data-source="bot"]')
        || document.querySelector('#financeSourceFilters .fin-pill[data-source="all"]');
      if (botSrcBtn) {
        botSrcBtn.classList.add("active");
        setFinanceSource(botSrcBtn.dataset.source || "bot");
      }
    }
  }
  const consoleTitle = document.getElementById("consoleLogTitle");
  const activeLogAcc = state.logAccountFilter || acc;
  if (consoleTitle) {
    consoleTitle.textContent =
      activeLogAcc === "live"
        ? "Console Log ao Vivo — Conta Real (logs/trading_bot_live.log)"
        : "Console Log ao Vivo — Conta Demo (logs/trading_bot_demo.log)";
  }
  document.querySelectorAll("#consoleAccountTabs .fin-pill[data-log-acc]").forEach((b) => {
    b.classList.toggle("active", b.dataset.logAcc === activeLogAcc);
  });
}

export async function switchAccount(targetAccount, { pushUrl = true, refresh = true } = {}) {
  const acc = targetAccount === "live" ? "live" : "demo";
  const changed = state.activeAccount !== acc;
  state.logAccountFilter = acc;
  applyAccountTheme(acc);

  try {
    window.localStorage.setItem(STORAGE_KEY, acc);
  } catch (_) {
    // silencioso
  }

  if (pushUrl && window.history && typeof window.history.pushState === "function") {
    const targetPath = acc === "live" ? "/live" : "/demo";
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ account: acc }, "", targetPath);
    }
  }

  if (refresh && typeof hooks.onAccountChange === "function") {
    await hooks.onAccountChange(acc, changed);
  }
  if (changed) {
    showToast(
      acc === "live"
        ? "💎 Alternado para CONTA REAL (Dinheiro Real • Modelo Campeão)."
        : "🧪 Alternado para CONTA DEMO (Laboratório de Treinamento & Simulação IA).",
      acc === "live" ? "warning" : "info"
    );
  }
}

export function syncPromoteButtonLabel(demoModelOverride = null) {
  const btnPromote = document.getElementById("btnPromoteModelToLive");
  if (!btnPromote) return;
  const verSel = document.getElementById("govPromoteVersionSelect");
  const selectedVer = verSel && verSel.value ? String(verSel.value) : "";
  const demoModel = demoModelOverride || (state.accountsOverview && state.accountsOverview.demo && state.accountsOverview.demo.active_model) || null;
  const targetVer = selectedVer || (demoModel && demoModel.version ? String(demoModel.version) : "");
  btnPromote.disabled = !targetVer;
  btnPromote.textContent = targetVer
    ? `🚀 Promover v${targetVer} para Conta Real`
    : "Treine um modelo na Demo primeiro";
}

export function renderAccountsOverview(data) {
  if (!data) return;
  state.accountsOverview = data;

  const demo = data.demo || {};
  const live = data.live || {};
  const policy = data.policy || {};
  const demoModel = demo.active_model || null;
  const liveModel = live.champion_model || null;
  const readiness = live.readiness || {};

  // 1. Sidebar switcher balances & parallel running dots
  const demoDot = document.getElementById("accDotDemo");
  const liveDot = document.getElementById("accDotLive");
  if (demoDot) demoDot.className = `acc-mini-dot demo ${demo.bot_online ? "online" : ""}`;
  if (liveDot) liveDot.className = `acc-mini-dot live ${live.bot_online ? "online" : ""}`;

  const demoDisplayBal =
    state.demoBrokerBalance !== null && state.demoBrokerBalance !== undefined
      ? state.demoBrokerBalance
      : demo.simulated_capital_usd ?? 1000;
  setText("accBalDemo", fmtUsd(demoDisplayBal));
  if (live.is_production_keys && state.liveUsdtFree !== null && state.liveUsdtFree !== undefined) {
    setText("accBalLive", fmtUsd(state.liveUsdtFree));
  } else {
    setText("accBalLive", live.is_production_keys ? "Conectada" : "Sem conta Real");
  }

  setText(
    "parallelDemoStatus",
    demo.bot_online ? `Demo: ON (#${demo.bot_pid})` : "Demo: OFF",
    `parallel-bot-chip ${demo.bot_online ? "text-up" : "dim"}`
  );
  setText(
    "parallelLiveStatus",
    live.bot_online ? `Real: ON (#${live.bot_pid})` : "Real: OFF",
    `parallel-bot-chip ${live.bot_online ? "text-up" : "dim"}`
  );

  // 2. Banner global no topo
  const activeIsLive = state.activeAccount === "live";
  const bannerModel = activeIsLive ? liveModel : demoModel;
  const bannerModelEl = document.getElementById("accBannerModelChip");
  if (bannerModelEl) {
    if (bannerModel) {
      const tag = activeIsLive
        ? live.has_explicit_champion
          ? "🏆 Campeão Real"
          : "⚠️ Fallback Latest"
        : "🧠 Modelo Demo";
      bannerModelEl.textContent = `${tag}: v${bannerModel.version} (${Number(bannerModel.accuracy_pct || 0).toFixed(1)}%)`;
    } else {
      bannerModelEl.textContent = activeIsLive ? "🏆 Sem modelo campeão ainda" : "🧠 Sem modelo treinado";
    }
  }

  const upgradeChip = document.getElementById("accBannerUpgradeBtn");
  if (upgradeChip) {
    if (live.has_newer_demo_model && demoModel) {
      upgradeChip.style.display = "inline-flex";
      upgradeChip.textContent = live.has_explicit_champion
        ? `✨ Promover v${demoModel.version} → Real`
        : `🚀 Promover v${demoModel.version} p/ Conta Real`;
    } else {
      upgradeChip.style.display = "none";
    }
  }

  const pendingBtn = document.getElementById("accBannerPendingBtn");
  const pendingCnt = Number(live.pending_approvals_count || 0);
  if (pendingBtn) {
    if (pendingCnt > 0) {
      pendingBtn.style.display = "inline-flex";
      pendingBtn.textContent = `🔐 ${pendingCnt} ordem(ns) aguardando aprovação`;
    } else {
      pendingBtn.style.display = "none";
    }
  }

  // 3. Card de Governança (Demo -> Ponte -> Real) na área Robô IA
  setText(
    "govDemoBotBadge",
    demo.bot_online ? `🟢 ONLINE (PID ${demo.bot_pid})` : "⚪ OFFLINE",
    `badge ${demo.bot_online ? "model-ver" : "badge-subtle"}`
  );
  setText("govDemoModelVer", demoModel ? `v${demoModel.version} (${String(demoModel.model_type || "ensemble").toUpperCase()})` : "Não treinado");
  setText("govDemoModelAcc", demoModel ? `${Number(demoModel.precision_buy_pct || demoModel.accuracy_pct || 0).toFixed(1)}%` : "--%");
  const dStats = demo.trade_stats || {};
  setText("govDemoWinRate", `${Number(dStats.win_rate || 0).toFixed(1)}% (${dStats.total_trades || 0} tr.)`);
  const dPnl = Number(dStats.total_pnl_usd || 0);
  setText("govDemoPnl", `${dPnl >= 0 ? "+$" : "-$"}${Math.abs(dPnl).toFixed(2)}`, `gov-metric-val ${dPnl >= 0 ? "text-up" : "text-down"}`);

  const btnDemoBot = document.getElementById("btnGovToggleDemoBot");
  if (btnDemoBot) {
    btnDemoBot.textContent = demo.bot_online ? "⏹ Parar Robô Demo" : "▶ Iniciar Robô Demo";
    btnDemoBot.className = demo.bot_online ? "btn btn-danger" : "btn btn-primary";
  }

  // Coluna Central: Ponte de Promoção
  const syncBadge = document.getElementById("govBridgeSyncBadge");
  if (syncBadge) {
    if (!demoModel) {
      syncBadge.textContent = "⏳ Aguardando treino na Demo";
      syncBadge.className = "badge badge-subtle";
    } else if (live.has_newer_demo_model) {
      syncBadge.textContent = live.has_explicit_champion
        ? `✨ Novo modelo v${demoModel.version} pronto!`
        : `🚀 v${demoModel.version} pronto para promoção`;
      syncBadge.className = "xtb-tag";
    } else {
      syncBadge.textContent = `✅ Sincronizado (v${liveModel ? liveModel.version : demoModel.version})`;
      syncBadge.className = "badge model-ver";
    }
  }

  const verSel = document.getElementById("govPromoteVersionSelect");
  if (verSel) {
    const versions = Array.isArray(data.available_versions) ? data.available_versions : [];
    const currentSelected = verSel.value;
    if (!versions.length) {
      verSel.innerHTML = '<option value="">Nenhum modelo em disco</option>';
    } else {
      verSel.innerHTML = versions
        .map((v) => {
          const flags = [];
          if (v.is_demo_latest) flags.push("Mais recente Demo");
          if (v.is_live_champion) flags.push("Atual Campeão Real");
          const suffix = flags.length ? ` — ${flags.join(" • ")}` : "";
          return `<option value="${escapeHtml(v.version)}">v${escapeHtml(v.version)}${escapeHtml(suffix)}</option>`;
        })
        .join("");
      if (currentSelected && versions.some((v) => String(v.version) === String(currentSelected))) {
        verSel.value = currentSelected;
      }
    }
  }

  const autoCheck = document.getElementById("chkAutoPromoteLive");
  if (autoCheck) autoCheck.checked = Boolean(policy.auto_promote_to_live);

  const demoAlwaysChk = document.getElementById("chkDemoAlwaysOn");
  if (demoAlwaysChk && policy.demo_always_on_training !== undefined) {
    demoAlwaysChk.checked = Boolean(policy.demo_always_on_training);
  }
  const liveHighChk = document.getElementById("chkLiveHighPotentialOnly");
  if (liveHighChk && policy.live_high_potential_only !== undefined) {
    liveHighChk.checked = Boolean(policy.live_high_potential_only);
  }
  const liveConfSel = document.getElementById("liveMinConfSelect");
  if (liveConfSel && policy.live_min_confidence_pct) {
    const cv = String(policy.live_min_confidence_pct);
    if (Array.from(liveConfSel.options).some((o) => o.value === cv)) liveConfSel.value = cv;
    liveConfSel.disabled = liveHighChk ? !liveHighChk.checked : false;
  }
  const liveScoreSel = document.getElementById("liveMinScoreSelect");
  if (liveScoreSel && policy.live_min_potential_score) {
    const sv = String(policy.live_min_potential_score);
    if (Array.from(liveScoreSel.options).some((o) => o.value === sv)) liveScoreSel.value = sv;
    liveScoreSel.disabled = liveHighChk ? !liveHighChk.checked : false;
  }
  const microChk = document.getElementById("chkLiveMicroCompound");
  if (microChk && policy.live_micro_compound_enabled !== undefined) {
    microChk.checked = Boolean(policy.live_micro_compound_enabled);
  }
  const allocSel = document.getElementById("liveCompoundPctSelect");
  if (allocSel && policy.live_compound_alloc_pct) {
    const av = String(policy.live_compound_alloc_pct);
    if (Array.from(allocSel.options).some((o) => o.value === av)) allocSel.value = av;
    allocSel.disabled = microChk ? !microChk.checked : false;
  }

  syncPromoteButtonLabel(demoModel);

  // Coluna Direita: Conta Real
  setText(
    "govLiveBotBadge",
    live.bot_online ? `🟢 ONLINE (PID ${live.bot_pid})` : "⚪ OFFLINE",
    `badge ${live.bot_online ? "model-ver" : "badge-subtle"}`
  );
  setText(
    "govLiveModelVer",
    liveModel
      ? `v${liveModel.version}${live.has_explicit_champion ? " 🏆" : " (Fallback)"}`
      : "Nenhum"
  );
  setText("govLiveModelAcc", liveModel ? `${Number(liveModel.precision_buy_pct || liveModel.accuracy_pct || 0).toFixed(1)}%` : "--%");
  const lStats = live.trade_stats || {};
  setText("govLiveWinRate", `${Number(lStats.win_rate || 0).toFixed(1)}% (${lStats.total_trades || 0} tr.)`);
  const lPnl = Number(lStats.total_pnl_usd || 0);
  setText("govLivePnl", `${lPnl >= 0 ? "+$" : "-$"}${Math.abs(lPnl).toFixed(2)}`, `gov-metric-val ${lPnl >= 0 ? "text-up" : "text-down"}`);

  const btnLiveBot = document.getElementById("btnGovToggleLiveBot");
  if (btnLiveBot) {
    btnLiveBot.textContent = live.bot_online ? "⏹ Parar Robô REAL" : "💎 Iniciar Robô REAL";
    btnLiveBot.className = live.bot_online ? "btn btn-danger" : "btn btn-acc-live";
  }

  // Checklist de Prontidão Live
  const checklistEl = document.getElementById("govLiveReadinessList");
  if (checklistEl && Array.isArray(readiness.checks)) {
    checklistEl.innerHTML = readiness.checks
      .map(
        (c) => `
          <div class="readiness-item ${c.ok ? "ok" : "warn"}">
            <span>${c.ok ? "✅" : "⚠️"}</span>
            <div class="readiness-item-text">
              <strong>${escapeHtml(c.label)}</strong>
              <span>${escapeHtml(c.detail)}</span>
            </div>
          </div>
        `
      )
      .join("");
  }

  // Histórico de promoções
  const promoBody = document.getElementById("govPromotionsHistoryBody");
  if (promoBody) {
    const promos = Array.isArray(data.promotions) ? data.promotions : [];
    if (!promos.length) {
      promoBody.innerHTML =
        '<tr><td colspan="6" class="empty-cell">Nenhuma promoção registrada ainda. Treine e valide a IA na Conta Demo e clique em "Promover para Conta Real".</td></tr>';
    } else {
      promoBody.innerHTML = promos
        .map(
          (p) => `
            <tr>
              <td class="dim">${escapeHtml(p.promoted_at || "")}</td>
              <td><strong>${escapeHtml(p.symbol)}</strong> <span class="dim">${escapeHtml(p.timeframe)}</span></td>
              <td><span class="xtb-tag">v${escapeHtml(p.model_version)}</span></td>
              <td class="mono-val text-up">${(Number(p.precision_buy || p.accuracy || 0) * 100).toFixed(1)}%</td>
              <td>${p.promoted_by === "auto" ? "⚡ Auto" : "👤 Manual"}</td>
              <td class="dim">${escapeHtml(p.notes || "Promovido para Conta Real")}</td>
            </tr>
          `
        )
        .join("");
    }
  }
}

export async function fetchAccountsOverview() {
  try {
    const sym = state.activeSymbol || "BTC/USDT";
    const tf = state.activeTimeframe || "4h";
    const q = new URLSearchParams({ symbol: sym, timeframe: tf });
    const res = await fetch(`/api/accounts/overview?${q.toString()}`);
    if (!res.ok) return null;
    const data = await res.json();
    renderAccountsOverview(data);
    return data;
  } catch (_) {
    return null;
  }
}

export async function promoteModelToLive(explicitVersion = null) {
  const sym = state.activeSymbol || "BTC/USDT";
  const tf = state.activeTimeframe || "4h";
  const verSel = document.getElementById("govPromoteVersionSelect");
  const verVal = explicitVersion ?? (verSel && verSel.value ? Number(verSel.value) : null);
  const verLabel = verVal ? `v${verVal}` : "mais recente";

  const ok = window.confirm(
    `Confirmar promoção do modelo ${verLabel} (${sym} ${tf}) da Conta Demo para Campeão oficial da CONTA REAL (Dinheiro Real)?`
  );
  if (!ok) return;

  const btn = document.getElementById("btnPromoteModelToLive");
  if (btn) btn.disabled = true;
  try {
    const res = await fetch("/api/accounts/promote-model", {
      method: "POST",
      headers: csrfHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        symbol: sym,
        timeframe: tf,
        version: verVal,
        notes: `Promovido da Conta Demo para Conta Real via dashboard (${sym} ${tf})`,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.detail || `Falha ao promover modelo (HTTP ${res.status}).`, "error");
      return;
    }
    showToast(`🏆 ${data.message}`, "success");
    await fetchAccountsOverview();
    if (typeof hooks.onRefreshStatus === "function") await hooks.onRefreshStatus();
  } catch (err) {
    showToast(`Erro ao promover modelo: ${err}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

export async function saveAccountPoliciesFromUI() {
  try {
    const sym = state.activeSymbol || "BTC/USDT";
    const tf = state.activeTimeframe || "4h";
    const autoPromote = Boolean(document.getElementById("chkAutoPromoteLive")?.checked ?? true);
    const demoAlwaysOn = Boolean(document.getElementById("chkDemoAlwaysOn")?.checked ?? true);
    const liveHighOnly = Boolean(document.getElementById("chkLiveHighPotentialOnly")?.checked ?? true);
    const liveMinConf = Number(document.getElementById("liveMinConfSelect")?.value || 72);
    const liveMinScore = Number(document.getElementById("liveMinScoreSelect")?.value || 78);
    const liveMicroCompound = Boolean(document.getElementById("chkLiveMicroCompound")?.checked ?? true);
    const liveCompoundPct = Number(document.getElementById("liveCompoundPctSelect")?.value || 40);

    const res = await fetch("/api/accounts/policy", {
      method: "POST",
      headers: csrfHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        auto_promote_to_live: autoPromote,
        demo_always_on_training: demoAlwaysOn,
        live_high_potential_only: liveHighOnly,
        live_min_confidence_pct: liveMinConf,
        live_min_potential_score: liveMinScore,
        live_micro_compound_enabled: liveMicroCompound,
        live_compound_alloc_pct: liveCompoundPct,
        symbol: sym,
        timeframe: tf,
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.detail || "Falha ao atualizar política das contas.", "error");
      return;
    }
    showToast(data.message || "Política de Demo e Conta Real atualizada.", "success");
    await fetchAccountsOverview();
    if (typeof hooks.onRefreshStatus === "function") await hooks.onRefreshStatus();
  } catch (err) {
    showToast(`Erro ao salvar política: ${err}`, "error");
  }
}

export async function updateAutoPromotePolicy(enabled) {
  const autoCheck = document.getElementById("chkAutoPromoteLive");
  if (autoCheck) autoCheck.checked = Boolean(enabled);
  await saveAccountPoliciesFromUI();
}

export async function controlAccountBot(targetAccount) {
  const acc = targetAccount === "live" ? "live" : "demo";
  const ov = state.accountsOverview || {};
  const isOnline = acc === "live" ? Boolean(ov.live && ov.live.bot_online) : Boolean(ov.demo && ov.demo.bot_online);

  if (!isOnline && acc === "live") {
    const ok = window.confirm(
      "⚠️ ATENÇÃO — DINHEIRO REAL!\n\nDeseja iniciar o robô na CONTA REAL (Exness MetaTrader 5 Live) usando o Modelo Campeão promovido?"
    );
    if (!ok) return;
  }

  try {
    let res;
    if (isOnline) {
      res = await fetch(`/api/bot/stop?account=${acc}`, { method: "POST", headers: csrfHeaders() });
    } else {
      const targetSymbol = state.activeSymbol || "AAPL/USD";
      const q = new URLSearchParams({
        symbol: targetSymbol,
        timeframe: state.activeTimeframe || "1h",
        account: acc,
        trading_mode: acc === "live" ? "live" : "paper",
      });
      res = await fetch(`/api/bot/start?${q.toString()}`, { method: "POST", headers: csrfHeaders() });
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.detail || `Falha ao controlar robô ${acc.toUpperCase()} (HTTP ${res.status}).`, "error");
    } else {
      showToast(data.message || `Comando enviado ao robô ${acc.toUpperCase()}.`, "success");
    }
    await fetchAccountsOverview();
    if (typeof hooks.onRefreshStatus === "function") await hooks.onRefreshStatus();
  } catch (err) {
    showToast(`Erro ao comunicar com servidor: ${err}`, "error");
  }
}
