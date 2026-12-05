/**
 * Terminal Principal: Polling, Status do Robô, Candles, Previsões, Trades, Logs e Saúde
 */

import { fetchAccountsOverview } from "./accounts.js";
import { fetchWithTimeout, reportServerReachability } from "./api.js";
import { fetchLiveApprovals } from "./live_approvals.js";
import {
  fetchAiErrorLessons,
  fetchAiEvolution,
  fetchAiGoalsPanel,
  fetchConnectivityHubPanel,
  fetchMicroBankrollPanel,
} from "./ai_center.js";
import { refreshEmaSeries, renderOpenPositionLines, updateLoadedCandlesWithTick } from "./chart.js";
import { fetchXtbCopilotSignals } from "./copilot_alerts.js";
import { fetchNewsFeed } from "./news.js";
import { state } from "./state.js";
import { update24hStatsUI, updateBidAskUI, updateLiveTickerPrice } from "./stream.js";
import { csrfHeaders, escapeHtml, isActiveForex, showToast } from "./utils.js";
import { fetchInstrumentsCatalog, fetchWatchlist, fetchXtbAccount } from "./xtb_desk.js";

function updateBrokerButtonUI(brokerCfg) {
  const txt = document.getElementById("binanceBtnText");
  const dot = document.getElementById("binanceBadgeDot");
  const hasCreds = Boolean(brokerCfg && brokerCfg.has_credentials);
  if (txt) txt.textContent = hasCreds ? (brokerCfg.is_demo ? "Exness Demo" : "Exness Real") : "Exness MT5";
  if (dot) dot.className = `binance-badge-dot ${hasCreds ? (brokerCfg.is_demo ? "testnet" : "connected") : ""}`;
}

export async function fetchLiveTickerFallback() {
  try {
    const q = new URLSearchParams({ symbol: state.activeSymbol });
    const res = await fetchWithTimeout(`/api/market/live?${q.toString()}`, {}, 9000);
    if (!res.ok) return;
    const data = await res.json();
    if (data && data.price > 0) {
      if (!state.liveWsConnected) updateLiveTickerPrice(data.price);
      update24hStatsUI({
        changePct: Number(data.change_24h_pct),
        high: Number(data.high_24h),
        low: Number(data.low_24h),
        quoteVolume: Number(data.volume_24h),
      });
      if (data.bid > 0 && data.ask > 0) updateBidAskUI(Number(data.bid), Number(data.ask));
      const latEl = document.getElementById("tickerLatency");
      if (latEl && data.latency_ms !== undefined) latEl.textContent = `${Math.round(data.latency_ms)} ms`;
    }
  } catch (_) {
    // fallback silencioso
  }
}

export async function fetchMarketDepth() {
  state.lastDepthFetchAt = Date.now();
  try {
    const q = new URLSearchParams({ symbol: state.activeSymbol, limit: "15" });
    const res = await fetchWithTimeout(`/api/market/depth?${q.toString()}`, {}, 9000);
    if (!res.ok) return;
    const data = await res.json();
    if (!data) return;

    if (data.best_bid > 0 && data.best_ask > 0 && !state.liveWsConnected) {
      updateBidAskUI(Number(data.best_bid), Number(data.best_ask));
    }
    const buyPct = Number(data.buy_pressure_pct ?? 50);
    const sellPct = Number(data.sell_pressure_pct ?? 100 - buyPct);
    const buyEl = document.getElementById("mktBuyPressure");
    const sellEl = document.getElementById("mktSellPressure");
    const barEl = document.getElementById("mktPressureBar");
    if (buyEl) buyEl.textContent = `${buyPct.toFixed(0)}% C`;
    if (sellEl) sellEl.textContent = `${sellPct.toFixed(0)}% V`;
    if (barEl) barEl.style.width = `${Math.max(5, Math.min(95, buyPct)).toFixed(1)}%`;
  } catch (_) {
    // silencioso
  }
}

export async function fetchBinanceHealth(forceRefresh = false) {
  state.lastHealthFetchAt = Date.now();
  try {
    const url = forceRefresh ? "/api/broker/health?refresh=true" : "/api/broker/health";
    const res = await fetchWithTimeout(url, {}, 10000);
    if (!res.ok) return;
    const h = await res.json();
    const dot = document.getElementById("mktHealthDot");
    const statusEl = document.getElementById("mktConnStatus");
    const detailEl = document.getElementById("mktConnDetail");
    const latBadge = document.getElementById("tickerLatency");

    const lat = h.latency_ms !== null && h.latency_ms !== undefined ? `${Math.round(h.latency_ms)} ms` : "-- ms";
    if (latBadge) latBadge.textContent = lat;
    const sysLat = document.getElementById("sysHealthLatency");
    if (sysLat) sysLat.textContent = lat;
    const sysMirror = document.getElementById("sysActiveMirror");
    if (sysMirror) sysMirror.textContent = h.server || h.broker || "Exness MT5";
    const sysClock = document.getElementById("sysClockDrift");
    if (sysClock) sysClock.textContent = h.connected ? "Sincronizado" : "--";
    const sysClockNote = document.getElementById("sysClockNote");
    if (sysClockNote) sysClockNote.textContent = h.connected ? `Servidor: ${h.server || "MT5"}` : "Terminal MT5 offline";
    const sysReqs = document.getElementById("sysTotalReqs");
    if (sysReqs && h.symbols_count !== undefined) sysReqs.textContent = `${h.symbols_count} ativos`;
    const sysSwitches = document.getElementById("sysMirrorSwitches");
    if (sysSwitches) sysSwitches.textContent = h.account_type || (h.is_demo ? "DEMO" : "REAL");

    if (h.connected || h.ok) {
      if (dot) dot.className = "health-dot healthy";
      if (statusEl) statusEl.textContent = "Exness MT5 Online";
      if (detailEl) detailEl.textContent = `${h.server || "Exness-MT5"} • ${lat}`;
      const sysSt = document.getElementById("sysHealthStatus");
      if (sysSt) sysSt.textContent = "🟢 Exness MT5 Operacional";
    } else {
      if (dot) dot.className = "health-dot degraded";
      if (statusEl) statusEl.textContent = "Modo Simulado";
      if (detailEl) detailEl.textContent = h.message ? String(h.message).slice(0, 48) : "Exness MT5 aguardando configuração";
      const sysSt = document.getElementById("sysHealthStatus");
      if (sysSt) sysSt.textContent = "🟡 Paper Trading ativo (MT5 offline)";
    }
  } catch (_) {
    // silencioso
  }
}

export async function fetchBinanceBalanceAuto(force = false) {
  if (!force && Date.now() - state.lastBalanceFetchAt < 20000) return;
  state.lastBalanceFetchAt = Date.now();
  try {
    const res = await fetchWithTimeout("/api/broker/account", {}, 10000);
    if (!res.ok) return;
    const data = await res.json();
    if (data && data.connected) {
      const isDemoBroker =
        data.is_demo === true || String(data.account_type || "").toUpperCase() === "DEMO";
      const balVal = Number(data.free_margin_usd ?? data.free_margin ?? data.balance_usd ?? data.balance ?? 0);
      const formattedBal = `$${balVal.toLocaleString("en-US", {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })}`;

      if (isDemoBroker) {
        state.demoBrokerBalance = balVal;
        state.liveUsdtFree = null;
        const accBalDemo = document.getElementById("accBalDemo");
        if (accBalDemo) accBalDemo.textContent = formattedBal;
        const accBalLive = document.getElementById("accBalLive");
        if (accBalLive) accBalLive.textContent = "Sem conta Real";
      } else {
        state.liveUsdtFree = balVal;
        state.demoBrokerBalance = null;
        const accBalLive = document.getElementById("accBalLive");
        if (accBalLive) accBalLive.textContent = formattedBal;
      }

      const kpiBalance = document.getElementById("kpiBinanceBalance");
      if (kpiBalance) {
        const eqStr = Number(data.equity_usd ?? data.equity ?? data.balance ?? 0).toLocaleString("en-US", {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2,
        });
        const tag = isDemoBroker ? "USD (Demo)" : "USD (Real)";
        kpiBalance.innerHTML = `$${escapeHtml(eqStr)} <span class="kpi-currency">${tag}</span>`;
      }
      const statusTag = document.getElementById("binanceStatusTag");
      if (statusTag) {
        statusTag.textContent = isDemoBroker ? "Exness Demo" : "Exness Real";
        statusTag.className = `status-pill ${isDemoBroker ? "testnet" : "connected"}`;
      }
      const kpiBtc = document.getElementById("kpiBinanceBtc");
      if (kpiBtc) {
        kpiBtc.textContent = `Margem livre: ${formattedBal} • ${data.server || "Exness MT5"}`;
      }
    }
  } catch (_) {
    // silencioso
  }
}

export async function fetchStatus() {
  try {
    const acc = state.activeAccount === "live" ? "live" : "demo";
    const q = new URLSearchParams({ symbol: state.activeSymbol, timeframe: state.activeTimeframe, account: acc });
    const res = await fetchWithTimeout(`/api/status?${q.toString()}`, {}, 10000);
    if (!res.ok) {
      if (res.status >= 502) reportServerReachability(false, `HTTP ${res.status}`);
      return;
    }
    reportServerReachability(true);
    const data = await res.json();

    const tfTag = document.getElementById("activeTimeframeTag");
    if (tfTag) tfTag.textContent = state.activeTimeframe;

    const currentPrice = data.latest_price || 0;
    if (!state.liveWsConnected && currentPrice > 0) updateLiveTickerPrice(currentPrice);

    state.isBotOnline = data.bot_online;
    const dot = document.getElementById("statusDot");
    const label = document.getElementById("statusLabel");
    const statusPill = document.getElementById("botStatusPill");
    const btn = document.getElementById("btnToggleBot");
    const btnText = document.getElementById("btnBotText");
    const btnIcon = document.getElementById("btnBotIcon");
    const accLabel = acc === "live" ? "REAL" : "Demo";

    if (state.isBotOnline) {
      const fullStatus = `${accLabel} Online (PID ${data.bot_pid} • ${data.bot_active_timeframe || state.activeTimeframe})`;
      if (dot) dot.className = "status-dot online";
      if (label) label.textContent = fullStatus;
      if (statusPill) statusPill.title = fullStatus;
      if (btn) btn.className = "btn btn-danger";
      if (btnText) btnText.textContent = `Parar Robô ${accLabel}`;
      if (btnIcon) btnIcon.textContent = "⏹";
    } else {
      const fullStatus = `${accLabel} Offline`;
      if (dot) dot.className = "status-dot offline";
      if (label) label.textContent = fullStatus;
      if (statusPill) statusPill.title = fullStatus;
      if (btn) btn.className = acc === "live" ? "btn btn-acc-live" : "btn btn-primary";
      if (btnText) btnText.textContent = acc === "live" ? "Iniciar Robô REAL" : "Iniciar Robô Demo";
      if (btnIcon) btnIcon.textContent = acc === "live" ? "💎" : "▶";
    }

    const capitalEl = document.getElementById("kpiCapital");
    const pnlBadge = document.getElementById("pnlBadge");
    const pnlUsd = document.getElementById("pnlUsd");
    if (capitalEl) {
      if (acc === "live") {
        const hasRealBroker = Boolean(data.broker && data.broker.has_credentials && !data.broker.is_demo);
        capitalEl.textContent =
          hasRealBroker && state.liveUsdtFree !== null && state.liveUsdtFree !== undefined
            ? `$${Number(state.liveUsdtFree).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
            : hasRealBroker
            ? "Conectado"
            : "Sem conta Real";
      } else {
        const demoCap =
          state.demoBrokerBalance !== null && state.demoBrokerBalance !== undefined
            ? state.demoBrokerBalance
            : data.simulated_capital || 1000;
        capitalEl.textContent = `$${Number(demoCap).toLocaleString("en-US", {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2,
        })}`;
      }
    }
    if (pnlBadge && data.trade_stats) {
      const pPct = data.trade_stats.total_pnl_pct || 0;
      const pUsdVal = data.trade_stats.total_pnl_usd || 0;
      pnlBadge.textContent = `${pPct >= 0 ? "+" : ""}${pPct.toFixed(2)}%`;
      pnlBadge.className = `pnl-badge ${pPct >= 0 ? "positive" : "negative"}`;
      pnlUsd.textContent = `${pUsdVal >= 0 ? "+$" : "-$"}${Math.abs(pUsdVal).toFixed(2)} (${acc === "live" ? "Real" : "Simulado"})`;
    }

    const accVal = document.getElementById("kpiAccuracy");
    const accProg = document.getElementById("accuracyProgress");
    const accEval = document.getElementById("kpiEvaluations");
    if (accVal && data.rolling_accuracy) {
      const acc = data.rolling_accuracy.accuracy_pct || 0;
      accVal.textContent = `${acc.toFixed(1)}%`;
      if (accProg) accProg.style.width = `${Math.min(100, Math.max(5, acc))}%`;
      if (accEval) {
        accEval.textContent = `${data.rolling_accuracy.correct} acertos / ${data.rolling_accuracy.total} previsões avaliadas`;
      }
    }

    const calibText = document.getElementById("calibModeText");
    const calibIcon = document.getElementById("calibBadgeIcon");
    const calibDesc = document.getElementById("kpiCalibDesc");
    if (calibText && data.calibration) {
      calibText.textContent = data.calibration.mode;
      calibIcon.textContent = data.calibration.badge;
      const th = Number(data.calibration.threshold || 55).toFixed(0);
      calibDesc.textContent = `Filtro de entrada ativo: ${th}%`;
    }

    const winRateEl = document.getElementById("kpiWinRate");
    const tradesCountEl = document.getElementById("kpiTradesCount");
    if (winRateEl && data.trade_stats) {
      winRateEl.innerHTML = `${escapeHtml(data.trade_stats.win_rate.toFixed(1))}% <span class="kpi-small">Win Rate</span>`;
      if (tradesCountEl) {
        tradesCountEl.textContent = `${data.trade_stats.total_trades} trades (${data.trade_stats.wins}V / ${data.trade_stats.losses}D)`;
      }
    }

    const modelBadge = document.getElementById("modelVerBadge");
    const modelAcc = document.getElementById("modelInitialAcc");
    if (modelBadge && data.model) {
      const prefix = acc === "live" ? (data.model.is_explicit_champion ? "Campeão Real v" : "Fallback v") : "Demo v";
      modelBadge.textContent = `${prefix}${data.model.version} (${data.model.timeframe || state.activeTimeframe})`;
      if (modelAcc) modelAcc.textContent = `${Number(data.model.accuracy || 0).toFixed(2)}%`;
    }

    const chartUpdateEl = document.getElementById("chartLastUpdate");
    if (chartUpdateEl && data.latest_update && !state.liveWsConnected) {
      const rawUpd = String(data.latest_update);
      const shortUpd = rawUpd.length >= 16 ? rawUpd.slice(11, 16) : rawUpd;
      chartUpdateEl.textContent = `Candle ${shortUpd} UTC`;
      chartUpdateEl.title = `Último candle (UTC): ${rawUpd}`;
    }

    renderOpenPositionLines(data.open_position);
    state.binanceHasKeys = Boolean(data.broker && data.broker.has_credentials);
    updateBrokerButtonUI(data.broker);
  } catch (err) {
    reportServerReachability(false, err && err.name === "AbortError" ? "Timeout" : "Sem resposta");
    console.error("Erro ao buscar status do robô:", err);
  }
}

export async function fetchCandles(fullReload = false) {
  if (!state.candleSeries) return;
  const reqSymbol = state.activeSymbol;
  const reqTf = state.activeTimeframe;
  try {
    const limit = fullReload || !state.chartInitializedWithData ? 150 : 5;
    const q = new URLSearchParams({ symbol: reqSymbol, timeframe: reqTf, limit: String(limit) });
    const res = await fetchWithTimeout(`/api/candles?${q.toString()}`, {}, 10000);
    if (!res.ok) return;
    const candles = await res.json();
    if (reqSymbol !== state.activeSymbol || reqTf !== state.activeTimeframe) return;
    if (!candles || candles.length === 0) {
      if (fullReload) {
        state.loadedCandles = [];
        state.candleSeries.setData([]);
        if (state.volumeSeries) state.volumeSeries.setData([]);
        refreshEmaSeries();
        const chartUpdateEl = document.getElementById("chartLastUpdate");
        if (chartUpdateEl) chartUpdateEl.textContent = "Sem candles disponíveis agora";
      }
      return;
    }

    if (fullReload || !state.chartInitializedWithData) {
      state.loadedCandles = candles.slice();
      state.candleSeries.setData(candles);
      if (state.volumeSeries) {
        state.volumeSeries.setData(
          candles.map((c) => ({
            time: c.time,
            value: c.volume || 0,
            color: c.close >= c.open ? "rgba(16, 185, 129, 0.35)" : "rgba(244, 63, 94, 0.35)",
          }))
        );
      }
      refreshEmaSeries();
      state.chartInitializedWithData = true;
    } else {
      const lastTime = state.loadedCandles.length ? Number(state.loadedCandles[state.loadedCandles.length - 1].time) : 0;
      const freshBars = candles.filter((c) => Number(c.time) >= lastTime);
      for (const c of freshBars) {
        state.candleSeries.update(c);
        if (state.volumeSeries) {
          state.volumeSeries.update({
            time: c.time,
            value: c.volume || 0,
            color: c.close >= c.open ? "rgba(16, 185, 129, 0.35)" : "rgba(244, 63, 94, 0.35)",
          });
        }
        updateLoadedCandlesWithTick(c);
      }
    }
  } catch (err) {
    console.error("Erro ao carregar candles:", err);
  }
}

export async function fetchPredictions() {
  const container = document.getElementById("predictionsList");
  const countBadge = document.getElementById("predictionsCountBadge");
  if (!container) return;

  try {
    const q = new URLSearchParams({ symbol: state.activeSymbol, timeframe: state.activeTimeframe, limit: "12" });
    const res = await fetchWithTimeout(`/api/predictions?${q.toString()}`, {}, 10000);
    if (!res.ok) return;
    const list = await res.json();

    if (countBadge) countBadge.textContent = `${list.length} recentes (${state.activeTimeframe})`;
    if (!list || list.length === 0) {
      container.innerHTML = '<div class="empty-state">Nenhuma previsão registrada ainda para este tempo gráfico.</div>';
      return;
    }

    container.innerHTML = list
      .map((item) => {
        const isUp = item.prediction === 1;
        const prob = (isUp ? item.prob_up : item.prob_down) * 100;
        let evalBadge = '<span class="eval-badge pending">⏳ Pendente</span>';
        if (item.is_correct !== null && item.is_correct !== undefined) {
          evalBadge =
            item.is_correct === 1
              ? '<span class="eval-badge correct">✅ Acerto</span>'
              : '<span class="eval-badge wrong">❌ Erro</span>';
        }
        const timeStr = item.predicted_at ? item.predicted_at.split(" ")[1] : "--:--:--";
        return `
        <div class="prediction-item">
          <div class="pred-left">
            <span class="pred-id-time">#${escapeHtml(item.id)} • ${escapeHtml(timeStr)} UTC (v${escapeHtml(item.model_version)})</span>
            <span class="pred-signal ${isUp ? "up" : "down"}">
              ${isUp ? "▲ ALTA" : "▼ BAIXA / NEUTRO"}
            </span>
          </div>
          <div class="pred-right">
            <span class="pred-prob">${escapeHtml(prob.toFixed(1))}% Confiança</span>
            ${evalBadge}
          </div>
        </div>
      `;
      })
      .join("");
  } catch (err) {
    console.error("Erro ao buscar previsões:", err);
  }
}

export async function fetchTrades() {
  const container = document.getElementById("tradesList");
  const countBadge = document.getElementById("tradesCountBadge");
  if (!container) return;

  try {
    const acc = state.activeAccount === "live" ? "live" : "demo";
    const q = new URLSearchParams({ symbol: state.activeSymbol, timeframe: state.activeTimeframe, limit: "10", account: acc });
    const res = await fetchWithTimeout(`/api/trades?${q.toString()}`, {}, 10000);
    if (!res.ok) return;
    const trades = await res.json();

    if (countBadge) countBadge.textContent = `${trades.length} operações`;
    if (!trades || trades.length === 0) {
      container.innerHTML = '<div class="empty-state">Nenhuma operação encerrada até o momento.</div>';
      return;
    }

    container.innerHTML = trades
      .map((t) => {
        const isWin = t.pnl_pct > 0;
        const mode = escapeHtml((t.mode || "paper").toUpperCase());
        const orderIdStr = t.order_id ? ` • ID: ${escapeHtml(String(t.order_id).slice(-6))}` : "";
        const reasonLabel =
          t.reason === "TAKE_PROFIT" ? "🎯 TAKE PROFIT" : "🚨 " + escapeHtml(t.reason || "STOP LOSS");
        return `
        <div class="trade-item">
          <div class="trade-left">
            <span class="trade-time">${escapeHtml(t.exit_time || t.entry_time)} UTC${orderIdStr}</span>
            <div style="display: flex; align-items: center; gap: 0.4rem;">
              <span style="font-weight: 600; font-size: 0.85rem; color: ${isWin ? "#10b981" : "#f43f5e"};">
                ${reasonLabel}
              </span>
              <span style="font-size: 0.65rem; padding: 1px 5px; border-radius: 4px; background: rgba(255,255,255,0.06); color: var(--text-dim); font-family: var(--font-mono);">
                ${mode}
              </span>
            </div>
          </div>
          <div class="trade-right">
            <span class="pnl-badge ${isWin ? "positive" : "negative"}">
              ${t.pnl_pct >= 0 ? "+" : ""}${escapeHtml(Number(t.pnl_pct).toFixed(2))}%
            </span>
            <span style="font-size: 0.75rem; color: var(--text-dim);">
              ${t.pnl_usd >= 0 ? "+$" : "-$"}${escapeHtml(Math.abs(Number(t.pnl_usd)).toFixed(2))}
            </span>
          </div>
        </div>
      `;
      })
      .join("");
  } catch (err) {
    console.error("Erro ao buscar trades:", err);
  }
}

export async function fetchLogs() {
  const body = document.getElementById("terminalBody");
  if (!body) return;
  try {
    const logAcc = state.logAccountFilter || state.activeAccount || "demo";
    const res = await fetchWithTimeout(`/api/logs?lines=40&account=${encodeURIComponent(logAcc)}`, {}, 10000);
    if (!res.ok) return;
    const data = await res.json();
    if (data.logs && data.logs.length > 0) {
      body.textContent = data.logs.join("\n");
      body.scrollTop = body.scrollHeight;
    } else {
      const accLabel = logAcc === "live" ? "Conta Real (logs/trading_bot_live.log)" : "Conta Demo (logs/trading_bot_demo.log)";
      body.textContent = `Aguardando eventos de execução para ${accLabel}...`;
    }
  } catch (err) {
    console.error("Erro ao buscar logs:", err);
  }
}

export async function toggleBot() {
  const acc = state.activeAccount === "live" ? "live" : "demo";
  if (!state.isBotOnline && acc === "live") {
    const ok = window.confirm(
      "⚠️ ATENÇÃO — CONTA REAL (DINHEIRO REAL)!\n\nDeseja iniciar o robô na Exness MetaTrader 5 Live usando o Modelo Campeão promovido?"
    );
    if (!ok) return;
  }

  const btn = document.getElementById("btnToggleBot");
  if (btn) btn.disabled = true;
  try {
    let res;
    if (state.isBotOnline) {
      res = await fetch(`/api/bot/stop?account=${acc}`, { method: "POST", headers: csrfHeaders() });
    } else {
      const targetSymbol = state.activeSymbol || "AAPL/USD";
      const q = new URLSearchParams({
        symbol: targetSymbol,
        timeframe: state.activeTimeframe,
        account: acc,
        trading_mode: acc === "live" ? "live" : "paper",
      });
      res = await fetch(`/api/bot/start?${q.toString()}`, { method: "POST", headers: csrfHeaders() });
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.detail || `Falha ao controlar o robô (HTTP ${res.status}).`, "error");
    } else {
      showToast(data.message || (state.isBotOnline ? "Robô finalizado." : "Robô iniciado em segundo plano!"), "success");
    }
    await Promise.all([fetchStatus(), fetchAccountsOverview()]);
  } catch (err) {
    showToast(`Falha ao comunicar com o servidor: ${err}`, "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

let lastAccountsFetchAt = 0;
let lastApprovalsFetchAt = 0;
let lastCandlesPollAt = 0;
let lastAiPanelsFetchAt = 0;
let lastLogsFetchAt = 0;
let secondaryBootTimer = null;

export async function fetchInitialData(syncAssetUiCb = null) {
  if (Object.keys(state.instrumentsMap).length === 0) {
    await fetchInstrumentsCatalog();
    if (typeof syncAssetUiCb === "function") syncAssetUiCb();
  }

  // Onda 1: Carregamento crítico para primeiro frame instantâneo (PC e servidor remoto)
  await Promise.all([
    fetchStatus(),
    fetchAccountsOverview(),
    fetchCandles(true),
    fetchLiveTickerFallback(),
    fetchWatchlist(),
    fetchXtbAccount(),
  ]);
  const now = Date.now();
  lastAccountsFetchAt = now;
  lastCandlesPollAt = now;

  // Onda 2: Dados secundários em segundo plano sem travar a renderização inicial
  if (secondaryBootTimer) clearTimeout(secondaryBootTimer);
  secondaryBootTimer = setTimeout(async () => {
    const wave2 = [
      fetchLiveApprovals(),
      fetchMarketDepth(),
      fetchBinanceHealth(),
      fetchNewsFeed(false),
      fetchAiEvolution(),
    ];
    if (state.activeView === "ai") {
      wave2.push(
        fetchPredictions(),
        fetchTrades(),
        fetchXtbCopilotSignals(),
        fetchAiErrorLessons(),
        fetchAiGoalsPanel(),
        fetchMicroBankrollPanel(),
        fetchConnectivityHubPanel(false)
      );
      lastAiPanelsFetchAt = Date.now();
    } else if (state.activeView === "system") {
      wave2.push(fetchLogs());
      lastLogsFetchAt = Date.now();
    } else {
      wave2.push(fetchPredictions(), fetchTrades());
    }
    await Promise.all(wave2);
    lastApprovalsFetchAt = Date.now();
    if (state.binanceHasKeys) await fetchBinanceBalanceAuto(true);
  }, 160);
}

export async function pollDashboardData() {
  if (state.isPolling || document.hidden) return;
  state.isPolling = true;
  try {
    const now = Date.now();
    const view = state.activeView || "terminal";

    // Heartbeat essencial sempre ativo (leve)
    const tasks = [fetchStatus()];

    if (now - lastAccountsFetchAt >= (view === "ai" ? 6000 : 12000)) {
      lastAccountsFetchAt = now;
      tasks.push(fetchAccountsOverview());
    }
    if (now - lastApprovalsFetchAt >= (view === "ai" ? 8000 : 18000)) {
      lastApprovalsFetchAt = now;
      tasks.push(fetchLiveApprovals());
    }

    // Polling orientado à aba ativa (reduz em ~70% a carga em PC e servidor)
    if (view === "terminal") {
      tasks.push(fetchLiveTickerFallback());
      if (now - lastCandlesPollAt >= 10000) {
        lastCandlesPollAt = now;
        tasks.push(fetchCandles(false));
      }
      if (now - state.lastDepthFetchAt >= 10000) tasks.push(fetchMarketDepth());
      if (now - state.lastXtbFetchAt >= 8000) tasks.push(fetchXtbAccount());
      if (now - state.lastWatchlistFetchAt >= 15000) tasks.push(fetchWatchlist());
      if (now - state.lastHealthFetchAt >= 25000) tasks.push(fetchBinanceHealth());
      if (now - state.lastNewsFetchAt >= 120000) tasks.push(fetchNewsFeed(false));
    } else if (view === "ai") {
      tasks.push(fetchPredictions(), fetchTrades());
      if (now - (state.lastCopilotFetchAt || 0) >= 20000) {
        state.lastCopilotFetchAt = now;
        tasks.push(fetchXtbCopilotSignals());
      }
      if (now - lastAiPanelsFetchAt >= 25000) {
        lastAiPanelsFetchAt = now;
        tasks.push(fetchAiGoalsPanel(), fetchMicroBankrollPanel(), fetchConnectivityHubPanel(false));
      }
    } else if (view === "system") {
      if (now - lastLogsFetchAt >= 5000) {
        lastLogsFetchAt = now;
        tasks.push(fetchLogs());
      }
      if (now - state.lastHealthFetchAt >= 15000) tasks.push(fetchBinanceHealth());
    } else if (view === "portfolio") {
      if (now - state.lastXtbFetchAt >= 8000) tasks.push(fetchXtbAccount());
      if (state.binanceHasKeys && now - state.lastBalanceFetchAt >= 25000) {
        tasks.push(fetchBinanceBalanceAuto(false));
      }
    } else if (view === "news") {
      if (now - state.lastNewsFetchAt >= 60000) tasks.push(fetchNewsFeed(false));
    }

    await Promise.all(tasks);
  } finally {
    state.isPolling = false;
  }
}
