/**
 * Centro de Treinamento da IA, Macro Inteligência, Evolução e Auto-Análise de Erros
 */

import { fetchAccountsOverview } from "./accounts.js";
import { apiGet, apiPost } from "./api.js";
import { hooks, state } from "./state.js";
import { escapeHtml, setText, showToast } from "./utils.js";

let aiTrainPollTimer = null;
let autoTrainTargetEpochMs = 0;
let autoTrainEnabledState = true;
let autoTrainRunningState = false;
let autoTrainCountdownTimer = null;

function formatCountdownSeconds(sec) {
  const s = Math.max(0, Math.floor(sec));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (hrs > 0) {
    return `${hrs}h ${String(mins).padStart(2, "0")}m ${String(rem).padStart(2, "0")}s`;
  }
  return `${String(mins).padStart(2, "0")}m ${String(rem).padStart(2, "0")}s`;
}

function tickAutoTrainCountdownUI() {
  if (document.hidden || state.activeView !== "ai") return;
  const el = document.getElementById("aiAutoTrainCountdown");
  if (!el) return;
  if (autoTrainRunningState) {
    el.textContent = "⏳ Treinando agora em segundo plano...";
    return;
  }
  if (!autoTrainEnabledState || !autoTrainTargetEpochMs) {
    el.textContent = "Agendamento pausado";
    return;
  }
  const remSec = Math.max(0, Math.round((autoTrainTargetEpochMs - Date.now()) / 1000));
  if (remSec <= 0) {
    el.textContent = "⏰ Iniciando novo ciclo automático...";
  } else {
    el.textContent = `⏰ Próximo auto-treino em: ${formatCountdownSeconds(remSec)}`;
  }
}

export function renderAiTrainScheduleUI(sched, isRunning = false) {
  if (!sched) return;
  autoTrainEnabledState = Boolean(sched.enabled);
  autoTrainRunningState = Boolean(isRunning);

  const badge = document.getElementById("aiAutoTrainStatusBadge");
  const meta = document.getElementById("aiAutoTrainMeta");
  const chk = document.getElementById("chkAiAutoTrainEnabled");
  const intSel = document.getElementById("aiAutoTrainIntervalSelect");
  const tfSel = document.getElementById("aiTrainTimeframe");
  const cdlSel = document.getElementById("aiTrainCandles");

  const hrs = Math.max(1, Math.round(Number(sched.interval_minutes || 60) / 60));
  if (badge) {
    if (isRunning) {
      badge.textContent = "🔄 Treinando IA agora";
      badge.className = "xtb-tag";
    } else if (sched.enabled) {
      badge.textContent = `🟢 Auto-Treino ${hrs}h ATIVO`;
      badge.className = "xtb-tag";
    } else {
      badge.textContent = "⏸️ Auto-Treino PAUSADO";
      badge.className = "badge badge-subtle";
    }
  }
  if (chk) chk.checked = Boolean(sched.enabled);
  if (intSel && sched.interval_minutes) {
    const valStr = String(sched.interval_minutes);
    if (Array.from(intSel.options).some((o) => o.value === valStr)) {
      intSel.value = valStr;
    }
  }
  if (tfSel && sched.timeframe && !tfSel.dataset.userEdited) {
    if (Array.from(tfSel.options).some((o) => o.value === sched.timeframe)) {
      tfSel.value = sched.timeframe;
    }
  }
  if (cdlSel && sched.candles && !cdlSel.dataset.userEdited) {
    const cStr = String(sched.candles);
    if (Array.from(cdlSel.options).some((o) => o.value === cStr)) {
      cdlSel.value = cStr;
    }
  }
  if (meta) {
    const lastStr = sched.last_run_at ? `Último: ${sched.last_run_at} UTC` : "Aguardando 1º ciclo";
    const runs = Number(sched.total_runs || 0);
    meta.textContent = `${sched.symbol || "BTC/USDT"} (${sched.timeframe || "4h"} • ${Number(sched.candles || 3000).toLocaleString("pt-BR")} candles) • ${lastStr} • ${runs} ciclo(s) auto`;
  }

  if (sched.enabled && typeof sched.seconds_until_next === "number") {
    autoTrainTargetEpochMs = Date.now() + Math.max(0, sched.seconds_until_next) * 1000;
  } else {
    autoTrainTargetEpochMs = 0;
  }
  tickAutoTrainCountdownUI();
  if (!autoTrainCountdownTimer) {
    autoTrainCountdownTimer = setInterval(tickAutoTrainCountdownUI, 1000);
  }
}

export async function fetchAiTrainSchedule() {
  try {
    const sched = await apiGet("/api/ai/train/schedule");
    renderAiTrainScheduleUI(sched, autoTrainRunningState);
    return sched;
  } catch (_) {
    return null;
  }
}

export async function saveAiTrainScheduleUI() {
  const enabled = Boolean(document.getElementById("chkAiAutoTrainEnabled")?.checked ?? true);
  const intervalMinutes = Number(document.getElementById("aiAutoTrainIntervalSelect")?.value || 60);
  const timeframe = document.getElementById("aiTrainTimeframe")?.value || "4h";
  const candles = Number(document.getElementById("aiTrainCandles")?.value || 3000);
  const symbol = state.activeSymbol || "BTC/USDT";

  try {
    const data = await apiPost("/api/ai/train/schedule", {
      enabled,
      interval_minutes: intervalMinutes,
      symbol,
      timeframe,
      candles,
    });
    if (data.schedule) renderAiTrainScheduleUI(data.schedule, autoTrainRunningState);
    showToast(`⚡ ${data.message || "Agendamento de auto-treino atualizado!"}`, enabled ? "success" : "info");
  } catch (err) {
    showToast(err?.payload?.detail || err?.message || `Erro ao salvar agendamento de auto-treino: ${err}`, "error");
  }
}

export async function startAiTraining() {
  const targetSymbol = state.activeSymbol || "BTC/USDT";
  const btn = document.getElementById("btnStartAiTrain");
  const stageEl = document.getElementById("aiTrainStage");
  const progEl = document.getElementById("aiTrainProgress");
  const trainTf = document.getElementById("aiTrainTimeframe")?.value || "4h";
  const candles = document.getElementById("aiTrainCandles")?.value || "3000";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "⏳ Iniciando...";
  }
  if (stageEl) stageEl.textContent = `Iniciando download e treino de ${targetSymbol} (${trainTf}, ${candles} candles)...`;
  if (progEl) progEl.style.width = "5%";

  try {
    const q = new URLSearchParams({
      symbol: targetSymbol,
      timeframe: trainTf,
      candles: String(candles),
    });
    const data = await apiPost(`/api/ai/train?${q.toString()}`);
    showToast(`🧠 ${data.message}`, "success");
    pollAiTrainStatus();
    if (aiTrainPollTimer) clearInterval(aiTrainPollTimer);
    aiTrainPollTimer = setInterval(pollAiTrainStatus, 2000);
  } catch (err) {
    const errMsg = err?.payload?.detail || err?.message || `Erro ao iniciar treino: ${err}`;
    if (stageEl) stageEl.textContent = `❌ ${errMsg}`;
    showToast(errMsg, "error");
    if (btn) {
      btn.disabled = false;
      btn.textContent = "🧠 Treinar IA Agora";
    }
  }
}

export async function pollAiTrainStatus() {
  try {
    const st = await apiGet("/api/ai/train/status");

    const stageEl = document.getElementById("aiTrainStage");
    const progEl = document.getElementById("aiTrainProgress");
    const btn = document.getElementById("btnStartAiTrain");
    const tbody = document.getElementById("aiTrainResultsBody");

    if (stageEl) stageEl.textContent = st.error ? `Erro: ${st.error}` : st.stage || "Pronto";
    if (progEl) progEl.style.width = `${Math.max(0, Math.min(100, Number(st.progress_pct || 0)))}%`;
    if (btn) {
      btn.disabled = Boolean(st.running);
      btn.textContent = st.running ? "⏳ Treinando..." : "🧠 Treinar IA Agora";
    }

    if (st.schedule) {
      renderAiTrainScheduleUI(st.schedule, Boolean(st.running));
    }

    if (st.running && !aiTrainPollTimer) {
      aiTrainPollTimer = setInterval(pollAiTrainStatus, 2000);
    }

    if (!st.running && aiTrainPollTimer) {
      clearInterval(aiTrainPollTimer);
      aiTrainPollTimer = null;
      if (st.error) {
        showToast(`❌ ${st.error}`, "error");
      } else if (st.last_result) {
        showToast(`✅ Treinamento concluído! ${st.stage}`, "success");
        if (typeof hooks.onRefreshStatus === "function") hooks.onRefreshStatus();
        fetchAccountsOverview();
      }
    }

    if (tbody && st.last_result && Array.isArray(st.last_result.candidates)) {
      const winnerType = st.last_result.winner?.model_type || "";
      tbody.innerHTML = st.last_result.candidates
        .map((c) => {
          const isWin = c.model_type === winnerType;
          const pnl = Number(c.sim_pnl_pct || 0);
          return `
            <tr>
              <td><strong>${escapeHtml(String(c.model_type).toUpperCase())}</strong></td>
              <td>${isWin ? '<span class="xtb-tag">🏆 CAMPEÃO</span>' : '<span class="dim">Candidato</span>'}</td>
              <td>${(Number(c.precision_buy || 0) * 100).toFixed(1)}%</td>
              <td>${Number(c.profit_factor || 0).toFixed(2)}</td>
              <td>${Number(c.roc_auc || 0.5).toFixed(3)}</td>
              <td class="${pnl >= 0 ? "text-up" : "text-down"}"><strong>${pnl >= 0 ? "+" : ""}${pnl.toFixed(2)}%</strong></td>
              <td>${(Number(c.optimal_threshold || 0.55) * 100).toFixed(0)}%</td>
              <td>${escapeHtml(c.buy_signals)}</td>
            </tr>
          `;
        })
        .join("");
    }
  } catch (_) {
    // silencioso
  }
}

export async function fetchMacroIntelligence(forceRefresh = false) {
  try {
    const m = await apiGet(`/api/macro/live?refresh=${forceRefresh ? "true" : "false"}`);

    setText("macroRegimeBadge", `${m.badge || "⚖️"} ${m.regime || "MACRO NEUTRO"}`);
    setText("macroRegimeDesc", m.description || "Contexto macro atualizado.");

    setText("macroDxyVal", m.dxy_price > 0 ? Number(m.dxy_price).toFixed(2) : "--");
    const dxyChg = Number(m.dxy_change_pct || 0);
    setText("macroDxyChg", `${dxyChg >= 0 ? "+" : ""}${dxyChg.toFixed(2)}% (hoje)`, `market-metric-sub ${dxyChg <= 0 ? "text-up" : "text-down"}`);

    setText("macroUs10yVal", m.us10y_yield > 0 ? `${Number(m.us10y_yield).toFixed(2)}%` : "--");
    const yChg = Number(m.us10y_change_pct || 0);
    setText("macroUs10yChg", `${yChg >= 0 ? "+" : ""}${yChg.toFixed(2)}%`, `market-metric-sub ${yChg <= 0 ? "text-up" : "text-down"}`);

    setText("macroSp500Val", m.sp500_price > 0 ? Number(m.sp500_price).toLocaleString("en-US", { maximumFractionDigits: 0 }) : "--");
    const spChg = Number(m.sp500_change_pct || 0);
    setText("macroSp500Chg", `${spChg >= 0 ? "+" : ""}${spChg.toFixed(2)}%`, `market-metric-sub ${spChg >= 0 ? "text-up" : "text-down"}`);

    setText("macroFngVal", m.fear_greed_value !== null && m.fear_greed_value !== undefined ? `${m.fear_greed_value}/100` : "--");
    setText("macroFngLabel", m.fear_greed_label || "N/D");

    const ns = Number(m.news_sentiment_score || 0);
    setText("macroNewsScore", `${ns >= 0 ? "+" : ""}${(ns * 100).toFixed(0)}%`);
    const fb = Number(m.inflation_fed_bias || 0);
    setText("macroFedBias", `Fed/Inflação: ${fb >= 0 ? "+" : ""}${(fb * 100).toFixed(0)}% (${m.inflation_fed_mentions || 0}x)`);

    const sc = Number(m.macro_score || 0);
    setText("macroTotalScore", `${sc >= 0 ? "+" : ""}${sc.toFixed(1)}`, `market-metric-value ${sc >= 0 ? "text-up" : "text-down"}`);
    const adj = Math.round(Number(m.confidence_adjustment || 0) * 100);
    setText("macroAdjFilter", `Ajuste filtro: ${adj >= 0 ? "+" : ""}${adj}%`);

    // Bolsas de Valores Globais & VIX
    setText("macroEquitiesBadge", `🏛️ ${m.equities_regime || "BOLSAS ESTÁVEIS"}`);

    const ndxChg = Number(m.nasdaq_change_pct || 0);
    setText("macroNasdaqVal", m.nasdaq_price > 0 ? Number(m.nasdaq_price).toLocaleString("en-US", { maximumFractionDigits: 0 }) : "--");
    setText("macroNasdaqChg", `${ndxChg >= 0 ? "+" : ""}${ndxChg.toFixed(2)}%`, `market-metric-sub ${ndxChg >= 0 ? "text-up" : "text-down"}`);

    const djiChg = Number(m.dowjones_change_pct || 0);
    setText("macroDowVal", m.dowjones_price > 0 ? Number(m.dowjones_price).toLocaleString("en-US", { maximumFractionDigits: 0 }) : "--");
    setText("macroDowChg", `${djiChg >= 0 ? "+" : ""}${djiChg.toFixed(2)}%`, `market-metric-sub ${djiChg >= 0 ? "text-up" : "text-down"}`);

    const vixVal = Number(m.vix_price || 0);
    const vixChg = Number(m.vix_change_pct || 0);
    setText("macroVixVal", vixVal > 0 ? vixVal.toFixed(2) : "--", `market-metric-value ${vixVal >= 25 ? "text-down" : "text-up"}`);
    setText("macroVixChg", `${vixChg >= 0 ? "+" : ""}${vixChg.toFixed(2)}%`, `market-metric-sub ${vixChg <= 0 ? "text-up" : "text-down"}`);

    const ibovChg = Number(m.ibovespa_change_pct || 0);
    setText("macroIbovVal", m.ibovespa_price > 0 ? Number(m.ibovespa_price).toLocaleString("pt-BR", { maximumFractionDigits: 0 }) : "--");
    setText("macroIbovChg", `${ibovChg >= 0 ? "+" : ""}${ibovChg.toFixed(2)}%`, `market-metric-sub ${ibovChg >= 0 ? "text-up" : "text-down"}`);

    const daxChg = Number(m.dax_change_pct || 0);
    setText("macroDaxVal", m.dax_price > 0 ? Number(m.dax_price).toLocaleString("en-US", { maximumFractionDigits: 0 }) : "--");
    setText("macroDaxChg", `${daxChg >= 0 ? "+" : ""}${daxChg.toFixed(2)}%`, `market-metric-sub ${daxChg >= 0 ? "text-up" : "text-down"}`);

    const eqAvg = Number(m.equities_avg_change_pct || 0);
    const ftseChg = Number(m.ftse_change_pct || 0);
    const nikChg = Number(m.nikkei_change_pct || 0);
    setText("macroGlobalEqVal", `${eqAvg >= 0 ? "+" : ""}${eqAvg.toFixed(2)}% méd.`, `market-metric-value ${eqAvg >= 0 ? "text-up" : "text-down"}`);
    setText("macroGlobalEqSub", `FTSE ${ftseChg >= 0 ? "+" : ""}${ftseChg.toFixed(1)}% • Nikkei ${nikChg >= 0 ? "+" : ""}${nikChg.toFixed(1)}%`);
  } catch (_) {
    // silencioso
  }
}

export async function fetchAiEvolution() {
  try {
    const q = new URLSearchParams({
      symbol: state.activeSymbol || "AAPL/USD",
      timeframe: state.activeTimeframe || "1h",
    });
    const data = await apiGet(`/api/ai/evolution?${q.toString()}`);
    const evo = data.evolution || {};
    const m = data.macro || {};
    const p = evo.pillars || {};

    const pct = Math.max(0, Math.min(100, Number(evo.progress_pct || 0)));

    setText("sideEvoPct", `${pct.toFixed(0)}%`);
    setText("sideEvoLevel", `Nível ${evo.level || 1}`);
    setText("sideEvoStatus", evo.adaptation_tone === "warning" ? "Adaptando..." : "🔄 Auto");
    const sideBar = document.getElementById("sideEvoBar");
    if (sideBar) sideBar.style.width = `${pct}%`;

    const mainBar = document.getElementById("evoMainBar");
    if (mainBar) mainBar.style.width = `${pct}%`;
    setText("evoLevelBadge", `Nível ${evo.level || 1} • ${evo.stage_name || ""} (${pct.toFixed(0)}%)`);
    setText("evoAdaptationBadge", evo.adaptation_status || "🟢 Sincronizada");
    setText("evoNextMilestone", `Próximo marco: ${evo.next_milestone || "Evolução contínua"}`);

    setText("evoCandlesVal", `${Number(p.candles_count || 0).toLocaleString("pt-BR")} / ${Number(p.candles_target || 3000).toLocaleString("pt-BR")}`);
    setText("evoMacroVal", `${p.macro_snapshots || 0} / ${p.macro_target || 100}`);
    setText("evoCyclesVal", `${p.learning_cycles || 0} ciclo(s) (v${p.model_version || 1})`);
    setText("evoAccVal", p.eval_total > 0 ? `${Number(p.eval_accuracy_pct || 0).toFixed(1)}% (${p.eval_total})` : "Coletando...");

    const oilChg = Number(m.oil_change_pct || 0);
    setText("globOilVal", m.oil_price > 0 ? `$${Number(m.oil_price).toFixed(2)}` : "--");
    setText("globOilChg", `${oilChg >= 0 ? "+" : ""}${oilChg.toFixed(2)}%`, `market-metric-sub ${oilChg <= 2.0 ? "text-up" : "text-down"}`);

    const goldChg = Number(m.gold_change_pct || 0);
    const silChg = Number(m.silver_change_pct || 0);
    setText("globGoldVal", m.gold_price > 0 ? `$${Number(m.gold_price).toLocaleString("en-US", { maximumFractionDigits: 0 })}` : "--");
    setText("globSilverChg", `Ouro ${goldChg >= 0 ? "+" : ""}${goldChg.toFixed(1)}% • Prata ${silChg >= 0 ? "+" : ""}${silChg.toFixed(1)}%`);

    const reChg = Number(m.rare_earth_change_pct || 0);
    setText("globRareVal", m.rare_earth_price > 0 ? `$${Number(m.rare_earth_price).toFixed(2)}` : "--");
    setText("globRareChg", `${reChg >= 0 ? "+" : ""}${reChg.toFixed(2)}%`, `market-metric-sub ${reChg >= 0 ? "text-up" : "text-down"}`);

    const copChg = Number(m.copper_change_pct || 0);
    setText("globCopperVal", m.copper_price > 0 ? `$${Number(m.copper_price).toFixed(2)}` : "--");
    setText("globCopperChg", `${copChg >= 0 ? "+" : ""}${copChg.toFixed(2)}%`, `market-metric-sub ${copChg >= 0 ? "text-up" : "text-down"}`);

    const warM = Number(m.war_geopolitics_mentions || 0);
    setText("globWarVal", `${warM} notícia(s)`, `market-metric-value ${warM >= 3 ? "text-down" : "text-up"}`);
    setText("globWarNote", warM >= 3 ? "Atenção geopolítica elevada" : "Estável nas manchetes");

    const cliM = Number(m.climate_energy_mentions || 0);
    const minM = Number(m.rare_earth_minerals_mentions || 0);
    setText("globClimateVal", `${cliM} clima/energia`);
    setText("globMineralsNote", `Minérios/Terras Raras: ${minM}`);
  } catch (_) {
    // silencioso
  }
}

export function cleanupAiCenterTimers() {
  if (autoTrainCountdownTimer) {
    clearInterval(autoTrainCountdownTimer);
    autoTrainCountdownTimer = null;
  }
  if (aiTrainPollTimer) {
    clearInterval(aiTrainPollTimer);
    aiTrainPollTimer = null;
  }
}

let connHubBound = false;

export async function fetchConnectivityHubPanel(force = false) {
  try {
    const probeBtn = document.getElementById("btnProbeConnHub");
    const healBtn = document.getElementById("btnHealConnHub");
    if ((probeBtn || healBtn) && !connHubBound) {
      connHubBound = true;
      if (probeBtn) {
        probeBtn.addEventListener("click", async () => {
          probeBtn.disabled = true;
          try {
            await fetchConnectivityHubPanel(true);
            showToast("🔄 Diagnóstico completo de conexões atualizado!", "info");
          } finally {
            probeBtn.disabled = false;
          }
        });
      }
      if (healBtn) {
        healBtn.addEventListener("click", async () => {
          healBtn.disabled = true;
          healBtn.textContent = "⏳ Reconectando...";
          try {
            const data = await apiPost("/api/connectivity/heal", null, 30000);
            if (data.hub) {
              showToast(`🔧 Auto-Healing concluído — Saúde Global: ${data.hub.health_score}%`, "success");
              await fetchConnectivityHubPanel(false);
            } else {
              showToast("Falha ao executar Auto-Healing de conexões.", "error");
            }
          } catch (_) {
            showToast("Erro ao acionar Auto-Healing.", "error");
          } finally {
            healBtn.disabled = false;
            healBtn.textContent = "🔧 Auto-Reconectar";
          }
        });
      }
    }

    const h = await apiGet(`/api/connectivity/hub?force=${force ? "true" : "false"}`);
    const score = Number(h.health_score || 0);
    setText("connHubScoreBadge", `Saúde: ${score}% (${h.overall_ok ? "100% Estável" : `${(h.degraded_components || []).length} alerta(s)`})`);
    setText("connHubSubtitle", `Última sonda: ${h.checked_at || "--"} • Auto-heals: ${(h.stats && h.stats.auto_heals_total) || 0}`);

    const grid = document.getElementById("connHubGrid");
    if (!grid) return;

    const api = h.api || {};
    const site = h.site || {};
    const mt5 = h.mt5 || {};
    const yahoo = (h.feeds && h.feeds.yahoo) || {};
    const binance = (h.feeds && h.feeds.binance) || {};
    const tg = (h.notifications && h.notifications.telegram) || {};
    const bots = h.bots || {};
    const db = h.database || {};

    const cards = [
      {
        label: "Servidor API Local",
        ok: Boolean(api.online),
        val: api.online ? `🟢 ON (${api.latency_ms}ms)` : `🔴 OFF (${api.error || "erro"})`,
      },
      {
        label: "Site Público",
        ok: !site.configured || Boolean(site.online),
        val: site.configured
          ? site.online
            ? `🟢 ON (${site.latency_ms}ms)`
            : `🔴 OFF (${site.error || "fora"})`
          : "⚪ Local (não definido)",
      },
      {
        label: "Exness MT5",
        ok: !mt5.configured || Boolean(mt5.connected),
        val: mt5.connected
          ? `🟢 ${String(mt5.mode || "demo").toUpperCase()} (${mt5.latency_ms ?? 0}ms)`
          : mt5.configured
          ? "🟡 Aguardando terminal"
          : "⚪ Sem credenciais",
      },
      {
        label: "Yahoo Finance (Multi-Host)",
        ok: Boolean(yahoo.online),
        val: yahoo.online ? `🟢 ON (${yahoo.latency_ms}ms)` : "⚠️ Failover ativo",
      },
      {
        label: "Binance (3 Mirrors)",
        ok: Boolean(binance.online),
        val: binance.online ? `🟢 ON (${binance.latency_ms}ms)` : "🔴 OFF",
      },
      {
        label: "Telegram Bot 24/7",
        ok: !tg.configured || Boolean(tg.online),
        val: tg.online
          ? `🟢 ${tg.bot_username || "ON"} (${tg.latency_ms}ms)`
          : tg.configured
          ? "🔴 Erro API"
          : "⚪ Não configurado",
      },
      {
        label: "Robô IA Demo (4h)",
        ok: Boolean(bots.demo_running),
        val: bots.demo_running ? `🟢 PID ${bots.demo_pid}` : "🔴 Parado",
      },
      {
        label: "SQLite (WAL)",
        ok: Boolean(db.ok),
        val: db.ok ? `🟢 ${Number(db.candles || 0).toLocaleString("pt-BR")} velas (${db.size_mb} MB)` : "🔴 Erro DB",
      },
    ];

    grid.innerHTML = cards
      .map(
        (c) => `
          <div class="evo-pillar">
            <span class="market-metric-label">${escapeHtml(c.label)}</span>
            <strong class="mono-val ${c.ok ? "text-up" : "text-down"}">${escapeHtml(c.val)}</strong>
          </div>
        `
      )
      .join("");
  } catch (_) {
    // silencioso
  }
}

let microBankrollBound = false;

export async function fetchMicroBankrollPanel() {
  try {
    const saveBtn = document.getElementById("btnSaveMicroBankroll");
    if (saveBtn && !microBankrollBound) {
      microBankrollBound = true;
      saveBtn.addEventListener("click", async () => {
        saveBtn.disabled = true;
        try {
          const brl = Number(document.getElementById("microInitialBrlInput")?.value || 200);
          const mult = Number(document.getElementById("microTargetMultSelect")?.value || 2);
          const accType = document.getElementById("microAccountTypeSelect")?.value || "cent";
          const autoAdv = Boolean(document.getElementById("microAutoAdvanceCheck")?.checked ?? true);
          const acc = state.activeAccount === "live" ? "live" : "demo";
          await apiPost(`/api/accounts/micro-bankroll?account=${acc}`, {
            enabled: true,
            initial_brl: brl,
            target_multiplier: mult,
            account_type: accType,
            auto_advance_cycle: autoAdv,
            lock_on_target: !autoAdv,
          });
          showToast(`Plano Micro-Caixa atualizado: R$ ${brl.toFixed(0)} → R$ ${(brl * mult).toFixed(0)} (${accType.toUpperCase()} • ${autoAdv ? "Rollover Infinito" : "Trava Manual"})`, "success");
          await fetchMicroBankrollPanel();
        } catch (err) {
          showToast(err?.payload?.detail || "Falha de comunicação ao salvar Micro-Caixa.", "error");
        } finally {
          saveBtn.disabled = false;
        }
      });
    }

    const acc = state.activeAccount === "live" ? "live" : "demo";
    const p = await apiGet(`/api/accounts/micro-bankroll?account=${acc}`);
    const st = p.stage || {};
    const cfg = p.config || {};
    const bsync = p.broker_sync || {};

    const syncTag = bsync.live_synced
      ? ` • Exness ${String(bsync.account || acc).toUpperCase()} Ao Vivo`
      : bsync.source === "exness_cached_db"
      ? ` • Exness ${String(bsync.account || acc).toUpperCase()} (Último Saldo)`
      : "";
    setText("microStageBadge", `Ciclo #${p.cycle_number || 1} • ${st.name || "Fase 1"}${syncTag}`);
    setText("microProgressBadge", `${Number(p.progress_pct || 0).toFixed(1)}% p/ ${Number(cfg.target_multiplier || 2).toFixed(1)}×`);
    setText(
      "microEquityVal",
      `R$ ${Number(p.current_equity_brl || 300).toFixed(2)} → R$ ${Number(p.target_equity_brl || 600).toFixed(2)} ($${Number(p.current_equity_usd || 52.63).toFixed(2)}${bsync.free_margin_usd != null ? ` • Livre $${Number(bsync.free_margin_usd).toFixed(2)}` : ""})`
    );
    setText(
      "microRiskTradeVal",
      `${Number(p.risk_per_trade_pct || 2.5).toFixed(1)}% (R$ ${Number(p.risk_per_trade_brl || 5).toFixed(2)} / $${Number(p.risk_per_trade_usd || 0.9).toFixed(2)})`
    );
    setText(
      "microLimitsVal",
      `Stop R$ ${Number(p.daily_loss_limit_brl || 10).toFixed(2)} / Piso R$ ${Number(p.protected_floor_brl || 160).toFixed(2)}`
    );
    const ladder = (p.milestones_ladder || []).slice(0, 3).map((s) => `R$ ${Number(s.to_brl || 0).toFixed(0)}`).join(" → ");
    const compat = p.compatible_symbols || [];
    setText(
      "microCompatVal",
      ladder ? `${ladder} (${compat.length} ativos ${String(cfg.account_type || "standard").toUpperCase()})` : `${compat.length} ativos`
    );
    setText("microBankrollTip", p.broker_tip || st.summary || "");

    const bar = document.getElementById("microProgressBar");
    if (bar) bar.style.width = `${Math.max(0, Math.min(100, Number(p.progress_pct || 0)))}%`;

    const brlInput = document.getElementById("microInitialBrlInput");
    if (brlInput && document.activeElement !== brlInput && cfg.initial_brl) brlInput.value = String(cfg.initial_brl);
    const multSel = document.getElementById("microTargetMultSelect");
    if (multSel && document.activeElement !== multSel && cfg.target_multiplier) {
      const mv = String(Number(cfg.target_multiplier));
      if (Array.from(multSel.options).some((o) => o.value === mv)) multSel.value = mv;
    }
    const typeSel = document.getElementById("microAccountTypeSelect");
    if (typeSel && document.activeElement !== typeSel && cfg.account_type) typeSel.value = cfg.account_type;
    const autoChk = document.getElementById("microAutoAdvanceCheck");
    if (autoChk && document.activeElement !== autoChk) autoChk.checked = Boolean(cfg.auto_advance_cycle ?? true);
  } catch (_) {
    // silencioso
  }
}

let goalsPhaseBtnBound = false;

export async function fetchAiGoalsPanel() {
  try {
    const btn = document.getElementById("btnRunNextEvoPhase");
    if (btn && !goalsPhaseBtnBound) {
      goalsPhaseBtnBound = true;
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        try {
          const data = await apiPost("/api/ai/train/evolution-phase");
          if (data.status === "started") {
            showToast(data.message || "Próxima fase de evolução iniciada!", "success");
            pollAiTrainStatus();
          } else {
            showToast(data.message || data.detail || "Não foi possível iniciar a fase.", "warning");
          }
        } catch (err) {
          showToast(err?.payload?.detail || err?.message || "Erro ao disparar fase de evolução.", "error");
        } finally {
          btn.disabled = false;
        }
      });

      const addGoalBtn = document.getElementById("btnAddCustomGoal");
      if (addGoalBtn) {
        addGoalBtn.addEventListener("click", async () => {
          const title = String(document.getElementById("newGoalTitleInput")?.value || "").trim();
          const targetVal = Number(document.getElementById("newGoalTargetInput")?.value || 0);
          const unit = String(document.getElementById("newGoalUnitSelect")?.value || "USD");
          if (title.length < 3 || !Number.isFinite(targetVal) || targetVal <= 0) {
            showToast("Informe um nome (3+ letras) e um valor positivo para a nova meta.", "warning");
            return;
          }
          const code = "custom_" + title.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 32);
          addGoalBtn.disabled = true;
          try {
            await apiPost("/api/ai/goals/custom", {
              code,
              title,
              target_value: targetVal,
              unit,
              step_mult: 1.5,
              xp_reward: 350,
            });
            showToast(`Nova meta criada: ${title} (${targetVal} ${unit}) — sobe automaticamente ao bater!`, "success");
            const tIn = document.getElementById("newGoalTitleInput");
            const vIn = document.getElementById("newGoalTargetInput");
            if (tIn) tIn.value = "";
            if (vIn) vIn.value = "";
            await fetchAiGoalsPanel();
          } catch (err) {
            showToast(err?.payload?.detail || "Erro ao salvar nova meta.", "error");
          } finally {
            addGoalBtn.disabled = false;
          }
        });
      }
    }

    const data = await apiGet("/api/ai/goals");
    const gs = data.goals_state || {};
    const post = data.posture || {};
    const reg = post.regime || {};
    const drift = post.drift || {};
    const stag = post.stagnation || {};
    const curr = data.curriculum || {};

    setText(
      "aiGoalsRankBadge",
      `Nível ${gs.infinite_level || 1} • ${gs.rank_title || "Observador"} (${Number(gs.total_xp || 0).toLocaleString("pt-BR")} / ${Number(gs.xp_next_level || 250).toLocaleString("pt-BR")} XP)`
    );
    setText("aiGoalsPostureBadge", post.label || "⚖️ Equilibrada");
    setText("aiGoalsRegimeVal", `${reg.label || "Observando"} (ADX ${Number(reg.adx_14 || 0).toFixed(0)})`);
    setText("aiGoalsPostureVal", `${post.mode || "BALANCED"} (${Number(post.score_delta || 0) >= 0 ? "+" : ""}${Number(post.score_delta || 0).toFixed(1)} pts)`);
    setText("aiGoalsNextPhaseVal", (curr.next_phase && curr.next_phase.label) || "Fase 1");
    setText(
      "aiGoalsDriftVal",
      drift.drift_detected
        ? `⚠️ Drift (${(drift.reasons || []).join(", ")})`
        : stag.stagnation_detected
        ? `🔥 Platô (${(stag.reasons || []).join(", ")})`
        : `🟢 Expansão Ativa (${Number(drift.recent_win_rate_pct || 50).toFixed(0)}% rec.)`
    );

    const listEl = document.getElementById("aiGoalsList");
    if (listEl && Array.isArray(gs.goals)) {
      listEl.innerHTML = gs.goals
        .map((g) => {
          const pct = Math.max(0, Math.min(100, Number(g.progress_pct || 0)));
          return `
            <div class="evo-pillar" title="${escapeHtml(g.description || "")}">
              <span class="market-metric-label">${escapeHtml(g.title)} (Nível ${escapeHtml(g.tier)})</span>
              <strong class="mono-val ${g.achieved ? "text-up" : ""}">${escapeHtml(g.current_value)} / ${escapeHtml(g.target_value)} ${escapeHtml(g.unit)} (${pct.toFixed(0)}%)</strong>
              <div class="kpi-progress-bar" style="margin-top:0.3rem;">
                <div class="kpi-progress-fill" style="width:${pct}%;"></div>
              </div>
            </div>
          `;
        })
        .join("");
    }
  } catch (_) {
    // silencioso
  }
}

export async function fetchAiErrorLessons() {
  try {
    const sym = state.activeSymbol || "AAPL/USD";
    const tf = state.activeTimeframe || "4h";
    const q = new URLSearchParams({ symbol: sym, timeframe: tf, limit: "8" });
    const rep = await apiGet(`/api/ai/error-lessons?${q.toString()}`);

    const countEl = document.getElementById("errLearnCountBadge");
    const rulesEl = document.getElementById("errLearnRulesBadge");
    const subEl = document.getElementById("errLearnSummarySub");
    const chipsEl = document.getElementById("errLearnRulesList");
    const tbody = document.getElementById("errLearnTableBody");

    const total14 = Number(rep.total_errors_14d || 0);
    const rules = rep.active_rules || [];
    if (countEl) countEl.textContent = `${total14} erro(s) (14d)`;
    if (rulesEl) rulesEl.textContent = `${rules.length} trava(s) ativa(s)`;
    if (subEl) {
      const slBoost = Number(rep.sl_atr_boost || 1.0);
      const pen = Number(rep.base_confidence_penalty_pct || 0);
      subEl.textContent =
        rules.length > 0
          ? `Adaptação ativa: ${rules.length} padrão(ões) de erro protegido(s) • Ajuste SL/ATR: ${slBoost.toFixed(2)}x • Penalidade extra: +${pen.toFixed(1)}%`
          : "Monitorando cada previsão e trade: se houver erro, todos os parâmetros são analisados automaticamente.";
    }
    if (chipsEl) {
      chipsEl.innerHTML = rules
        .map(
          (r) =>
            `<span class="sent-chip negativo" title="${escapeHtml(r.advice || "")}">🛡️ ${escapeHtml(r.label)} (${escapeHtml(r.count)}x • ${escapeHtml(r.action)})</span>`
        )
        .join("");
    }
    if (tbody) {
      const items = rep.recent_errors || [];
      if (!items.length) {
        tbody.innerHTML =
          '<tr><td colspan="5" class="empty-cell">Nenhum erro analisado ainda neste par/timeframe. A auto-análise roda automaticamente a cada falha.</td></tr>';
      } else {
        tbody.innerHTML = items
          .map((e) => {
            const isTradeLoss = e.source === "TRADE_LOSS" || e.source === "XTB_TRADE_LOSS";
            const srcLabel = e.source === "XTB_TRADE_LOSS" ? "XTB (Prejuízo)" : isTradeLoss ? "Trade (Prejuízo)" : "Previsão (Falso +)";
            const metric = isTradeLoss
              ? `$${Number(e.pnl_usd || 0).toFixed(2)} (${Number(e.pnl_pct || 0).toFixed(2)}%)`
              : `Prob. ${(Number(e.prob_up || 0) * 100).toFixed(1)}%`;
            return `
              <tr>
                <td class="dim">${escapeHtml(e.created_at || "")}</td>
                <td><span class="side-pill sell">${escapeHtml(srcLabel)}</span></td>
                <td><strong>${escapeHtml(e.primary_label || e.primary_cause)}</strong></td>
                <td class="mono-val text-down">${escapeHtml(metric)}</td>
                <td class="dim">${escapeHtml(e.lesson_text || "")}</td>
              </tr>
            `;
          })
          .join("");
      }
    }
  } catch (_) {
    // silencioso
  }
}


export async function fetchAiV5Status() {
  try {
    const sym = encodeURIComponent(state.activeSymbol || "BTC/USDT");
    const tf = encodeURIComponent(state.activeTimeframe || "4h");
    const data = await apiGet(`/api/ai/v5-status?symbol=${sym}&timeframe=${tf}&limit=10`);

    const onnxBadge = document.getElementById("aiV5OnnxBadge");
    if (onnxBadge) {
      onnxBadge.textContent = data.onnx_ready ? "✅ SeqNet ONNX Ativa" : "⚪ ONNX Offline";
      onnxBadge.className = data.onnx_ready ? "xtb-tag" : "badge badge-subtle";
    }

    const drift = data.drift_monitor || {};
    const sev = String(drift.severity || "ok").toUpperCase();
    const driftBadge = document.getElementById("aiV5DriftBadge");
    if (driftBadge) {
      const psiVal = Number(drift.max_psi || 0).toFixed(3);
      driftBadge.textContent = `Drift: ${sev} (PSI ${psiVal})`;
      driftBadge.className = sev === "OK" ? "badge badge-subtle" : "side-pill sell";
    }

    const ens = data.ensemble_v5 || {};
    const hm = ens.holdout_metrics || {};
    setText("aiV5Auc", hm.roc_auc != null ? Number(hm.roc_auc).toFixed(4) : "--");
    setText(
      "aiV5LossSub",
      hm.log_loss != null
        ? `LogLoss: ${Number(hm.log_loss).toFixed(4)} • Brier: ${Number(hm.brier_score || 0).toFixed(4)}`
        : "Aguardando avaliação holdout"
    );

    const weights = (ens.stacking && ens.stacking.weights) || [];
    if (weights.length >= 2) {
      setText("aiV5Weights", `${(weights[0] * 100).toFixed(0)}% / ${(weights[1] * 100).toFixed(0)}%`);
      setText("aiV5SourcesSub", `LGBM ${(weights[0] * 100).toFixed(1)}% • SeqNet ONNX ${(weights[1] * 100).toFixed(1)}%`);
    }

    const sb = data.scoreboard_global || data.scoreboard_symbol || {};
    const totalRes = Number(sb.total_resolved || 0);
    const entries = Number(sb.shadow_entries || 0);
    setText("aiV5ShadowWinRate", entries > 0 ? `${(Number(sb.shadow_win_rate || 0) * 100).toFixed(1)}%` : "Shadow ativo");
    setText(
      "aiV5ShadowCounts",
      `Resolvidas: ${totalRes} • Entradas: ${entries} (TP ${Number(sb.shadow_tp || 0)} × SL ${Number(sb.shadow_sl || 0)})`
    );

    const rows = data.recent_shadow || [];
    if (rows.length > 0) {
      const last = rows[0];
      setText("aiV5LastEns", `${(Number(last.prob_ensemble || 0) * 100).toFixed(1)}%`);
      setText("aiV5LastRegime", `${last.symbol} • Regime: ${last.regime || "normal"}`);
    } else {
      setText("aiV5LastEns", "--");
      setText("aiV5LastRegime", "Aguardando próximo candle fechado 4h");
    }

    const tbody = document.getElementById("aiV5ShadowTbody");
    if (tbody) {
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="ai-v5-empty">Nenhuma leitura Shadow registrada ainda neste ativo.</td></tr>';
      } else {
        tbody.innerHTML = rows
          .slice(0, 8)
          .map((r) => {
            const lg = r.prob_lgbm != null ? `${(Number(r.prob_lgbm) * 100).toFixed(1)}%` : "--";
            const sq = r.prob_seqnet != null ? `${(Number(r.prob_seqnet) * 100).toFixed(1)}%` : "--";
            const ep = `${(Number(r.prob_ensemble || 0) * 100).toFixed(1)}%`;
            const actPill = r.would_enter
              ? '<span class="side-pill buy">ENTRAR</span>'
              : '<span class="badge badge-subtle">AGUARDAR</span>';
            return `
              <tr>
                <td><strong>${escapeHtml(r.symbol || "")}</strong></td>
                <td class="dim mono-val">${escapeHtml(r.recorded_at || "")}</td>
                <td class="mono-val">${lg}</td>
                <td class="mono-val accent-cyan">${sq}</td>
                <td class="mono-val"><strong>${ep}</strong></td>
                <td class="dim">${escapeHtml(r.regime || "normal")}</td>
                <td>${actPill}</td>
              </tr>
            `;
          })
          .join("");
      }
    }
  } catch (_) {
    // silencioso
  }
}


export async function fetchAiMarketContext() {
  try {
    const data = await apiGet("/api/ai/market-context?limit=12");
    if (!data) return;
    const lr = data.live_readiness || {};
    const trades = Number(lr.demo_trades || 0);
    const goal = Number(lr.goal_trades || 30);
    const pct = Math.max(0, Math.min(100, Number(lr.progress_pct || 0)));
    const pnl = Number(lr.demo_pnl_usd || 0);
    const approved = lr.approved_models || [];

    setText("mcLiveGoalBadge", `Meta Demo: ${trades}/${goal} (${pct}%)`);
    setText("mcApprovedModelsBadge", `Aprovados Live: ${approved.length}`);
    setText(
      "mcLiveProgressLabel",
      `Progresso até Conta Real Cent: ${trades}/${goal} trades fechados em Demo (${pct}%)`
    );
    const pnlEl = document.getElementById("mcLivePnlLabel");
    if (pnlEl) {
      pnlEl.textContent = `PnL Demo: ${pnl >= 0 ? "+" : ""}$${pnl.toFixed(2)}`;
      pnlEl.className = `mono-val ${pnl >= 0 ? "text-up" : "text-down"}`;
    }
    const bar = document.getElementById("mcLiveProgressBar");
    if (bar) bar.style.width = `${pct}%`;

    const listEl = document.getElementById("mcApprovedModelsList");
    if (listEl) {
      if (approved.length > 0) {
        const items = approved.map(
          (m) => `${escapeHtml(m.symbol)} (${escapeHtml(m.timeframe)} • PF ${Number(m.profit_factor).toFixed(2)})`
        );
        listEl.innerHTML = `✅ <strong>Modelos aprovados nos gates Live:</strong> ${items.join(" • ")}`;
      } else {
        listEl.textContent = "Aguardando modelos aprovarem todos os gates quantitativos.";
      }
    }

    const tbody = document.getElementById("mcAssetsTbody");
    const assets = data.assets || [];
    if (tbody) {
      if (!assets.length) {
        tbody.innerHTML = '<tr><td colspan="7" class="ai-v5-empty">Nenhum snapshot de valorização gravado ainda.</td></tr>';
      } else {
        const zoneMap = {
          NEAR_RESISTANCE: '<span class="side-pill sell">RESISTÊNCIA</span>',
          NEAR_SUPPORT: '<span class="side-pill buy">SUPORTE</span>',
          BREAKOUT_ABOVE_PDH: '<span class="side-pill buy">ROMP. PDH</span>',
          BREAKDOWN_BELOW_PDL: '<span class="side-pill sell">ROMP. PDL</span>',
          MID_RANGE: '<span class="badge badge-subtle">MEIO</span>',
        };
        tbody.innerHTML = assets
          .map((a) => {
            const ret24 = Number(a.ret_24h_pct || 0);
            const d24 = Number(a.delta_24h || 0);
            const ret7 = Number(a.ret_7d_pct || 0);
            const cls24 = ret24 >= 0 ? "text-up" : "text-down";
            const cls7 = ret7 >= 0 ? "text-up" : "text-down";
            const prob = Math.round(Number(a.open_up_prob || 0.5) * 100);
            let openPill = `<span class="badge badge-subtle">NEUTRO (${prob}%)</span>`;
            if (a.expected_open === "BULLISH_OPEN") {
              openPill = `<span class="side-pill buy">ALTA (${prob}%)</span>`;
            } else if (a.expected_open === "BEARISH_OPEN") {
              openPill = `<span class="side-pill sell">BAIXA (${100 - prob}%)</span>`;
            }
            const pdhPdl =
              a.pdh != null && a.pdl != null
                ? `${Number(a.pdh).toFixed(2)} / ${Number(a.pdl).toFixed(2)}`
                : "--";
            return `
              <tr>
                <td><strong>${escapeHtml(a.symbol)}</strong></td>
                <td class="mono-val">${Number(a.last_price).toFixed(2)}</td>
                <td class="mono-val ${cls24}">${d24 >= 0 ? "+" : ""}${d24.toFixed(2)} (${ret24 >= 0 ? "+" : ""}${ret24.toFixed(2)}%)</td>
                <td class="mono-val ${cls7}">${ret7 >= 0 ? "+" : ""}${ret7.toFixed(2)}%</td>
                <td>${openPill}</td>
                <td class="dim mono-val">${pdhPdl}</td>
                <td>${zoneMap[a.level_zone] || zoneMap.MID_RANGE}</td>
              </tr>
            `;
          })
          .join("");
      }
    }
  } catch (_) {
    // silencioso
  }
}
