/**
 * Central Financeira & Extrato Unificado (FyNex Quant AI)
 * Consome `/api/finance/overview` e delega renderização de gráficos HiDPI para `finance_charts.js`.
 */

import { apiGet } from "./api.js";
import {
  bindFinanceCanvasTooltips,
  renderAssetBreakdown,
  renderCalendarHeatmap,
  renderDailyPnlChart,
  renderDonutChart,
  renderEquityChart,
} from "./finance_charts.js";
import { state } from "./state.js";
import { escapeHtml, fmtSignedCompactUsd, fmtSignedUsd, fmtUsd, formatPrice, setText, showToast } from "./utils.js";

const financeState = {
  period: "30d",
  source: "all",
  equityMode: "equity",
  donutMode: "category",
  ledgerOutcome: "all",
  ledgerQuery: "",
  data: null,
  eventsBound: false,
  equityHoverIdx: -1,
  dailyHoverIdx: -1,
};

export function setFinanceSource(src) {
  const clean = String(src || "all").trim().toLowerCase();
  if (["all", "bot", "xtb"].includes(clean)) {
    financeState.source = clean;
  }
}

function updateSidebarBadge(summary) {
  const badge = document.getElementById("navFinancePnlBadge");
  if (!badge || !summary) return;
  const net = Number(summary.net_pnl_usd || 0);
  badge.textContent = fmtSignedCompactUsd(net);
  badge.classList.remove("pos-pill", "neg-pill");
  if (net > 0) badge.classList.add("pos-pill");
  else if (net < 0) badge.classList.add("neg-pill");
}

function renderSummary(summary) {
  if (!summary) return;

  setText("finHeroEquity", fmtUsd(summary.equity_usd));
  setText("finHeroBaseCap", `Capital base: ${fmtUsd(summary.starting_capital_usd)}`);

  const roiBadge = document.getElementById("finHeroRoiBadge");
  const roi = Number(summary.roi_pct || 0);
  if (roiBadge) {
    roiBadge.textContent = `${roi >= 0 ? "+" : ""}${roi.toFixed(2)}% ROI`;
    roiBadge.className = `finance-roi-badge ${roi > 0 ? "pos" : roi < 0 ? "neg" : "neutral"}`;
  }

  setText("finHeroBalance", fmtUsd(summary.balance_usd));
  setText("finHeroRealizedPeriod", `Realizado no período: ${fmtSignedUsd(summary.realized_pnl_usd)}`);

  const fl = Number(summary.floating_pnl_usd || 0);
  setText("finHeroFloating", fmtSignedUsd(fl), `finance-hero-metric-val ${fl > 0 ? "text-up" : fl < 0 ? "text-down" : ""}`);
  setText("finHeroOpenCount", `${summary.open_positions_count || 0} posição(ões) aberta(s)`);

  setText("finHeroFreeMargin", fmtUsd(summary.free_margin_usd));
  const usedM = Number(summary.used_margin_usd || 0);
  const eq = Math.max(1, Number(summary.equity_usd || 1));
  const freePct = Math.max(0, Math.min(100, (Number(summary.free_margin_usd || 0) / eq) * 100));
  const mlText = summary.margin_level_pct != null ? `Nível: ${summary.margin_level_pct}%` : "Saúde 100%";
  setText("finHeroMarginLevel", `Uso: ${fmtUsd(usedM)} • ${mlText}`);
  const bar = document.getElementById("finHeroMarginBar");
  if (bar) {
    bar.style.width = `${freePct.toFixed(1)}%`;
    bar.style.background =
      freePct < 30
        ? "linear-gradient(90deg, #f6465d, #f0b90b)"
        : "linear-gradient(90deg, #0ecb81, #00d4aa)";
  }

  const net = Number(summary.net_pnl_usd || 0);
  setText("finKpiNetPnl", fmtSignedUsd(net), `fin-kpi-val ${net > 0 ? "text-up" : net < 0 ? "text-down" : ""}`);
  setText("finKpiGrossProfit", `+${fmtUsd(summary.gross_profit_usd)}`);
  setText("finKpiGrossLoss", `-${fmtUsd(summary.gross_loss_usd)}`);

  const wr = Number(summary.win_rate_pct || 0);
  setText("finKpiWinRate", `${wr.toFixed(1)}%`);
  const winBar = document.getElementById("finKpiWinBar");
  if (winBar) winBar.style.width = `${Math.max(0, Math.min(100, wr))}%`;
  setText(
    "finKpiWinLossCount",
    `${summary.wins || 0}W • ${summary.losses || 0}L (${summary.total_trades || 0} trades)`
  );

  const pf = Number(summary.profit_factor || 0);
  setText(
    "finKpiProfitFactor",
    pf >= 9.99 ? "∞" : pf.toFixed(2),
    `fin-kpi-val ${pf >= 1.3 ? "text-up" : pf > 0 && pf < 1.0 ? "text-down" : ""}`
  );
  const payoff = Number(summary.payoff_ratio || 0);
  setText("finKpiPayoff", `Payoff: ${payoff >= 9.99 ? "∞" : payoff.toFixed(2)}x • Méd W ${fmtUsd(summary.avg_win_usd)}`);

  const exp = Number(summary.expectancy_usd || 0);
  setText("finKpiExpectancy", fmtSignedUsd(exp), `fin-kpi-val ${exp > 0 ? "text-up" : exp < 0 ? "text-down" : ""}`);
  const streak = Number(summary.current_streak || 0);
  const streakTxt =
    streak > 0 ? `Sequência: +${streak} vitória(s)` : streak < 0 ? `Sequência: ${streak} perda(s)` : "Sequência: neutra";
  setText("finKpiStreak", streakTxt);

  setText("finKpiDrawdown", `-${Number(summary.max_drawdown_pct || 0).toFixed(2)}%`);
  setText("finKpiSharpe", `${fmtUsd(summary.max_drawdown_usd)} • Sharpe ${Number(summary.sharpe_ratio || 0).toFixed(2)}`);

  setText("finKpiBestTrade", fmtSignedUsd(summary.best_trade_usd));
  setText("finKpiWorstTrade", fmtSignedUsd(summary.worst_trade_usd));

  updateSidebarBadge(summary);
}

function renderLedgerTable() {
  const tbody = document.getElementById("finLedgerBody");
  const sub = document.getElementById("finLedgerSub");
  if (!tbody) return;

  const allRows = (financeState.data && financeState.data.ledger) || [];
  const q = financeState.ledgerQuery.trim().toLowerCase();
  const outcome = financeState.ledgerOutcome;

  const filtered = allRows.filter((row) => {
    if (outcome === "win" && Number(row.pnl_usd || 0) <= 0) return false;
    if (outcome === "loss" && Number(row.pnl_usd || 0) >= 0) return false;
    if (q) {
      const hay = `${row.symbol} ${row.source_label} ${row.reason} ${row.side}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (sub) {
    sub.textContent = `Exibindo ${filtered.length} de ${allRows.length} operação(ões) encerrada(s) no período`;
  }

  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="10" class="empty-cell">Nenhuma operação encontrada com os filtros atuais.</td></tr>';
    return;
  }

  tbody.innerHTML = filtered
    .map((r) => {
      const pnl = Number(r.pnl_usd || 0);
      const roi = Number(r.pnl_pct || 0);
      const pnlCls = pnl > 0 ? "text-up" : pnl < 0 ? "text-down" : "dim";
      const sideCls = r.side === "BUY" ? "text-up" : "text-down";
      const srcCls = r.source === "xtb" ? "xtb" : "bot";
      let rCls = "";
      if (r.reason === "TAKE_PROFIT") rCls = "tp";
      else if (r.reason === "STOP_LOSS") rCls = "sl";
      else if (r.reason === "BREAKEVEN") rCls = "be";

      return `
        <tr>
          <td class="mono-val dim">${escapeHtml((r.closed_at || "").replace("T", " ").slice(0, 16))}</td>
          <td><span class="fin-source-tag ${srcCls}">${escapeHtml(r.source_label || r.source)}</span></td>
          <td class="mono-val"><strong>${escapeHtml(r.symbol)}</strong></td>
          <td class="mono-val ${sideCls}"><strong>${escapeHtml(r.side)}</strong></td>
          <td class="mono-val dim">${escapeHtml(r.size_label || "--")}</td>
          <td class="mono-val">${escapeHtml(formatPrice(r.entry_price, r.symbol))}</td>
          <td class="mono-val">${escapeHtml(formatPrice(r.exit_price, r.symbol))}</td>
          <td><span class="fin-reason-tag ${rCls}">${escapeHtml(r.reason)}</span></td>
          <td class="mono-val ${pnlCls}"><strong>${fmtSignedUsd(pnl)}</strong></td>
          <td class="mono-val ${pnlCls}">${roi >= 0 ? "+" : ""}${roi.toFixed(2)}%</td>
        </tr>
      `;
    })
    .join("");
}

export function renderAllFinanceCharts() {
  if (!financeState.data) return;
  renderEquityChart(financeState);
  renderDailyPnlChart(financeState);
  renderDonutChart(financeState);
  renderAssetBreakdown(financeState);
  renderCalendarHeatmap(financeState);
  renderLedgerTable();
}

export async function fetchFinanceOverview(showSuccessToast = false) {
  try {
    const acc = state.activeAccount === "live" ? "live" : "demo";
    const effSource = acc === "live" ? "bot" : financeState.source;
    const url = `/api/finance/overview?period=${encodeURIComponent(financeState.period)}&source=${encodeURIComponent(effSource)}&account=${encodeURIComponent(acc)}`;
    const data = await apiGet(url);
    financeState.data = data;
    renderSummary(data.summary);
    renderAllFinanceCharts();
    if (showSuccessToast) {
      showToast(
        acc === "live"
          ? "💎 Painel financeiro da CONTA REAL atualizado."
          : "🧪 Painel financeiro da CONTA DEMO atualizado.",
        "success"
      );
    }
  } catch (err) {
    if (showSuccessToast) {
      showToast(`Erro ao carregar dados financeiros: ${err.message || err}`, "error");
    }
  }
}

export function initFinanceUI() {
  if (financeState.eventsBound) return;
  financeState.eventsBound = true;

  document.querySelectorAll("#financePeriodFilters .fin-pill[data-period]").forEach((btn) => {
    btn.addEventListener("click", () => {
      financeState.period = btn.dataset.period || "30d";
      document.querySelectorAll("#financePeriodFilters .fin-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      fetchFinanceOverview(false);
    });
  });

  document.querySelectorAll("#financeSourceFilters .fin-pill[data-source]").forEach((btn) => {
    btn.addEventListener("click", () => {
      financeState.source = btn.dataset.source || "all";
      document.querySelectorAll("#financeSourceFilters .fin-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      fetchFinanceOverview(false);
    });
  });

  document.querySelectorAll("#finEquityModeTabs .fin-pill[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      financeState.equityMode = btn.dataset.mode || "equity";
      document.querySelectorAll("#finEquityModeTabs .fin-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderEquityChart(financeState);
    });
  });

  document.querySelectorAll("#finDonutModeTabs .fin-pill[data-dmode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      financeState.donutMode = btn.dataset.dmode || "category";
      document.querySelectorAll("#finDonutModeTabs .fin-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderDonutChart(financeState);
    });
  });

  document.querySelectorAll("#finLedgerOutcomeFilters .fin-pill[data-outcome]").forEach((btn) => {
    btn.addEventListener("click", () => {
      financeState.ledgerOutcome = btn.dataset.outcome || "all";
      document.querySelectorAll("#finLedgerOutcomeFilters .fin-pill").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderLedgerTable();
    });
  });

  const searchInp = document.getElementById("finLedgerSearch");
  if (searchInp) {
    searchInp.addEventListener("input", () => {
      financeState.ledgerQuery = searchInp.value || "";
      renderLedgerTable();
    });
  }

  const refreshBtn = document.getElementById("btnFinanceRefresh");
  if (refreshBtn) {
    refreshBtn.addEventListener("click", () => fetchFinanceOverview(true));
  }

  const exportBtn = document.getElementById("btnFinanceExportCsv");
  if (exportBtn) {
    exportBtn.addEventListener("click", () => {
      const acc = state.activeAccount === "live" ? "live" : "demo";
      const effSource = acc === "live" ? "bot" : financeState.source;
      const dlUrl = `/api/finance/export.csv?period=${encodeURIComponent(financeState.period)}&source=${encodeURIComponent(effSource)}&account=${encodeURIComponent(acc)}`;
      window.location.href = dlUrl;
      showToast(`⬇️ Gerando extrato CSV financeiro (${acc === "live" ? "Conta Real" : "Conta Demo"})...`, "info");
    });
  }

  bindFinanceCanvasTooltips(financeState);

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      const view = document.getElementById("view-finance");
      if (view && view.classList.contains("active")) {
        renderAllFinanceCharts();
      }
    }, 100);
  });
}
