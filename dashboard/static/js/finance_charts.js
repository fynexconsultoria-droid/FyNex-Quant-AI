/**
 * Renderizadores HiDPI de Gráficos Financeiros e Tooltips (FyNex Quant AI)
 */

import { escapeHtml, fmtSignedCompactUsd, fmtSignedUsd, fmtUsd } from "./utils.js";

const PALETTE = [
  "#00d4aa",
  "#0ecb81",
  "#3b82f6",
  "#f0b90b",
  "#6366f1",
  "#f6465d",
  "#14b8a6",
];

function setupHiDpiCanvas(canvas) {
  if (!canvas) return null;
  const parent = canvas.parentElement;
  const width = Math.max(180, Math.floor((parent ? parent.clientWidth : canvas.clientWidth) || 300));
  const height = Math.max(150, Math.floor((parent ? parent.clientHeight : canvas.clientHeight) || 260));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

export function renderEquityChart(financeState) {
  const canvas = document.getElementById("finEquityCanvas");
  const setup = setupHiDpiCanvas(canvas);
  if (!setup) return;
  const { ctx, width, height } = setup;

  const series = (financeState.data && financeState.data.equity_curve) || [];
  const mode = financeState.equityMode;

  const titleEl = document.getElementById("finEquityChartTitle");
  const subEl = document.getElementById("finEquityChartSub");
  if (titleEl && subEl) {
    if (mode === "equity") {
      titleEl.textContent = "Curva de Patrimônio (Equity Curve)";
      subEl.textContent = "Evolução cronológica do patrimônio real + posição flutuante atual";
    } else if (mode === "pnl") {
      titleEl.textContent = "PnL Acumulado do Período ($)";
      subEl.textContent = "Lucro/prejuízo líquido acumulado trade a trade";
    } else {
      titleEl.textContent = "Curva de Drawdown (%)";
      subEl.textContent = "Queda percentual a partir do topo histórico do período";
    }
  }

  if (series.length < 2) {
    ctx.fillStyle = "#8b95a5";
    ctx.font = "500 13px 'Plus Jakarta Sans', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Sem operações suficientes no período para traçar a curva.", width / 2, height / 2);
    return;
  }

  const values = series.map((pt) => {
    if (mode === "pnl") return Number(pt.cumulative_pnl || 0);
    if (mode === "drawdown") return Number(pt.drawdown_pct || 0);
    return Number(pt.equity || 0);
  });

  const pad = { top: 20, right: 20, bottom: 32, left: 74 };
  const plotW = Math.max(40, width - pad.left - pad.right);
  const plotH = Math.max(40, height - pad.top - pad.bottom);

  let minV = Math.min(...values);
  let maxV = Math.max(...values);
  if (mode === "drawdown") {
    maxV = 0;
    if (minV === 0) minV = -1;
  } else if (mode === "pnl") {
    minV = Math.min(minV, 0);
    maxV = Math.max(maxV, 0);
  }
  if (Math.abs(maxV - minV) < 1e-6) {
    minV -= 10;
    maxV += 10;
  } else {
    const margin = (maxV - minV) * 0.12;
    maxV += mode === "drawdown" ? 0 : margin;
    minV -= margin;
  }

  const xOf = (i) => pad.left + (i / (series.length - 1)) * plotW;
  const yOf = (v) => pad.top + ((maxV - v) / (maxV - minV)) * plotH;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "500 11px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  const yTicks = 5;
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const v = maxV - frac * (maxV - minV);
    const y = pad.top + frac * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();

    const lbl = mode === "drawdown" ? `${v.toFixed(2)}%` : fmtUsd(v);
    ctx.fillText(lbl, pad.left - 10, y);
  }

  const baseVal = mode === "equity" ? values[0] : 0;
  if (baseVal >= minV && baseVal <= maxV) {
    const by = yOf(baseVal);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.32)";
    ctx.beginPath();
    ctx.moveTo(pad.left, by);
    ctx.lineTo(width - pad.right, by);
    ctx.stroke();
    ctx.restore();
  }

  const lastVal = values[values.length - 1];
  const isPositive = mode === "drawdown" ? false : lastVal >= (mode === "equity" ? values[0] : 0);
  const strokeColor = mode === "drawdown" ? "#f43f5e" : isPositive ? "#10b981" : "#f43f5e";
  const gradTop = mode === "drawdown" ? "rgba(244, 63, 94, 0.04)" : isPositive ? "rgba(16, 185, 129, 0.30)" : "rgba(244, 63, 94, 0.28)";
  const gradBot = mode === "drawdown" ? "rgba(244, 63, 94, 0.30)" : "rgba(15, 23, 42, 0.0)";

  const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
  grad.addColorStop(0, gradTop);
  grad.addColorStop(1, gradBot);

  ctx.beginPath();
  ctx.moveTo(xOf(0), mode === "drawdown" ? yOf(0) : pad.top + plotH);
  for (let i = 0; i < series.length; i++) {
    ctx.lineTo(xOf(i), yOf(values[i]));
  }
  ctx.lineTo(xOf(series.length - 1), mode === "drawdown" ? yOf(0) : pad.top + plotH);
  ctx.closePath();
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  for (let i = 0; i < series.length; i++) {
    const x = xOf(i);
    const y = yOf(values[i]);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2.4;
  ctx.lineJoin = "round";
  ctx.stroke();

  if (series.length <= 40) {
    for (let i = 0; i < series.length; i++) {
      const x = xOf(i);
      const y = yOf(values[i]);
      ctx.beginPath();
      ctx.arc(x, y, i === financeState.equityHoverIdx ? 5.2 : 3, 0, Math.PI * 2);
      ctx.fillStyle = i === financeState.equityHoverIdx ? "#ffffff" : strokeColor;
      ctx.fill();
    }
  }

  ctx.fillStyle = "#64748b";
  ctx.font = "500 10.5px 'JetBrains Mono', monospace";
  ctx.textBaseline = "top";
  const maxLabels = Math.min(6, series.length);
  for (let k = 0; k < maxLabels; k++) {
    const idx = Math.round((k / Math.max(1, maxLabels - 1)) * (series.length - 1));
    ctx.textAlign = k === 0 ? "left" : k === maxLabels - 1 ? "right" : "center";
    ctx.fillText(series[idx].label || "", xOf(idx), height - pad.bottom + 9);
  }

  const hIdx = financeState.equityHoverIdx;
  if (hIdx >= 0 && hIdx < series.length) {
    const hx = xOf(hIdx);
    const hy = yOf(values[hIdx]);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = "rgba(0, 242, 254, 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx, pad.top);
    ctx.lineTo(hx, pad.top + plotH);
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(hx, hy, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = "#00f2fe";
    ctx.fill();
    ctx.strokeStyle = "#0b1120";
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}

export function renderDailyPnlChart(financeState) {
  const canvas = document.getElementById("finDailyCanvas");
  const setup = setupHiDpiCanvas(canvas);
  if (!setup) return;
  const { ctx, width, height } = setup;

  const daily = (financeState.data && financeState.data.daily_pnl) || [];
  const badge = document.getElementById("finDailyDaysBadge");
  if (badge) badge.textContent = `${daily.length} dia(s) ativo(s)`;

  if (!daily.length) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "500 13px Outfit, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Nenhuma operação fechada no período selecionado.", width / 2, height / 2);
    return;
  }

  const pad = { top: 18, right: 16, bottom: 32, left: 66 };
  const plotW = Math.max(40, width - pad.left - pad.right);
  const plotH = Math.max(40, height - pad.top - pad.bottom);

  const vals = daily.map((d) => Number(d.pnl_usd || 0));
  const maxAbs = Math.max(10, ...vals.map((v) => Math.abs(v))) * 1.15;
  const yOf = (v) => pad.top + ((maxAbs - v) / (2 * maxAbs)) * plotH;
  const zeroY = yOf(0);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.1)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "500 10.5px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of [maxAbs, maxAbs / 2, 0, -maxAbs / 2, -maxAbs]) {
    const y = yOf(v);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(fmtSignedUsd(v), pad.left - 8, y);
  }

  ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(pad.left, zeroY);
  ctx.lineTo(width - pad.right, zeroY);
  ctx.stroke();

  const slotW = plotW / daily.length;
  const barW = Math.max(6, Math.min(34, slotW * 0.62));

  daily.forEach((d, idx) => {
    const v = Number(d.pnl_usd || 0);
    const cx = pad.left + slotW * idx + slotW / 2;
    const x = cx - barW / 2;
    const yVal = yOf(v);
    const yTop = Math.min(zeroY, yVal);
    const bh = Math.max(2, Math.abs(yVal - zeroY));
    const hovered = idx === financeState.dailyHoverIdx;

    if (v >= 0) {
      ctx.fillStyle = hovered ? "#34d399" : "rgba(16, 185, 129, 0.85)";
    } else {
      ctx.fillStyle = hovered ? "#fb7185" : "rgba(244, 63, 94, 0.85)";
    }

    ctx.beginPath();
    const r = Math.min(4, barW / 2, bh / 2);
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(x, yTop, barW, bh, v >= 0 ? [r, r, 0, 0] : [0, 0, r, r]);
    } else {
      ctx.rect(x, yTop, barW, bh);
    }
    ctx.fill();

    const step = Math.max(1, Math.ceil(daily.length / 7));
    if (idx % step === 0 || idx === daily.length - 1) {
      ctx.fillStyle = "#64748b";
      ctx.font = "500 10px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(d.date.slice(5), cx, height - pad.bottom + 8);
    }
  });
}

export function renderDonutChart(financeState) {
  const canvas = document.getElementById("finDonutCanvas");
  const legendEl = document.getElementById("finDonutLegend");
  const centerVal = document.getElementById("finDonutCenterVal");
  const centerLbl = document.getElementById("finDonutCenterLbl");
  const titleEl = document.getElementById("finDonutTitle");
  const subEl = document.getElementById("finDonutSub");
  if (!canvas || !legendEl) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const size = 185;
  canvas.width = size * dpr;
  canvas.height = size * dpr;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, size, size);

  const isCat = financeState.donutMode === "category";
  const items = isCat
    ? (financeState.data && financeState.data.category_allocation) || []
    : (financeState.data && financeState.data.exit_reasons) || [];

  if (titleEl && subEl) {
    titleEl.textContent = isCat ? "Alocação por Classe" : "Eficiência de Saídas";
    subEl.textContent = isCat ? "Distribuição de volume financeiro" : "Motivos de encerramento das operações";
  }

  const cx = size / 2;
  const cy = size / 2;
  const radius = 68;
  const thickness = 20;

  if (!items.length) {
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = thickness;
    ctx.stroke();
    if (centerVal) centerVal.textContent = "0";
    if (centerLbl) centerLbl.textContent = "Sem dados";
    legendEl.innerHTML = '<div class="empty-state">Sem operações no período.</div>';
    return;
  }

  const totalCount = items.reduce((acc, it) => acc + Number(isCat ? it.trades : it.count || 0), 0);
  if (centerVal) centerVal.textContent = String(totalCount);
  if (centerLbl) centerLbl.textContent = isCat ? "Operações" : "Saídas";

  let startAngle = -Math.PI / 2;
  const reasonColors = {
    TAKE_PROFIT: "#10b981",
    STOP_LOSS: "#f43f5e",
    BREAKEVEN: "#f59e0b",
    TRAILING_STOP: "#00f2fe",
    MANUAL: "#38bdf8",
    SIGNAL: "#8b5cf6",
    OUTRO: "#64748b",
  };

  legendEl.innerHTML = items
    .map((it, idx) => {
      const share = Math.max(0.5, Number(it.share_pct || 0));
      const sliceAngle = (share / 100) * Math.PI * 2;
      const color = isCat ? PALETTE[idx % PALETTE.length] : reasonColors[it.reason] || PALETTE[idx % PALETTE.length];

      ctx.beginPath();
      ctx.arc(cx, cy, radius, startAngle, startAngle + sliceAngle - 0.03);
      ctx.strokeStyle = color;
      ctx.lineWidth = thickness;
      ctx.lineCap = "butt";
      ctx.stroke();
      startAngle += sliceAngle;

      const pnl = Number(it.pnl_usd || 0);
      const pnlCls = pnl > 0 ? "text-up" : pnl < 0 ? "text-down" : "dim";
      const countNum = isCat ? it.trades : it.count;
      return `
        <div class="fin-legend-item">
          <div class="fin-legend-left">
            <span class="fin-legend-dot" style="background:${color};"></span>
            <span class="fin-legend-name">${escapeHtml(it.label || it.category || it.reason)}</span>
          </div>
          <div class="fin-legend-right">
            <span class="dim">${Number(it.share_pct || 0).toFixed(0)}% (${Number(countNum || 0)})</span>
            <strong class="${pnlCls}">${fmtSignedUsd(pnl)}</strong>
          </div>
        </div>
      `;
    })
    .join("");
}

export function renderAssetBreakdown(financeState) {
  const container = document.getElementById("finAssetBars");
  const badge = document.getElementById("finAssetsCountBadge");
  if (!container) return;

  const assets = (financeState.data && financeState.data.asset_breakdown) || [];
  if (badge) badge.textContent = `${assets.length} ativo(s)`;

  if (!assets.length) {
    container.innerHTML = '<div class="empty-state">Nenhuma operação fechada no período selecionado.</div>';
    return;
  }

  const maxAbs = Math.max(1, ...assets.map((a) => Math.abs(Number(a.pnl_usd || 0))));
  container.innerHTML = assets
    .map((a) => {
      const pnl = Number(a.pnl_usd || 0);
      const pctW = Math.max(4, Math.min(100, (Math.abs(pnl) / maxAbs) * 100));
      const cls = pnl >= 0 ? "pos" : "neg";
      const txtCls = pnl > 0 ? "text-up" : pnl < 0 ? "text-down" : "dim";
      return `
        <div class="fin-asset-row">
          <div class="fin-asset-meta">
            <span class="fin-asset-sym">${escapeHtml(a.symbol)}</span>
            <span class="fin-asset-sub">${Number(a.trades || 0)}x • ${Number(a.win_rate_pct || 0).toFixed(0)}% WR</span>
          </div>
          <div class="fin-asset-track">
            <div class="fin-asset-fill ${cls}" style="width: ${pctW.toFixed(1)}%;"></div>
          </div>
          <span class="fin-asset-pnl ${txtCls}">${fmtSignedUsd(pnl)}</span>
        </div>
      `;
    })
    .join("");
}

export function renderCalendarHeatmap(financeState) {
  const grid = document.getElementById("finHeatmapGrid");
  if (!grid) return;

  const days = (financeState.data && financeState.data.calendar_35d) || [];
  if (!days.length) {
    grid.innerHTML = '<div class="empty-state">Calendário indisponível.</div>';
    return;
  }

  const maxAbs = Math.max(10, ...days.map((d) => Math.abs(Number(d.pnl_usd || 0))));
  grid.innerHTML = days
    .map((d) => {
      const pnl = Number(d.pnl_usd || 0);
      const trades = Number(d.trades || 0);
      let lvl = "";
      if (trades > 0) {
        const ratio = Math.abs(pnl) / maxAbs;
        if (pnl > 0) lvl = ratio > 0.65 ? "lvl-pos-3" : ratio > 0.28 ? "lvl-pos-2" : "lvl-pos-1";
        else if (pnl < 0) lvl = ratio > 0.65 ? "lvl-neg-3" : ratio > 0.28 ? "lvl-neg-2" : "lvl-neg-1";
      }
      const valCls = pnl > 0 ? "text-up" : pnl < 0 ? "text-down" : "dim";
      const title = `${d.date}: ${fmtSignedUsd(pnl)} (${trades} ops, ${d.wins || 0}W)`;
      return `
        <div class="fin-cal-cell ${lvl}" title="${escapeHtml(title)}">
          <span class="fin-cal-date">${escapeHtml(d.day_label)}</span>
          <span class="fin-cal-val ${valCls}">${trades > 0 ? fmtSignedCompactUsd(pnl) : "—"}</span>
          <span class="fin-cal-trades">${trades > 0 ? `${trades} op` : ""}</span>
        </div>
      `;
    })
    .join("");
}

export function bindFinanceCanvasTooltips(financeState) {
  const eqCanvas = document.getElementById("finEquityCanvas");
  const eqTip = document.getElementById("finEquityTooltip");
  if (eqCanvas && eqTip) {
    eqCanvas.addEventListener("mousemove", (ev) => {
      const series = (financeState.data && financeState.data.equity_curve) || [];
      if (series.length < 2) return;
      const rect = eqCanvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const padLeft = 74;
      const padRight = 20;
      const plotW = Math.max(40, rect.width - padLeft - padRight);
      const frac = Math.max(0, Math.min(1, (x - padLeft) / plotW));
      const idx = Math.round(frac * (series.length - 1));
      if (financeState.equityHoverIdx !== idx) {
        financeState.equityHoverIdx = idx;
        renderEquityChart(financeState);
      }
      const pt = series[idx];
      const pnlCls = Number(pt.trade_pnl || 0) >= 0 ? "text-up" : "text-down";
      eqTip.innerHTML = `
        <div class="tt-title">${escapeHtml(pt.label)} • ${escapeHtml(pt.symbol || "")}</div>
        <div class="tt-row"><span class="tt-label">Equity</span><strong>${fmtUsd(pt.equity)}</strong></div>
        <div class="tt-row"><span class="tt-label">PnL Acum.</span><strong class="${Number(pt.cumulative_pnl) >= 0 ? "text-up" : "text-down"}">${fmtSignedUsd(pt.cumulative_pnl)}</strong></div>
        <div class="tt-row"><span class="tt-label">Evento</span><strong class="${pnlCls}">${fmtSignedUsd(pt.trade_pnl)}</strong></div>
        <div class="tt-row"><span class="tt-label">Drawdown</span><strong class="text-down">${Number(pt.drawdown_pct || 0).toFixed(2)}%</strong></div>
      `;
      const leftPos = Math.min(rect.width - 190, Math.max(10, x + 14));
      eqTip.style.left = `${leftPos}px`;
      eqTip.style.top = "14px";
      eqTip.classList.add("visible");
    });

    eqCanvas.addEventListener("mouseleave", () => {
      financeState.equityHoverIdx = -1;
      eqTip.classList.remove("visible");
      renderEquityChart(financeState);
    });
  }

  const dayCanvas = document.getElementById("finDailyCanvas");
  const dayTip = document.getElementById("finDailyTooltip");
  if (dayCanvas && dayTip) {
    dayCanvas.addEventListener("mousemove", (ev) => {
      const daily = (financeState.data && financeState.data.daily_pnl) || [];
      if (!daily.length) return;
      const rect = dayCanvas.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const padLeft = 66;
      const padRight = 16;
      const plotW = Math.max(40, rect.width - padLeft - padRight);
      const frac = Math.max(0, Math.min(0.9999, (x - padLeft) / plotW));
      const idx = Math.floor(frac * daily.length);
      if (financeState.dailyHoverIdx !== idx) {
        financeState.dailyHoverIdx = idx;
        renderDailyPnlChart(financeState);
      }
      const d = daily[idx];
      const pnlCls = Number(d.pnl_usd || 0) >= 0 ? "text-up" : "text-down";
      dayTip.innerHTML = `
        <div class="tt-title">📅 ${escapeHtml(d.date)}</div>
        <div class="tt-row"><span class="tt-label">PnL do Dia</span><strong class="${pnlCls}">${fmtSignedUsd(d.pnl_usd)}</strong></div>
        <div class="tt-row"><span class="tt-label">Operações</span><strong>${Number(d.trades || 0)} (${Number(d.wins || 0)}W / ${Number(d.losses || 0)}L)</strong></div>
      `;
      const leftPos = Math.min(rect.width - 185, Math.max(10, x + 12));
      dayTip.style.left = `${leftPos}px`;
      dayTip.style.top = "14px";
      dayTip.classList.add("visible");
    });

    dayCanvas.addEventListener("mouseleave", () => {
      financeState.dailyHoverIdx = -1;
      dayTip.classList.remove("visible");
      renderDailyPnlChart(financeState);
    });
  }
}
