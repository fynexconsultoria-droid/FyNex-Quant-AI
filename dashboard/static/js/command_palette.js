/**
 * FyNex Quant Desk v3 — Command Palette (Ctrl+K), Atalhos 1-6 & Sidebar Colapsável
 */

import { resizeChart } from "./chart.js";
import { state } from "./state.js";
import { escapeHtml } from "./utils.js";

const VIEW_COMMANDS = [
  { id: "view:terminal", section: "Áreas do Terminal", label: "Terminal Ao Vivo", meta: "Atalho 1", view: "terminal" },
  { id: "view:ai", section: "Áreas do Terminal", label: "Robô IA, Metas Infinitas & Conexões", meta: "Atalho 2", view: "ai" },
  { id: "view:portfolio", section: "Áreas do Terminal", label: "Portfólio & Mesa Multi-Ativos", meta: "Atalho 3", view: "portfolio" },
  { id: "view:finance", section: "Áreas do Terminal", label: "Central Financeira & Analytics", meta: "Atalho 4", view: "finance" },
  { id: "view:news", section: "Áreas do Terminal", label: "Notícias & Radar Global", meta: "Atalho 5", view: "news" },
  { id: "view:system", section: "Áreas do Terminal", label: "Console de Logs & APIs", meta: "Atalho 6", view: "system" },
];

const QUICK_ACTIONS = [
  { id: "acc:demo", section: "Contas", label: "Alternar para Conta DEMO (Treino IA)", meta: "/demo", account: "demo" },
  { id: "acc:live", section: "Contas", label: "Alternar para Conta REAL (Exness MT5)", meta: "/live", account: "live" },
  { id: "tf:4h", section: "Timeframe Swing", label: "Mudar gráfico para 4h (Swing Padrão)", meta: "4h", timeframe: "4h" },
  { id: "tf:1d", section: "Timeframe Swing", label: "Mudar gráfico para 1d (Swing 1d–2d)", meta: "1d", timeframe: "1d" },
];

let paletteOpen = false;
let filteredItems = [];
let selectedIndex = 0;
let callbacks = {};

function collectAssetCommands() {
  const seen = new Set();
  const list = [];
  const sel = document.getElementById("symbolSelect");
  if (sel) {
    Array.from(sel.options).forEach((opt) => {
      const sym = opt.value;
      if (!sym || seen.has(sym)) return;
      seen.add(sym);
      const group = opt.parentElement?.label || "Ativo";
      list.push({
        id: `sym:${sym}`,
        section: "Ativos & Mercados",
        label: opt.textContent || sym,
        meta: group.split("(")[0].trim(),
        symbol: sym,
      });
    });
  }
  return list;
}

function buildAllCommands() {
  return [...VIEW_COMMANDS, ...QUICK_ACTIONS, ...collectAssetCommands()];
}

function renderPaletteList(query = "") {
  const listEl = document.getElementById("cmdPaletteList");
  if (!listEl) return;

  const q = String(query || "").trim().toLowerCase();
  const all = buildAllCommands();
  filteredItems = q
    ? all.filter(
        (it) =>
          it.label.toLowerCase().includes(q) ||
          it.meta.toLowerCase().includes(q) ||
          (it.symbol && it.symbol.toLowerCase().includes(q))
      )
    : all.slice(0, 18);

  if (selectedIndex >= filteredItems.length) selectedIndex = Math.max(0, filteredItems.length - 1);

  if (filteredItems.length === 0) {
    listEl.innerHTML = '<div class="empty-state" style="padding:1.25rem;text-align:center;">Nenhum resultado encontrado.</div>';
    return;
  }

  let lastSection = "";
  const html = [];
  filteredItems.forEach((it, idx) => {
    if (it.section !== lastSection) {
      lastSection = it.section;
      html.push(`<div class="cmd-palette-section">${escapeHtml(it.section)}</div>`);
    }
    const selCls = idx === selectedIndex ? " selected" : "";
    html.push(
      `<button type="button" class="cmd-palette-item${selCls}" data-cmd-idx="${idx}">
        <span>${escapeHtml(it.label)}</span>
        <span class="cmd-palette-item-meta">${escapeHtml(it.meta)}</span>
      </button>`
    );
  });
  listEl.innerHTML = html.join("");

  listEl.querySelectorAll(".cmd-palette-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.cmdIdx);
      if (Number.isFinite(idx) && filteredItems[idx]) {
        executeCommand(filteredItems[idx]);
      }
    });
  });
}

function executeCommand(item) {
  closeCommandPalette();
  if (!item) return;
  if (item.view && typeof callbacks.onSwitchView === "function") {
    callbacks.onSwitchView(item.view);
  } else if (item.account && typeof callbacks.onSwitchAccount === "function") {
    callbacks.onSwitchAccount(item.account);
  } else if (item.timeframe && typeof callbacks.onTimeframeChange === "function") {
    const tfSel = document.getElementById("timeframeSelect");
    if (tfSel) tfSel.value = item.timeframe;
    callbacks.onTimeframeChange(item.timeframe);
  } else if (item.symbol && typeof callbacks.onSymbolChange === "function") {
    if (state.activeView !== "terminal" && typeof callbacks.onSwitchView === "function") {
      callbacks.onSwitchView("terminal");
    }
    callbacks.onSymbolChange(item.symbol);
  }
}

export function openCommandPalette() {
  const bd = document.getElementById("cmdPaletteBackdrop");
  const inp = document.getElementById("cmdPaletteInput");
  if (!bd) return;
  paletteOpen = true;
  selectedIndex = 0;
  bd.classList.add("open");
  if (inp) {
    inp.value = "";
    renderPaletteList("");
    setTimeout(() => inp.focus(), 10);
  }
}

export function closeCommandPalette() {
  const bd = document.getElementById("cmdPaletteBackdrop");
  if (bd) bd.classList.remove("open");
  paletteOpen = false;
}

function isEditableElement(el) {
  if (!el) return false;
  const tag = String(el.tagName || "").toUpperCase();
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

export function initInstitutionalShell(opts = {}) {
  callbacks = opts || {};

  // 1. Sidebar Colapsável no Desktop (persistente em localStorage)
  const collapseBtn = document.getElementById("btnToggleSidebarCollapse");
  try {
    if (window.localStorage.getItem("fynex_sidebar_collapsed") === "1") {
      document.body.classList.add("sidebar-collapsed");
    }
  } catch (_) {
    // storage bloqueado
  }

  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      const collapsed = document.body.classList.toggle("sidebar-collapsed");
      try {
        window.localStorage.setItem("fynex_sidebar_collapsed", collapsed ? "1" : "0");
      } catch (_) {
        // silencioso
      }
      setTimeout(resizeChart, 220);
    });
  }

  // 2. Command Palette (Botão + Ctrl/Cmd+K + Navegação por Teclado)
  const triggerBtn = document.getElementById("btnOpenCmdPalette");
  const backdrop = document.getElementById("cmdPaletteBackdrop");
  const input = document.getElementById("cmdPaletteInput");

  if (triggerBtn) triggerBtn.addEventListener("click", openCommandPalette);
  if (backdrop) {
    backdrop.addEventListener("click", (e) => {
      if (e.target === backdrop) closeCommandPalette();
    });
  }
  if (input) {
    input.addEventListener("input", () => {
      selectedIndex = 0;
      renderPaletteList(input.value);
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (filteredItems.length > 0) {
          selectedIndex = (selectedIndex + 1) % filteredItems.length;
          renderPaletteList(input.value);
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (filteredItems.length > 0) {
          selectedIndex = (selectedIndex - 1 + filteredItems.length) % filteredItems.length;
          renderPaletteList(input.value);
        }
      } else if (e.key === "Enter") {
        e.preventDefault();
        if (filteredItems[selectedIndex]) executeCommand(filteredItems[selectedIndex]);
      } else if (e.key === "Escape") {
        e.preventDefault();
        closeCommandPalette();
      }
    });
  }

  // 3. Atalhos Globais: Ctrl+K e teclas 1–6 para trocar de view
  const keyToView = {
    1: "terminal",
    2: "ai",
    3: "portfolio",
    4: "finance",
    5: "news",
    6: "system",
  };

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (paletteOpen) closeCommandPalette();
      else openCommandPalette();
      return;
    }
    if (e.key === "Escape" && paletteOpen) {
      closeCommandPalette();
      return;
    }
    if (!paletteOpen && !e.ctrlKey && !e.metaKey && !e.altKey && !isEditableElement(document.activeElement)) {
      const targetView = keyToView[e.key];
      if (targetView && typeof callbacks.onSwitchView === "function") {
        callbacks.onSwitchView(targetView);
      }
    }
  });

  // 4. Sub-abas inteligentes no Cockpit de IA (organiza os 14 cards sem rolagem infinita)
  const subtabBar = document.getElementById("aiSubtabsBar");
  const viewAiEl = document.getElementById("view-ai");
  if (subtabBar && viewAiEl) {
    const applyAiSubtab = (tab) => {
      const target = tab || "overview";
      subtabBar.querySelectorAll(".ai-subtab[data-ai-tab]").forEach((btn) => {
        const active = btn.dataset.aiTab === target;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
      viewAiEl.querySelectorAll("[data-ai-group]").forEach((card) => {
        const show = target === "all" || card.dataset.aiGroup === target;
        card.classList.toggle("ai-group-hidden", !show);
      });
      try {
        window.localStorage.setItem("fynex_ai_subtab", target);
      } catch (_) {
        // storage bloqueado
      }
    };

    let savedTab = "overview";
    try {
      const stored = window.localStorage.getItem("fynex_ai_subtab");
      if (stored && ["overview", "evolution", "goals", "channels", "macro", "all"].includes(stored)) {
        savedTab = stored;
      }
    } catch (_) {
      // silencioso
    }
    applyAiSubtab(savedTab);

    subtabBar.querySelectorAll(".ai-subtab[data-ai-tab]").forEach((btn) => {
      btn.addEventListener("click", () => applyAiSubtab(btn.dataset.aiTab));
    });
  }
}
