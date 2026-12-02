/**
 * Fila de Aprovação do Administrador para Ordens da Conta Real (FyNex Quant AI)
 * Gerencia listagem, aprovação, rejeição e sincronização via Telegram.
 */

import { fetchAccountsOverview } from "./accounts.js";
import { apiGet, apiPost } from "./api.js";
import { hooks } from "./state.js";
import { escapeHtml, formatPrice, setText, showToast } from "./utils.js";

export async function approveLiveOrder(orderId) {
  const ok = window.confirm(
    `⚠️ CONFIRMAR EXECUÇÃO COM DINHEIRO REAL\n\nAprovar e enviar a ordem #${orderId} para a Exness MetaTrader 5 (SL/TP nativos)?`
  );
  if (!ok) return;
  try {
    const data = await apiPost(`/api/live/approvals/${orderId}/approve`, {
      note: "Aprovada pelo administrador no painel",
    });
    showToast(`✅ ${data.message}`, "success");
    await Promise.all([fetchLiveApprovals(), fetchAccountsOverview()]);
    if (typeof hooks.onRefreshStatus === "function") await hooks.onRefreshStatus();
  } catch (err) {
    showToast(err.message || `Erro ao aprovar ordem #${orderId}`, "error");
    await Promise.all([fetchLiveApprovals(), fetchAccountsOverview()]);
  }
}

export async function rejectLiveOrder(orderId) {
  try {
    const data = await apiPost(`/api/live/approvals/${orderId}/reject`, {
      note: "Rejeitada pelo administrador no painel",
    });
    showToast(`❌ ${data.message}`, "info");
    await Promise.all([fetchLiveApprovals(), fetchAccountsOverview()]);
  } catch (err) {
    showToast(err.message || `Erro ao rejeitar ordem #${orderId}`, "error");
  }
}

export async function pollTelegramApprovalsNow() {
  const btn = document.getElementById("btnPollTelegramApprovals");
  if (btn) btn.disabled = true;
  try {
    const data = await apiPost("/api/live/approvals/poll-telegram");
    const n = Number(data.processed_count || 0);
    showToast(
      n > 0
        ? `📲 ${n} decisão(ões) sincronizada(s) do Telegram!`
        : "📲 Telegram sincronizado — nenhuma nova resposta pendente.",
      n > 0 ? "success" : "info"
    );
    await Promise.all([fetchLiveApprovals(), fetchAccountsOverview()]);
  } catch (err) {
    showToast(err.message || "Falha ao sincronizar respostas do Telegram.", "error");
  } finally {
    if (btn) btn.disabled = false;
  }
}

export async function fetchLiveApprovals() {
  try {
    const data = await apiGet("/api/live/approvals?limit=25");

    const cnt = Number(data.pending_count || 0);
    setText(
      "liveApprovalsCountBadge",
      cnt > 0 ? `🔐 ${cnt} pendente(s)` : "0 pendente(s)",
      cnt > 0 ? "xtb-tag" : "badge badge-subtle"
    );
    const tgCfg = data.telegram || {};
    const waCfg = data.whatsapp || {};
    setText("approvalTgStatusBadge", tgCfg.configured ? "📲 Telegram: ATIVO" : "📲 Telegram: OFF");
    setText("approvalWaStatusBadge", waCfg.active ? "💬 WhatsApp: ATIVO" : "💬 WhatsApp: OFF");

    const tbody = document.getElementById("liveApprovalsTableBody");
    if (!tbody) return data;
    const items = Array.isArray(data.items) ? data.items : [];
    if (!items.length) {
      tbody.innerHTML =
        '<tr><td colspan="10" class="empty-cell">Nenhuma ordem da Conta Real aguardando aprovação. Quando a IA encontrar uma entrada em 1h+, ela pesquisará bolsas globais e notícias e enviará aqui e no seu Telegram/WhatsApp.</td></tr>';
      return data;
    }

    const statusBadge = (st) => {
      if (st === "PENDING") return '<span class="xtb-tag">⏳ AGUARDANDO</span>';
      if (st === "EXECUTED") return '<span class="eval-badge correct">✅ EXECUTADA</span>';
      if (st === "REJECTED") return '<span class="eval-badge wrong">❌ REJEITADA</span>';
      if (st === "EXPIRED") return '<span class="dim">⌛ EXPIRADA</span>';
      if (st === "FAILED") return '<span class="eval-badge wrong">⚠️ FALHOU</span>';
      return `<span class="dim">${escapeHtml(st)}</span>`;
    };

    tbody.innerHTML = items
      .map((o) => {
        const isPending = o.status === "PENDING";
        const phoneChannels =
          [o.notified_telegram ? "📲 TG" : "", o.notified_whatsapp ? "💬 WA" : ""]
            .filter(Boolean)
            .join(" • ") || '<span class="dim">—</span>';
        const intel = o.pre_order_intel || null;
        let intelHtml = '<span class="dim">Sem dossiê</span>';
        if (intel) {
          const hl = intel.top_headline
            ? `<div class="dim" style="font-size:0.68rem;">📰 ${escapeHtml(String(intel.top_headline).slice(0, 72))}</div>`
            : "";
          intelHtml = `
            <div><strong>${escapeHtml(intel.verdict_badge || "Pesquisado")}</strong></div>
            <div class="dim" style="font-size:0.7rem;">🏛️ ${escapeHtml(intel.equities_line || "")}</div>
            ${hl}
          `;
        }
        const actionsHtml = isPending
          ? `<div class="approval-action-row">
              <button type="button" class="btn-approve-mini" data-approve-id="${escapeHtml(o.id)}">✅ Aprovar</button>
              <button type="button" class="btn-reject-mini" data-reject-id="${escapeHtml(o.id)}">❌ Rejeitar</button>
            </div>`
          : `<span class="dim">${escapeHtml(o.execution_error || o.decision_note || o.decided_by || "—")}</span>`;

        return `
          <tr>
            <td class="mono-val"><strong>#${escapeHtml(o.id)}</strong></td>
            <td class="dim">${escapeHtml(o.created_at || "")}</td>
            <td><strong>${escapeHtml(o.symbol)}</strong> <span class="badge badge-subtle">${escapeHtml(o.timeframe)}</span></td>
            <td>v${escapeHtml(o.model_version)} • <strong>${(Number(o.prob_up || 0) * 100).toFixed(1)}%</strong></td>
            <td class="mono-val">${escapeHtml(formatPrice(o.entry_price, o.symbol))}<br><span class="dim">$${Number(o.amount_usdt || 0).toFixed(2)}</span></td>
            <td class="mono-val"><span class="text-up">${escapeHtml(formatPrice(o.tp_price, o.symbol))}</span><br><span class="text-down">${escapeHtml(formatPrice(o.sl_price, o.symbol))}</span></td>
            <td>${intelHtml}</td>
            <td>${phoneChannels}</td>
            <td>${statusBadge(o.status)}</td>
            <td>${actionsHtml}</td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("[data-approve-id]").forEach((btn) => {
      btn.addEventListener("click", () => approveLiveOrder(Number(btn.dataset.approveId)));
    });
    tbody.querySelectorAll("[data-reject-id]").forEach((btn) => {
      btn.addEventListener("click", () => rejectLiveOrder(Number(btn.dataset.rejectId)));
    });
    return data;
  } catch (_) {
    return null;
  }
}
