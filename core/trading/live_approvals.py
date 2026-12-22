"""
Fila de Aprovação do Administrador para Ordens da Conta Real (FyNex Quant AI)
=============================================================================
Na Conta Real (Dinheiro Real), a IA nunca executa uma ordem diretamente sem aprovação
explícita do administrador:
1. A IA identifica oportunidades em gráficos >= 1h (1h, 4h, 1d) usando o Modelo Campeão.
2. Enfileira a ordem como `PENDING` em `live_order_approvals` (SQLite WAL).
3. Envia imediatamente um pedido de aprovação via Telegram (com botões inline e
   comandos `/aprovar <id>` / `/rejeitar <id>`) e/ou WhatsApp CallMeBot.
4. Enquanto aguarda aprovação, a IA NÃO trava e continua buscando novas oportunidades.
5. Ao aprovar (pelo painel `/live` ou pelo Telegram autorizado do administrador),
   executa a ordem real na corretora Exness MT5 com SL/TP nativos de forma atômica e idempotente.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import alerts
from core import macro_intelligence
from core.database import TradingDatabase
from core.infra.env_store import scrub_secrets
from core.infra.sqlite import SQLiteStoreBase, ensure_wal_mode
from core.infra.utils import parse_utc_str, utc_now_str
from core.notifications.telegram import (
    answer_telegram_callback,
    fetch_telegram_updates,
    get_telegram_config,
    send_telegram_approval_prompt,
    send_telegram_message,
)
from core.notifications.whatsapp import get_whatsapp_config, send_whatsapp_message
from core.trading.position_manager import PositionManager
from core.trading.risk import RiskManager
from strategy_config import OPERATIONAL_TIMEFRAMES, get_strategy_profile, is_operational_timeframe

logger = logging.getLogger("QuantTradingBot")

VALID_APPROVAL_STATUSES = ("PENDING", "APPROVED", "EXECUTING", "EXECUTED", "REJECTED", "EXPIRED", "FAILED")

# Validade padrão da proposta de aprovação conforme o tempo gráfico
APPROVAL_TTL_MINUTES: Dict[str, int] = {
    "1h": 60,
    "4h": 180,
    "1d": 360,
}

_CMD_APPROVE_RE = re.compile(r"^/?(?:aprovar|approve|sim)\s+#?(\d+)\b", re.IGNORECASE)
_CMD_REJECT_RE = re.compile(r"^/?(?:rejeitar|reject|recusar|nao|não)\s+#?(\d+)\b", re.IGNORECASE)


def format_live_approval_message(proposal: Dict[str, Any], *, channel: str = "telegram") -> str:
    """Formata mensagem clara de pedido de aprovação de ordem na Conta Real."""
    oid = int(proposal["id"])
    sym = str(proposal["symbol"])
    tf = str(proposal["timeframe"])
    side = "COMPRA (BUY)" if str(proposal.get("side", "BUY")).upper() == "BUY" else "VENDA (SELL)"
    entry = float(proposal.get("entry_price") or 0.0)
    sl = float(proposal.get("sl_price") or 0.0)
    tp = float(proposal.get("tp_price") or 0.0)
    sl_pct = float(proposal.get("sl_pct") or 0.0) * 100.0
    tp_pct = float(proposal.get("tp_pct") or 0.0) * 100.0
    amount = float(proposal.get("amount_usdt") or 0.0)
    prob = float(proposal.get("prob_up") or 0.0) * 100.0
    th = float(proposal.get("confidence_threshold") or 0.0) * 100.0
    ver = int(proposal.get("model_version") or 1)
    reason = str(proposal.get("reason") or "Confluência IA Campeã + Macro")

    ctx_parsed: Dict[str, Any] = {}
    try:
        raw_ctx = json.loads(proposal.get("context_json") or "{}")
        if isinstance(raw_ctx, dict):
            ctx_parsed = raw_ctx
    except Exception:
        ctx_parsed = {}

    intel = proposal.get("pre_order_intel")
    if not isinstance(intel, dict):
        intel = ctx_parsed.get("pre_order_intel") if isinstance(ctx_parsed.get("pre_order_intel"), dict) else None

    pot_score = ctx_parsed.get("live_potential_score")
    pot_badge = str(ctx_parsed.get("live_potential_badge") or "")
    pot_line = (
        f"🎯 Potencial Conta Real: {pot_badge}\n"
        if pot_badge
        else (f"🎯 Score de Potencial: {float(pot_score):.0f}/100\n" if pot_score is not None else "")
    )

    intel_block = ""
    if isinstance(intel, dict) and intel:
        verdict_badge = str(intel.get("verdict_badge") or "🔎 Pesquisado")
        eq_line = str(intel.get("equities_line") or "")
        macro_line = str(intel.get("macro_line") or "")
        top_hl = str(intel.get("top_headline") or "")
        flags = intel.get("risk_flags") or []
        lines = [f"📊 Pesquisa Pré-Ordem: {verdict_badge}"]
        if eq_line:
            lines.append(f"🏛️ Bolsas: {eq_line}")
        if macro_line:
            lines.append(f"🌎 {macro_line}")
        if top_hl:
            lines.append(f"📰 Notícia: {top_hl[:110]}")
        if flags:
            lines.append(f"⚠️ Alertas: {'; '.join(str(f) for f in flags[:2])}")
        intel_block = "\n" + "\n".join(lines) + "\n"

    action_hint = (
        f"Toque nos botões abaixo ou responda:\n/aprovar {oid}  ou  /rejeitar {oid}"
        if channel == "telegram"
        else f"Acesse o painel /live para APROVAR ou REJEITAR a ordem #{oid}."
    )
    return (
        f"🔐 APROVAÇÃO NECESSÁRIA — CONTA REAL (#{oid})\n"
        f"Ativo: {sym} | Gráfico: {tf} | {side}\n"
        f"Preço Ref.: ${entry:,.4f} | Valor: ${amount:,.2f} USDT\n"
        f"Take Profit: ${tp:,.4f} (+{tp_pct:.2f}%)\n"
        f"Stop Loss: ${sl:,.4f} (-{sl_pct:.2f}%)\n"
        f"IA Campeã: v{ver} | Confiança: {prob:.1f}% (filtro {th:.1f}%)\n"
        f"{pot_line}"
        f"Motivo: {reason}"
        f"{intel_block}\n"
        f"👉 {action_hint}\n"
        f"ℹ️ Enquanto aguarda sua decisão, a IA segue buscando novas oportunidades."
    )


class LiveOrderApprovalStore(SQLiteStoreBase):
    """Gerencia propostas de ordens reais pendentes de aprovação do administrador."""

    _schema_name = "live_approvals"

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS live_order_approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    side TEXT NOT NULL DEFAULT 'BUY',
                    model_version INTEGER NOT NULL,
                    prob_up REAL NOT NULL,
                    confidence_threshold REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    sl_pct REAL NOT NULL,
                    tp_pct REAL NOT NULL,
                    amount_usdt REAL NOT NULL,
                    estimated_qty REAL NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    context_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    notified_telegram INTEGER NOT NULL DEFAULT 0,
                    notified_whatsapp INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    decided_at TEXT,
                    decided_by TEXT,
                    decision_note TEXT DEFAULT '',
                    execution_order_id TEXT DEFAULT '',
                    execution_price REAL,
                    execution_error TEXT DEFAULT ''
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_live_approvals_status
                ON live_order_approvals(status, id DESC);
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_live_approvals_sym_tf_status
                ON live_order_approvals(symbol, timeframe, status);
                """
            )

    def expire_stale_orders(self, now_utc: Optional[datetime] = None) -> int:
        now = now_utc or datetime.now(timezone.utc)
        now_iso = now.strftime("%Y-%m-%d %H:%M:%S")
        with self._connect(write_immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE live_order_approvals
                SET status = 'EXPIRED', decided_at = ?, decided_by = 'system_ttl',
                    decision_note = 'Expirada sem resposta dentro da janela do candle'
                WHERE status = 'PENDING' AND expires_at <= ?
                """,
                (now_iso, now_iso),
            )
            return int(cur.rowcount or 0)

    def _notify_admin_of_proposal(self, proposal: Dict[str, Any]) -> Tuple[bool, bool]:
        """Envia o pedido de aprovação para Telegram (com botões inline) e/ou WhatsApp CallMeBot."""
        oid = int(proposal["id"])
        tg_ok = False
        wa_ok = False

        try:
            if get_telegram_config().get("configured"):
                tg_msg = format_live_approval_message(proposal, channel="telegram")
                res = send_telegram_approval_prompt(tg_msg, order_id=oid)
                tg_ok = bool(res.get("sent"))
        except Exception as e:
            logger.debug(f"[APROVAÇÃO LIVE] Falha ao notificar Telegram: {e}")

        try:
            wa_cfg = get_whatsapp_config()
            if wa_cfg.get("active"):
                wa_msg = format_live_approval_message(proposal, channel="whatsapp")
                res = send_whatsapp_message(wa_msg)
                wa_ok = bool(res.get("sent"))
        except Exception as e:
            logger.debug(f"[APROVAÇÃO LIVE] Falha ao notificar WhatsApp: {e}")

        if tg_ok or wa_ok:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "UPDATE live_order_approvals SET notified_telegram = ?, notified_whatsapp = ? WHERE id = ?",
                        (1 if tg_ok else 0, 1 if wa_ok else 0, oid),
                    )
            except Exception:
                pass
        return tg_ok, wa_ok

    def create_proposal(
        self,
        *,
        symbol: str,
        timeframe: str,
        model_version: int,
        prob_up: float,
        confidence_threshold: float,
        entry_price: float,
        sl_pct: float,
        tp_pct: float,
        amount_usdt: float,
        side: str = "BUY",
        reason: str = "",
        entry_context: Optional[Dict[str, Any]] = None,
        ttl_minutes: Optional[int] = None,
        notify: bool = True,
        pre_order_intel: Optional[Dict[str, Any]] = None,
        collect_intel: bool = True,
    ) -> Tuple[Dict[str, Any], bool]:
        """
        Cria uma proposta de ordem real `PENDING` aguardando aprovação do administrador.
        Antes de enfileirar, consolida o dossiê pré-ordem (Bolsas Globais S&P500/Nasdaq/VIX,
        Macro e Notícias relevantes) para embasar a decisão do administrador.
        """
        tf = str(timeframe or "").strip().lower()
        if not is_operational_timeframe(tf):
            raise ValueError(
                f"Timeframe '{timeframe}' não permitido para Conta Real. "
                f"Use apenas gráficos >= 4h (Swing 4h–2d): {', '.join(OPERATIONAL_TIMEFRAMES)}."
            )
        sym = str(symbol or "").strip().upper()
        side_u = str(side or "BUY").strip().upper()
        if side_u not in ("BUY", "SELL"):
            raise ValueError(f"Lado inválido: '{side}'.")
        if not (math.isfinite(entry_price) and entry_price > 0):
            raise ValueError(f"Preço de referência inválido: {entry_price}")
        if not (math.isfinite(amount_usdt) and amount_usdt > 0):
            raise ValueError(f"Valor USDT inválido: {amount_usdt}")
        if not (math.isfinite(float(sl_pct)) and 0.0 < float(sl_pct) < 1.0):
            raise ValueError(f"Stop Loss percentual inválido: {sl_pct}")
        if not (math.isfinite(float(tp_pct)) and 0.0 < float(tp_pct) < 5.0):
            raise ValueError(f"Take Profit percentual inválido: {tp_pct}")

        ctx_dict = dict(entry_context or {})
        intel_data = pre_order_intel or ctx_dict.get("pre_order_intel")
        if intel_data is None and collect_intel:
            try:
                intel_data = macro_intelligence.build_live_pre_order_intelligence(
                    sym,
                    side=side_u,
                    macro_snapshot=ctx_dict.get("macro") if isinstance(ctx_dict.get("macro"), dict) else None,
                    refresh_ttl_seconds=60.0,
                )
            except Exception as intel_err:
                logger.debug(f"[APROVAÇÃO LIVE] Pesquisa pré-ordem indisponível: {intel_err}")
                intel_data = None
        if isinstance(intel_data, dict):
            ctx_dict["pre_order_intel"] = intel_data

        now_utc = datetime.now(timezone.utc)
        self.expire_stale_orders(now_utc)
        now_iso = now_utc.strftime("%Y-%m-%d %H:%M:%S")
        ttl = int(ttl_minutes if ttl_minutes is not None else APPROVAL_TTL_MINUTES.get(tf, 60))
        expires_iso = (now_utc + timedelta(minutes=max(5, ttl))).strftime("%Y-%m-%d %H:%M:%S")

        sl_price = entry_price * (1.0 - float(sl_pct)) if side_u == "BUY" else entry_price * (1.0 + float(sl_pct))
        tp_price = entry_price * (1.0 + float(tp_pct)) if side_u == "BUY" else entry_price * (1.0 - float(tp_pct))
        est_qty = float(amount_usdt) / float(entry_price)
        ctx_str = json.dumps(ctx_dict, default=str)

        with self._connect(write_immediate=True) as conn:
            existing = conn.execute(
                """
                SELECT * FROM live_order_approvals
                WHERE symbol = ? AND timeframe = ? AND side = ?
                  AND status IN ('PENDING', 'EXECUTING') AND expires_at > ?
                ORDER BY id DESC LIMIT 1
                """,
                (sym, tf, side_u, now_iso),
            ).fetchone()
            if existing is not None:
                return dict(existing), False

            cur = conn.execute(
                """
                INSERT INTO live_order_approvals (
                    symbol, timeframe, side, model_version, prob_up, confidence_threshold,
                    entry_price, sl_price, tp_price, sl_pct, tp_pct, amount_usdt, estimated_qty,
                    reason, context_json, status, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (
                    sym, tf, side_u, int(model_version), float(prob_up), float(confidence_threshold),
                    float(entry_price), float(sl_price), float(tp_price), float(sl_pct), float(tp_pct),
                    float(amount_usdt), float(est_qty), str(reason or "Sinal IA Campeã"),
                    ctx_str, now_iso, expires_iso,
                ),
            )
            order_id = int(cur.lastrowid or 0)
            row = conn.execute("SELECT * FROM live_order_approvals WHERE id = ?", (order_id,)).fetchone()

        proposal = self._hydrate_proposal(dict(row))
        if notify:
            tg_ok, wa_ok = self._notify_admin_of_proposal(proposal)
            proposal["notified_telegram"] = 1 if tg_ok else 0
            proposal["notified_whatsapp"] = 1 if wa_ok else 0

        logger.info(
            f"🔐 [APROVAÇÃO CONTA REAL #{proposal['id']}] {sym} ({tf}) @ ${entry_price:,.4f} | "
            f"${amount_usdt:.2f} USDT | Confiança {prob_up:.1%} | Aguardando administrador "
            f"(Telegram={'OK' if proposal['notified_telegram'] else '-'}, "
            f"WhatsApp={'OK' if proposal['notified_whatsapp'] else '-'})."
        )
        return proposal, True

    @staticmethod
    def _hydrate_proposal(row_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Expõe `pre_order_intel` já decodificado a partir de `context_json`."""
        try:
            ctx = json.loads(row_dict.get("context_json") or "{}")
            if isinstance(ctx, dict) and isinstance(ctx.get("pre_order_intel"), dict):
                row_dict["pre_order_intel"] = ctx["pre_order_intel"]
            else:
                row_dict["pre_order_intel"] = None
        except Exception:
            row_dict["pre_order_intel"] = None
        return row_dict

    def get_proposal(self, order_id: int) -> Optional[Dict[str, Any]]:
        self.expire_stale_orders()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM live_order_approvals WHERE id = ?", (int(order_id),)).fetchone()
        return self._hydrate_proposal(dict(row)) if row else None

    def list_proposals(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        self.expire_stale_orders()
        with self._connect() as conn:
            if status and status.upper() in VALID_APPROVAL_STATUSES:
                rows = conn.execute(
                    "SELECT * FROM live_order_approvals WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status.upper(), max(1, min(int(limit), 200))),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM live_order_approvals
                    ORDER BY CASE WHEN status = 'PENDING' THEN 0 ELSE 1 END ASC, id DESC
                    LIMIT ?
                    """,
                    (max(1, min(int(limit), 200)),),
                ).fetchall()
        return [self._hydrate_proposal(dict(r)) for r in rows]

    def count_pending(self) -> int:
        self.expire_stale_orders()
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM live_order_approvals WHERE status = 'PENDING'").fetchone()
        return int(row["n"] or 0) if row else 0

    def reject_proposal(
        self,
        order_id: int,
        *,
        decided_by: str = "admin_dashboard",
        note: str = "",
    ) -> Dict[str, Any]:
        self.expire_stale_orders()
        now_iso = utc_now_str()
        with self._connect(write_immediate=True) as conn:
            row = conn.execute("SELECT * FROM live_order_approvals WHERE id = ?", (int(order_id),)).fetchone()
            if row is None:
                raise KeyError(f"Ordem pendente #{order_id} não encontrada.")
            if row["status"] != "PENDING":
                raise ValueError(f"Ordem #{order_id} não está pendente (status atual: {row['status']}).")
            conn.execute(
                """
                UPDATE live_order_approvals
                SET status = 'REJECTED', decided_at = ?, decided_by = ?, decision_note = ?
                WHERE id = ?
                """,
                (now_iso, str(decided_by), str(note or "Rejeitada pelo administrador")[:240], int(order_id)),
            )
            updated = conn.execute("SELECT * FROM live_order_approvals WHERE id = ?", (int(order_id),)).fetchone()
        return dict(updated)

    def approve_and_execute(
        self,
        order_id: int,
        *,
        decided_by: str = "admin_dashboard",
        note: str = "",
        exchange_override: Any = None,
    ) -> Dict[str, Any]:
        """
        Aprova e executa de forma atômica uma ordem pendente na Conta Real (Binance Spot Live).
        Garante que:
        - Apenas ordens `PENDING` não expiradas podem ser executadas (idempotente).
        - Chaves de produção e trava `LIVE_TRADING_ENABLED` estejam liberadas antes de travar execução.
        """
        import trading_bot

        self.expire_stale_orders()

        # 1. Pré-checagem de segurança (mantém a proposta PENDING se a trava ainda estiver bloqueada)
        from core import mt5 as mt5_broker

        mt5_cfg = mt5_broker.load_mt5_config()
        use_mt5_live, _ = mt5_broker.should_route_to_mt5(account_mode="live")
        if exchange_override is None:
            if not getattr(trading_bot, "LIVE_TRADING_ENABLED", False):
                raise PermissionError(
                    "Trava de segurança ativa (LIVE_TRADING_ENABLED = False em trading_bot.py). "
                    "A ordem permanece pendente até você liberar ordens reais."
                )
            if not use_mt5_live:
                raise PermissionError(
                    "Credenciais de PRODUÇÃO da Exness MT5 não configuradas antes de aprovar a execução."
                )
            from core.trading.risk import KILL_SWITCH_PATH
            if os.path.exists(KILL_SWITCH_PATH):
                raise PermissionError(
                    f"Kill-switch STOP ativo ('{KILL_SWITCH_PATH}') — ordem mantida PENDING por segurança."
                )

        now_iso = utc_now_str()
        with self._connect(write_immediate=True) as conn:
            row = conn.execute("SELECT * FROM live_order_approvals WHERE id = ?", (int(order_id),)).fetchone()
            if row is None:
                raise KeyError(f"Ordem #{order_id} não encontrada.")
            if row["status"] != "PENDING":
                raise ValueError(f"Ordem #{order_id} já foi processada (status atual: {row['status']}).")
            side_u = str(row["side"] or "BUY").upper()
            if side_u not in ("BUY", "SELL"):
                raise ValueError(f"Direção '{row['side']}' não suportada na fila de aprovação automática (use BUY ou SELL).")
            exp_dt = parse_utc_str(row["expires_at"])
            if exp_dt is not None and exp_dt <= datetime.now(timezone.utc):
                conn.execute(
                    "UPDATE live_order_approvals SET status = 'EXPIRED', decided_at = ?, decided_by = 'system_ttl' WHERE id = ?",
                    (now_iso, int(order_id)),
                )
                raise ValueError(f"Ordem #{order_id} expirou antes da aprovação.")
            # A-02: Recupera propostas presas em EXECUTING há >5 min (ex.: crash do processo)
            stale_cutoff = (datetime.now(timezone.utc) - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S")
            stale_exec = conn.execute(
                """
                SELECT id, symbol, timeframe FROM live_order_approvals
                WHERE status = 'EXECUTING' AND decided_at IS NOT NULL AND decided_at <= ?
                """,
                (stale_cutoff,),
            ).fetchall()
            for srow in stale_exec:
                open_pos = conn.execute(
                    "SELECT order_id, entry_price FROM open_positions WHERE symbol = ? AND timeframe = ? AND mode = 'live' LIMIT 1",
                    (srow["symbol"], srow["timeframe"]),
                ).fetchone()
                if open_pos is not None:
                    conn.execute(
                        """
                        UPDATE live_order_approvals
                        SET status = 'EXECUTED', execution_order_id = ?, execution_price = ?,
                            execution_error = 'Reconciliado após recuperação de EXECUTING'
                        WHERE id = ?
                        """,
                        (str(open_pos["order_id"] or ""), float(open_pos["entry_price"] or 0.0), int(srow["id"])),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE live_order_approvals
                        SET status = 'FAILED',
                            execution_error = 'Timeout em EXECUTING (>5 min) — reconcilie no terminal MT5'
                        WHERE id = ?
                        """,
                        (int(srow["id"]),),
                    )

            in_flight = conn.execute(
                """
                SELECT id FROM live_order_approvals
                WHERE symbol = ? AND timeframe = ? AND status = 'EXECUTING' AND id != ?
                LIMIT 1
                """,
                (row["symbol"], row["timeframe"], int(order_id)),
            ).fetchone()
            if in_flight is not None:
                raise RuntimeError(
                    f"Já existe outra ordem (#{in_flight['id']}) em execução para {row['symbol']} ({row['timeframe']})."
                )
            conn.execute(
                """
                UPDATE live_order_approvals
                SET status = 'EXECUTING', decided_at = ?, decided_by = ?, decision_note = ?
                WHERE id = ?
                """,
                (now_iso, str(decided_by), str(note or "Aprovada pelo administrador")[:240], int(order_id)),
            )
            proposal = dict(row)

        # 2. Execução real na Corretora Exness MT5 via PositionManager(mode="live")
        db = TradingDatabase(db_path=self.db_path)
        try:
            exchange = exchange_override
            ref_price = float(proposal["entry_price"])
            exec_price = ref_price
            side_exec = str(proposal.get("side") or "BUY").upper()
            if exchange_override is None:
                tick = mt5_broker.fetch_mt5_ticker(symbol=proposal["symbol"]) or {}
                live_p = float(
                    (tick.get("bid") if side_exec == "SELL" else tick.get("ask"))
                    or tick.get("price")
                    or 0.0
                )
                if not (math.isfinite(live_p) and live_p > 0):
                    raise RuntimeError(
                        f"Cotação ao vivo indisponível na Exness MT5 para {proposal['symbol']} — execução abortada por segurança."
                    )
                max_drift = min(0.01, max(0.004, float(proposal["sl_pct"]) * 0.50))
                drift = abs(live_p - ref_price) / ref_price if ref_price > 0 else 0.0
                if drift > max_drift:
                    raise RuntimeError(
                        f"Desvio de preço excessivo ({drift * 100:.2f}% > {max_drift * 100:.2f}%) entre proposta "
                        f"({ref_price:.6g}) e mercado ({live_p:.6g}) — execução abortada."
                    )
                exec_price = live_p

            profile = get_strategy_profile(proposal["timeframe"])
            risk = RiskManager(
                db,
                mode="live",
                max_daily_loss_usdt=mt5_cfg["max_daily_loss_usd"],
                max_trades_per_day=mt5_cfg["max_trades_per_day"],
                max_trade_amount_usdt=float(mt5_cfg.get("max_trade_amount_usd", mt5_cfg["trade_amount_usd"] * 2.0)),
            )
            pm = PositionManager(
                db,
                exchange,
                mode="live",
                symbol=proposal["symbol"],
                timeframe=proposal["timeframe"],
                stop_loss_pct=float(proposal["sl_pct"]),
                take_profit_pct=float(proposal["tp_pct"]),
                trade_amount_usdt=float(proposal["amount_usdt"]),
                use_exchange_oco=False,
                risk=risk,
                horizon_candles=profile.horizon_candles,
            )
            pm.restore()
            if pm.in_position:
                raise RuntimeError(
                    f"Já existe uma posição REAL aberta em {proposal['symbol']} ({proposal['timeframe']})."
                )

            try:
                ctx = json.loads(proposal.get("context_json") or "{}")
            except Exception:
                ctx = {}

            mb_meta = ctx.get("micro_bankroll_plan") if isinstance(ctx, dict) else None
            if isinstance(mb_meta, dict) and mb_meta.get("micro_max_positions"):
                max_pos_allowed = max(1, int(mb_meta["micro_max_positions"]))
                with self._connect() as conn:
                    r_open = conn.execute(
                        "SELECT COUNT(*) AS n FROM open_positions WHERE mode IN ('live', 'mt5_live') AND status = 'OPEN'"
                    ).fetchone()
                    open_cnt = int(r_open["n"] or 0) if r_open else 0
                if open_cnt >= max_pos_allowed:
                    raise RuntimeError(
                        f"Limite Micro-Caixa atingido: já existem {open_cnt}/{max_pos_allowed} posição(ões) Live aberta(s)."
                    )

            order_opened = False
            opened = pm.try_open(
                exec_price,
                int(proposal["model_version"]),
                float(proposal["prob_up"]),
                side=str(proposal.get("side") or "BUY").upper(),
                tp_pct_override=float(proposal["tp_pct"]),
                sl_pct_override=float(proposal["sl_pct"]),
                amount_usdt_override=float(proposal["amount_usdt"]),
                entry_context=ctx,
            )
            if not opened or pm.position is None:
                raise RuntimeError(
                    "Ordem aprovada não pôde ser aberta na Exness MT5 (verifique margem, limites diários ou logs)."
                )
            order_opened = True

            res_dict: Dict[str, Any] = dict(proposal)
            try:
                with self._connect(write_immediate=True) as conn:
                    conn.execute(
                        """
                        UPDATE live_order_approvals
                        SET status = 'EXECUTED', execution_order_id = ?, execution_price = ?, execution_error = ''
                        WHERE id = ?
                        """,
                        (str(pm.position.order_id or ""), float(pm.position.entry_price), int(order_id)),
                    )
                    updated = conn.execute("SELECT * FROM live_order_approvals WHERE id = ?", (int(order_id),)).fetchone()
                if updated is not None:
                    res_dict = dict(updated)
            except Exception as db_upd_err:
                logger.critical(
                    f"🆘 [LIVE APPROVALS] Ordem #{order_id} ABERTA no MT5 ({pm.position.order_id}), "
                    f"mas falhou ao marcar EXECUTED no SQLite: {db_upd_err}"
                )
                res_dict["status"] = "EXECUTED"
                res_dict["execution_order_id"] = str(pm.position.order_id or "")
                res_dict["execution_price"] = float(pm.position.entry_price)

            header_title = (
                f"🚀 ORDEM REAL #{order_id} ABERTA AUTOMATICAMENTE (EXNESS MT5)!"
                if str(decided_by) == "auto_live_engine"
                else f"✅ ORDEM REAL #{order_id} APROVADA E EXECUTADA (EXNESS MT5)!"
            )
            try:
                alerts.send_alert(
                    (
                        f"{header_title}\n"
                        f"Ativo: {proposal['symbol']} ({proposal['timeframe']})\n"
                        f"Preço Executado: ${pm.position.entry_price:,.4f} | Lotes: {pm.position.quantity:.4f}\n"
                        f"TP: ${pm.position.tp_price:,.4f} | SL: ${pm.position.sl_price:,.4f}\n"
                        f"Order ID: {pm.position.order_id or 'N/A'}"
                    ),
                    level="LIVE_EXECUTED",
                )
            except Exception as alert_err:
                logger.warning(f"⚠️ [LIVE APPROVALS] Ordem #{order_id} executada, mas falha ao enviar alerta: {alert_err}")
            return res_dict

        except Exception as exc:
            err_msg = scrub_secrets(str(exc), (mt5_cfg.get("password") or "",))[:300]
            if not locals().get("order_opened", False):
                with self._connect(write_immediate=True) as conn:
                    conn.execute(
                        "UPDATE live_order_approvals SET status = 'FAILED', execution_error = ? WHERE id = ?",
                        (err_msg, int(order_id)),
                    )
            raise RuntimeError(f"Falha ao executar ordem real #{order_id}: {err_msg}") from exc

    def poll_telegram_admin_commands(self) -> List[Dict[str, Any]]:
        """
        Verifica comandos `/aprovar <id>`, `/rejeitar <id>` ou cliques nos botões inline
        enviados exclusivamente pelo `TELEGRAM_CHAT_ID` autorizado do administrador.
        Usa lease inter-processo no SQLite e atualização monotônica de `telegram_last_update_id`.
        """
        db = TradingDatabase(db_path=self.db_path)
        now_ts = datetime.now(timezone.utc).timestamp()
        lease_token = f"{os.getpid()}:{now_ts + 15.0:.3f}:{id(self)}"
        # Lease inter-processo (15s) fail-closed com token único para evitar sobreposição entre Bot Live e Dashboard
        try:
            with self._connect(write_immediate=True) as conn:
                lease_row = conn.execute(
                    "SELECT value FROM account_settings WHERE key = 'telegram_poll_lease_until'"
                ).fetchone()
                raw_lease = str(lease_row["value"] or "") if lease_row else ""
                lease_until = 0.0
                if raw_lease:
                    parts = raw_lease.split(":")
                    try:
                        lease_until = float(parts[1]) if len(parts) >= 2 else float(raw_lease)
                    except (TypeError, ValueError):
                        lease_until = 0.0
                if lease_until > now_ts:
                    return []
                conn.execute(
                    """
                    INSERT INTO account_settings (key, value, updated_at)
                    VALUES ('telegram_poll_lease_until', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (lease_token, utc_now_str()),
                )
        except Exception as lease_err:
            logger.debug(f"[TELEGRAM POLL LEASE] Falha ao adquirir lease (fail-closed): {lease_err}")
            return []

        try:
            return self._poll_telegram_admin_commands_locked(db)
        finally:
            try:
                with self._connect(write_immediate=True) as conn:
                    conn.execute(
                        "UPDATE account_settings SET value = '0' WHERE key = 'telegram_poll_lease_until' AND value = ?",
                        (lease_token,),
                    )
            except Exception:
                pass

    def _poll_telegram_admin_commands_locked(self, db: TradingDatabase) -> List[Dict[str, Any]]:
        raw_offset = db.get_account_setting("telegram_last_update_id", "0")
        try:
            offset = int(raw_offset) + 1 if int(raw_offset) > 0 else 0
        except Exception:
            offset = 0

        res = fetch_telegram_updates(offset=offset)
        if not res.get("ok"):
            return []

        authorized_chat_id = str(res.get("chat_id") or "").strip()
        if not authorized_chat_id:
            return []
        env_data: Dict[str, Any] = {}
        try:
            from core.infra.env_store import read_env_file
            from core.notifications.telegram import ENV_PATH as TG_ENV_PATH

            env_data = read_env_file(TG_ENV_PATH)
        except Exception:
            env_data = {}

        authorized_admin_user_id = str(
            os.environ.get("TELEGRAM_ADMIN_USER_ID", "")
            or (env_data.get("TELEGRAM_ADMIN_USER_ID") or "")
        ).strip()
        strict_private_raw = str(
            os.environ.get("TELEGRAM_STRICT_PRIVATE_ONLY", "")
            or (env_data.get("TELEGRAM_STRICT_PRIVATE_ONLY") or "true")
        ).strip().lower()
        strict_private = strict_private_raw in ("1", "true", "yes", "sim")
        updates = res.get("updates") or []
        if not updates:
            return []

        max_update_id = offset - 1
        actions: List[Dict[str, Any]] = []

        for upd in updates:
            uid = int(upd.get("update_id") or 0)
            if uid > max_update_id:
                max_update_id = uid

            action_kind: Optional[str] = None
            target_order_id: Optional[int] = None
            cb_id: Optional[str] = None
            cb_data: str = ""
            raw_msg_text: str = ""
            sender_chat_id = ""
            sender_user: Dict[str, Any] = {}

            if "callback_query" in upd:
                cq = upd["callback_query"] or {}
                cb_id = str(cq.get("id") or "")
                msg_obj = cq.get("message") or {}
                sender_chat_id = str((msg_obj.get("chat") or {}).get("id") or "")
                sender_user = cq.get("from") or {}
                cb_data = str(cq.get("data") or "").strip()
                if cb_data.startswith("approve:") and cb_data.split(":", 1)[1].isdigit():
                    action_kind = "approve"
                    target_order_id = int(cb_data.split(":", 1)[1])
                elif cb_data.startswith("reject:") and cb_data.split(":", 1)[1].isdigit():
                    action_kind = "reject"
                    target_order_id = int(cb_data.split(":", 1)[1])
            elif "message" in upd:
                msg_obj = upd["message"] or {}
                sender_chat_id = str((msg_obj.get("chat") or {}).get("id") or "")
                sender_user = msg_obj.get("from") or {}
                raw_msg_text = str(msg_obj.get("text") or "").strip()
                m_app = _CMD_APPROVE_RE.match(raw_msg_text)
                m_rej = _CMD_REJECT_RE.match(raw_msg_text)
                if m_app:
                    action_kind = "approve"
                    target_order_id = int(m_app.group(1))
                elif m_rej:
                    action_kind = "reject"
                    target_order_id = int(m_rej.group(1))

            # Segurança estrita (Admin Único): aceita comandos SOMENTE do administrador autorizado
            import secrets as _secrets

            chat_obj = (msg_obj.get("chat") or {}) if isinstance(msg_obj, dict) else {}
            chat_type = str(chat_obj.get("type") or "").strip().lower()
            # Para chat privado (ID numérico positivo), o próprio TELEGRAM_CHAT_ID é o admin_user_id obrigatório
            effective_admin_uid = authorized_admin_user_id or (
                authorized_chat_id if authorized_chat_id.isdigit() else ""
            )
            sender_uid = str(sender_user.get("id") or "").strip()

            def _audit_tg(
                action_name: str,
                allowed_flag: bool,
                detail_msg: str,
                _uid: str = sender_uid,
                _chat: str = sender_chat_id,
            ) -> None:
                try:
                    from core.database import TradingDatabase

                    TradingDatabase(db_path=self.db_path).record_security_event(
                        channel="telegram",
                        action=action_name,
                        actor=f"uid:{_uid or 'unknown'}|chat:{_chat or 'unknown'}",
                        allowed=allowed_flag,
                        detail=detail_msg,
                    )
                except Exception:
                    pass

            if not sender_chat_id or not _secrets.compare_digest(sender_chat_id, authorized_chat_id):
                _audit_tg("unauthorized_chat", False, f"chat_id={sender_chat_id} rejeitado")
                continue
            if bool(sender_user.get("is_bot", False)):
                _audit_tg("bot_sender_blocked", False, "remetente is_bot=True bloqueado")
                continue
            if strict_private and authorized_chat_id.isdigit() and chat_type and chat_type != "private":
                _audit_tg("non_private_chat_blocked", False, f"chat_type={chat_type} rejeitado")
                continue
            if effective_admin_uid:
                if sender_uid and not _secrets.compare_digest(sender_uid, effective_admin_uid):
                    _audit_tg("unauthorized_user_id", False, f"uid={sender_uid} != admin")
                    continue
                if not sender_uid and (action_kind in ("approve", "reject") or cb_data.startswith("cmd:") or raw_msg_text.startswith("/")):
                    # Se o update veio sem campo `from.id` em chat privado, bloqueia ações sensíveis (fail-closed)
                    if action_kind in ("approve", "reject"):
                        _audit_tg("missing_sender_uid_blocked", False, "from.id ausente em aprovacao/rejeicao")
                        continue
            # Em grupos (chat_id negativo), aprovações/rejeições exigem TELEGRAM_ADMIN_USER_ID configurado
            if authorized_chat_id.startswith("-") and action_kind in ("approve", "reject"):
                if not authorized_admin_user_id or not sender_uid or not _secrets.compare_digest(sender_uid, authorized_admin_user_id):
                    _audit_tg("group_unauthorized_approval", False, f"uid={sender_uid} bloqueado em grupo")
                    continue

            if action_kind and target_order_id is not None:
                try:
                    if action_kind == "approve":
                        updated = self.approve_and_execute(target_order_id, decided_by="admin_telegram")
                        reply = f"✅ Ordem #{target_order_id} ({updated['symbol']}) APROVADA e EXECUTADA!"
                        actions.append({"action": "approve", "order_id": target_order_id, "status": "executed"})
                    else:
                        updated = self.reject_proposal(target_order_id, decided_by="admin_telegram")
                        reply = f"❌ Ordem #{target_order_id} ({updated['symbol']}) REJEITADA. A IA segue buscando novas oportunidades."
                        actions.append({"action": "reject", "order_id": target_order_id, "status": "rejected"})
                except Exception as err:
                    reply = f"⚠️ Ordem #{target_order_id}: {err}"
                    actions.append({"action": action_kind, "order_id": target_order_id, "status": "error", "error": str(err)})

                if cb_id:
                    answer_telegram_callback(cb_id, text=reply)
                send_telegram_message(reply)
                continue

            # Central Interativa Telegram: botões inline `cmd:*`, comandos slash (/status, /mercado, /servidor, ...) e chat livre
            try:
                from core.notifications.telegram_assistant import (
                    handle_telegram_admin_message,
                    handle_telegram_callback_command,
                )

                if cb_data.startswith("cmd:"):
                    if cb_id:
                        answer_telegram_callback(cb_id, text="⚡ Atualizando...")
                    cb_res = handle_telegram_callback_command(cb_data, db_path=self.db_path)
                    if cb_res is not None:
                        reply_txt, markup, intent = cb_res
                        cb_msg_id = int((msg_obj.get("message_id") or 0)) if isinstance(msg_obj, dict) else 0
                        edited_ok = False
                        if cb_msg_id > 0 and cb_data not in ("cmd:aovivo_novo", "cmd:fixar_painel"):
                            try:
                                from core.notifications.telegram import edit_telegram_message

                                ed = edit_telegram_message(cb_msg_id, reply_txt, reply_markup=markup)
                                edited_ok = bool(ed.get("ok"))
                            except Exception:
                                edited_ok = False
                        if not edited_ok:
                            send_telegram_message(reply_txt, reply_markup=markup)
                        actions.append({"action": "assistant_callback", "intent": intent, "status": "replied"})
                elif raw_msg_text:
                    reply_txt, markup, intent = handle_telegram_admin_message(raw_msg_text, db_path=self.db_path)
                    send_res = send_telegram_message(reply_txt, reply_markup=markup)
                    if intent in ("cmd:aovivo", "cmd:ao_vivo", "cmd:live_panel", "cmd:tempo_real"):
                        mid = (send_res or {}).get("message_id")
                        if mid:
                            try:
                                from core.notifications.telegram_live_panel import LIVE_PANEL_MSG_ID_KEY

                                db.set_account_setting(LIVE_PANEL_MSG_ID_KEY, str(int(mid)))
                            except Exception:
                                pass
                    actions.append({"action": "assistant_reply", "intent": intent, "status": "replied"})
            except Exception as assist_err:
                logger.debug(f"Falha ao responder comando interativo Telegram: {assist_err}")

        if max_update_id > 0:
            # Atualização estritamente monotônica (nunca regride telegram_last_update_id)
            with self._connect(write_immediate=True) as conn:
                cur_row = conn.execute(
                    "SELECT value FROM account_settings WHERE key = 'telegram_last_update_id'"
                ).fetchone()
                try:
                    cur_val = int(cur_row["value"]) if cur_row else 0
                except (TypeError, ValueError):
                    cur_val = 0
                new_val = max(cur_val, max_update_id)
                conn.execute(
                    """
                    INSERT INTO account_settings (key, value, updated_at)
                    VALUES ('telegram_last_update_id', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                    """,
                    (str(new_val), utc_now_str()),
                )
        return actions
