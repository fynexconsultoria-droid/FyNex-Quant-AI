"""
Rastreador de Fluxo de Caixa (Depósitos & Saques) — FyNex Quant AI
==================================================================
Sincroniza automaticamente operações de saldo (`DEAL_TYPE_BALANCE`) da
plataforma Exness / MetaTrader 5 (Demo e Real), mantém histórico auditável
no SQLite (`account_cashflows`), calcula o PnL/ROI real de trading (sem
distorção por aportes ou retiradas) e rebalanceia automaticamente a base
de gestão de risco (`MicroBankrollManager`) a cada depósito ou saque.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.database import TradingDatabase
from core.logging_setup import DEFAULT_DB_PATH, logger


def _normalize_account(account: Optional[str]) -> str:
    acc = str(account or "demo").strip().lower()
    return "live" if acc in ("live", "real", "mt5_live") else "demo"


class AccountCashflowTracker:
    """Ledger idempotente de depósitos e saques por conta (Demo / Real) com rebalanceamento automático."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self.db = TradingDatabase(db_path=db_path)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self.db._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS account_cashflows (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account TEXT NOT NULL,
                    login TEXT NOT NULL DEFAULT '',
                    deal_ticket TEXT NOT NULL,
                    flow_type TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    signed_amount_usd REAL NOT NULL,
                    amount_raw REAL,
                    currency TEXT NOT NULL DEFAULT 'USD',
                    balance_after_usd REAL,
                    comment TEXT DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'mt5_deal',
                    occurred_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(account, login, deal_ticket)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cashflows_acc_time "
                "ON account_cashflows (account, occurred_at DESC)"
            )
            conn.commit()

    def count_flows(self, account: str = "demo", *, login: Optional[str] = None) -> int:
        acc = _normalize_account(account)
        with self.db._get_connection() as conn:
            if login:
                row = conn.execute(
                    "SELECT COUNT(*) FROM account_cashflows WHERE account = ? AND login = ?",
                    (acc, str(login).strip()),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM account_cashflows WHERE account = ?",
                    (acc,),
                ).fetchone()
            return int(row[0]) if row else 0

    def record_cashflow(
        self,
        *,
        account: str,
        flow_type: str,
        amount_usd: float,
        deal_ticket: Optional[str] = None,
        login: str = "",
        amount_raw: Optional[float] = None,
        currency: str = "USD",
        balance_after_usd: Optional[float] = None,
        comment: str = "",
        source: str = "manual",
        occurred_at: Optional[str] = None,
        rebalance_bankroll: bool = True,
        notify_telegram: bool = True,
    ) -> Dict[str, Any]:
        """Registra um depósito ou saque de forma idempotente e rebalanceia o caixa se for novo."""
        acc = _normalize_account(account)
        ft = str(flow_type or "").strip().upper()
        if ft not in ("DEPOSIT", "WITHDRAWAL"):
            raise ValueError(f"flow_type inválido: {flow_type!r} (use 'DEPOSIT' ou 'WITHDRAWAL')")
        amt = round(abs(float(amount_usd)), 2)
        if amt <= 0:
            raise ValueError("amount_usd deve ser > 0")

        signed = amt if ft == "DEPOSIT" else -amt
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        occ = str(occurred_at or now_str)
        ticket = str(deal_ticket or f"manual-{int(datetime.now(timezone.utc).timestamp() * 1000)}").strip()
        login_s = str(login or "").strip()
        cur = str(currency or "USD").strip().upper()

        inserted = False
        with self.db._get_connection() as conn:
            cur_res = conn.execute(
                """
                INSERT OR IGNORE INTO account_cashflows (
                    account, login, deal_ticket, flow_type, amount_usd, signed_amount_usd,
                    amount_raw, currency, balance_after_usd, comment, source, occurred_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    acc,
                    login_s,
                    ticket,
                    ft,
                    amt,
                    signed,
                    float(amount_raw) if amount_raw is not None else signed,
                    cur,
                    float(balance_after_usd) if balance_after_usd is not None else None,
                    str(comment or "").strip()[:200],
                    str(source or "manual").strip(),
                    occ,
                    now_str,
                ),
            )
            inserted = (cur_res.rowcount or 0) > 0
            conn.commit()

        rebalance_info: Optional[Dict[str, Any]] = None
        if inserted and rebalance_bankroll:
            rebalance_info = self._rebalance_bankroll_for_flow(
                account=acc,
                flow_type=ft,
                amount_usd=amt,
                current_equity_usd=balance_after_usd,
                comment=comment,
                notify_telegram=notify_telegram,
            )

        return {
            "inserted": inserted,
            "account": acc,
            "login": login_s,
            "deal_ticket": ticket,
            "flow_type": ft,
            "amount_usd": amt,
            "signed_amount_usd": signed,
            "currency": cur,
            "occurred_at": occ,
            "rebalance": rebalance_info,
        }

    def _rebalance_bankroll_for_flow(
        self,
        *,
        account: str,
        flow_type: str,
        amount_usd: float,
        current_equity_usd: Optional[float] = None,
        comment: str = "",
        notify_telegram: bool = True,
    ) -> Dict[str, Any]:
        """
        Rebalanceia `MicroBankrollManager` após depósito ou saque:
        - Depósito (+$X): soma na base (`initial_brl`/`initial_usd`) e `high_water_usd` sem
          contabilizar falsamente como lucro de trading ou disparar ciclo fake de 2x.
        - Saque (-$X): reduz proporcionalmente base, `high_water_usd` e `ratchet_floor_usd`
          para evitar falso bloqueio de drawdown/piso após retirada legítima.
        """
        from core.trading.micro_bankroll import MicroBankrollManager

        mbm = MicroBankrollManager(db_path=self.db_path, account=account)
        cfg = mbm.get_config()
        rate = float(cfg["usd_brl_rate"])
        old_init_usd = float(cfg["initial_usd"])
        old_hwm_usd = float(cfg["high_water_usd"])
        old_ratchet_usd = float(cfg["ratchet_floor_usd"])

        if flow_type == "DEPOSIT":
            new_init_usd = round(old_init_usd + amount_usd, 2)
            new_hwm_usd = round(max(new_init_usd, old_hwm_usd + amount_usd), 2)
            new_ratchet_usd = round(old_ratchet_usd + amount_usd * 0.80, 2) if old_ratchet_usd > 0 else 0.0
        else:
            new_init_usd = round(max(10.0, old_init_usd - amount_usd), 2)
            new_hwm_usd = round(max(new_init_usd, old_hwm_usd - amount_usd), 2)
            new_ratchet_usd = round(max(0.0, old_ratchet_usd - amount_usd), 2)
            if current_equity_usd is not None and float(current_equity_usd) > 0:
                eq_f = float(current_equity_usd)
                new_init_usd = min(new_init_usd, round(max(10.0, eq_f), 2))
                new_hwm_usd = min(new_hwm_usd, round(max(new_init_usd, eq_f), 2))
                new_ratchet_usd = min(new_ratchet_usd, round(eq_f * 0.90, 2))

        new_init_brl = round(max(50.0, new_init_usd * rate), 2)
        self.db.set_account_setting(mbm._k("initial_brl"), f"{new_init_brl:.2f}")
        self.db.set_account_setting(mbm._k("high_water_usd"), f"{new_hwm_usd:.2f}")
        self.db.set_account_setting(mbm._k("ratchet_floor_usd"), f"{new_ratchet_usd:.2f}")

        verb = "DEPÓSITO" if flow_type == "DEPOSIT" else "SAQUE"
        icon = "💰" if flow_type == "DEPOSIT" else "🏦"
        logger.info(
            f"{icon} [FLUXO DE CAIXA {account.upper()}] {verb} de ${amount_usd:.2f} detectado "
            f"({comment or 'Exness MT5'}) → Base rebalanceada: ${old_init_usd:.2f} → ${new_init_usd:.2f} "
            f"| HWM: ${new_hwm_usd:.2f} | Piso: ${new_ratchet_usd:.2f}"
        )

        if notify_telegram:
            try:
                import alerts

                alerts.send_alert(
                    (
                        f"{icon} {verb} DETECTADO NA EXNESS ({account.upper()})\n"
                        f"• Valor: {'+' if flow_type == 'DEPOSIT' else '-'}${amount_usd:.2f} "
                        f"(~R$ {amount_usd * rate:.2f})\n"
                        f"• Base Rebalanceada: ${old_init_usd:.2f} → ${new_init_usd:.2f}\n"
                        f"• Piso de Proteção: ${new_ratchet_usd:.2f} | Risco proporcional mantido.\n"
                        f"• Detalhe: {comment or 'Operação de saldo MT5'}"
                    ),
                    level="CASHFLOW",
                )
            except Exception:
                pass

        return {
            "old_initial_usd": old_init_usd,
            "new_initial_usd": new_init_usd,
            "new_high_water_usd": new_hwm_usd,
            "new_ratchet_floor_usd": new_ratchet_usd,
        }

    def sync_from_mt5(
        self,
        account: str = "demo",
        *,
        days_back: int = 120,
        current_equity_usd: Optional[float] = None,
        login: Optional[str] = None,
        rebalance_bankroll: bool = True,
        notify_telegram: bool = True,
    ) -> Dict[str, Any]:
        """
        Sincroniza depósitos e saques diretamente do histórico oficial MT5 (`DEAL_TYPE_BALANCE`).
        Na primeira carga histórica de um login (0 registros prévios), grava o histórico completo
        para cálculo exato de capital líquido investido e só dispara rebalanceamento/alerta para
        novas movimentações posteriores.
        """
        from core import mt5 as mt5_broker

        acc = _normalize_account(account)
        if not hasattr(mt5_broker, "fetch_mt5_balance_operations"):
            return {"synced": False, "new_flows": 0, "reason": "mt5_balance_ops_unavailable"}

        ops = mt5_broker.fetch_mt5_balance_operations(days_back=days_back)
        if not ops:
            return {"synced": True, "new_flows": 0, "flows": []}

        eff_login = str(login or ops[0].get("login") or "").strip()
        prior_count = self.count_flows(acc, login=eff_login or None)
        is_initial_backfill = prior_count == 0

        new_flows: List[Dict[str, Any]] = []
        for op in ops:
            op_login = str(op.get("login") or eff_login).strip()
            res = self.record_cashflow(
                account=acc,
                flow_type=op["flow_type"],
                amount_usd=float(op["amount_usd"]),
                deal_ticket=str(op["deal_ticket"]),
                login=op_login,
                amount_raw=float(op.get("amount_raw", op["signed_amount_usd"])),
                currency=str(op.get("currency") or "USD"),
                balance_after_usd=current_equity_usd,
                comment=str(op.get("comment") or ""),
                source="mt5_deal",
                occurred_at=str(op.get("occurred_at") or ""),
                rebalance_bankroll=(rebalance_bankroll and not is_initial_backfill),
                notify_telegram=(notify_telegram and not is_initial_backfill),
            )
            if res["inserted"]:
                new_flows.append(res)

        if is_initial_backfill and new_flows:
            logger.info(
                f"📒 [FLUXO DE CAIXA {acc.upper()}] Carga inicial sincronizada: "
                f"{len(new_flows)} operação(ões) de depósito/saque registradas no histórico."
            )

        return {
            "synced": True,
            "initial_backfill": is_initial_backfill,
            "new_flows": len(new_flows),
            "flows": new_flows,
        }

    def get_summary(
        self,
        account: str = "demo",
        *,
        current_equity_usd: Optional[float] = None,
        limit: int = 20,
    ) -> Dict[str, Any]:
        """Retorna resumo consolidado de depósitos, saques, capital líquido e PnL real de trading."""
        acc = _normalize_account(account)
        with self.db._get_connection() as conn:
            agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN flow_type = 'DEPOSIT' THEN amount_usd ELSE 0 END), 0.0) AS dep_usd,
                    COALESCE(SUM(CASE WHEN flow_type = 'WITHDRAWAL' THEN amount_usd ELSE 0 END), 0.0) AS wit_usd,
                    SUM(CASE WHEN flow_type = 'DEPOSIT' THEN 1 ELSE 0 END) AS dep_cnt,
                    SUM(CASE WHEN flow_type = 'WITHDRAWAL' THEN 1 ELSE 0 END) AS wit_cnt
                FROM account_cashflows
                WHERE account = ?
                """,
                (acc,),
            ).fetchone()
            rows = conn.execute(
                """
                SELECT id, login, deal_ticket, flow_type, amount_usd, signed_amount_usd,
                       currency, comment, source, occurred_at
                FROM account_cashflows
                WHERE account = ?
                ORDER BY occurred_at DESC, id DESC
                LIMIT ?
                """,
                (acc, max(1, int(limit))),
            ).fetchall()

        total_dep = round(float(agg[0] or 0.0), 2) if agg else 0.0
        total_wit = round(float(agg[1] or 0.0), 2) if agg else 0.0
        dep_cnt = int(agg[2] or 0) if agg else 0
        wit_cnt = int(agg[3] or 0) if agg else 0
        net_invested = round(total_dep - total_wit, 2)

        eq_val: Optional[float] = None
        if current_equity_usd is not None:
            eq_val = round(float(current_equity_usd), 2)
        else:
            try:
                raw_eq = self.db.get_account_setting(f"exness_{acc}_equity_usd", "")
                if raw_eq:
                    eq_val = round(float(raw_eq), 2)
            except Exception:
                eq_val = None

        true_pnl: Optional[float] = None
        true_roi_pct: Optional[float] = None
        if eq_val is not None and net_invested > 0:
            true_pnl = round(eq_val - net_invested, 2)
            true_roi_pct = round((true_pnl / net_invested) * 100.0, 2)

        recent = [
            {
                "id": int(r[0]),
                "login": str(r[1] or ""),
                "deal_ticket": str(r[2] or ""),
                "flow_type": str(r[3]),
                "amount_usd": round(float(r[4] or 0.0), 2),
                "signed_amount_usd": round(float(r[5] or 0.0), 2),
                "currency": str(r[6] or "USD"),
                "comment": str(r[7] or ""),
                "source": str(r[8] or "mt5_deal"),
                "occurred_at": str(r[9] or ""),
            }
            for r in rows
        ]
        return {
            "account": acc,
            "total_deposited_usd": total_dep,
            "total_withdrawn_usd": total_wit,
            "net_invested_usd": net_invested,
            "deposits_count": dep_cnt,
            "withdrawals_count": wit_cnt,
            "current_equity_usd": eq_val,
            "true_trading_pnl_usd": true_pnl,
            "true_roi_pct": true_roi_pct,
            "recent_flows": recent,
        }
