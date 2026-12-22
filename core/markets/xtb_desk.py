"""
Motor da Mesa de Operações XTB (Simulador Multi-Ativos — FyNex Quant AI)
========================================================================
Gerencia posições abertas e histórico de operações manuais estilo XTB
(BUY/SELL, lotes, alavancagem, margem, SL/TP e PnL flutuante em USD).
"""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import alerts
from core.infra.sqlite import SQLiteStoreBase, ensure_column, ensure_wal_mode
from core.infra.utils import finite_float, utc_now_str
from core.logging_setup import logger
from core.markets.catalog import MARKET_INSTRUMENTS
from core.markets.yahoo_feed import FOREX_QUOTE_CACHE, fetch_any_quote

DEFAULT_XTB_CAPITAL_USD = 50.0  # US$ 50,00 (depósito mínimo Exness — Demo/Treino/Live)


def _is_finite_pos(val: Any) -> bool:
    f = finite_float(val)
    return f is not None and f > 0.0


def _resolve_fetch_any_quote():
    fm = sys.modules.get("core.forex_market")
    if fm is not None and hasattr(fm, "fetch_any_quote"):
        return fm.fetch_any_quote
    return fetch_any_quote


class XTBDeskStore(SQLiteStoreBase):
    """Gerencia posições abertas e histórico de operações manuais estilo corretora XTB."""

    _schema_name = "xtb_desk"

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        with self._connect(write_immediate=True) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS xtb_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    category TEXT NOT NULL,
                    side TEXT NOT NULL,
                    lots REAL NOT NULL,
                    contract_size REAL NOT NULL,
                    leverage INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    margin_usd REAL NOT NULL,
                    sl_price REAL,
                    tp_price REAL,
                    opened_at TEXT NOT NULL,
                    mt5_ticket INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'OPEN'
                );
            """)
            ensure_column(conn, "xtb_positions", "mt5_ticket", "INTEGER DEFAULT 0")
            ensure_column(conn, "xtb_positions", "status", "TEXT NOT NULL DEFAULT 'OPEN'")
            ensure_column(conn, "xtb_positions", "account", "TEXT NOT NULL DEFAULT 'demo'")
            ensure_column(conn, "xtb_positions", "status_updated_at", "TEXT DEFAULT ''")
            ensure_column(conn, "xtb_positions", "entry_spread_pct", "REAL DEFAULT 0.0")
            ensure_column(conn, "xtb_positions", "entry_slippage_pct", "REAL DEFAULT 0.0")
            ensure_column(conn, "xtb_positions", "mfe_pct", "REAL DEFAULT 0.0")
            ensure_column(conn, "xtb_positions", "mae_pct", "REAL DEFAULT 0.0")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS xtb_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    category TEXT NOT NULL,
                    side TEXT NOT NULL,
                    lots REAL NOT NULL,
                    leverage INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    margin_usd REAL NOT NULL,
                    pnl_usd REAL NOT NULL,
                    pnl_pct REAL NOT NULL,
                    reason TEXT NOT NULL,
                    opened_at TEXT NOT NULL,
                    closed_at TEXT NOT NULL
                );
            """)
            ensure_column(conn, "xtb_trades", "account", "TEXT NOT NULL DEFAULT 'demo'")
            ensure_column(conn, "xtb_trades", "entry_spread_pct", "REAL DEFAULT 0.0")
            ensure_column(conn, "xtb_trades", "entry_slippage_pct", "REAL DEFAULT 0.0")
            ensure_column(conn, "xtb_trades", "mfe_pct", "REAL DEFAULT 0.0")
            ensure_column(conn, "xtb_trades", "mae_pct", "REAL DEFAULT 0.0")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_xtb_positions_status_sym ON xtb_positions (status, symbol);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_xtb_positions_acc_status ON xtb_positions (account, status, symbol);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_xtb_trades_closed_at ON xtb_trades (closed_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_xtb_trades_acc_closed ON xtb_trades (account, closed_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_xtb_trades_cat_closed ON xtb_trades (category, closed_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_xtb_trades_sym_id ON xtb_trades (symbol, id DESC);")

    @staticmethod
    def _cross_usd_rate(currency: str, fallback: float = 1.0) -> float:
        cur = currency.upper()
        if cur in ("USD", "USDT"):
            return 1.0
        hit, direct = FOREX_QUOTE_CACHE.peek(f"{cur}/USD")
        if hit and direct and direct.get("price", 0.0) > 0:
            return float(direct["price"])
        hit_inv, inv = FOREX_QUOTE_CACHE.peek(f"USD/{cur}")
        if hit_inv and inv and inv.get("price", 0.0) > 0:
            return 1.0 / float(inv["price"])
        return fallback

    @staticmethod
    def calculate_notional_usd(symbol: str, lots: float, price: float, contract_size: float) -> float:
        if not (_is_finite_pos(lots) and _is_finite_pos(price) and _is_finite_pos(contract_size)):
            return 0.0
        sym = symbol.upper()
        base, _, quote = sym.partition("/")
        units = float(lots) * float(contract_size)
        if quote in ("USD", "USDT"):
            return units * float(price)
        if base == "USD":
            return units
        # Índices/ativos cotados em moeda local (ex.: IBOV/BRL) ou cross currencies
        inst = MARKET_INSTRUMENTS.get(sym, {})
        if inst.get("category") not in ("forex", None):
            quote_fallbacks = {"BRL": 0.175, "EUR": 1.08, "GBP": 1.27, "JPY": 0.0065}
            quote_usd = XTBDeskStore._cross_usd_rate(quote, fallback=quote_fallbacks.get(quote, 1.0))
            return units * float(price) * quote_usd
        base_usd = XTBDeskStore._cross_usd_rate(base, fallback=1.08 if base == "EUR" else 1.0)
        return units * base_usd

    @staticmethod
    def calculate_pnl_usd(
        symbol: str,
        side: str,
        lots: float,
        contract_size: float,
        entry_price: float,
        current_price: float,
    ) -> float:
        if not (_is_finite_pos(lots) and _is_finite_pos(contract_size) and _is_finite_pos(entry_price) and _is_finite_pos(current_price)):
            return 0.0
        sym = symbol.upper()
        base, _, quote = sym.partition("/")
        units = float(lots) * float(contract_size)
        diff = (float(current_price) - float(entry_price)) if side.upper() == "BUY" else (float(entry_price) - float(current_price))
        if quote in ("USD", "USDT"):
            return diff * units
        if base == "USD":
            return (diff * units) / float(current_price)
        quote_fallbacks = {"BRL": 0.175, "EUR": 1.08, "GBP": 1.27, "JPY": 0.0065}
        quote_usd = XTBDeskStore._cross_usd_rate(quote, fallback=quote_fallbacks.get(quote, 0.0))
        if quote_usd > 0:
            return (diff * units) * quote_usd
        base_usd = XTBDeskStore._cross_usd_rate(base, fallback=1.08 if base == "EUR" else 1.0)
        return (diff * units) / max(1e-6, float(current_price) / base_usd)

    def get_today_realized_pnl_usd(
        self,
        category: Optional[str] = None,
        exclude_categories: Optional[tuple] = None,
        date_prefix: Optional[str] = None,
    ) -> float:
        """Retorna PnL realizado do dia inteiro (sem LIMIT 30) para validação de limite diário de perda."""
        day_str = date_prefix or utc_now_str()[:10]
        with self._connect() as conn:
            if category:
                row = conn.execute(
                    "SELECT COALESCE(SUM(pnl_usd), 0.0) AS total FROM xtb_trades "
                    "WHERE category = ? AND substr(closed_at, 1, 10) = ?",
                    (category, day_str),
                ).fetchone()
            elif exclude_categories:
                placeholders = ",".join("?" for _ in exclude_categories)
                row = conn.execute(
                    f"SELECT COALESCE(SUM(pnl_usd), 0.0) AS total FROM xtb_trades "
                    f"WHERE category NOT IN ({placeholders}) AND substr(closed_at, 1, 10) = ?",
                    (*exclude_categories, day_str),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COALESCE(SUM(pnl_usd), 0.0) AS total FROM xtb_trades "
                    "WHERE substr(closed_at, 1, 10) = ?",
                    (day_str,),
                ).fetchone()
        return float(row["total"] or 0.0) if row else 0.0

    def _get_desk_settings(self, conn: sqlite3.Connection, account: str = "demo") -> Dict[str, Any]:
        """Lê configurações do Micro-Caixa (Cent vs Standard, banca base e baseline de PnL) respeitando a moeda real da Exness."""
        acc_clean = "live" if str(account or "demo").strip().lower() == "live" else "demo"
        prefix = "micro_demo_" if acc_clean == "demo" else "micro_"
        acc_type = "cent"
        baseline_id = 0
        base_capital_usd = DEFAULT_XTB_CAPITAL_USD
        try:
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='account_settings'"
            ).fetchone()
            if tbl:
                keys = (
                    f"{prefix}account_type",
                    f"{prefix}initial_brl",
                    f"{prefix}usd_brl",
                    f"{prefix}bankroll_enabled",
                    f"exness_{acc_clean}_currency",
                    "micro_account_type",
                    "xtb_pnl_baseline_id",
                    "micro_initial_brl",
                    "micro_usd_brl",
                )
                placeholders = ",".join("?" for _ in keys)
                rows = {
                    str(r["key"]): str(r["value"])
                    for r in conn.execute(
                        f"SELECT key, value FROM account_settings WHERE key IN ({placeholders})",
                        keys,
                    ).fetchall()
                }
                raw_type = str(
                    rows.get(f"{prefix}account_type")
                    or rows.get("micro_account_type")
                    or "cent"
                ).strip().lower()
                if raw_type in ("cent", "standard"):
                    acc_type = raw_type
                # Moeda real persistida da Exness para esta conta prevalece SEMPRE sobre o default local
                broker_cur = str(rows.get(f"exness_{acc_clean}_currency") or "").strip().upper()
                if broker_cur:
                    acc_type = "cent" if broker_cur in ("USC", "USX", "CENT", "USCENT") else "standard"
                try:
                    baseline_id = max(0, int(float(rows.get("xtb_pnl_baseline_id", "0") or 0)))
                except (TypeError, ValueError):
                    baseline_id = 0
                raw_init_brl = rows.get(f"{prefix}initial_brl") or rows.get("micro_initial_brl")
                if raw_init_brl is not None:
                    try:
                        init_brl = max(50.0, float(raw_init_brl))
                        raw_rate = rows.get(f"{prefix}usd_brl") or rows.get("micro_usd_brl") or "5.70"
                        rate = max(3.0, min(10.0, float(raw_rate)))
                        base_capital_usd = round(init_brl / rate, 2)
                    except (TypeError, ValueError):
                        base_capital_usd = DEFAULT_XTB_CAPITAL_USD
        except Exception:
            pass
        return {
            "account_type": acc_type,
            "baseline_id": baseline_id,
            "base_capital_usd": base_capital_usd,
        }

    def _realized_pnl_usd(self, conn: sqlite3.Connection) -> float:
        baseline_id = int(self._get_desk_settings(conn).get("baseline_id", 0) or 0)
        if baseline_id > 0:
            row = conn.execute(
                "SELECT COALESCE(SUM(pnl_usd), 0.0) AS total FROM xtb_trades WHERE id > ?",
                (baseline_id,),
            ).fetchone()
        else:
            row = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS total FROM xtb_trades").fetchone()
        return float(row["total"] or 0.0) if row else 0.0

    def _used_margin_usd(self, conn: sqlite3.Connection) -> float:
        row = conn.execute(
            "SELECT COALESCE(SUM(margin_usd), 0.0) AS total FROM xtb_positions WHERE COALESCE(status, 'OPEN') IN ('OPEN', 'PENDING')"
        ).fetchone()
        return float(row["total"] or 0.0) if row else 0.0

    def _cached_floating_pnl_usd(self, conn: sqlite3.Connection) -> float:
        rows = conn.execute(
            "SELECT symbol, category, side, lots, contract_size, entry_price FROM xtb_positions WHERE COALESCE(status, 'OPEN') = 'OPEN'"
        ).fetchall()
        total = 0.0
        for r in rows:
            hit, q = FOREX_QUOTE_CACHE.peek(r["symbol"])
            if not hit or not q:
                continue
            mark = float((q.get("bid") if r["side"] == "BUY" else q.get("ask")) or q.get("price") or 0.0)
            if mark > 0:
                total += self.calculate_pnl_usd(
                    r["symbol"], r["side"], r["lots"], r["contract_size"], r["entry_price"], mark
                )
        return total

    def open_position(
        self,
        symbol: str,
        side: str,
        lots: float,
        leverage: int = 30,
        sl_price: Optional[float] = None,
        tp_price: Optional[float] = None,
        quote_override: Optional[Dict[str, Any]] = None,
        allow_mt5_live: bool = False,
        route_mt5: Optional[bool] = None,
        account: str = "demo",
        reject_if_symbol_open: bool = False,
        max_open_in_category: Optional[int] = None,
        account_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        sym = symbol.upper()
        inst = MARKET_INSTRUMENTS.get(sym)
        if not inst:
            raise ValueError(f"Instrumento '{symbol}' não suportado na mesa XTB.")

        side_u = (side or "").upper()
        if side_u not in ("BUY", "SELL"):
            raise ValueError("Lado da ordem inválido: use 'BUY' ou 'SELL'.")

        acc_clean = "live" if str(account or "demo").strip().lower() == "live" else "demo"
        with self._connect() as _cfg_conn:
            desk_cfg = self._get_desk_settings(_cfg_conn, account=acc_clean)
        eff_acc_type = (
            str(account_type).strip().lower()
            if account_type is not None
            else str(desk_cfg.get("account_type", "cent"))
        )
        if eff_acc_type not in ("cent", "standard"):
            eff_acc_type = "cent"
        eff_min_lot = min(0.01, float(inst["min_lot"])) if eff_acc_type == "cent" else float(inst["min_lot"])

        if not _is_finite_pos(lots):
            raise ValueError(f"Lote inválido: informe um número finito maior que zero (mínimo {eff_min_lot}).")
        lots_f = float(lots)
        if lots_f < eff_min_lot or lots_f > 1000.0:
            raise ValueError(f"Lote fora do intervalo permitido (mínimo {eff_min_lot}, máximo 1000).")

        lev = max(1, min(int(leverage), int(inst["max_leverage"])))
        quote = quote_override if quote_override is not None else _resolve_fetch_any_quote()(sym)
        if quote_override is None and bool(quote.get("stale", False)):
            raise ValueError(f"Cotação defasada (stale) para {sym} — entrada bloqueada por segurança.")
        entry_price = float((quote.get("ask") if side_u == "BUY" else quote.get("bid")) or 0.0)
        if not _is_finite_pos(entry_price):
            entry_price = float(quote.get("price") or 0.0)
        if not _is_finite_pos(entry_price):
            raise ValueError(f"Cotação indisponível no momento para {sym}.")
        signal_entry_price = entry_price
        q_bid = float(quote.get("bid") or 0.0)
        q_ask = float(quote.get("ask") or 0.0)
        entry_spread_pct = (
            round(max(0.0, (q_ask - q_bid) / ((q_ask + q_bid) * 0.5) * 100.0), 5)
            if (_is_finite_pos(q_bid) and _is_finite_pos(q_ask) and q_ask >= q_bid)
            else 0.0
        )
        entry_slippage_pct = 0.0

        if sl_price is not None:
            if not _is_finite_pos(sl_price):
                if sl_price == 0:
                    sl_price = None
                else:
                    raise ValueError("Stop Loss inválido (deve ser um número finito positivo).")
            else:
                sl_price = float(sl_price)
                if side_u == "BUY" and sl_price >= entry_price:
                    raise ValueError("Stop Loss em ordem BUY deve ficar abaixo do preço de entrada.")
                if side_u == "SELL" and sl_price <= entry_price:
                    raise ValueError("Stop Loss em ordem SELL deve ficar acima do preço de entrada.")

        if tp_price is not None:
            if not _is_finite_pos(tp_price):
                if tp_price == 0:
                    tp_price = None
                else:
                    raise ValueError("Take Profit inválido (deve ser um número finito positivo).")
            else:
                tp_price = float(tp_price)
                if side_u == "BUY" and tp_price <= entry_price:
                    raise ValueError("Take Profit em ordem BUY deve ficar acima do preço de entrada.")
                if side_u == "SELL" and tp_price >= entry_price:
                    raise ValueError("Take Profit em ordem SELL deve ficar abaixo do preço de entrada.")

        cent_divisor = 100.0 if eff_acc_type == "cent" else 1.0
        contract_size = float(inst["contract_size"]) / cent_divisor
        notional = self.calculate_notional_usd(sym, lots_f, entry_price, contract_size)
        margin_usd = max(0.01, round(notional / lev, 2))

        # Reserva atômica de margem e slot em `xtb_positions` (`status='PENDING'`) sob `BEGIN IMMEDIATE`
        # ANTES de rotear qualquer ordem à corretora MT5 (elimina corrida TOCTOU / ordens duplicadas).
        opened_at = utc_now_str()
        acc_clean = "live" if str(account or "demo").strip().lower() == "live" else "demo"
        with self._connect(write_immediate=True) as conn:
            if reject_if_symbol_open:
                dup = conn.execute(
                    "SELECT id FROM xtb_positions WHERE symbol = ? AND COALESCE(status, 'OPEN') IN ('OPEN', 'PENDING') LIMIT 1",
                    (sym,),
                ).fetchone()
                if dup is not None:
                    raise ValueError(f"Já existe posição aberta ou em envio para {sym} (#{dup['id']}).")
            if max_open_in_category is not None and int(max_open_in_category) > 0:
                cat_cnt = conn.execute(
                    "SELECT COUNT(*) AS n FROM xtb_positions WHERE category = ? AND COALESCE(status, 'OPEN') IN ('OPEN', 'PENDING')",
                    (inst["category"],),
                ).fetchone()
                if cat_cnt is not None and int(cat_cnt["n"] or 0) >= int(max_open_in_category):
                    raise ValueError(
                        f"Limite máximo de {int(max_open_in_category)} posição(ões) aberta(s) na categoria '{inst['category']}' atingido."
                    )
            base_cap = float(self._get_desk_settings(conn, account=acc_clean).get("base_capital_usd", DEFAULT_XTB_CAPITAL_USD))
            pre_balance = base_cap + self._realized_pnl_usd(conn)
            pre_floating = min(0.0, self._cached_floating_pnl_usd(conn))
            pre_free_margin = (pre_balance + pre_floating) - self._used_margin_usd(conn)
            if margin_usd > pre_free_margin:
                raise ValueError(
                    f"Margem livre insuficiente: necessária ${margin_usd:,.2f}, disponível ${max(0.0, pre_free_margin):,.2f}."
                )
            cur = conn.execute(
                """
                INSERT INTO xtb_positions
                    (symbol, category, side, lots, contract_size, leverage, entry_price, margin_usd, sl_price, tp_price, opened_at, mt5_ticket, status, account, status_updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'PENDING', ?, ?)
                """,
                (sym, inst["category"], side_u, lots_f, contract_size, lev, entry_price, margin_usd, sl_price, tp_price, opened_at, acc_clean, opened_at),
            )
            pos_id = cur.lastrowid

        mt5_ticket = 0
        mt5_exec_note = ""
        should_attempt_mt5 = (quote_override is None) if route_mt5 is None else bool(route_mt5)
        try:
            if should_attempt_mt5:
                from core import mt5 as mt5_broker

                route_demo, _ = mt5_broker.should_route_to_mt5(account_mode="demo")
                route_live = False
                if not route_demo and allow_mt5_live:
                    try:
                        import trading_bot
                        if getattr(trading_bot, "LIVE_TRADING_ENABLED", False):
                            route_live, _ = mt5_broker.should_route_to_mt5(account_mode="live")
                    except Exception:
                        route_live = False
                if route_demo or route_live:
                    acc_clean = "live" if route_live else "demo"
                    # TRAVA CRÍTICA PRÉ-ENVIO EXNESS MT5:
                    # Sempre consulta saldo real, moeda real (USD vs USC) e contract_size real na corretora
                    # ANTES de enviar qualquer ordem — impede para sempre lotes 100x maiores por erro Cent/Standard!
                    try:
                        from core.trading.broker_equity import fetch_exness_account_equity

                        exness_snap = fetch_exness_account_equity(
                            acc_clean, db_path=self.db_path, force_refresh=True
                        )
                    except Exception:
                        exness_snap = {}

                    mt5_spec = None
                    try:
                        if hasattr(mt5_broker, "get_mt5_symbol_spec"):
                            mt5_spec = mt5_broker.get_mt5_symbol_spec(sym)
                    except Exception:
                        mt5_spec = None

                    if str(exness_snap.get("source") or "fallback_local") != "fallback_local":
                        real_is_cent = bool(exness_snap.get("is_cent_account", False))
                        real_cent_div = 100.0 if real_is_cent else 1.0
                        raw_cs = float((mt5_spec or {}).get("trade_contract_size") or inst["contract_size"])
                        contract_size = raw_cs / real_cent_div
                        eff_broker_lev = max(1, int(exness_snap.get("leverage") or lev))
                        # Para cálculo de margem na Exness usa a menor alavancagem conservadora entre ativo e conta
                        notional = self.calculate_notional_usd(sym, lots_f, entry_price, contract_size)
                        margin_usd = max(0.01, round(notional / max(1, min(eff_broker_lev, max(lev, int(inst["max_leverage"])))), 2))
                        # Quando a conta MT5 tem alavancagem própria (ex.: 100x para índices/forex), estima margem real
                        # e prefere `mt5.order_calc_margin()` convertido para USD quando disponível na corretora
                        real_est_margin = max(0.01, round(notional / eff_broker_lev, 2))
                        try:
                            if hasattr(mt5_broker, "calc_mt5_margin"):
                                raw_m = mt5_broker.calc_mt5_margin(sym, side_u, lots_f, entry_price)
                                if raw_m is not None and float(raw_m) > 0:
                                    cur_u = str(exness_snap.get("currency") or "USD").strip().upper()
                                    c_fac = mt5_broker.currency_to_usd_factor(cur_u) or (0.01 if real_is_cent else 1.0)
                                    real_est_margin = max(0.01, round(float(raw_m) * float(c_fac), 2))
                        except Exception:
                            pass
                        broker_eq = float(exness_snap.get("equity_usd") or 0.0)
                        broker_bal = float(exness_snap.get("balance_usd") or broker_eq)
                        broker_free = (
                            float(exness_snap["free_margin_usd"])
                            if exness_snap.get("free_margin_usd") is not None
                            else broker_eq
                        )
                        # Respeita SEMPRE o menor valor entre o saldo real disponível na Exness e o teto do Micro-Caixa (ex.: R$ 300)
                        working_cap_usd = min(broker_eq, broker_bal) if broker_bal > 0 else broker_eq
                        try:
                            from core.trading.micro_bankroll import MicroBankrollManager

                            _mb_guard = MicroBankrollManager(db_path=self.db_path, account=acc_clean).get_config()
                            if _mb_guard.get("enabled"):
                                _cycle_cap = max(
                                    float(_mb_guard["initial_usd"]),
                                    float(_mb_guard.get("high_water_usd", _mb_guard["initial_usd"])),
                                )
                                if working_cap_usd > _cycle_cap:
                                    working_cap_usd = _cycle_cap
                        except Exception:
                            pass

                        if broker_eq > 0 and working_cap_usd > 0:
                            usable_margin_base = min(broker_free, working_cap_usd)
                            if broker_free < 1.0 or real_est_margin > (usable_margin_base * 0.40):
                                block_msg = (
                                    f"🛡️ [TRAVA EXNESS {acc_clean.upper()}] Ordem {side_u} {lots_f} em {sym} BLOQUEADA: "
                                    f"margem real estimada (${real_est_margin:.2f}, contrato={contract_size:g}, moeda={exness_snap.get('currency','USD')}) "
                                    f"excede 40% da base disponível (${usable_margin_base:.2f} | Livre Exness ${broker_free:.2f} | Ref ${working_cap_usd:.2f})."
                                )
                                try:
                                    alerts.send_alert(block_msg, level="RISK_GUARD")
                                except Exception:
                                    pass
                                raise ValueError(block_msg)
                            if sl_price is not None:
                                real_sl_loss = abs(
                                    self.calculate_pnl_usd(sym, side_u, lots_f, contract_size, entry_price, sl_price)
                                )
                                real_sl_risk_pct = (real_sl_loss / working_cap_usd) * 100.0
                                if real_sl_risk_pct > 6.0:
                                    block_msg_sl = (
                                        f"🛡️ [TRAVA EXNESS {acc_clean.upper()}] Ordem {side_u} {lots_f} em {sym} BLOQUEADA: "
                                        f"risco real no Stop Loss (${real_sl_loss:.2f} = {real_sl_risk_pct:.1f}% da base ${working_cap_usd:.2f}) "
                                        f"excede o teto rígido de 6.0% (moeda={exness_snap.get('currency','USD')}, contrato={contract_size:g})."
                                    )
                                    try:
                                        alerts.send_alert(block_msg_sl, level="RISK_GUARD")
                                    except Exception:
                                        pass
                                    raise ValueError(block_msg_sl)
                        margin_usd = real_est_margin

                    mt5_res = mt5_broker.execute_mt5_market_order(
                        symbol=sym,
                        side=side_u,
                        volume_lots=lots_f,
                        sl_price=sl_price,
                        tp_price=tp_price,
                        comment="FyNex Desk AI",
                        db_path=self.db_path,
                    )
                    if mt5_res.get("success"):
                        raw_tid = str(mt5_res.get("order_id") or mt5_res.get("deal_id") or "0")
                        mt5_ticket = int(raw_tid) if raw_tid.isdigit() else 0
                        if _is_finite_pos(mt5_res.get("price")):
                            entry_price = float(mt5_res["price"])
                            if _is_finite_pos(signal_entry_price):
                                slip_raw = (
                                    (entry_price - signal_entry_price) / signal_entry_price * 100.0
                                    if side_u == "BUY"
                                    else (signal_entry_price - entry_price) / signal_entry_price * 100.0
                                )
                                entry_slippage_pct = round(slip_raw, 5)
                        if _is_finite_pos(mt5_res.get("lots")):
                            lots_f = float(mt5_res["lots"])
                        if _is_finite_pos(mt5_res.get("sl_price")):
                            sl_price = float(mt5_res["sl_price"])
                        if _is_finite_pos(mt5_res.get("tp_price")):
                            tp_price = float(mt5_res["tp_price"])
                        notional = self.calculate_notional_usd(sym, lots_f, entry_price, contract_size)
                        eff_post_lev = max(1, int(exness_snap.get("leverage") or lev)) if exness_snap else lev
                        margin_usd = max(0.01, round(notional / eff_post_lev, 2))
                        mt5_exec_note = f"MT5 #{mt5_ticket}"
                        logger.info(
                            f"✅ [EXNESS MT5 DESK] Ordem {side_u} {lots_f} lote(s) em {sym} aberta @ {entry_price} "
                            f"(Ticket #{mt5_ticket} | contrato={contract_size:g} | margem~${margin_usd:.2f})"
                        )
                    else:
                        # P0-12: Ordem rejeitada pela corretora MT5 -> NÃO criar posição fantasma OPEN!
                        mt5_exec_note = str(mt5_res.get("message") or "Falha MT5")
                        logger.warning(f"⚠️ [EXNESS MT5 DESK] Ordem em {sym} recusada no MT5 (abortando abertura local): {mt5_exec_note}")
                        raise RuntimeError(f"Ordem em {sym} não executada na Exness MT5: {mt5_exec_note}")

            upd_ts = utc_now_str()
            for attempt in range(3):
                try:
                    with self._connect(write_immediate=True) as conn:
                        conn.execute(
                            """
                            UPDATE xtb_positions
                            SET lots = ?, contract_size = ?, entry_price = ?, margin_usd = ?, sl_price = ?, tp_price = ?,
                                mt5_ticket = ?, status = 'OPEN', account = ?, status_updated_at = ?,
                                entry_spread_pct = ?, entry_slippage_pct = ?
                            WHERE id = ?
                            """,
                            (
                                lots_f, contract_size, entry_price, margin_usd, sl_price, tp_price,
                                mt5_ticket, acc_clean, upd_ts, entry_spread_pct, entry_slippage_pct, pos_id,
                            ),
                        )
                    break
                except Exception as upd_err:
                    if attempt == 2:
                        if mt5_ticket > 0:
                            logger.critical(
                                f"🆘 [EXNESS MT5 DESK] Posição MT5 #{mt5_ticket} ({sym}) aberta na corretora, "
                                f"mas falhou ao promover PENDING->{pos_id} no SQLite: {upd_err}"
                            )
                        raise
                    time.sleep(0.15 * (attempt + 1))
        except Exception:
            if mt5_ticket <= 0:
                try:
                    with self._connect(write_immediate=True) as conn:
                        conn.execute("DELETE FROM xtb_positions WHERE id = ? AND status = 'PENDING'", (pos_id,))
                except Exception:
                    pass
            raise

        return {
            "id": pos_id,
            "symbol": sym,
            "category": inst["category"],
            "side": side_u,
            "lots": lots_f,
            "leverage": lev,
            "entry_price": entry_price,
            "margin_usd": margin_usd,
            "sl_price": sl_price,
            "tp_price": tp_price,
            "opened_at": opened_at,
            "mt5_ticket": mt5_ticket,
            "mt5_status": mt5_exec_note,
        }

    def attach_mt5_ticket(self, position_id: int, mt5_ticket: int) -> bool:
        """Associa um ticket real/demo do MT5 a uma posição já aberta na tabela xtb_positions."""
        tid = int(mt5_ticket or 0)
        if tid <= 0:
            return False
        with self._connect(write_immediate=True) as conn:
            cur = conn.execute(
                "UPDATE xtb_positions SET mt5_ticket = ? WHERE id = ?",
                (tid, int(position_id)),
            )
            return cur.rowcount == 1

    def close_position(
        self,
        position_id: int,
        reason: str = "MANUAL",
        quote_override: Optional[Dict[str, Any]] = None,
        sync_mt5: bool = True,
    ) -> Dict[str, Any]:
        # Transição atômica estritamente OPEN -> CLOSING sob BEGIN IMMEDIATE (nunca encerra PENDING/CLOSING)
        now_upd = utc_now_str()
        with self._connect(write_immediate=True) as conn:
            row = conn.execute("SELECT * FROM xtb_positions WHERE id = ?", (int(position_id),)).fetchone()
            if not row:
                raise ValueError(f"Posição #{position_id} não encontrada.")
            pos = dict(row)
            cur_status = str(pos.get("status") or "OPEN").upper()
            if cur_status == "CLOSING":
                raise ValueError(f"Posição #{position_id} já está sendo encerrada por outra operação.")
            if cur_status == "PENDING":
                raise ValueError(f"Posição #{position_id} ainda está em envio (PENDING) — aguarde confirmação.")
            upd = conn.execute(
                "UPDATE xtb_positions SET status = 'CLOSING', status_updated_at = ? WHERE id = ? AND COALESCE(status, 'OPEN') = 'OPEN'",
                (now_upd, int(position_id)),
            )
            if upd.rowcount != 1:
                raise ValueError(f"Posição #{position_id} já foi fechada ou alterada por outra operação.")

        def _revert_closing() -> None:
            try:
                with self._connect(write_immediate=True) as conn:
                    conn.execute(
                        "UPDATE xtb_positions SET status = 'OPEN' WHERE id = ? AND status = 'CLOSING'",
                        (int(position_id),),
                    )
            except Exception:
                pass

        try:
            quote = quote_override if quote_override is not None else _resolve_fetch_any_quote()(pos["symbol"])
            exit_price = float((quote.get("bid") if pos["side"] == "BUY" else quote.get("ask")) or 0.0)
            if not _is_finite_pos(exit_price):
                exit_price = float(quote.get("price") or 0.0)
            if not _is_finite_pos(exit_price):
                raise ValueError(f"Cotação indisponível para encerrar posição #{position_id} ({pos['symbol']}).")

            real_pnl_override: Optional[float] = None
            if sync_mt5 and int(pos.get("mt5_ticket") or 0) > 0:
                from core import mt5 as mt5_broker

                tid_int = int(pos["mt5_ticket"])
                c_res = mt5_broker.close_mt5_position(tid_int)
                if c_res.get("success"):
                    if _is_finite_pos(c_res.get("close_price")):
                        exit_price = float(c_res["close_price"])
                    try:
                        deal = mt5_broker.get_mt5_position_close_deal(tid_int)
                        if deal is not None and deal.get("net_pnl_usd") is not None:
                            real_pnl_override = float(deal["net_pnl_usd"])
                            if _is_finite_pos(deal.get("exit_price")):
                                exit_price = float(deal["exit_price"])
                    except Exception:
                        pass
                    logger.info(
                        f"✅ [EXNESS MT5 DESK] Posição #{tid_int} ({pos['symbol']}) encerrada na Exness MT5 ({reason}) @ {exit_price}."
                    )
                elif c_res.get("not_found"):
                    try:
                        deal = mt5_broker.get_mt5_position_close_deal(tid_int)
                        if deal is not None:
                            if _is_finite_pos(deal.get("exit_price")):
                                exit_price = float(deal["exit_price"])
                            if deal.get("net_pnl_usd") is not None:
                                real_pnl_override = float(deal["net_pnl_usd"])
                            if deal.get("reason") and reason == "MANUAL":
                                reason = str(deal["reason"])
                    except Exception:
                        pass
                    logger.info(
                        f"ℹ️ [EXNESS MT5 DESK] Ticket #{tid_int} ({pos['symbol']}) já estava encerrado na corretora — sincronizando local."
                    )
                else:
                    msg = str(c_res.get("message") or "Falha ao encerrar ticket na corretora MT5.")
                    logger.error(
                        f"🆘 [EXNESS MT5 DESK] Falha ao fechar ticket #{tid_int} ({pos['symbol']}): {msg}. "
                        "Mantendo posição aberta no SQLite para evitar posição órfã."
                    )
                    raise RuntimeError(f"Falha ao fechar posição #{tid_int} na corretora MT5: {msg}")

            pnl_usd = (
                round(real_pnl_override, 2)
                if real_pnl_override is not None
                else round(
                    self.calculate_pnl_usd(
                        pos["symbol"], pos["side"], pos["lots"], pos["contract_size"], pos["entry_price"], exit_price
                    ),
                    2,
                )
            )
            pnl_pct = round((pnl_usd / pos["margin_usd"] * 100.0), 2) if pos["margin_usd"] > 0 else 0.0
            closed_at = utc_now_str()

            with self._connect(write_immediate=True) as conn:
                del_cur = conn.execute("DELETE FROM xtb_positions WHERE id = ?", (pos["id"],))
                if del_cur.rowcount != 1:
                    raise ValueError(f"Posição #{position_id} já foi fechada por outra operação.")
                pos_acc = "live" if str(pos.get("account") or "demo").strip().lower() == "live" else "demo"
                entry_p = float(pos.get("entry_price") or 0.0)
                final_move_pct = 0.0
                if entry_p > 0 and _is_finite_pos(exit_price):
                    final_move_pct = (
                        (float(exit_price) - entry_p) / entry_p * 100.0
                        if pos["side"] == "BUY"
                        else (entry_p - float(exit_price)) / entry_p * 100.0
                    )
                final_mfe = round(max(float(pos.get("mfe_pct") or 0.0), max(0.0, final_move_pct)), 4)
                final_mae = round(min(float(pos.get("mae_pct") or 0.0), min(0.0, final_move_pct)), 4)
                final_spread = round(float(pos.get("entry_spread_pct") or 0.0), 5)
                final_slip = round(float(pos.get("entry_slippage_pct") or 0.0), 5)
                ins_cur = conn.execute(
                    """
                    INSERT INTO xtb_trades
                        (symbol, category, side, lots, leverage, entry_price, exit_price, margin_usd, pnl_usd, pnl_pct, reason, opened_at, closed_at, account, entry_spread_pct, entry_slippage_pct, mfe_pct, mae_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pos["symbol"], pos["category"], pos["side"], pos["lots"], pos["leverage"],
                        pos["entry_price"], exit_price, pos["margin_usd"], pnl_usd, pnl_pct,
                        reason, pos["opened_at"], closed_at, pos_acc,
                        final_spread, final_slip, final_mfe, final_mae,
                    ),
                )
                trade_id = ins_cur.lastrowid
        except Exception:
            _revert_closing()
            raise

        icon = "✅" if pnl_usd > 0 else ("❌" if pnl_usd < 0 else "⚪")
        verdict = "DEU RESULTADO (LUCRO)" if pnl_usd > 0 else ("PREJUÍZO" if pnl_usd < 0 else "EMPATE")
        # Aprendizado Experiencial Contínuo (aprende com CADA GANHO e CADA PERDA + cenário global)
        lesson_line = ""
        try:
            from core.intelligence.adaptive_memory import AdaptiveExperienceEngine
            from core.macro_intelligence import get_cached_macro_snapshot

            _learn_res = AdaptiveExperienceEngine(self.db_path).record_trade_outcome(
                symbol=pos["symbol"],
                side=pos["side"],
                pnl_usd=pnl_usd,
                pnl_pct=pnl_pct,
                macro_snapshot=get_cached_macro_snapshot(),
                reason=reason,
                category=pos.get("category"),
            )
            if _learn_res and _learn_res.get("lesson_summary"):
                lesson_line = f"\n🧠 Aprendizado IA: {_learn_res['lesson_summary']}"
        except Exception:
            pass
        if pnl_usd < 0:
            try:
                from core.error_learning import ErrorLearningStore
                el_store = ErrorLearningStore(self.db_path)
                sl_dist_pct = (
                    abs(float(pos["entry_price"]) - float(exit_price)) / float(pos["entry_price"])
                    if float(pos.get("entry_price") or 0) > 0
                    else 0.0
                )
                snap_params: Dict[str, Any] = {}
                try:
                    snap = el_store.get_snapshot(pos["symbol"], "4h") or el_store.get_snapshot(pos["symbol"], "1d")
                    if snap and isinstance(snap.get("parameters"), dict):
                        snap_params.update(snap["parameters"])
                except Exception:
                    pass
                snap_params.update({
                    "side": pos["side"],
                    "category": pos["category"],
                    "entry_price": pos["entry_price"],
                    "exit_price": exit_price,
                    "sl_pct": round(sl_dist_pct, 5),
                })
                el_store.record_error_postmortem(
                    source="XTB_TRADE_LOSS",
                    symbol=pos["symbol"],
                    timeframe="4h",
                    params=snap_params,
                    outcome_reason=reason,
                    pnl_usd=pnl_usd,
                    pnl_pct=pnl_pct,
                )
            except Exception:
                pass
        alerts.send_alert(
            (
                f"{icon} [{reason} • Forex/XTB] {pos['symbol']} ({pos['side']}) — {verdict}\n"
                f"Entrada: {pos['entry_price']} | Saída: {exit_price}\n"
                f"PnL: ${pnl_usd:+.2f} ({pnl_pct:+.2f}% sobre margem) | Lotes: {pos['lots']}{lesson_line}"
            ),
            level="TRADE_EXIT",
        )

        return {
            "closed_id": pos["id"],
            "trade_id": trade_id,
            "symbol": pos["symbol"],
            "side": pos["side"],
            "lots": pos["lots"],
            "entry_price": pos["entry_price"],
            "exit_price": exit_price,
            "pnl_usd": pnl_usd,
            "pnl_pct": pnl_pct,
            "reason": reason,
            "closed_at": closed_at,
        }

    def get_account_snapshot(
        self,
        live_prices: Optional[Dict[str, Dict[str, Any]]] = None,
        *,
        read_only: bool = False,
    ) -> Dict[str, Any]:
        """
        Retorna resumo completo da conta XTB: saldo, equity, margem, posições e histórico.
        Quando `read_only=True` (ex.: `GET /api/xtb/account`), não executa nenhuma mutação no SQLite nem no MT5.
        Para posições com `mt5_ticket > 0`, só aciona Breakeven/SL/TP se a cotação vier do MT5 (`source == 'mt5'`),
        evitando liquidação indevida por divergência Yahoo Futuros vs Exness Spot.
        """
        if not read_only:
            # Recuperação de linhas presas em PENDING/CLOSING há >90s após crash de processo
            stale_cutoff = (datetime.now(timezone.utc) - timedelta(seconds=90)).strftime("%Y-%m-%d %H:%M:%S")
            try:
                with self._connect(write_immediate=True) as conn:
                    conn.execute(
                        """
                        UPDATE xtb_positions
                        SET status = 'OPEN', status_updated_at = ?
                        WHERE status = 'CLOSING'
                          AND COALESCE(NULLIF(status_updated_at, ''), opened_at) <= ?
                        """,
                        (utc_now_str(), stale_cutoff),
                    )
                    conn.execute(
                        """
                        DELETE FROM xtb_positions
                        WHERE status = 'PENDING' AND COALESCE(mt5_ticket, 0) <= 0
                          AND COALESCE(NULLIF(status_updated_at, ''), opened_at) <= ?
                        """,
                        (stale_cutoff,),
                    )
            except Exception:
                pass

        with self._connect() as conn:
            pos_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM xtb_positions WHERE COALESCE(status, 'OPEN') = 'OPEN' ORDER BY id DESC"
                ).fetchall()
            ]
            trade_rows = [dict(r) for r in conn.execute("SELECT * FROM xtb_trades ORDER BY id DESC LIMIT 30").fetchall()]
            realized_pnl = self._realized_pnl_usd(conn)

        quote_fn = _resolve_fetch_any_quote()
        quotes_map: Dict[str, Dict[str, Any]] = dict(live_prices or {})
        mt5_open_tickets: Optional[set[int]] = None
        has_mt5_pos = any(int(p.get("mt5_ticket") or 0) > 0 for p in pos_rows)
        if not read_only and has_mt5_pos and not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                from core import mt5 as mt5_broker

                acct_snap = mt5_broker.get_mt5_account_summary()
                if acct_snap.get("connected") and acct_snap.get("positions_ok", True):
                    mt5_open_tickets = {int(p.get("ticket", 0)) for p in (acct_snap.get("positions") or [])}
                for p in pos_rows:
                    if int(p.get("mt5_ticket") or 0) > 0 and p["symbol"] not in quotes_map:
                        tk = mt5_broker.fetch_mt5_ticker(p["symbol"])
                        if tk and _is_finite_pos(tk.get("price")):
                            quotes_map[p["symbol"]] = tk
            except Exception as mt5_sync_err:
                logger.debug(f"[EXNESS MT5 DESK] Falha ao sincronizar snapshot MT5: {mt5_sync_err}")

        unique_syms = {p["symbol"] for p in pos_rows if p["symbol"] not in quotes_map}
        for sym in unique_syms:
            try:
                quotes_map[sym] = quote_fn(sym)
            except Exception:
                quotes_map[sym] = {"price": 0.0, "bid": 0.0, "ask": 0.0}

        enriched_positions: List[Dict[str, Any]] = []
        floating_pnl_total = 0.0
        used_margin = 0.0

        for pos in pos_rows:
            mt5_tid = int(pos.get("mt5_ticket") or 0)
            # P1-17: Reconcilia automaticamente posições já fechadas por SL/TP nativo no MT5
            if (not read_only) and mt5_tid > 0 and mt5_open_tickets is not None and mt5_tid not in mt5_open_tickets:
                try:
                    q_rec = quotes_map.get(pos["symbol"]) or {"price": pos["entry_price"], "bid": pos["entry_price"], "ask": pos["entry_price"]}
                    closed = self.close_position(pos["id"], reason="MT5_SL_TP", quote_override=q_rec, sync_mt5=True)
                    realized_pnl += closed["pnl_usd"]
                    trade_rows.insert(0, {
                        "id": closed.get("trade_id") or closed["closed_id"],
                        "symbol": pos["symbol"],
                        "category": pos["category"],
                        "side": pos["side"],
                        "lots": pos["lots"],
                        "leverage": pos["leverage"],
                        "entry_price": pos["entry_price"],
                        "exit_price": closed["exit_price"],
                        "margin_usd": pos["margin_usd"],
                        "pnl_usd": closed["pnl_usd"],
                        "pnl_pct": closed["pnl_pct"],
                        "reason": closed.get("reason") or "MT5_SL_TP",
                        "opened_at": pos["opened_at"],
                        "closed_at": closed["closed_at"],
                    })
                    continue
                except (ValueError, RuntimeError):
                    pass

            q = quotes_map.get(pos["symbol"]) or {}
            mark = float((q.get("bid") if pos["side"] == "BUY" else q.get("ask")) or 0.0)
            if mark <= 0:
                mark = float(q.get("price") or pos["entry_price"])

            # Atualiza MFE (excursão máxima favorável) e MAE (excursão máxima adversa) enquanto aberta
            if (not read_only) and _is_finite_pos(mark) and float(pos.get("entry_price") or 0.0) > 0:
                _entry_p = float(pos["entry_price"])
                _mv_pct = (
                    (mark - _entry_p) / _entry_p * 100.0
                    if pos["side"] == "BUY"
                    else (_entry_p - mark) / _entry_p * 100.0
                )
                _prev_mfe = float(pos.get("mfe_pct") or 0.0)
                _prev_mae = float(pos.get("mae_pct") or 0.0)
                _new_mfe = round(max(_prev_mfe, max(0.0, _mv_pct)), 4)
                _new_mae = round(min(_prev_mae, min(0.0, _mv_pct)), 4)
                if (_new_mfe - _prev_mfe) >= 0.01 or (_prev_mae - _new_mae) >= 0.01:
                    try:
                        with self._connect(write_immediate=True) as conn:
                            conn.execute(
                                "UPDATE xtb_positions SET mfe_pct = ?, mae_pct = ? WHERE id = ?",
                                (_new_mfe, _new_mae, pos["id"]),
                            )
                        pos["mfe_pct"] = _new_mfe
                        pos["mae_pct"] = _new_mae
                    except Exception:
                        pass

            sl = pos.get("sl_price")
            tp = pos.get("tp_price")
            quote_source = str(q.get("source") or "").lower()
            # Posições com ticket MT5 nunca devem ser fechadas/ajustadas por cotação Yahoo Futuros
            can_mutate_pos = (not read_only) and (mt5_tid <= 0 or quote_source == "mt5")

            # Proteção automática de lucro (Breakeven em >= 60% do caminho até o TP)
            reconciled_closed = False
            if can_mutate_pos and sl is not None and tp is not None and pos["entry_price"] > 0:
                entry = float(pos["entry_price"])
                inst_dec = int(MARKET_INSTRUMENTS.get(pos["symbol"], {}).get("decimals", 5))
                side = str(pos["side"]).upper()
                be_sl: Optional[float] = None
                if side == "BUY" and tp > entry:
                    prog = (mark - entry) / (tp - entry)
                    cand_sl = round(entry * 1.0005, inst_dec)
                    if prog >= 0.60 and cand_sl > float(sl) and cand_sl < mark:
                        be_sl = cand_sl
                elif side == "SELL" and tp < entry:
                    prog = (entry - mark) / (entry - tp)
                    cand_sl = round(entry * 0.9995, inst_dec)
                    if prog >= 0.60 and cand_sl < float(sl) and cand_sl > mark:
                        be_sl = cand_sl

                if be_sl is not None:
                    try:
                        sync_ok = True
                        if mt5_tid > 0:
                            from core import mt5 as mt5_broker

                            mod_res = mt5_broker.modify_mt5_position_sl_tp(mt5_tid, sl_price=be_sl, tp_price=tp)
                            if not mod_res.get("success"):
                                sync_ok = False
                                if mod_res.get("market_closed") or mod_res.get("retcode") == 10018:
                                    logger.debug(
                                        f"[EXNESS MT5 DESK] Breakeven {side} #{mt5_tid} adiado: mercado fechado (retcode=10018)."
                                    )
                                elif mod_res.get("not_found"):
                                    logger.info(
                                        f"🔄 [EXNESS MT5 DESK] Posição {side} #{mt5_tid} já encerrada no MT5 durante Breakeven — reconciliando."
                                    )
                                    closed = self.close_position(
                                        pos["id"], reason="MT5_SL_TP", quote_override=q, sync_mt5=True
                                    )
                                    realized_pnl += closed["pnl_usd"]
                                    trade_rows.insert(0, {
                                        "id": closed.get("trade_id") or closed["closed_id"],
                                        "symbol": pos["symbol"],
                                        "category": pos["category"],
                                        "side": pos["side"],
                                        "lots": pos["lots"],
                                        "entry_price": pos["entry_price"],
                                        "exit_price": closed["exit_price"],
                                        "pnl_usd": closed["pnl_usd"],
                                        "pnl_pct": closed["pnl_pct"],
                                        "reason": "MT5_SL_TP",
                                        "opened_at": pos["opened_at"],
                                        "closed_at": closed["closed_at"],
                                    })
                                    reconciled_closed = True
                                else:
                                    logger.warning(
                                        f"⚠️ [EXNESS MT5 DESK] Falha ao sincronizar Breakeven {side} #{mt5_tid}: "
                                        f"{mod_res.get('message', 'Falha SLTP MT5')}"
                                    )
                        if sync_ok:
                            with self._connect(write_immediate=True) as conn:
                                conn.execute("UPDATE xtb_positions SET sl_price = ? WHERE id = ?", (be_sl, pos["id"]))
                            sl = be_sl
                            pos["sl_price"] = be_sl
                    except Exception as be_err:
                        logger.warning(f"⚠️ [EXNESS MT5 DESK] Falha ao sincronizar Breakeven {side} #{mt5_tid}: {be_err}")

            if reconciled_closed:
                continue

            auto_reason = None
            if can_mutate_pos and sl is not None:
                if (pos["side"] == "BUY" and mark <= sl) or (pos["side"] == "SELL" and mark >= sl):
                    sl_is_profit_locked = (
                        (pos["side"] == "BUY" and float(sl) > float(pos["entry_price"]))
                        or (pos["side"] == "SELL" and float(sl) < float(pos["entry_price"]))
                    )
                    auto_reason = "BREAKEVEN" if sl_is_profit_locked else "STOP_LOSS"
            if can_mutate_pos and auto_reason is None and tp is not None:
                if (pos["side"] == "BUY" and mark >= tp) or (pos["side"] == "SELL" and mark <= tp):
                    auto_reason = "TAKE_PROFIT"

            if auto_reason is not None:
                try:
                    closed = self.close_position(pos["id"], reason=auto_reason, quote_override=q)
                    realized_pnl += closed["pnl_usd"]
                    trade_rows.insert(0, {
                        "id": closed.get("trade_id") or closed["closed_id"],
                        "symbol": pos["symbol"],
                        "category": pos["category"],
                        "side": pos["side"],
                        "lots": pos["lots"],
                        "leverage": pos["leverage"],
                        "entry_price": pos["entry_price"],
                        "exit_price": closed["exit_price"],
                        "margin_usd": pos["margin_usd"],
                        "pnl_usd": closed["pnl_usd"],
                        "pnl_pct": closed["pnl_pct"],
                        "reason": auto_reason,
                        "opened_at": pos["opened_at"],
                        "closed_at": closed["closed_at"],
                    })
                    continue
                except (ValueError, RuntimeError):
                    # Outra thread encerrou ou MT5 recusou fechamento: ressincroniza saldo/histórico e mantém visível
                    with self._connect() as conn:
                        realized_pnl = self._realized_pnl_usd(conn)
                        trade_rows = [
                            dict(r) for r in conn.execute("SELECT * FROM xtb_trades ORDER BY id DESC LIMIT 30").fetchall()
                        ]
                        still = conn.execute("SELECT 1 FROM xtb_positions WHERE id = ?", (pos["id"],)).fetchone()
                        if not still:
                            continue

            pnl_usd = round(
                self.calculate_pnl_usd(
                    pos["symbol"], pos["side"], pos["lots"], pos["contract_size"], pos["entry_price"], mark
                ),
                2,
            )
            pnl_pct = round((pnl_usd / pos["margin_usd"] * 100.0), 2) if pos["margin_usd"] > 0 else 0.0
            floating_pnl_total += pnl_usd
            used_margin += float(pos["margin_usd"])

            inst = MARKET_INSTRUMENTS.get(pos["symbol"], {})
            pos["current_price"] = round(mark, inst.get("decimals", 4))
            pos["pnl_usd"] = pnl_usd
            pos["pnl_pct"] = pnl_pct
            pos["decimals"] = inst.get("decimals", 4)
            enriched_positions.append(pos)

        with self._connect() as _snap_conn:
            snap_cfg = self._get_desk_settings(_snap_conn)
        base_cap_snap = float(snap_cfg.get("base_capital_usd", DEFAULT_XTB_CAPITAL_USD))
        balance = round(base_cap_snap + realized_pnl, 2)
        equity = round(balance + floating_pnl_total, 2)
        free_margin = round(equity - used_margin, 2)
        margin_level_pct = round((equity / used_margin * 100.0), 1) if used_margin > 0 else None

        return {
            "balance_usd": balance,
            "equity_usd": equity,
            "initial_capital_usd": round(base_cap_snap, 2),
            "account_type": str(snap_cfg.get("account_type", "cent")),
            "used_margin_usd": round(used_margin, 2),
            "free_margin_usd": free_margin,
            "margin_level_pct": margin_level_pct,
            "floating_pnl_usd": round(floating_pnl_total, 2),
            "realized_pnl_usd": round(realized_pnl, 2),
            "open_positions": enriched_positions,
            "recent_trades": trade_rows[:30],
        }
