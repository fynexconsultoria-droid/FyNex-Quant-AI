"""
Repositório de Estado do Bot, Configurações de Conta e Promoções (FyNex Quant AI)
=================================================================================
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.infra.utils import to_float, utc_now_str


class StateAndSettingsMixin:
    """Mixin de persistência para `bot_state`, `bot_account_state`, `account_settings` e `model_promotions`."""

    def set_order_in_flight(self, active: bool, account: Optional[str] = None) -> None:
        val = 1 if active else 0
        now_s = utc_now_str()
        try:
            conn_ctx = self._get_connection(write_immediate=True)  # type: ignore[attr-defined]
        except TypeError:
            conn_ctx = self._get_connection()  # type: ignore[attr-defined]
        with conn_ctx as conn:
            if account in ("demo", "live"):
                conn.execute(
                    """
                    INSERT INTO bot_account_state (
                        account, pid, symbol, timeframe, trading_mode, model_version, model_accuracy,
                        model_source, base_confidence, active_confidence, calibration_mode,
                        calibration_badge, calibration_desc, in_position, entry_price,
                        order_in_flight, updated_at
                    ) VALUES (?, 0, 'BTC/USDT', '4h', ?, 0, 0.0, ?, 0.65, 0.65, '', '', '', 0, 0.0, ?, ?)
                    ON CONFLICT(account) DO UPDATE SET
                        order_in_flight = excluded.order_in_flight,
                        updated_at = excluded.updated_at
                    """,
                    (
                        account,
                        "live" if account == "live" else "paper",
                        "live_champion" if account == "live" else "demo_latest",
                        val,
                        now_s,
                    ),
                )
                agg = conn.execute(
                    "SELECT COALESCE(MAX(order_in_flight), 0) AS any_active FROM bot_account_state"
                ).fetchone()
                agg_val = int(agg["any_active"] or 0) if agg else val
                conn.execute("UPDATE bot_state SET order_in_flight = ? WHERE id = 1", (agg_val,))
            else:
                conn.execute("UPDATE bot_state SET order_in_flight = ? WHERE id = 1", (val,))
            conn.commit()

    def is_order_in_flight(self, account: Optional[str] = None) -> bool:
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            if account in ("demo", "live"):
                row = conn.execute(
                    "SELECT order_in_flight FROM bot_account_state WHERE account = ?",
                    (account,),
                ).fetchone()
                if row is not None:
                    return bool(row["order_in_flight"])
                return False
            acc_row = conn.execute(
                "SELECT COALESCE(MAX(order_in_flight), 0) AS any_active FROM bot_account_state"
            ).fetchone()
            if acc_row is not None and bool(acc_row["any_active"]):
                return True
            row = conn.execute("SELECT order_in_flight FROM bot_state WHERE id = 1").fetchone()
        return bool(row and row["order_in_flight"])

    def upsert_bot_state(
        self,
        pid: int,
        symbol: str,
        timeframe: str,
        trading_mode: str,
        model_version: int,
        model_accuracy: float,
        base_confidence: float,
        active_confidence: float,
        calibration_mode: str,
        calibration_badge: str,
        calibration_desc: str,
        in_position: bool,
        entry_price: float = 0.0,
        account: Optional[str] = None,
        model_source: Optional[str] = None,
    ) -> None:
        now_str = utc_now_str()
        acc = account if account in ("demo", "live") else ("live" if str(trading_mode).lower() == "live" else "demo")
        src = model_source or ("live_champion" if acc == "live" else "demo_latest")
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            conn.execute("""
                INSERT INTO bot_account_state (
                    account, pid, symbol, timeframe, trading_mode, model_version, model_accuracy,
                    model_source, base_confidence, active_confidence, calibration_mode, calibration_badge,
                    calibration_desc, in_position, entry_price, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(account) DO UPDATE SET
                    pid = excluded.pid,
                    symbol = excluded.symbol,
                    timeframe = excluded.timeframe,
                    trading_mode = excluded.trading_mode,
                    model_version = excluded.model_version,
                    model_accuracy = excluded.model_accuracy,
                    model_source = excluded.model_source,
                    base_confidence = excluded.base_confidence,
                    active_confidence = excluded.active_confidence,
                    calibration_mode = excluded.calibration_mode,
                    calibration_badge = excluded.calibration_badge,
                    calibration_desc = excluded.calibration_desc,
                    in_position = excluded.in_position,
                    entry_price = excluded.entry_price,
                    updated_at = excluded.updated_at
            """, (
                acc, pid, symbol, timeframe, trading_mode, model_version, float(model_accuracy),
                src, float(base_confidence), float(active_confidence), calibration_mode,
                calibration_badge, calibration_desc, 1 if in_position else 0,
                float(entry_price), now_str,
            ))
            conn.execute("""
                INSERT INTO bot_state (
                    id, pid, symbol, timeframe, trading_mode, model_version, model_accuracy,
                    base_confidence, active_confidence, calibration_mode, calibration_badge,
                    calibration_desc, in_position, entry_price, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    pid = excluded.pid,
                    symbol = excluded.symbol,
                    timeframe = excluded.timeframe,
                    trading_mode = excluded.trading_mode,
                    model_version = excluded.model_version,
                    model_accuracy = excluded.model_accuracy,
                    base_confidence = excluded.base_confidence,
                    active_confidence = excluded.active_confidence,
                    calibration_mode = excluded.calibration_mode,
                    calibration_badge = excluded.calibration_badge,
                    calibration_desc = excluded.calibration_desc,
                    in_position = excluded.in_position,
                    entry_price = excluded.entry_price,
                    updated_at = excluded.updated_at
            """, (
                pid, symbol, timeframe, trading_mode, model_version, float(model_accuracy),
                float(base_confidence), float(active_confidence), calibration_mode,
                calibration_badge, calibration_desc, 1 if in_position else 0,
                float(entry_price), now_str,
            ))
            conn.commit()

    def get_bot_state(self, account: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            if account in ("demo", "live"):
                row = conn.execute(
                    "SELECT * FROM bot_account_state WHERE account = ?",
                    (account,),
                ).fetchone()
                return dict(row) if row else None
            row = conn.execute("SELECT * FROM bot_state WHERE id = 1").fetchone()
        return dict(row) if row else None

    def get_account_setting(self, key: str, default: str = "") -> str:
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            row = conn.execute("SELECT value FROM account_settings WHERE key = ?", (str(key),)).fetchone()
        return str(row["value"]) if row else default

    def is_auto_evolution_enabled(self) -> bool:
        """Retorna True quando a evolução automática sincronizada Demo ↔ Live está ativa."""
        raw = self.get_account_setting("auto_promote_to_live", "1").strip().lower()
        return raw in ("1", "true", "yes", "sim", "on")

    def is_demo_always_on_enabled(self) -> bool:
        """Retorna True quando a Conta Demo deve permanecer sempre treinando/acompanhando o mercado."""
        raw = self.get_account_setting("demo_always_on_training", "1").strip().lower()
        return raw in ("1", "true", "yes", "sim", "on")

    def get_live_potential_policy(self) -> Dict[str, Any]:
        """Retorna a política de seletividade (somente alto potencial) para a Conta Real."""
        only_high = self.get_account_setting("live_high_potential_only", "1").strip().lower() in (
            "1", "true", "yes", "sim", "on",
        )
        try:
            min_conf = int(float(self.get_account_setting("live_min_confidence_pct", "72")))
        except (TypeError, ValueError):
            min_conf = 72
        try:
            min_score = int(float(self.get_account_setting("live_min_potential_score", "78")))
        except (TypeError, ValueError):
            min_score = 78
        min_rr = to_float(self.get_account_setting("live_min_risk_reward", "1.5"), 1.5)
        micro_enabled = self.get_account_setting("live_micro_compound_enabled", "1").strip().lower() in (
            "1", "true", "yes", "sim", "on",
        )
        alloc_pct = int(to_float(self.get_account_setting("live_compound_alloc_pct", "40"), 40.0))
        min_ord = to_float(self.get_account_setting("live_min_order_usdt", "10.0"), 10.0)
        return {
            "live_high_potential_only": bool(only_high),
            "live_min_confidence_pct": max(60, min(90, min_conf)),
            "live_min_potential_score": max(60, min(95, min_score)),
            "live_min_risk_reward": max(1.1, min(4.0, round(min_rr, 2))),
            "live_micro_compound_enabled": bool(micro_enabled),
            "live_compound_alloc_pct": max(20, min(65, alloc_pct)),
            "live_min_order_usdt": max(5.0, min(50.0, round(min_ord, 2))),
        }

    def set_account_setting(self, key: str, value: str) -> None:
        now_str = utc_now_str()
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            conn.execute(
                """
                INSERT INTO account_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (str(key), str(value), now_str),
            )
            conn.commit()

    def record_model_promotion(
        self,
        *,
        symbol: str,
        timeframe: str,
        model_version: int,
        model_type: str = "ensemble",
        accuracy: float = 0.0,
        precision_buy: float = 0.0,
        profit_factor: float = 0.0,
        promoted_by: str = "manual",
        notes: str = "",
    ) -> int:
        now_str = utc_now_str()
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cur = conn.execute(
                """
                INSERT INTO model_promotions (
                    symbol, timeframe, model_version, model_type, accuracy,
                    precision_buy, profit_factor, promoted_by, notes, promoted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    timeframe,
                    int(model_version),
                    str(model_type or "ensemble"),
                    float(accuracy),
                    float(precision_buy),
                    float(profit_factor),
                    str(promoted_by or "manual"),
                    str(notes or ""),
                    now_str,
                ),
            )
            conn.commit()
            return int(cur.lastrowid or 0)

    def get_model_promotions(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            clauses = []
            params: List[Any] = []
            if symbol:
                clauses.append("symbol = ?")
                params.append(symbol)
            if timeframe:
                clauses.append("timeframe = ?")
                params.append(timeframe)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(int(limit))
            rows = conn.execute(
                f"SELECT * FROM model_promotions {where_sql} ORDER BY id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [dict(r) for r in rows]
