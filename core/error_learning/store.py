"""
Persistência SQLite e Motor Adaptativo de Lições de Erro (FyNex Quant AI)
=========================================================================
Gerencia snapshots de decisão, autópsias deduplicadas por candle e geração
de travas/penalidades adaptativas para o `entry_guard` e Dashboard.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional

from core.error_learning.detectors import (
    CAUSE_CATALOG,
    clean_params_dict,
    detect_risk_factors,
    diagnose_error_parameters,
)
from core.error_learning.profile import (
    build_adaptive_profile,
    deduplicate_postmortem_rows,
    evaluate_setup_against_profile,
    format_error_learning_report,
)
from core.infra.sqlite import SCHEMA_REGISTRY, ensure_wal_mode, sqlite_connection, table_exists
from core.infra.utils import utc_now_str


class ErrorLearningStore:
    """Persistência SQLite e motor de consulta/aprendizado a partir de erros reais."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        SCHEMA_REGISTRY.ensure_initialized("error_learning", self.db_path, self._init_tables)

    @contextmanager
    def _connect(self, write_immediate: bool = False) -> Iterator[sqlite3.Connection]:
        with sqlite_connection(
            self.db_path,
            timeout=15.0,
            configure_pragmas=False,
            write_immediate=write_immediate,
        ) as conn:
            yield conn

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decision_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    candle_timestamp INTEGER,
                    prediction_id INTEGER,
                    order_id TEXT DEFAULT '',
                    model_version INTEGER DEFAULT 1,
                    prob_up REAL DEFAULT 0.0,
                    parameters_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_dec_snap_lookup
                ON decision_snapshots(symbol, timeframe, candle_timestamp DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_dec_snap_order
                ON decision_snapshots(symbol, timeframe, order_id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS error_postmortems (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    candle_timestamp INTEGER,
                    model_version INTEGER DEFAULT 1,
                    prob_up REAL DEFAULT 0.0,
                    pnl_usd REAL DEFAULT 0.0,
                    pnl_pct REAL DEFAULT 0.0,
                    outcome_reason TEXT DEFAULT '',
                    primary_cause TEXT NOT NULL,
                    causes_json TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    lesson_text TEXT NOT NULL,
                    severity REAL DEFAULT 1.0
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_err_pm_sym_tf_date
                ON error_postmortems(symbol, timeframe, created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_err_pm_sym_tf_ts
                ON error_postmortems(symbol, timeframe, candle_timestamp)
                """
            )

    def save_decision_snapshot(
        self,
        symbol: str,
        timeframe: str,
        features_row: Optional[Dict[str, Any]],
        macro_snapshot: Optional[Dict[str, Any]] = None,
        candle_timestamp: Optional[int] = None,
        prediction_id: Optional[int] = None,
        order_id: str = "",
        model_version: int = 1,
        prob_up: float = 0.0,
        extra: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
    ) -> int:
        params = clean_params_dict(
            features_row=features_row,
            macro_snapshot=macro_snapshot,
            extra={**(extra or {}), "prob_up": prob_up, "model_version": model_version},
        )
        now_str = utc_now_str(now_utc)
        ord_clean = str(order_id or "")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO decision_snapshots (
                    created_at, symbol, timeframe, candle_timestamp, prediction_id,
                    order_id, model_version, prob_up, parameters_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_str,
                    symbol,
                    timeframe,
                    int(candle_timestamp) if candle_timestamp is not None else None,
                    int(prediction_id) if prediction_id is not None else None,
                    ord_clean,
                    int(model_version),
                    float(prob_up or 0.0),
                    json.dumps(params, ensure_ascii=False),
                ),
            )
            if not ord_clean:
                conn.execute(
                    """
                    DELETE FROM decision_snapshots
                    WHERE symbol = ? AND timeframe = ? AND COALESCE(order_id, '') = ''
                      AND id NOT IN (
                        SELECT id FROM decision_snapshots
                        WHERE symbol = ? AND timeframe = ? AND COALESCE(order_id, '') = ''
                        ORDER BY id DESC LIMIT 1000
                      )
                    """,
                    (symbol, timeframe, symbol, timeframe),
                )
            else:
                conn.execute(
                    """
                    DELETE FROM decision_snapshots
                    WHERE COALESCE(order_id, '') != ''
                      AND id NOT IN (
                        SELECT id FROM decision_snapshots
                        WHERE COALESCE(order_id, '') != ''
                        ORDER BY id DESC LIMIT 500
                      )
                    """
                )
            return int(cur.lastrowid or 0)

    def update_snapshot_order_id(
        self,
        symbol: str,
        timeframe: str,
        old_order_id: str,
        new_order_id: str,
    ) -> None:
        if not old_order_id or not new_order_id or old_order_id == new_order_id:
            return
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE decision_snapshots
                SET order_id = ?
                WHERE symbol = ? AND timeframe = ? AND order_id = ?
                """,
                (str(new_order_id), symbol, timeframe, str(old_order_id)),
            )

    def get_snapshot(
        self,
        symbol: str,
        timeframe: str,
        prediction_id: Optional[int] = None,
        order_id: Optional[str] = None,
        candle_timestamp: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = None
            if order_id:
                row = conn.execute(
                    """
                    SELECT * FROM decision_snapshots
                    WHERE symbol = ? AND timeframe = ? AND order_id = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (symbol, timeframe, str(order_id)),
                ).fetchone()
            if row is None and prediction_id is not None:
                row = conn.execute(
                    """
                    SELECT * FROM decision_snapshots
                    WHERE symbol = ? AND timeframe = ? AND prediction_id = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (symbol, timeframe, int(prediction_id)),
                ).fetchone()
            if row is None and candle_timestamp is not None:
                row = conn.execute(
                    """
                    SELECT * FROM decision_snapshots
                    WHERE symbol = ? AND timeframe = ? AND candle_timestamp = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (symbol, timeframe, int(candle_timestamp)),
                ).fetchone()
            if row is None:
                return None
            d = dict(row)
            try:
                d["parameters"] = json.loads(d.get("parameters_json") or "{}")
            except Exception:
                d["parameters"] = {}
            return d

    def record_error_postmortem(
        self,
        source: str,
        symbol: str,
        timeframe: str,
        params: Dict[str, Any],
        outcome_reason: str = "",
        candle_timestamp: Optional[int] = None,
        model_version: int = 1,
        prob_up: float = 0.0,
        pnl_usd: float = 0.0,
        pnl_pct: float = 0.0,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        src_u = str(source).upper()
        enriched = dict(params or {})
        if prob_up and "prob_up" not in enriched:
            enriched["prob_up"] = round(float(prob_up), 6)

        diag = diagnose_error_parameters(
            enriched,
            source=src_u,
            outcome_reason=outcome_reason,
            pnl_pct=pnl_pct if "TRADE_LOSS" in src_u else None,
        )
        now_str = utc_now_str(now_utc)
        ts_val = int(candle_timestamp) if candle_timestamp is not None else None

        with self._connect(write_immediate=True) as conn:
            if ts_val is not None:
                existing = conn.execute(
                    """
                    SELECT * FROM error_postmortems
                    WHERE symbol = ? AND timeframe = ? AND candle_timestamp = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (symbol, timeframe, ts_val),
                ).fetchone()
                if existing is not None:
                    ex_src = str(existing["source"]).upper()
                    if ex_src == src_u or ("TRADE_LOSS" in ex_src and src_u == "PREDICTION_MISS"):
                        try:
                            ex_causes = json.loads(existing["causes_json"] or "[]")
                        except Exception:
                            ex_causes = []
                        try:
                            ex_params = json.loads(existing["parameters_json"] or "{}")
                        except Exception:
                            ex_params = enriched
                        return {
                            "id": int(existing["id"]),
                            "created_at": existing["created_at"],
                            "source": ex_src,
                            "symbol": symbol,
                            "timeframe": timeframe,
                            "candle_timestamp": ts_val,
                            "primary_cause": existing["primary_cause"],
                            "primary_label": CAUSE_CATALOG.get(existing["primary_cause"], {}).get(
                                "label", existing["primary_cause"]
                            ),
                            "causes": ex_causes,
                            "severity": float(existing["severity"] or 1.0),
                            "lesson_text": existing["lesson_text"],
                            "parameters": ex_params,
                            "deduplicated": True,
                        }
                    if ex_src == "PREDICTION_MISS" and "TRADE_LOSS" in src_u:
                        conn.execute(
                            """
                            UPDATE error_postmortems
                            SET created_at = ?, source = ?, model_version = ?, prob_up = ?,
                                pnl_usd = ?, pnl_pct = ?, outcome_reason = ?, primary_cause = ?,
                                causes_json = ?, parameters_json = ?, lesson_text = ?, severity = ?
                            WHERE id = ?
                            """,
                            (
                                now_str, src_u, int(model_version), float(prob_up or 0.0),
                                round(float(pnl_usd or 0.0), 4), round(float(pnl_pct or 0.0), 4),
                                str(outcome_reason or ""), diag["primary_cause"],
                                json.dumps(diag["causes"], ensure_ascii=False),
                                json.dumps(enriched, ensure_ascii=False),
                                diag["lesson_text"], float(diag["severity"]), int(existing["id"]),
                            ),
                        )
                        return {
                            "id": int(existing["id"]),
                            "created_at": now_str,
                            "source": src_u,
                            "symbol": symbol,
                            "timeframe": timeframe,
                            "candle_timestamp": ts_val,
                            "primary_cause": diag["primary_cause"],
                            "primary_label": diag["primary_label"],
                            "causes": diag["causes"],
                            "severity": diag["severity"],
                            "lesson_text": diag["lesson_text"],
                            "parameters": enriched,
                            "upgraded": True,
                        }

            cur = conn.execute(
                """
                INSERT INTO error_postmortems (
                    created_at, source, symbol, timeframe, candle_timestamp, model_version,
                    prob_up, pnl_usd, pnl_pct, outcome_reason, primary_cause,
                    causes_json, parameters_json, lesson_text, severity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_str, src_u, symbol, timeframe, ts_val,
                    int(model_version), float(prob_up or 0.0),
                    round(float(pnl_usd or 0.0), 4), round(float(pnl_pct or 0.0), 4),
                    str(outcome_reason or ""), diag["primary_cause"],
                    json.dumps(diag["causes"], ensure_ascii=False),
                    json.dumps(enriched, ensure_ascii=False),
                    diag["lesson_text"], float(diag["severity"]),
                ),
            )
            pm_id = int(cur.lastrowid or 0)

        return {
            "id": pm_id,
            "created_at": now_str,
            "source": src_u,
            "symbol": symbol,
            "timeframe": timeframe,
            "candle_timestamp": ts_val,
            "primary_cause": diag["primary_cause"],
            "primary_label": diag["primary_label"],
            "causes": diag["causes"],
            "severity": diag["severity"],
            "lesson_text": diag["lesson_text"],
            "parameters": enriched,
        }

    def _recent_recovery_streak(
        self,
        symbol: str,
        timeframe: str,
        since_utc_str: Optional[str] = None,
        now_utc_str: Optional[str] = None,
    ) -> int:
        try:
            with self._connect() as conn:
                if not table_exists(conn, "simulated_trades"):
                    return 0
                clauses = ["symbol = ?", "timeframe = ?"]
                params: List[Any] = [symbol, timeframe]
                if since_utc_str:
                    clauses.append("COALESCE(exit_time, entry_time) > ?")
                    params.append(since_utc_str)
                if now_utc_str:
                    clauses.append("COALESCE(exit_time, entry_time) <= ?")
                    params.append(now_utc_str)
                rows = conn.execute(
                    f"""
                    SELECT pnl_usd FROM simulated_trades
                    WHERE {' AND '.join(clauses)}
                    ORDER BY id DESC LIMIT 5
                    """,
                    tuple(params),
                ).fetchall()
            streak = 0
            for r in rows:
                if float(r["pnl_usd"] or 0.0) > 0:
                    streak += 1
                else:
                    break
            return streak
        except Exception:
            return 0

    def get_adaptive_learning_profile(
        self,
        symbol: str,
        timeframe: str,
        lookback_days: int = 14,
        now_utc: Optional[datetime] = None,
        max_candle_ts_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        now_dt = now_utc or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        else:
            now_dt = now_dt.astimezone(timezone.utc)
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        cutoff = (now_dt - timedelta(days=max(1, int(lookback_days)))).strftime("%Y-%m-%d %H:%M:%S")

        clauses = ["symbol = ?", "timeframe = ?", "created_at >= ?", "created_at <= ?"]
        params: List[Any] = [symbol, timeframe, cutoff, now_str]
        if max_candle_ts_ms is not None:
            max_ts_dt = datetime.fromtimestamp(int(max_candle_ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            clauses.append("((candle_timestamp IS NOT NULL AND candle_timestamp <= ?) OR (candle_timestamp IS NULL AND created_at <= ?))")
            params.extend([int(max_candle_ts_ms), max_ts_dt])

        with self._connect() as conn:
            raw_rows = conn.execute(
                f"""
                SELECT id, created_at, source, candle_timestamp, prob_up, pnl_usd, pnl_pct,
                       outcome_reason, primary_cause, causes_json, lesson_text, severity
                FROM error_postmortems
                WHERE {' AND '.join(clauses)}
                ORDER BY id DESC
                LIMIT 120
                """,
                tuple(params),
            ).fetchall()

        dedup_rows = deduplicate_postmortem_rows(raw_rows)
        latest_err_at = max((str(r["created_at"]) for r in dedup_rows), default=None)
        recovery_wins = self._recent_recovery_streak(
            symbol, timeframe, since_utc_str=latest_err_at, now_utc_str=now_str
        )
        return build_adaptive_profile(
            symbol=symbol,
            timeframe=timeframe,
            lookback_days=lookback_days,
            dedup_rows=dedup_rows,
            recovery_wins=recovery_wins,
        )

    def evaluate_setup_against_lessons(
        self,
        symbol: str,
        timeframe: str,
        features_row: Dict[str, Any],
        macro_snapshot: Optional[Dict[str, Any]] = None,
        sl_pct: Optional[float] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        profile = self.get_adaptive_learning_profile(symbol, timeframe, now_utc=now_utc)
        return evaluate_setup_against_profile(
            profile,
            features_row=features_row,
            macro_snapshot=macro_snapshot,
            sl_pct=sl_pct,
        )

    def get_error_learning_report(
        self,
        symbol: str = "BTC/USDT",
        timeframe: str = "1h",
        limit: int = 12,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        profile = self.get_adaptive_learning_profile(symbol, timeframe, now_utc=now_utc)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, source, symbol, timeframe, model_version,
                       prob_up, pnl_usd, pnl_pct, outcome_reason, primary_cause,
                       causes_json, lesson_text, severity
                FROM error_postmortems
                WHERE symbol = ? AND timeframe = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (symbol, timeframe, max(1, min(int(limit), 50))),
            ).fetchall()
        return format_error_learning_report(
            symbol=symbol,
            timeframe=timeframe,
            profile=profile,
            rows=rows,
        )
