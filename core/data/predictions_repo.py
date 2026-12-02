"""
Repositório de Previsões e Avaliação Triple Barrier / t+1 (FyNex Quant AI)
==========================================================================
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional

from core.infra.utils import utc_now_str


def _evaluate_triple_barrier_row(
    cursor: sqlite3.Cursor,
    row: sqlite3.Row,
    *,
    symbol: str,
    timeframe: str,
    tf_ms: int,
    current_closed_ts: int,
    now_str: str,
) -> Optional[Dict[str, Any]]:
    pred_id = row["id"]
    pred_ts = int(row["candle_timestamp"])
    pred = row["prediction"]
    entry_p = float(row["entry_price"])
    prob_up = float(row["prob_up"])
    horizon_int = max(1, int(row["horizon_candles"]))

    # A-13: Busca os próximos `horizon_int` candles reais (suporta mercados com pregão fechado
    # à noite e fins de semana como Ações EUA e Forex, sem encerrar prematuramente por wall-clock).
    c_rows = cursor.execute("""
        SELECT timestamp, high, low, close
        FROM ohlcv_candles
        WHERE symbol = ? AND timeframe = ? AND timestamp > ?
        ORDER BY timestamp ASC
        LIMIT ?
    """, (symbol, timeframe, pred_ts, horizon_int)).fetchall()
    if not c_rows:
        return None

    tp_level = entry_p * (1.0 + float(row["tp_pct"]))
    sl_level = entry_p * (1.0 - float(row["sl_pct"]))
    outcome: Optional[str] = None
    target_close: Optional[float] = None
    actual_dir: Optional[int] = None

    for cr in c_rows:
        hit_sl = float(cr["low"]) <= sl_level
        hit_tp = float(cr["high"]) >= tp_level
        if hit_sl and hit_tp:
            outcome, actual_dir, target_close = "SL", 0, sl_level
            break
        if hit_sl:
            outcome, actual_dir, target_close = "SL", 0, sl_level
            break
        if hit_tp:
            outcome, actual_dir, target_close = "TP", 1, tp_level
            break

    if outcome is None:
        if len(c_rows) >= horizon_int:
            outcome = "TIME"
            actual_dir = 0
            target_close = float(c_rows[-1]["close"])
        else:
            return None

    is_correct = 1 if pred == actual_dir else 0
    cursor.execute("""
        UPDATE predictions
        SET actual_close = ?, actual_direction = ?, is_correct = ?,
            outcome = ?, resolved_at = ?
        WHERE id = ?
    """, (target_close, actual_dir, is_correct, outcome, now_str, pred_id))

    return {
        "id": pred_id,
        "prediction": pred,
        "actual_direction": actual_dir,
        "is_correct": bool(is_correct),
        "outcome": outcome,
        "prob_up": prob_up,
        "entry_price": entry_p,
        "actual_close": target_close,
    }


def _evaluate_next_candle_row(
    cursor: sqlite3.Cursor,
    row: sqlite3.Row,
    *,
    symbol: str,
    timeframe: str,
    tf_ms: int,
    current_closed_ts: int,
    current_closed_close: float,
    now_str: str,
) -> Optional[Dict[str, Any]]:
    pred_id = row["id"]
    pred_ts = int(row["candle_timestamp"])
    pred = row["prediction"]
    entry_p = float(row["entry_price"])
    prob_up = float(row["prob_up"])

    target_ts = pred_ts + tf_ms
    if target_ts == current_closed_ts:
        target_close: Optional[float] = float(current_closed_close)
    else:
        c_row = cursor.execute(
            "SELECT close FROM ohlcv_candles WHERE symbol = ? AND timeframe = ? AND timestamp > ? ORDER BY timestamp ASC LIMIT 1",
            (symbol, timeframe, pred_ts),
        ).fetchone()
        target_close = float(c_row["close"]) if c_row else None

    if target_close is None:
        return None

    actual_dir = 1 if target_close > entry_p else 0
    is_correct = 1 if pred == actual_dir else 0

    cursor.execute("""
        UPDATE predictions
        SET actual_close = ?, actual_direction = ?, is_correct = ?,
            outcome = ?, resolved_at = ?
        WHERE id = ?
    """, (target_close, actual_dir, is_correct, "NEXT_CANDLE", now_str, pred_id))

    return {
        "id": pred_id,
        "prediction": pred,
        "actual_direction": actual_dir,
        "is_correct": bool(is_correct),
        "outcome": "NEXT_CANDLE",
        "prob_up": prob_up,
        "entry_price": entry_p,
        "actual_close": target_close,
    }


class PredictionsRepoMixin:
    """Mixin de persistência para a tabela `predictions`."""

    def record_prediction(
        self,
        symbol: str,
        timeframe: str,
        model_version: int,
        candle_timestamp: int,
        prediction: int,
        prob_up: float,
        prob_down: float,
        entry_price: float,
        tp_pct: Optional[float] = None,
        sl_pct: Optional[float] = None,
        horizon_candles: Optional[int] = None,
    ) -> Optional[int]:
        """Registra uma nova previsão feita pela IA (idempotente por symbol, timeframe, candle_timestamp)."""
        now_str = utc_now_str()
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR IGNORE INTO predictions (
                    symbol, timeframe, model_version, candle_timestamp,
                    predicted_at, prediction, prob_up, prob_down, entry_price,
                    tp_pct, sl_pct, horizon_candles
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                symbol, timeframe, model_version, candle_timestamp, now_str,
                prediction, prob_up, prob_down, entry_price,
                tp_pct, sl_pct, horizon_candles,
            ))
            conn.commit()
            if cursor.lastrowid and cursor.rowcount > 0:
                return cursor.lastrowid
            row = conn.execute(
                "SELECT id FROM predictions WHERE symbol = ? AND timeframe = ? AND candle_timestamp = ?",
                (symbol, timeframe, candle_timestamp),
            ).fetchone()
            return int(row["id"]) if row else None

    def evaluate_pending_predictions(
        self,
        symbol: str,
        timeframe: str,
        current_closed_ts: int,
        current_closed_close: float,
    ) -> List[Dict[str, Any]]:
        """Avalia previsões pendentes via Triple Barrier ou fechamento t + tf_ms."""
        from core.database import timeframe_to_ms

        tf_ms = timeframe_to_ms(timeframe)
        now_str = utc_now_str()
        evaluated: List[Dict[str, Any]] = []
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, candle_timestamp, prediction, prob_up, entry_price,
                       tp_pct, sl_pct, horizon_candles
                FROM predictions
                WHERE symbol = ? AND timeframe = ? AND actual_direction IS NULL AND candle_timestamp < ?
                ORDER BY candle_timestamp ASC
            """, (symbol, timeframe, current_closed_ts))
            rows = cursor.fetchall()

            for row in rows:
                has_tb = (
                    row["tp_pct"] is not None
                    and row["sl_pct"] is not None
                    and row["horizon_candles"] is not None
                    and int(row["horizon_candles"]) > 0
                )
                if has_tb:
                    res = _evaluate_triple_barrier_row(
                        cursor,
                        row,
                        symbol=symbol,
                        timeframe=timeframe,
                        tf_ms=tf_ms,
                        current_closed_ts=current_closed_ts,
                        now_str=now_str,
                    )
                else:
                    res = _evaluate_next_candle_row(
                        cursor,
                        row,
                        symbol=symbol,
                        timeframe=timeframe,
                        tf_ms=tf_ms,
                        current_closed_ts=current_closed_ts,
                        current_closed_close=current_closed_close,
                        now_str=now_str,
                    )
                if res is not None:
                    evaluated.append(res)

            conn.commit()
        return evaluated

    def get_rolling_accuracy(self, symbol: str, timeframe: str, last_n: int = 30) -> Dict[str, Any]:
        """Calcula a taxa de acerto real das últimas N previsões avaliadas e precisão de COMPRA."""
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute("""
                SELECT prediction, is_correct
                FROM predictions
                WHERE symbol = ? AND timeframe = ? AND is_correct IS NOT NULL
                ORDER BY id DESC
                LIMIT ?
            """, (symbol, timeframe, last_n))
            rows = cursor.fetchall()

            cursor.execute("""
                SELECT is_correct
                FROM predictions
                WHERE symbol = ? AND timeframe = ? AND is_correct IS NOT NULL AND prediction = 1
                ORDER BY id DESC
                LIMIT ?
            """, (symbol, timeframe, last_n))
            buy_rows = cursor.fetchall()

        if not rows:
            return {
                "total": 0,
                "correct": 0,
                "accuracy_pct": 50.0,
                "buy_total": 0,
                "buy_correct": 0,
                "buy_precision_pct": 50.0,
            }

        total = len(rows)
        correct = sum(1 for r in rows if r["is_correct"] == 1)
        acc = (correct / total) * 100.0

        buy_total = len(buy_rows)
        buy_correct = sum(1 for r in buy_rows if r["is_correct"] == 1)
        buy_prec = (buy_correct / buy_total * 100.0) if buy_total > 0 else acc

        return {
            "total": total,
            "correct": correct,
            "accuracy_pct": acc,
            "buy_total": buy_total,
            "buy_correct": buy_correct,
            "buy_precision_pct": buy_prec,
        }
