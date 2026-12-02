"""
Repositório de Candles OHLCV (FyNex Quant AI)
=============================================
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

import pandas as pd


class CandlesRepoMixin:
    """Mixin de persistência para a tabela `ohlcv_candles`."""

    def save_candles(
        self,
        symbol: str,
        timeframe: str,
        df: pd.DataFrame,
        drop_last_open: bool = False,
    ) -> int:
        """Salva ou atualiza candles no banco via UPSERT."""
        if df.empty:
            return 0

        if drop_last_open:
            if len(df) <= 1:
                return 0
            work_df = df.iloc[:-1]
        else:
            work_df = df
        if work_df.empty:
            return 0

        rows = []
        for ts_raw, o, h, l, c, v in zip(
            work_df["timestamp"],
            work_df["open"],
            work_df["high"],
            work_df["low"],
            work_df["close"],
            work_df["volume"],
        ):
            try:
                o_f, h_f, l_f, c_f, v_f = float(o), float(h), float(l), float(c), float(v)
            except (TypeError, ValueError):
                continue
            if not (
                math.isfinite(o_f) and math.isfinite(h_f) and math.isfinite(l_f)
                and math.isfinite(c_f) and math.isfinite(v_f)
                and o_f > 0.0 and h_f > 0.0 and l_f > 0.0 and c_f > 0.0
                and h_f >= l_f and v_f >= 0.0
            ):
                continue
            if isinstance(ts_raw, pd.Timestamp):
                if pd.isna(ts_raw):
                    continue
                ts = int(ts_raw.timestamp() * 1000)
            elif isinstance(ts_raw, datetime):
                dt_obj = ts_raw if ts_raw.tzinfo is not None else ts_raw.replace(tzinfo=timezone.utc)
                ts = int(dt_obj.timestamp() * 1000)
            else:
                ts_val = int(ts_raw)
                ts = ts_val * 1000 if 0 < ts_val < 100_000_000_000 else ts_val
            dt_str = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            rows.append((symbol, timeframe, ts, dt_str, o_f, h_f, l_f, c_f, v_f))

        if not rows:
            return 0

        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            initial_changes = conn.total_changes
            cursor.executemany("""
                INSERT INTO ohlcv_candles
                (symbol, timeframe, timestamp, datetime_utc, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe, timestamp) DO UPDATE SET
                    datetime_utc = excluded.datetime_utc,
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume
            """, rows)
            conn.commit()
            changed = conn.total_changes - initial_changes

        return changed

    def get_last_candle_timestamp(self, symbol: str, timeframe: str) -> Optional[int]:
        """Retorna o maior timestamp (ms) armazenado para o par/timeframe, ou None."""
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            row = conn.execute(
                "SELECT MAX(timestamp) AS max_ts FROM ohlcv_candles WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe),
            ).fetchone()
        return int(row["max_ts"]) if row and row["max_ts"] is not None else None

    def get_last_predicted_candle_timestamp(self, symbol: str, timeframe: str) -> int:
        """Retorna o último candle_timestamp para o qual já houve previsão registrada."""
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            row = conn.execute(
                "SELECT MAX(candle_timestamp) AS max_ts FROM predictions WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe),
            ).fetchone()
        return int(row["max_ts"]) if row and row["max_ts"] is not None else 0

    def get_recent_candles(self, symbol: str, timeframe: str, limit: int = 1500) -> pd.DataFrame:
        """Recupera os últimos N candles ordenados cronologicamente."""
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            query = """
                SELECT timestamp, datetime_utc, open, high, low, close, volume
                FROM ohlcv_candles
                WHERE symbol = ? AND timeframe = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """
            df = pd.read_sql_query(query, conn, params=(symbol, timeframe, limit))

        if df.empty:
            return pd.DataFrame()

        df = df.iloc[::-1].reset_index(drop=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        return df
