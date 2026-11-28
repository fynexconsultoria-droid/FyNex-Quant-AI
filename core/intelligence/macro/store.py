"""
Persistência SQLite de Contexto Macro e Histórico de Aprendizado (FyNex Quant AI)
=================================================================================
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List

from core.infra.sqlite import SCHEMA_REGISTRY, ensure_wal_mode, sqlite_connection
from core.infra.utils import utc_now_str


class MacroLearningStore:
    """
    Salva continuamente no SQLite:
    - `macro_context_snapshots`: contexto macro + notícias de cada candle fechado
    - `learning_history`: cada ciclo de treinamento/retreino da IA para evolução contínua
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        SCHEMA_REGISTRY.ensure_initialized("macro_learning", self.db_path, self._init_tables)

    @contextmanager
    def _connect(self, *, write_immediate: bool = False) -> Iterator[sqlite3.Connection]:
        with sqlite_connection(self.db_path, timeout=15.0, write_immediate=write_immediate) as conn:
            yield conn

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path, timeout=15.0)
        with self._connect(write_immediate=True) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS macro_context_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    candle_timestamp INTEGER NOT NULL,
                    recorded_at TEXT NOT NULL,
                    dxy_price REAL DEFAULT 0.0,
                    dxy_change_pct REAL DEFAULT 0.0,
                    us10y_yield REAL DEFAULT 0.0,
                    us10y_change_pct REAL DEFAULT 0.0,
                    sp500_change_pct REAL DEFAULT 0.0,
                    fear_greed_value INTEGER,
                    news_sentiment_score REAL DEFAULT 0.0,
                    inflation_fed_bias REAL DEFAULT 0.0,
                    macro_score REAL DEFAULT 0.0,
                    regime TEXT DEFAULT 'MACRO NEUTRO',
                    UNIQUE(symbol, timeframe, candle_timestamp)
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS learning_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    model_version INTEGER NOT NULL,
                    model_type TEXT NOT NULL,
                    samples INTEGER DEFAULT 0,
                    precision_buy REAL DEFAULT 0.0,
                    profit_factor REAL DEFAULT 0.0,
                    sim_pnl_pct REAL DEFAULT 0.0,
                    optimal_threshold REAL DEFAULT 0.55,
                    macro_score REAL DEFAULT 0.0,
                    promoted INTEGER DEFAULT 1,
                    notes TEXT DEFAULT ''
                );
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_macro_ts ON macro_context_snapshots(candle_timestamp DESC);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_learning_sym_tf ON learning_history(symbol, timeframe, id DESC);"
            )

    def save_macro_snapshot(
        self,
        symbol: str,
        timeframe: str,
        candle_timestamp: int,
        snapshot: Dict[str, Any],
    ) -> None:
        now_str = utc_now_str()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO macro_context_snapshots (
                    symbol, timeframe, candle_timestamp, recorded_at,
                    dxy_price, dxy_change_pct, us10y_yield, us10y_change_pct,
                    sp500_change_pct, fear_greed_value, news_sentiment_score,
                    inflation_fed_bias, macro_score, regime
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe, candle_timestamp) DO UPDATE SET
                    dxy_price=excluded.dxy_price,
                    dxy_change_pct=excluded.dxy_change_pct,
                    us10y_yield=excluded.us10y_yield,
                    us10y_change_pct=excluded.us10y_change_pct,
                    sp500_change_pct=excluded.sp500_change_pct,
                    fear_greed_value=excluded.fear_greed_value,
                    news_sentiment_score=excluded.news_sentiment_score,
                    inflation_fed_bias=excluded.inflation_fed_bias,
                    macro_score=excluded.macro_score,
                    regime=excluded.regime
                """,
                (
                    symbol,
                    timeframe,
                    int(candle_timestamp),
                    now_str,
                    float(snapshot.get("dxy_price") or 0.0),
                    float(snapshot.get("dxy_change_pct") or 0.0),
                    float(snapshot.get("us10y_yield") or 0.0),
                    float(snapshot.get("us10y_change_pct") or 0.0),
                    float(snapshot.get("sp500_change_pct") or 0.0),
                    snapshot.get("fear_greed_value"),
                    float(snapshot.get("news_sentiment_score") or 0.0),
                    float(snapshot.get("inflation_fed_bias") or 0.0),
                    float(snapshot.get("macro_score") or 0.0),
                    str(snapshot.get("regime") or "MACRO NEUTRO"),
                ),
            )
            conn.commit()

    def record_learning_cycle(
        self,
        symbol: str,
        timeframe: str,
        model_version: int,
        model_type: str,
        metrics: Dict[str, Any],
        macro_score: float = 0.0,
        promoted: bool = True,
        notes: str = "",
    ) -> None:
        now_str = utc_now_str()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO learning_history (
                    recorded_at, symbol, timeframe, model_version, model_type,
                    samples, precision_buy, profit_factor, sim_pnl_pct,
                    optimal_threshold, macro_score, promoted, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_str,
                    symbol,
                    timeframe,
                    int(model_version),
                    str(model_type),
                    int(metrics.get("samples", 0)),
                    float(metrics.get("precision_buy", 0.0)),
                    float(metrics.get("profit_factor", 0.0)),
                    float(metrics.get("sim_pnl_pct", 0.0)),
                    float(metrics.get("optimal_threshold", 0.55)),
                    float(macro_score),
                    1 if promoted else 0,
                    str(notes)[:240],
                ),
            )
            conn.commit()

    def get_learning_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM learning_history ORDER BY id DESC LIMIT ?",
                (max(1, min(int(limit), 100)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_macro_snapshots(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM macro_context_snapshots ORDER BY candle_timestamp DESC LIMIT ?",
                (max(1, min(int(limit), 200)),),
            ).fetchall()
        return [dict(r) for r in rows]
