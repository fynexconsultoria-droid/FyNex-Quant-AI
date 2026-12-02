"""
Schema DDL e Migrações Idempotentes do Banco Principal (FyNex Quant AI)
=======================================================================
"""

from __future__ import annotations

import sqlite3

from core.infra.sqlite import ensure_column


def init_trading_database_schema(conn: sqlite3.Connection) -> None:
    """Cria tabelas, migrações seguras e índices do `TradingDatabase`."""
    cursor = conn.cursor()
    cursor.execute("PRAGMA wal_autocheckpoint=1000;")

    # 1. Candles históricos e em tempo real
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS ohlcv_candles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            datetime_utc TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            spread REAL NOT NULL DEFAULT 0.0,
            UNIQUE(symbol, timeframe, timestamp)
        );
    """)
    ensure_column(cursor, "ohlcv_candles", "spread", "REAL NOT NULL DEFAULT 0.0")
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_ohlcv_sym_tf_ts
        ON ohlcv_candles(symbol, timeframe, timestamp DESC);
    """)

    # 2. Previsões do modelo e feedback de acerto/erro
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            model_version INTEGER NOT NULL,
            candle_timestamp INTEGER NOT NULL,
            predicted_at TEXT NOT NULL,
            prediction INTEGER NOT NULL,
            prob_up REAL NOT NULL,
            prob_down REAL NOT NULL,
            entry_price REAL NOT NULL,
            actual_close REAL,
            actual_direction INTEGER,
            is_correct INTEGER,
            UNIQUE(symbol, timeframe, candle_timestamp)
        );
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_pred_resolved
        ON predictions(symbol, timeframe, is_correct, id DESC);
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_pred_buy_resolved
        ON predictions(symbol, timeframe, prediction, is_correct, id DESC);
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_pred_pending
        ON predictions(symbol, timeframe, candle_timestamp)
        WHERE actual_direction IS NULL;
    """)

    for col_name, col_def in [
        ("tp_pct", "REAL"),
        ("sl_pct", "REAL"),
        ("horizon_candles", "INTEGER"),
        ("outcome", "TEXT"),
        ("resolved_at", "TEXT"),
    ]:
        ensure_column(cursor, "predictions", col_name, col_def)

    # 3. Operações executadas (Paper / Testnet / Live)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS simulated_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            model_version INTEGER NOT NULL,
            entry_time TEXT NOT NULL,
            entry_price REAL NOT NULL,
            exit_time TEXT NOT NULL,
            exit_price REAL NOT NULL,
            reason TEXT NOT NULL,
            pnl_pct REAL NOT NULL,
            pnl_usd REAL NOT NULL,
            mode TEXT DEFAULT 'paper',
            order_id TEXT DEFAULT '',
            quantity REAL DEFAULT 0.0
        );
    """)
    for col_name, col_def in [
        ("mode", "TEXT DEFAULT 'paper'"),
        ("order_id", "TEXT DEFAULT ''"),
        ("quantity", "REAL DEFAULT 0.0"),
    ]:
        ensure_column(cursor, "simulated_trades", col_name, col_def)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_trades_sym_tf_id
        ON simulated_trades(symbol, timeframe, id DESC);
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_trades_mode_id
        ON simulated_trades(mode, id DESC);
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_trades_sym_tf_mode_id
        ON simulated_trades(symbol, timeframe, mode, id DESC);
    """)

    # 4. Estado vivo legado (id=1)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS bot_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            pid INTEGER,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            trading_mode TEXT NOT NULL,
            model_version INTEGER NOT NULL,
            model_accuracy REAL NOT NULL,
            base_confidence REAL NOT NULL,
            active_confidence REAL NOT NULL,
            calibration_mode TEXT NOT NULL,
            calibration_badge TEXT NOT NULL,
            calibration_desc TEXT NOT NULL,
            in_position INTEGER NOT NULL DEFAULT 0,
            entry_price REAL NOT NULL DEFAULT 0.0,
            order_in_flight INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
    """)
    ensure_column(cursor, "bot_state", "order_in_flight", "INTEGER NOT NULL DEFAULT 0")

    # 5. Estado vivo por conta (demo / live)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS bot_account_state (
            account TEXT PRIMARY KEY CHECK (account IN ('demo', 'live')),
            pid INTEGER,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            trading_mode TEXT NOT NULL,
            model_version INTEGER NOT NULL,
            model_accuracy REAL NOT NULL,
            model_source TEXT NOT NULL DEFAULT 'latest',
            base_confidence REAL NOT NULL,
            active_confidence REAL NOT NULL,
            calibration_mode TEXT NOT NULL,
            calibration_badge TEXT NOT NULL,
            calibration_desc TEXT NOT NULL,
            in_position INTEGER NOT NULL DEFAULT 0,
            entry_price REAL NOT NULL DEFAULT 0.0,
            order_in_flight INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        );
    """)

    # 6. Configurações persistentes de governança entre contas
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS account_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
    """)

    # 7. Histórico auditável de promoções Demo -> Conta Real
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_promotions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            model_version INTEGER NOT NULL,
            model_type TEXT NOT NULL DEFAULT 'ensemble',
            accuracy REAL NOT NULL DEFAULT 0.0,
            precision_buy REAL NOT NULL DEFAULT 0.0,
            profit_factor REAL NOT NULL DEFAULT 0.0,
            promoted_by TEXT NOT NULL DEFAULT 'manual',
            notes TEXT NOT NULL DEFAULT '',
            promoted_at TEXT NOT NULL
        );
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_model_promotions_sym_tf
        ON model_promotions(symbol, timeframe, id DESC);
    """)

    # 8. Calendário de eventos macroeconômicos e balanços (Earnings / CPI / FOMC / NFP)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS market_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_time_utc TEXT NOT NULL,
            event_ts_ms INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            category TEXT NOT NULL,
            title TEXT NOT NULL,
            impact TEXT NOT NULL DEFAULT 'HIGH',
            source TEXT NOT NULL DEFAULT 'system',
            created_at TEXT NOT NULL,
            UNIQUE(event_ts_ms, symbol, category, title)
        );
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_market_events_ts_sym
        ON market_events(event_ts_ms, symbol, impact);
    """)
