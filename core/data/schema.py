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
    # UNIQUE(symbol, timeframe, timestamp) já provê índice B-tree nativo para buscas ASC e DESC;
    # remove índices duplicados legados que duplicavam 240k+ linhas e lentificavam gravações.
    cursor.execute("DROP INDEX IF EXISTS idx_candles_lookup;")
    cursor.execute("DROP INDEX IF EXISTS idx_ohlcv_sym_tf_ts;")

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
    cursor.execute("DROP INDEX IF EXISTS idx_pred_eval;")
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_pred_sym_tf_id
        ON predictions(symbol, timeframe, id DESC);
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

    cursor.execute("DROP INDEX IF EXISTS idx_trades_mode;")
    cursor.execute("DROP INDEX IF EXISTS idx_trades_sym_tf;")
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_trades_sym_tf_id
        ON simulated_trades(symbol, timeframe, id DESC);
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_trades_mode_id
        ON simulated_trades(mode, id DESC);
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_trades_mode_exit
        ON simulated_trades(mode, exit_time DESC);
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

    # 9. Agregação horária/periódica de spread real (MT5)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS spread_ticks_agg (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            avg_spread REAL NOT NULL,
            max_spread REAL NOT NULL,
            min_spread REAL NOT NULL DEFAULT 0.0,
            samples INTEGER NOT NULL DEFAULT 1,
            recorded_at TEXT NOT NULL,
            UNIQUE(symbol, timeframe, timestamp)
        );
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_spread_agg_sym_tf_ts
        ON spread_ticks_agg(symbol, timeframe, timestamp DESC);
    """)

    # 10. Histórico persistido de notícias e sentimento direcional
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS news_sentiment (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            published_at TEXT NOT NULL,
            published_ts_ms INTEGER NOT NULL,
            source TEXT NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'macro',
            symbol TEXT NOT NULL DEFAULT 'GLOBAL',
            sentiment_score REAL NOT NULL DEFAULT 0.0,
            sentiment_label TEXT NOT NULL DEFAULT 'neutral',
            url TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            UNIQUE(source, title, published_ts_ms)
        );
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_news_sent_sym_ts
        ON news_sentiment(symbol, published_ts_ms DESC);
    """)

    # 11. Feature Store versionado (evita recalcular tudo e reduz pico de RAM)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feature_store (
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            feature_version TEXT NOT NULL,
            features_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (symbol, timeframe, timestamp, feature_version)
        );
    """)

    # 12. Rótulos Triple Barrier versionados por perfil
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS labels (
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            profile_key TEXT NOT NULL,
            label_version TEXT NOT NULL,
            target INTEGER NOT NULL,
            barrier_ret REAL NOT NULL DEFAULT 0.0,
            barrier_bars INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            PRIMARY KEY (symbol, timeframe, timestamp, profile_key, label_version)
        );
    """)

    # 13. Catálogo imutável de datasets de treino
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_id TEXT PRIMARY KEY,
            version TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            symbols_json TEXT NOT NULL,
            start_ts_ms INTEGER NOT NULL DEFAULT 0,
            end_ts_ms INTEGER NOT NULL DEFAULT 0,
            row_count INTEGER NOT NULL DEFAULT 0,
            feature_version TEXT NOT NULL DEFAULT 'v2',
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
    """)

    # 14. Registro unificado de modelos (árvores, boosting, redes neurais, ensembles)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_registry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_key TEXT NOT NULL,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            version INTEGER NOT NULL,
            architecture TEXT NOT NULL,
            dataset_id TEXT NOT NULL DEFAULT '',
            artifact_path TEXT NOT NULL DEFAULT '',
            artifact_sha256 TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'candidate',
            roc_auc REAL NOT NULL DEFAULT 0.5,
            log_loss REAL NOT NULL DEFAULT 0.6931,
            brier_score REAL NOT NULL DEFAULT 0.25,
            profit_factor REAL NOT NULL DEFAULT 0.0,
            pf_ci_low REAL NOT NULL DEFAULT 0.0,
            deflated_sharpe REAL NOT NULL DEFAULT 0.0,
            buy_signals INTEGER NOT NULL DEFAULT 0,
            metrics_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(model_key, version)
        );
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_model_registry_sym_tf_status
        ON model_registry(symbol, timeframe, status, id DESC);
    """)

    # 15. Previsões em Modo Shadow (LightGBM Global v3 + Rede Neural SeqNet ONNX + Ensemble v5)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS shadow_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            candle_timestamp INTEGER NOT NULL,
            recorded_at TEXT NOT NULL,
            entry_price REAL NOT NULL,
            champion_prob_up REAL NOT NULL DEFAULT 0.5,
            prob_lgbm REAL,
            prob_seqnet REAL,
            prob_ensemble REAL NOT NULL,
            q10 REAL,
            q50 REAL,
            q90 REAL,
            vol_pred REAL,
            regime TEXT NOT NULL DEFAULT 'normal',
            risk_multiplier REAL NOT NULL DEFAULT 1.0,
            would_enter INTEGER NOT NULL DEFAULT 0,
            threshold_used REAL NOT NULL DEFAULT 0.55,
            UNIQUE(symbol, timeframe, candle_timestamp)
        );
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_shadow_pred_sym_tf_ts
        ON shadow_predictions(symbol, timeframe, candle_timestamp DESC);
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_shadow_pred_sym_tf_id
        ON shadow_predictions(symbol, timeframe, id DESC);
    """)
    for col_name, col_def in [
        ("tp_pct", "REAL"),
        ("sl_pct", "REAL"),
        ("horizon_candles", "INTEGER"),
        ("actual_close", "REAL"),
        ("outcome", "TEXT"),
        ("is_correct", "INTEGER"),
        ("resolved_at", "TEXT"),
    ]:
        ensure_column(cursor, "shadow_predictions", col_name, col_def)

    # 16. Trilha imutável de auditoria de segurança (API, Telegram Admin Único e Transações Live)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS security_audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            channel TEXT NOT NULL,
            action TEXT NOT NULL,
            actor TEXT NOT NULL,
            allowed INTEGER NOT NULL DEFAULT 1,
            detail TEXT NOT NULL DEFAULT ''
        );
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_security_audit_ts
        ON security_audit_log(created_at DESC, channel, allowed);
    """)
