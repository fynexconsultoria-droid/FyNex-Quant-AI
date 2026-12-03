"""Rotas de Status, Candles, Previsões, Trades e Logs do Dashboard."""

from __future__ import annotations

import os
import sqlite3
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from core import forex_market
from core.infra.sqlite import sqlite_readonly_optional, table_exists
from core.infra.utils import tail_lines
from core.logging_setup import (
    BASE_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_LOGS_DIR,
    DEFAULT_LOG_PATH,
    DEFAULT_MODELS_DIR,
    get_account_log_path,
)
from dashboard.schemas import ACCOUNT_PATTERN, SYMBOL_PATTERN, TIMEFRAME_PATTERN
from dashboard.security import require_csrf
from dashboard.services.db_queries import (
    account_mode_clause,
)
from dashboard.services.runtime import resolve_server_attr as _srv_attr
from dashboard.services.status_service import (
    build_bot_status,
    load_crypto_candles,
    query_status_metrics as _query_status_metrics,  # noqa: F401 (compatibilidade testes)
)

router = APIRouter(tags=["status"])
LEGACY_LOG_PATH = os.path.join(BASE_DIR, "trading_bot.log")


def _status_db_path() -> str:
    return str(_srv_attr("DB_PATH", DEFAULT_DB_PATH))


def _status_models_dir() -> str:
    return str(_srv_attr("MODELS_DIR", DEFAULT_MODELS_DIR))


@router.get("/api/status")
def get_bot_status(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: Optional[str] = Query(default=None, pattern=TIMEFRAME_PATTERN),
    account: Optional[str] = Query(default=None, pattern=ACCOUNT_PATTERN),
):
    """Retorna o estado geral do sistema, métricas da IA e saldo filtrados por par, timeframe e conta (demo/live)."""
    return build_bot_status(
        db_path=_status_db_path(),
        models_dir=_status_models_dir(),
        symbol=symbol,
        timeframe=timeframe,
        account=account,
    )


@router.get("/api/candles")
def get_candles(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=TIMEFRAME_PATTERN),
    limit: int = Query(default=150, ge=1, le=1000),
    source: str = Query(default="auto", pattern="^(auto|db|live)$"),
):
    """Retorna candles OHLCV prontos para o gráfico TradingView com failover automático ao SQLite."""
    if source == "live" or forex_market.is_forex_symbol(symbol):
        try:
            return forex_market.fetch_forex_candles(symbol=symbol, timeframe=timeframe, limit=limit)
        except Exception:
            # Failover automático para o histórico local SQLite (evita tela em branco se o feed externo oscilar)
            fallback = load_crypto_candles(
                db_path=_status_db_path(),
                symbol=symbol,
                timeframe=timeframe,
                limit=limit,
                source="db",
            )
            if fallback:
                return fallback
            raise HTTPException(status_code=503, detail=f"Falha ao buscar candles ao vivo para {symbol}.")

    return load_crypto_candles(
        db_path=_status_db_path(),
        symbol=symbol,
        timeframe=timeframe,
        limit=limit,
        source=source,
    )


@router.get("/api/predictions")
def get_predictions(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=TIMEFRAME_PATTERN),
    limit: int = Query(default=15, ge=1, le=200),
):
    """Retorna as últimas previsões e seus status de validação."""
    with sqlite_readonly_optional(_status_db_path()) as conn:
        if conn is None or not table_exists(conn, "predictions"):
            return []
        try:
            rows = conn.execute(
                """
                SELECT id, symbol, timeframe, predicted_at, model_version, prediction, prob_up, prob_down,
                       entry_price, actual_close, actual_direction, is_correct
                FROM predictions
                WHERE symbol = ? AND timeframe = ?
                ORDER BY id DESC LIMIT ?
                """,
                (symbol, timeframe, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            return []


@router.get("/api/trades")
def get_trades(
    symbol: Optional[str] = Query(default=None, pattern=SYMBOL_PATTERN),
    timeframe: Optional[str] = Query(default=None, pattern=TIMEFRAME_PATTERN),
    limit: int = Query(default=20, ge=1, le=200),
    account: Optional[str] = Query(default=None, pattern=ACCOUNT_PATTERN),
):
    """Retorna histórico de operações executadas (filtrável por par, timeframe e conta demo/live)."""
    with sqlite_readonly_optional(_status_db_path()) as conn:
        if conn is None or not table_exists(conn, "simulated_trades"):
            return []
        try:
            clauses = []
            params: list[Any] = []
            if symbol:
                clauses.append("symbol = ?")
                params.append(symbol)
            if timeframe:
                clauses.append("timeframe = ?")
                params.append(timeframe)
            mode_sql = account_mode_clause(account)
            if mode_sql:
                clauses.append(mode_sql)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            rows = conn.execute(
                f"SELECT * FROM simulated_trades {where_sql} ORDER BY id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            return []


@router.get("/api/logs")
def get_recent_logs(
    lines: int = Query(default=50, ge=1, le=500),
    account: Optional[str] = Query(default=None, pattern=ACCOUNT_PATTERN),
):
    """Retorna as últimas linhas do log do robô (isolado por conta demo/live, com fallback legado)."""
    log_path = str(_srv_attr("LOG_PATH", DEFAULT_LOG_PATH))
    legacy_path = str(_srv_attr("LEGACY_LOG_PATH", LEGACY_LOG_PATH))
    if account in ("demo", "live"):
        acc_log = get_account_log_path(account, logs_dir=os.path.dirname(log_path) or DEFAULT_LOGS_DIR)
        if os.path.exists(acc_log):
            target_log = acc_log
        elif account == "demo":
            target_log = log_path if os.path.exists(log_path) else legacy_path
        else:
            return {"logs": ["Nenhum log registrado ainda na Conta Real (logs/trading_bot_live.log)."], "account": account}
    else:
        target_log = log_path if os.path.exists(log_path) else legacy_path
    if not os.path.exists(target_log):
        return {"logs": ["Arquivo de log ainda não encontrado."], "account": account or "demo"}
    try:
        from core.infra.env_store import scrub_secrets
        raw_lines = tail_lines(target_log, max_lines=lines)
        return {"logs": [scrub_secrets(ln, max_len=600) for ln in raw_lines], "account": account or "demo"}
    except Exception:
        return {"logs": ["Erro interno ao ler arquivo de log."], "account": account or "demo"}


@router.get("/api/connectivity/hub")
def get_connectivity_hub(
    force: bool = Query(default=False),
    probe: bool = Query(default=True),
):
    """Retorna diagnóstico unificado dos 8 elos críticos (API, Site, MT5, Yahoo, Binance, Telegram, Robôs, SQLite)."""
    from core.infra.connectivity_hub import collect_connectivity_hub

    return collect_connectivity_hub(
        db_path=_status_db_path(),
        probe_network=probe,
        force_refresh=force,
    )


@router.post("/api/connectivity/heal", dependencies=[Depends(require_csrf)])
def trigger_connectivity_auto_heal():
    """Executa Auto-Healing de todas as conexões (limpa caches stale, reconecta Exness MT5 e verifica Robô Demo 4h)."""
    from core.infra.connectivity_hub import run_auto_heal

    return run_auto_heal(db_path=_status_db_path(), probe_network=True)
