"""
Camada de Persistência SQLite (FyNex Quant AI)
==============================================
Facade unificada de `TradingDatabase` composta pelos repositórios modulares
em `core.data` (schema, candles, previsões, trades e estado/governança).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Dict, Iterator

from core.data.candles_repo import CandlesRepoMixin
from core.data.events_repo import EventsRepoMixin
from core.data.expansion_repo import ExpansionRepoMixin
from core.data.predictions_repo import PredictionsRepoMixin
from core.data.schema import init_trading_database_schema
from core.data.state_repo import StateAndSettingsMixin
from core.data.trades_repo import TradesRepoMixin
from core.infra.sqlite import SCHEMA_REGISTRY, ensure_column, ensure_wal_mode, sqlite_connection
from core.logging_setup import DEFAULT_DB_PATH, logger

TIMEFRAME_MS: Dict[str, int] = {
    "1m": 60_000,
    "3m": 3 * 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "30m": 30 * 60_000,
    "1h": 60 * 60_000,
    "4h": 4 * 60 * 60_000,
    "1d": 24 * 60 * 60_000,
    "1w": 7 * 24 * 60 * 60_000,
}


def timeframe_to_ms(timeframe: str) -> int:
    if not timeframe or not isinstance(timeframe, str):
        raise ValueError(f"Timeframe inválido: {timeframe!r}")
    if timeframe in TIMEFRAME_MS:
        return TIMEFRAME_MS[timeframe]
    unit = timeframe[-1]
    mult_map = {"m": 60_000, "h": 3_600_000, "d": 86_400_000, "w": 604_800_000}
    if unit not in mult_map or not timeframe[:-1].isdigit():
        raise ValueError(f"Timeframe não suportado: {timeframe!r}")
    val = int(timeframe[:-1])
    if val <= 0:
        raise ValueError(f"Timeframe inválido: {timeframe!r}")
    return val * mult_map[unit]


def timeframe_to_seconds(timeframe: str) -> int:
    return timeframe_to_ms(timeframe) // 1000


class TradingDatabase(
    StateAndSettingsMixin,
    CandlesRepoMixin,
    EventsRepoMixin,
    ExpansionRepoMixin,
    PredictionsRepoMixin,
    TradesRepoMixin,
):
    """
    Gerenciador de banco de dados SQLite para persistência contínua de candles,
    previsões geradas pelo modelo, histórico de trades e governança de contas.
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        SCHEMA_REGISTRY.ensure_initialized("trading_db", self.db_path, self._init_database)

    @contextmanager
    def _get_connection(self, *, write_immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """Cria uma conexão SQLite com busy_timeout primeiro e fechamento garantido."""
        with sqlite_connection(self.db_path, timeout=15.0, write_immediate=write_immediate) as conn:
            yield conn

    @staticmethod
    def _ensure_column(cursor: sqlite3.Cursor, table: str, column: str, col_def: str) -> None:
        ensure_column(cursor, table, column, col_def)

    def _init_database(self) -> None:
        """Cria as tabelas, migrações seguras e índices necessários (executa 1x por banco)."""
        ensure_wal_mode(self.db_path, timeout=15.0)
        with self._get_connection(write_immediate=True) as conn:
            init_trading_database_schema(conn)
        logger.info(f"Banco de dados SQLite operacional (WAL): {self.db_path}")
