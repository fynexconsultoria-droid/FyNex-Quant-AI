"""
Coleta e Integridade de Dados de Mercado (FyNex Quant AI — Feed Unificado)
==========================================================================
Coleta candles OHLCV unificados via Yahoo Finance (Ações EUA Exness, Forex,
Metais/Commodities, Índices e Cripto 24/7), realiza backfill no SQLite local
e extrai o segmento contíguo mais recente sem lacunas anormais.
"""

from __future__ import annotations

import os
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

from core import forex_market
from core.database import TradingDatabase, timeframe_to_ms
from core.logging_setup import logger


def _fetch_mt5_ohlcv_df(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Tenta coletar candles OHLCV com tick volume real direto da Exness MT5 (retorna vazio se offline)."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return pd.DataFrame()
    try:
        from core import mt5 as mt5_broker

        cfg = mt5_broker.load_mt5_config()
        if cfg.get("broker_provider") != "mt5" or not cfg.get("has_credentials"):
            return pd.DataFrame()
        rows = mt5_broker.fetch_mt5_candles(symbol=symbol, timeframe=timeframe, limit=max(10, int(limit)))
        if not rows or len(rows) < 2:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
        df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


def fetch_live_ohlcv(
    exchange: Optional[Any] = None,
    symbol: str = "AAPL/USD",
    timeframe: str = "1h",
    limit: int = 1000,
    since: Optional[int] = None,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Coleta candles OHLCV priorizando Exness MT5 (tick volume e preço reais) com fallback para Yahoo Finance."""
    mt5_df = _fetch_mt5_ohlcv_df(symbol=symbol, timeframe=timeframe, limit=limit)
    if not mt5_df.empty:
        if since is not None:
            since_dt = pd.to_datetime(int(since), unit="ms")
            mt5_df = mt5_df[mt5_df["timestamp"] >= since_dt].reset_index(drop=True)
        if not mt5_df.empty:
            return mt5_df

    for attempt in range(1, max(1, max_retries) + 1):
        try:
            df = forex_market.fetch_forex_history(
                symbol=symbol,
                timeframe=timeframe,
                target_candles=max(1, int(limit)),
            )
            if df.empty:
                return pd.DataFrame()
            if since is not None:
                since_dt = pd.to_datetime(int(since), unit="ms")
                df = df[df["timestamp"] >= since_dt].reset_index(drop=True)
            return df
        except Exception as e:
            if attempt < max_retries:
                backoff = min(5.0, 0.5 * (2 ** (attempt - 1)))
                logger.warning(f"Instabilidade no feed OHLCV para {symbol} (tentativa {attempt}/{max_retries}): {e}. Aguardando {backoff:.1f}s...")
                time.sleep(backoff)
                continue
            logger.error(f"Erro na coleta OHLCV para {symbol} após {max_retries} tentativas: {e}")
            return pd.DataFrame()
    return pd.DataFrame()


def _filter_closed_candles(df: pd.DataFrame, tf_ms: int, now_ms: int) -> pd.DataFrame:
    """Mantém apenas candles comprovadamente fechados (timestamp_ms + tf_ms <= now_ms)."""
    if df.empty:
        return df
    if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        ts_ms = df["timestamp"].map(lambda t: int(t.timestamp() * 1000))
    else:
        ts_ms = df["timestamp"].astype("int64")
    return df.loc[(ts_ms + tf_ms) <= now_ms].reset_index(drop=True)


def backfill_candles(
    db: TradingDatabase,
    exchange: Optional[Any] = None,
    symbol: str = "AAPL/USD",
    timeframe: str = "1h",
    min_candles: int = 1000,
    max_batches: int = 15,
) -> int:
    """Sincroniza candles fechados no SQLite a partir do feed unificado (Yahoo Finance / Exness)."""
    tf_ms = timeframe_to_ms(timeframe)
    now_ms = int(time.time() * 1000)
    df = fetch_live_ohlcv(exchange=exchange, symbol=symbol, timeframe=timeframe, limit=min_candles)
    if df.empty:
        return 0
    closed_df = _filter_closed_candles(df, tf_ms, now_ms)
    if closed_df.empty:
        return 0
    return db.save_candles(symbol, timeframe, closed_df, drop_last_open=False)


def _slice_after_last_gap(work: pd.DataFrame, max_allowed_gap_ms: float) -> pd.DataFrame:
    """Retorna a fatia mais recente após a última lacuna temporal acima de `max_allowed_gap_ms`."""
    if pd.api.types.is_datetime64_any_dtype(work["timestamp"]):
        diffs_ms = work["timestamp"].diff().dt.total_seconds() * 1000.0
    else:
        raw_ts = work["timestamp"].astype("int64")
        if int(raw_ts.max()) < 100_000_000_000:
            raw_ts = raw_ts * 1000
        diffs_ms = raw_ts.diff()
    gap_mask = diffs_ms > max_allowed_gap_ms
    if not gap_mask.any():
        return work
    last_gap_pos = int(np.where(gap_mask.values)[0][-1])
    return work.iloc[last_gap_pos:].reset_index(drop=True)


def get_latest_contiguous_segment(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """
    Retorna apenas o segmento contíguo mais recente do DataFrame (ordenado, sem duplicatas
    e sem buracos temporais), garantindo que indicadores e alvos nunca cruzem uma lacuna.
    """
    if df.empty or len(df) < 2:
        return df

    work = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    if len(work) < 2:
        return work

    return _slice_after_last_gap(work, timeframe_to_ms(timeframe) * 1.5)


def prepare_training_history(
    df: pd.DataFrame,
    timeframe: str,
    allow_weekend_gaps: bool = False,
) -> pd.DataFrame:
    """
    Prepara o histórico de candles para treino ML:
    - Cripto 24/7 (`allow_weekend_gaps=False`): exige segmento 100% contíguo.
    - Ações EUA/Forex/Commodities/Índices (`allow_weekend_gaps=True`): preserva sessões através de
      fins de semana e feriados (lacunas <= 7 dias), removendo apenas buracos anormais.
    """
    if not allow_weekend_gaps:
        return get_latest_contiguous_segment(df, timeframe)
    if df.empty or len(df) < 2:
        return df

    work = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    work = work[(work["close"] > 0) & (work["high"] >= work["low"])].reset_index(drop=True)
    if len(work) < 2:
        return work

    max_allowed_gap_ms = max(timeframe_to_ms(timeframe) * 1.5, 7 * 24 * 3600 * 1000)
    return _slice_after_last_gap(work, max_allowed_gap_ms)
