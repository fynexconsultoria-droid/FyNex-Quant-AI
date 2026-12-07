"""
Filtro de Análise Ao Vivo 1h em Memória (FyNex Quant AI)
========================================================
Busca os últimos 24–48 candles fechados de `1h` diretamente em memória
(MT5 / Yahoo Feed com TTLCache, SEM gravar no SQLite) para validar timing,
exaustão, rejeição e spikes de volatilidade antes de enviar uma proposta Live.
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from core.infra.cache import TTLCache
from core.logging_setup import logger
from core.market_data import fetch_live_ohlcv

_LIVE_1H_CACHE: TTLCache[str, pd.DataFrame] = TTLCache(max_size=64, default_ttl=120.0)


def clear_live_1h_cache() -> None:
    """Limpa o cache em memória de candles 1h (útil em testes)."""
    _LIVE_1H_CACHE.clear()


def _compute_rsi_14(close: pd.Series) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    last_gain = float(avg_gain.iloc[-1])
    last_loss = float(avg_loss.iloc[-1])
    if not (math.isfinite(last_gain) and math.isfinite(last_loss)):
        return 50.0
    if last_loss <= 1e-12:
        return 100.0 if last_gain > 0.0 else 50.0
    rs = last_gain / last_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def _fetch_1h_memory_candles(
    symbol: str,
    *,
    limit: int = 48,
    fetcher: Optional[Callable[..., Any]] = None,
) -> Optional[pd.DataFrame]:
    cache_key = f"{symbol}:{int(limit)}"
    if fetcher is None:
        cached = _LIVE_1H_CACHE.get(cache_key)
        if cached is not None and not cached.empty:
            return cached

    fn = fetcher or fetch_live_ohlcv
    try:
        df = fn(symbol, "1h", limit=limit)
    except TypeError:
        df = fn(symbol, "1h", limit)
    except Exception as exc:
        logger.warning(f"⚠️ [FILTRO 1H AO VIVO] Falha ao buscar candles 1h em memória para {symbol}: {exc}")
        return None

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None

    if fetcher is None:
        _LIVE_1H_CACHE.set(cache_key, df)
    return df


def evaluate_live_1h_timing(
    symbol: str,
    *,
    side: str = "BUY",
    candles_df: Optional[pd.DataFrame] = None,
    fetcher: Optional[Callable[..., Any]] = None,
    limit: int = 48,
    drop_last_open: bool = True,
) -> Dict[str, Any]:
    """
    Avalia os últimos candles fechados de `1h` em memória (sem tocar no banco de dados).

    Retorna dict com:
    - `allowed` (bool): False se houver bloqueio forte (exaustão extrema, spike de notícia ou rejeição).
    - `available` (bool): True se conseguiu analisar candles 1h válidos.
    - `size_multiplier` (float): 1.0 normal ou reduzido (ex.: 0.75 / 0.56) em alerta moderado.
    - `flags` (List[str]): motivos de bloqueio ou cautela.
    - `metrics` (Dict[str, float]): RSI 1h, range_ratio, wick_ratio, return_3h_pct, ema_aligned.
    """
    side_u = (side or "BUY").strip().upper()
    default_pass: Dict[str, Any] = {
        "allowed": True,
        "available": False,
        "side": side_u,
        "size_multiplier": 1.0,
        "flags": [],
        "metrics": {},
    }

    # Em testes unitários sem feed/df explícito, não faz chamada externa de rede/MT5
    if candles_df is None and fetcher is None and os.environ.get("PYTEST_CURRENT_TEST"):
        default_pass["reason"] = "skipped_in_test"
        return default_pass

    df = candles_df if candles_df is not None else _fetch_1h_memory_candles(symbol, limit=limit, fetcher=fetcher)
    if df is None or df.empty:
        default_pass["reason"] = "no_1h_data"
        return default_pass

    work = df.copy()
    if drop_last_open and len(work) > 16:
        work = work.iloc[:-1].copy()

    for col in ("open", "high", "low", "close"):
        if col not in work.columns:
            default_pass["reason"] = f"missing_col_{col}"
            return default_pass
        work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    if len(work) < 16:
        default_pass["reason"] = f"insufficient_1h_bars ({len(work)})"
        return default_pass

    close = work["close"]
    last = work.iloc[-1]
    o_last = float(last["open"])
    h_last = float(last["high"])
    l_last = float(last["low"])
    c_last = float(last["close"])
    if c_last <= 0.0 or h_last < l_last:
        default_pass["reason"] = "invalid_last_bar"
        return default_pass

    rsi_1h = _compute_rsi_14(close)
    ema8 = float(close.ewm(span=8, adjust=False).mean().iloc[-1])
    ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
    ema_aligned = (ema8 >= ema21) if side_u == "BUY" else (ema8 <= ema21)

    c_3_ago = float(close.iloc[-4]) if len(close) >= 4 else c_last
    ret_3h_pct = ((c_last - c_3_ago) / c_3_ago) * 100.0 if c_3_ago > 0 else 0.0

    bar_ranges = ((work["high"] - work["low"]) / work["close"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    last_range = float(bar_ranges.iloc[-1]) if pd.notna(bar_ranges.iloc[-1]) else 0.0
    hist_ranges = bar_ranges.iloc[-21:-1].dropna()
    med_range = float(hist_ranges.median()) if not hist_ranges.empty else last_range
    range_ratio = (last_range / med_range) if med_range > 1e-9 else 1.0

    full_bar = max(1e-12, h_last - l_last)
    upper_wick_ratio = (h_last - max(o_last, c_last)) / full_bar
    lower_wick_ratio = (min(o_last, c_last) - l_last) / full_bar

    flags: List[str] = []
    block_reasons: List[str] = []
    size_mult = 1.0

    # 1. Exaustão via RSI 1h
    if side_u == "BUY":
        if rsi_1h >= 76.0:
            block_reasons.append(f"rsi_1h_sobrecomprado={rsi_1h:.1f}")
        elif rsi_1h >= 70.0:
            flags.append(f"rsi_1h_esticado={rsi_1h:.1f}")
            size_mult *= 0.75
    else:
        if rsi_1h <= 24.0:
            block_reasons.append(f"rsi_1h_sobrevendido={rsi_1h:.1f}")
        elif rsi_1h <= 30.0:
            flags.append(f"rsi_1h_esticado={rsi_1h:.1f}")
            size_mult *= 0.75

    # 2. Spike anormal de volatilidade na última hora (notícia/flash)
    if range_ratio >= 3.0:
        block_reasons.append(f"spike_volatilidade_1h={range_ratio:.2f}x")
    elif range_ratio >= 2.2:
        flags.append(f"volatilidade_elevada_1h={range_ratio:.2f}x")
        size_mult *= 0.75

    # 3. Pavio de rejeição forte contra a direção na última vela 1h
    if side_u == "BUY" and upper_wick_ratio >= 0.65 and c_last < o_last:
        block_reasons.append(f"rejeicao_topo_1h(pavio={upper_wick_ratio:.0%})")
    elif side_u == "SELL" and lower_wick_ratio >= 0.65 and c_last > o_last:
        block_reasons.append(f"rejeicao_fundo_1h(pavio={lower_wick_ratio:.0%})")

    # 4. Momentum curto fortemente contrário (3h)
    if not ema_aligned:
        if (side_u == "BUY" and ret_3h_pct <= -1.2) or (side_u == "SELL" and ret_3h_pct >= 1.2):
            flags.append(f"momentum_1h_contra={ret_3h_pct:+.2f}%")
            size_mult *= 0.75

    allowed = len(block_reasons) == 0
    all_flags = block_reasons + flags
    return {
        "allowed": allowed,
        "available": True,
        "side": side_u,
        "size_multiplier": round(max(0.5, min(1.0, size_mult)), 3),
        "flags": all_flags,
        "block_reasons": block_reasons,
        "metrics": {
            "bars_used": int(len(work)),
            "rsi_1h": round(rsi_1h, 2),
            "range_ratio_1h": round(range_ratio, 3),
            "upper_wick_ratio_1h": round(upper_wick_ratio, 3),
            "lower_wick_ratio_1h": round(lower_wick_ratio, 3),
            "return_3h_pct": round(ret_3h_pct, 3),
            "ema_aligned_1h": bool(ema_aligned),
        },
    }
