"""
Dados de Mercado e Especificações de Símbolos MetaTrader 5 (FyNex Quant AI)
===========================================================================
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from core.mt5 import client as _mt5_client
from core.mt5.config import load_mt5_config, resolve_mt5_symbol

_MT5_LOCK = _mt5_client._MT5_LOCK
_MT5_SYMBOLS_CACHE = _mt5_client._MT5_SYMBOLS_CACHE
_TF_ATTR_MAP = _mt5_client._TF_ATTR_MAP
logger = _mt5_client.logger


def connect_mt5(env_path: Optional[str] = None):
    return _mt5_client.connect_mt5(env_path=env_path)


def _available_symbol_names(mt5: Any, *, force_refresh: bool = False) -> List[str]:
    cache_key = str(id(mt5))
    if not force_refresh:
        hit, cached = _MT5_SYMBOLS_CACHE.get(cache_key)
        if hit and cached is not None:
            return list(cached)
    syms = mt5.symbols_get() or []
    names = [str(getattr(s, "name", "")) for s in syms if getattr(s, "name", "")]
    if names:
        _MT5_SYMBOLS_CACHE.set(cache_key, names)
    return names


def get_mt5_symbol_spec(symbol: str, env_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retorna especificações reais do instrumento na corretora MT5 (`contract_size`, `volume_min/max/step`, `digits`)."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return None
        info = mt5.symbol_info(mt5_sym)
        if info is None:
            return None
        tick = mt5.symbol_info_tick(mt5_sym)
        return {
            "symbol": symbol,
            "mt5_symbol": mt5_sym,
            "trade_contract_size": float(getattr(info, "trade_contract_size", 0.0) or 0.0),
            "volume_min": float(getattr(info, "volume_min", 0.01) or 0.01),
            "volume_max": float(getattr(info, "volume_max", 100.0) or 100.0),
            "volume_step": float(getattr(info, "volume_step", 0.01) or 0.01),
            "digits": int(getattr(info, "digits", 5) or 5),
            "point": float(getattr(info, "point", 0.0) or 0.0),
            "trade_stops_level": int(getattr(info, "trade_stops_level", 0) or 0),
            "trade_mode": getattr(info, "trade_mode", None),
            "trade_tick_value": float(getattr(info, "trade_tick_value", 0.0) or 0.0),
            "trade_tick_size": float(getattr(info, "trade_tick_size", 0.0) or 0.0),
            "bid": float(getattr(tick, "bid", 0.0) or 0.0) if tick is not None else 0.0,
            "ask": float(getattr(tick, "ask", 0.0) or 0.0) if tick is not None else 0.0,
        }


def calc_mt5_margin(
    symbol: str,
    side: str,
    volume_lots: float,
    price: float,
    env_path: Optional[str] = None,
) -> Optional[float]:
    """Consulta a margem real exigida pela corretora via `mt5.order_calc_margin()`."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None or not hasattr(mt5, "order_calc_margin"):
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        mt5.symbol_select(mt5_sym, True)
        order_type = (
            getattr(mt5, "ORDER_TYPE_BUY", 0)
            if (side or "BUY").strip().upper() == "BUY"
            else getattr(mt5, "ORDER_TYPE_SELL", 1)
        )
        try:
            margin = mt5.order_calc_margin(order_type, mt5_sym, float(volume_lots), float(price))
        except Exception as exc:
            logger.warning(f"⚠️ [MT5 MARGIN] Falha em order_calc_margin({mt5_sym}, {volume_lots}): {exc}")
            return None
        if margin is None:
            return None
        try:
            m_f = float(margin)
            return m_f if (math.isfinite(m_f) and m_f >= 0.0) else None
        except (TypeError, ValueError):
            return None


def fetch_mt5_ticker(symbol: str, env_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Busca cotação ao vivo (bid/ask/spread) direto da corretora MT5."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return None
        tick = mt5.symbol_info_tick(mt5_sym)
        if tick is None:
            return None
        bid = float(getattr(tick, "bid", 0.0) or 0.0)
        ask = float(getattr(tick, "ask", 0.0) or 0.0)
        if not (math.isfinite(bid) and math.isfinite(ask)) or (bid <= 0 and ask <= 0):
            return None
        last = float(getattr(tick, "last", 0.0) or 0.0) or ((bid + ask) / 2.0 if bid and ask else bid or ask)
        if not (math.isfinite(last) and last > 0):
            return None
        return {
            "symbol": symbol,
            "mt5_symbol": mt5_sym,
            "bid": bid,
            "ask": ask,
            "price": last,
            "last": last,
            "spread": round(max(0.0, ask - bid), 6),
            "source": "mt5",
        }


def fetch_mt5_candles(
    symbol: str,
    timeframe: str = "1h",
    limit: int = 150,
    env_path: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Busca candles OHLCV direto da corretora MT5 no formato TradingView."""
    cfg = load_mt5_config(env_path=env_path)
    tf_attr = _TF_ATTR_MAP.get((timeframe or "1h").lower(), "TIMEFRAME_H1")
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return None
        tf_const = getattr(mt5, tf_attr, None)
        if tf_const is None:
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        mt5.symbol_select(mt5_sym, True)
        rates = mt5.copy_rates_from_pos(mt5_sym, tf_const, 0, max(10, min(int(limit), 5000)))
        if rates is None or len(rates) == 0:
            return None
        out: List[Dict[str, Any]] = []
        for r in rates:
            out.append({
                "time": int(r["time"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["tick_volume"] if "tick_volume" in r.dtype.names else 0.0)
                if hasattr(r, "dtype") and r.dtype.names
                else float(r.get("tick_volume", 0.0) if isinstance(r, dict) else 0.0),
            })
        return out


def fetch_mt5_history_df(
    symbol: str,
    timeframe: str = "1h",
    target_candles: int = 5000,
    env_path: Optional[str] = None,
) -> Any:
    """
    Baixa histórico profundo de velas FECHADAS direto da corretora Exness MT5
    incluindo `tick_volume` e `spread` real (fração do preço, ex.: 0.0002 = 0.02%).
    Retorna DataFrame vazio se o MT5 estiver desconectado ou sem histórico suficiente.
    """
    import pandas as pd

    empty = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "spread"])
    cfg = load_mt5_config(env_path=env_path)
    if not cfg.get("has_credentials"):
        return empty
    tf_attr = _TF_ATTR_MAP.get((timeframe or "1h").lower())
    if not tf_attr:
        return empty
    count = max(50, min(int(target_candles), 20000))
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return empty
        tf_const = getattr(mt5, tf_attr, None)
        if tf_const is None:
            return empty
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return empty
        sinfo = mt5.symbol_info(mt5_sym)
        point = float(getattr(sinfo, "point", 0.0) or 0.0) if sinfo is not None else 0.0
        # Começa da posição 1 (última vela FECHADA) para garantir ausência de repainting
        rates = mt5.copy_rates_from_pos(mt5_sym, tf_const, 1, count)
        if rates is None or len(rates) == 0:
            return empty
        rows: List[Dict[str, Any]] = []
        for r in rates:
            has_fields = hasattr(r, "dtype") and bool(r.dtype.names)
            names = set(r.dtype.names) if has_fields else (set(r.keys()) if isinstance(r, dict) else set())
            t_sec = int(r["time"])
            o_f = float(r["open"])
            h_f = float(r["high"])
            l_f = float(r["low"])
            c_f = float(r["close"])
            if not (c_f > 0.0 and h_f >= l_f):
                continue
            vol_f = float(r["tick_volume"]) if "tick_volume" in names else 0.0
            raw_sp = float(r["spread"]) if "spread" in names else 0.0
            sp_pct = (raw_sp * point / c_f) if (raw_sp > 0.0 and point > 0.0 and c_f > 0.0) else 0.0
            rows.append({
                "timestamp": t_sec * 1000,
                "open": o_f,
                "high": h_f,
                "low": l_f,
                "close": c_f,
                "volume": max(0.0, vol_f),
                "spread": max(0.0, sp_pct),
            })
        if not rows:
            return empty
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)


def fetch_mt5_history_range_df(
    symbol: str,
    timeframe: str,
    date_from: Any,
    date_to: Any,
    *,
    env_path: Optional[str] = None,
) -> Any:
    """
    Baixa um bloco histórico fechado entre `date_from` e `date_to` (UTC) via
    `mt5.copy_rates_range`, incluindo `tick_volume` e `spread` real em fração do preço.
    """
    from datetime import timezone
    import pandas as pd

    empty = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "spread"])
    cfg = load_mt5_config(env_path=env_path)
    if not cfg.get("has_credentials"):
        return empty
    tf_attr = _TF_ATTR_MAP.get((timeframe or "1h").lower())
    if not tf_attr:
        return empty

    dt_from = date_from.astimezone(timezone.utc) if getattr(date_from, "tzinfo", None) else date_from.replace(tzinfo=timezone.utc)
    dt_to = date_to.astimezone(timezone.utc) if getattr(date_to, "tzinfo", None) else date_to.replace(tzinfo=timezone.utc)
    if dt_to <= dt_from:
        return empty

    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return empty
        tf_const = getattr(mt5, tf_attr, None)
        if tf_const is None:
            return empty
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return empty
        sinfo = mt5.symbol_info(mt5_sym)
        point = float(getattr(sinfo, "point", 0.0) or 0.0) if sinfo is not None else 0.0
        rates = mt5.copy_rates_range(mt5_sym, tf_const, dt_from, dt_to)
        if rates is None or len(rates) == 0:
            return empty

        rows: List[Dict[str, Any]] = []
        for r in rates:
            has_fields = hasattr(r, "dtype") and bool(r.dtype.names)
            names = set(r.dtype.names) if has_fields else (set(r.keys()) if isinstance(r, dict) else set())
            t_sec = int(r["time"])
            o_f = float(r["open"])
            h_f = float(r["high"])
            l_f = float(r["low"])
            c_f = float(r["close"])
            if not (c_f > 0.0 and h_f >= l_f):
                continue
            vol_f = float(r["tick_volume"]) if "tick_volume" in names else 0.0
            raw_sp = float(r["spread"]) if "spread" in names else 0.0
            sp_pct = (raw_sp * point / c_f) if (raw_sp > 0.0 and point > 0.0 and c_f > 0.0) else 0.0
            rows.append({
                "timestamp": t_sec * 1000,
                "open": o_f,
                "high": h_f,
                "low": l_f,
                "close": c_f,
                "volume": max(0.0, vol_f),
                "spread": max(0.0, sp_pct),
            })
        if not rows:
            return empty
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
