"""
Infraestrutura Compartilhada para Scanners Autônomos Multi-Ativos (FyNex Quant AI)
==================================================================================
Centraliza cache/hot-reload de modelos ML por ativo, cooldown pós-Stop Loss e
conversão de candles OHLCV usados por `StockAITrader` e `ForexAITrader`.
"""

from __future__ import annotations

import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from core.infra.utils import finite_float as _safe_float, parse_utc_str


class ScannerTraderMixin:
    """Mixin com utilitários compartilhados pelos scanners autônomos (Ações e Forex/XTB)."""

    model_storage: Any
    sl_cooldown_hours: float
    _ml_cache: Dict[Any, Tuple[int, Any, List[str]]]
    _ml_cache_lock: threading.Lock

    def _load_cached_ml_model(
        self,
        symbol: str,
        timeframe: str,
        cache_key: Any = None,
    ) -> Tuple[Optional[Any], Optional[List[str]]]:
        """Carrega (com cache + hot-reload por versão e gate de sanidade) o modelo ML treinado."""
        try:
            meta = self.model_storage.load_metadata(symbol, timeframe)
            if not meta:
                return None, None
            val = meta.get("validation") if isinstance(meta.get("validation"), dict) else None
            if val:
                buy_sig = int(val.get("buy_signals", 0) or 0)
                sim_pnl = float(val.get("sim_pnl_pct", 0.0) or 0.0)
                pf = float(val.get("profit_factor", 0.0) or 0.0)
                roc_auc = val.get("roc_auc")
                if roc_auc is not None and float(roc_auc) < 0.51:
                    return None, None
                if buy_sig >= 10 and sim_pnl < -5.0 and pf < 0.90:
                    return None, None
            disk_ver = int(meta.get("version", 0) or 0)
            key = (symbol, timeframe) if cache_key is None else cache_key
            with self._ml_cache_lock:
                cached = self._ml_cache.get(key)
                if cached and cached[0] == disk_ver:
                    return cached[1], cached[2]
            loaded = self.model_storage.load_latest_model(symbol, timeframe)
            if not loaded:
                return None, None
            mdl, ver, _acc, fcols = loaded
            if len(list(getattr(mdl, "classes_", []))) < 2:
                return None, None
            with self._ml_cache_lock:
                self._ml_cache[key] = (int(ver), mdl, list(fcols))
            return mdl, list(fcols)
        except Exception:
            return None, None

    def _is_symbol_in_sl_cooldown(
        self,
        symbol: str,
        recent_trades: List[Dict[str, Any]],
        now_dt: datetime,
    ) -> bool:
        """Bloqueia reentrada imediata no mesmo ativo após Stop Loss ou prejuízo recente."""
        if self.sl_cooldown_hours <= 0:
            return False
        sym_u = symbol.upper()
        for tr in recent_trades:
            if str(tr.get("symbol", "")).upper() != sym_u:
                continue
            reason = str(tr.get("reason", "")).upper()
            pnl = _safe_float(tr.get("pnl_usd"), 0.0) or 0.0
            if "STOP" in reason or pnl < 0:
                closed_dt = parse_utc_str(str(tr.get("closed_at") or ""))
                if closed_dt is not None:
                    elapsed_h = (now_dt - closed_dt).total_seconds() / 3600.0
                    if elapsed_h < self.sl_cooldown_hours:
                        return True
            break
        return False

    @staticmethod
    def _is_mt5_symbol_tradable_now(symbol: str, max_tick_age_sec: float = 900.0) -> Tuple[bool, str]:
        """Pré-checagem rápida de mercado aberto e frescor do tick MT5 antes de tentar abrir ordem."""
        try:
            import time as _time
            from core import mt5 as mt5_broker

            if not hasattr(mt5_broker, "fetch_mt5_ticker"):
                return True, ""
            tk = mt5_broker.fetch_mt5_ticker(symbol)
            if not tk:
                return True, ""
            tick_time = float(tk.get("time") or tk.get("timestamp") or 0.0)
            if tick_time > 1e12:
                tick_time = tick_time / 1000.0
            if tick_time > 0:
                age = _time.time() - tick_time
                if age > max_tick_age_sec:
                    return False, f"Cotação obsoleta em {symbol} (idade {int(age)}s > {int(max_tick_age_sec)}s)"
            return True, ""
        except Exception:
            return True, ""

    @staticmethod
    def _candles_to_df(candles: List[Dict[str, Any]], min_rows: int = 35) -> pd.DataFrame:
        if not candles or len(candles) < min_rows:
            return pd.DataFrame()
        df = pd.DataFrame(candles)
        if "time" in df.columns:
            df = df.rename(columns={"time": "timestamp"})
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
        return df
