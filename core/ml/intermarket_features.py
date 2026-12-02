"""
Features Intermercado & Força Relativa 100% Causais (FyNex Quant AI)
====================================================================
Alinha séries históricas dos drivers globais (S&P 500, DXY, VIX, US10Y)
ao ativo-alvo usando `pd.merge_asof(..., direction="backward")` — garantindo
ausência total de vazamento futuro (lookahead bias).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

INTERMARKET_BENCHMARKS: Tuple[str, ...] = (
    "US500/USD",
    "DXY/USD",
    "VIX/USD",
    "US10Y/USD",
)

INTERMARKET_FEATURE_COLUMNS: Tuple[str, ...] = (
    "rel_strength_5",
    "rel_strength_20",
    "sp500_trend_ratio",
    "dxy_ret_5",
    "vix_level_norm",
    "vix_change_5",
)


def _normalize_ts(series: pd.Series) -> pd.Series:
    """Converte timestamps (datetime, epoch s/ms ou string ISO) para datetime64[ns] UTC-naive."""
    if pd.api.types.is_datetime64_any_dtype(series):
        s = series
        if getattr(s.dt, "tz", None) is not None:
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        return s.astype("datetime64[ns]")
    if pd.api.types.is_numeric_dtype(series):
        num = pd.to_numeric(series, errors="coerce")
        med = float(num.dropna().median()) if not num.dropna().empty else 0.0
        unit = "s" if 0 < med < 100_000_000_000 else "ms"
        return pd.to_datetime(num, unit=unit, errors="coerce").astype("datetime64[ns]")
    s = pd.to_datetime(series, errors="coerce", utc=True)
    return s.dt.tz_localize(None).astype("datetime64[ns]")


def _prepare_bench(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or df.empty or "timestamp" not in df.columns or "close" not in df.columns:
        return None
    out = pd.DataFrame({
        "_ts": _normalize_ts(df["timestamp"]),
        "_close": pd.to_numeric(df["close"], errors="coerce"),
    })
    out = out.dropna(subset=["_ts", "_close"])
    out = out[out["_close"] > 0.0]
    if len(out) < 10:
        return None
    return out.sort_values("_ts").drop_duplicates(subset=["_ts"], keep="last").reset_index(drop=True)


def append_intermarket_features(
    df: pd.DataFrame,
    benchmark_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Acrescenta 6 features estacionárias intermercado (força relativa vs S&P 500,
    regime do S&P 500, momentum do DXY e regime/aceleração do VIX) de forma 100% causal.
    """
    work = df.copy()
    if work.empty or "timestamp" not in work.columns or "close" not in work.columns:
        for col in INTERMARKET_FEATURE_COLUMNS:
            work[col] = 0.0
        return work, list(INTERMARKET_FEATURE_COLUMNS)

    bmap = benchmark_dfs or {}
    orig_index = work.index
    work_ts = _normalize_ts(work["timestamp"])
    asset_close = pd.to_numeric(work["close"], errors="coerce")
    asset_ret_5 = asset_close.pct_change(5).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    asset_ret_20 = asset_close.pct_change(20).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    key_df = pd.DataFrame({"_row_pos": np.arange(len(work)), "_ts": work_ts.to_numpy()})
    valid_mask = key_df["_ts"].notna()
    key_sorted = key_df[valid_mask].sort_values("_ts").reset_index(drop=True)

    def _align_cols(bench_df: Optional[pd.DataFrame], cols_builder) -> Dict[str, np.ndarray]:
        n = len(work)
        prep = _prepare_bench(bench_df)
        if prep is None or key_sorted.empty:
            return {}
        feats = cols_builder(prep)
        feat_names = [c for c in feats.columns if c != "_ts"]
        merged = pd.merge_asof(
            key_sorted,
            feats.sort_values("_ts"),
            on="_ts",
            direction="backward",
            tolerance=pd.Timedelta(days=7),
        )
        aligned: Dict[str, np.ndarray] = {}
        pos_idx = merged["_row_pos"].to_numpy(dtype=int)
        for col in feat_names:
            arr = np.zeros(n, dtype=float)
            vals = pd.to_numeric(merged[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
            arr[pos_idx] = vals
            aligned[col] = arr
        return aligned

    # 1. S&P 500 (Força Relativa + Tendência Macro)
    sp_aligned = _align_cols(
        bmap.get("US500/USD"),
        lambda b: pd.DataFrame({
            "_ts": b["_ts"],
            "_sp_ret5": b["_close"].pct_change(5).fillna(0.0),
            "_sp_ret20": b["_close"].pct_change(20).fillna(0.0),
            "_sp_trend": (
                b["_close"].ewm(span=12, adjust=False).mean()
                / b["_close"].ewm(span=26, adjust=False).mean().replace(0, np.nan)
                - 1.0
            ).fillna(0.0),
        }),
    )
    if sp_aligned:
        work["rel_strength_5"] = np.clip(asset_ret_5.to_numpy() - sp_aligned["_sp_ret5"], -0.25, 0.25)
        work["rel_strength_20"] = np.clip(asset_ret_20.to_numpy() - sp_aligned["_sp_ret20"], -0.40, 0.40)
        work["sp500_trend_ratio"] = np.clip(sp_aligned["_sp_trend"], -0.15, 0.15)
    else:
        work["rel_strength_5"] = 0.0
        work["rel_strength_20"] = 0.0
        work["sp500_trend_ratio"] = 0.0

    # 2. Dólar Global (DXY)
    dxy_aligned = _align_cols(
        bmap.get("DXY/USD"),
        lambda b: pd.DataFrame({
            "_ts": b["_ts"],
            "_dxy_ret5": b["_close"].pct_change(5).fillna(0.0),
        }),
    )
    work["dxy_ret_5"] = np.clip(dxy_aligned["_dxy_ret5"], -0.10, 0.10) if dxy_aligned else 0.0

    # 3. Volatilidade Global (VIX)
    vix_aligned = _align_cols(
        bmap.get("VIX/USD"),
        lambda b: pd.DataFrame({
            "_ts": b["_ts"],
            "_vix_norm": (b["_close"] - 20.0) / 20.0,
            "_vix_chg5": b["_close"].pct_change(5).fillna(0.0),
        }),
    )
    if vix_aligned:
        work["vix_level_norm"] = np.clip(vix_aligned["_vix_norm"], -0.75, 3.0)
        work["vix_change_5"] = np.clip(vix_aligned["_vix_chg5"], -0.60, 1.50)
    else:
        work["vix_level_norm"] = 0.0
        work["vix_change_5"] = 0.0

    work.index = orig_index
    return work, list(INTERMARKET_FEATURE_COLUMNS)


def load_intermarket_benchmarks(
    db: Any,
    timeframe: str = "1h",
    limit: int = 5000,
) -> Dict[str, pd.DataFrame]:
    """
    Carrega séries históricas de benchmarks intermercado do SQLite.
    Quando um driver macro (ex.: VIX/DXY/US10Y) não tem candles no timeframe intradiário,
    faz fallback seguro para `1d` (alinhado causalmente via `merge_asof(backward)`).
    """
    out: Dict[str, pd.DataFrame] = {}
    for sym in INTERMARKET_BENCHMARKS:
        try:
            df = db.get_recent_candles(sym, timeframe, limit=limit)
            if (df is None or len(df) < 30) and timeframe != "1d":
                df = db.get_recent_candles(sym, "1d", limit=min(limit, 3000))
            if df is not None and len(df) >= 15:
                out[sym] = df
        except Exception:
            continue
    return out
