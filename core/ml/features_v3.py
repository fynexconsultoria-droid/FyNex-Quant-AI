"""
Engenharia de Features Quantitativas v3 — Multi-Ativo & Microestrutura (FyNex Quant AI — Fase 2)
================================================================================================
Adiciona 4 novas famílias 100% causais (sem vazamento futuro) sobre `build_features` v2:
1. Volatilidade Realizada OHLC: Parkinson, Garman-Klass e Yang-Zhang (janelas 14 e 30).
2. Alinhamento Multi-Timeframe (`1d` dentro do `4h`): retorno D1, distância EMA20 D1 e volatilidade D1
   usando `merge_asof(..., direction="backward")` com shift de 1 dia completo para garantir causalidade.
3. Regime de Volatilidade & Custo: percentil rolante de ATR (100 barras) e `spread_to_atr`.
4. Diferenciação Fracionária FFD (López de Prado, d=0.4): preserva memória longa mantendo estacionariedade.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.ml.features import build_features

V3_EXTRA_FEATURE_COLUMNS: Tuple[str, ...] = (
    "vol_parkinson_14",
    "vol_garman_klass_14",
    "vol_yang_zhang_20",
    "vol_regime_pct_100",
    "spread_to_atr",
    "fracdiff_close_04",
    "d1_return_1",
    "d1_return_5",
    "d1_ema20_dist",
    "d1_vol_14",
)


def _fracdiff_ffd_weights(d: float = 0.4, thres: float = 1e-4, max_len: int = 32) -> np.ndarray:
    """Pesos de diferenciação fracionária de janela fixa (López de Prado, Cap. 5)."""
    w = [1.0]
    for k in range(1, max_len):
        w_k = -w[-1] * (d - k + 1.0) / float(k)
        if abs(w_k) < thres:
            break
        w.append(w_k)
    return np.asarray(w, dtype=np.float64)


def compute_fracdiff_ffd(series: pd.Series, d: float = 0.4, thres: float = 1e-4, max_len: int = 24) -> pd.Series:
    """
    Aplica diferenciação fracionária FFD estritamente causal sobre `log(close)`.
    Usa apenas valores presentes e passados (`t, t-1, ..., t-k+1`).
    """
    log_p = np.log(pd.to_numeric(series, errors="coerce").replace(0, np.nan).clip(lower=1e-12))
    weights = _fracdiff_ffd_weights(d=d, thres=thres, max_len=max_len)
    k = len(weights)
    arr = log_p.to_numpy(dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if len(arr) >= k:
        # Convolução causal: out[t] = sum_{j=0}^{k-1} w[j] * arr[t - j]
        for t in range(k - 1, len(arr)):
            window = arr[t - k + 1 : t + 1][::-1]
            if np.all(np.isfinite(window)):
                out[t] = float(np.dot(weights, window))
    return pd.Series(out, index=series.index, dtype=np.float32)


def add_v3_features(
    df: pd.DataFrame,
    *,
    daily_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Adiciona as features v3 sobre um DataFrame que já passou por `build_features`
    (ou que contenha OHLCV + `atr_pct`). Retorna `(df_out, added_feature_cols)`.
    """
    out = df.copy()
    o = pd.to_numeric(out["open"], errors="coerce").clip(lower=1e-12)
    h = pd.to_numeric(out["high"], errors="coerce").clip(lower=1e-12)
    lo = pd.to_numeric(out["low"], errors="coerce").clip(lower=1e-12)
    c = pd.to_numeric(out["close"], errors="coerce").clip(lower=1e-12)

    # 1. Volatilidade realizada OHLC (100% causal)
    log_hl = np.log(h / lo)
    log_co = np.log(c / o)
    prev_c = c.shift(1).clip(lower=1e-12)
    log_oc = np.log(o / prev_c)

    park_var = (log_hl ** 2) / (4.0 * np.log(2.0))
    out["vol_parkinson_14"] = np.sqrt(park_var.rolling(14, min_periods=5).mean().clip(lower=0.0))

    gk_var = (0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
    out["vol_garman_klass_14"] = np.sqrt(gk_var.rolling(14, min_periods=5).mean().clip(lower=0.0))

    # Yang-Zhang (overnight + open-to-close + Rogers-Satchell)
    rs_var = (np.log(h / c) * np.log(h / o) + np.log(lo / c) * np.log(lo / o)).clip(lower=0.0)
    k_yz = 0.34 / (1.34 + 21.0 / 19.0)
    yz_var = (
        log_oc.rolling(20, min_periods=8).var().fillna(0.0)
        + k_yz * log_co.rolling(20, min_periods=8).var().fillna(0.0)
        + (1.0 - k_yz) * rs_var.rolling(20, min_periods=8).mean().fillna(0.0)
    ).clip(lower=0.0)
    out["vol_yang_zhang_20"] = np.sqrt(yz_var)

    # 2. Regime de volatilidade (quantil rolante 100 barras do ATR%)
    if "atr_pct" in out.columns:
        atr_s = pd.to_numeric(out["atr_pct"], errors="coerce")
    else:
        atr_s = (h - lo) / c
    out["vol_regime_pct_100"] = (
        atr_s.rolling(100, min_periods=20)
        .apply(lambda x: float(np.mean(x <= x[-1])), raw=True)
        .fillna(0.5)
        .clip(0.0, 1.0)
    )

    # 3. Custo relativo: spread / ATR
    if "spread" in out.columns:
        sp = pd.to_numeric(out["spread"], errors="coerce").fillna(0.0).clip(lower=0.0)
        out["spread_to_atr"] = (sp / atr_s.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 2.0)
    else:
        out["spread_to_atr"] = 0.0

    # 4. Diferenciação fracionária FFD (d=0.4)
    out["fracdiff_close_04"] = compute_fracdiff_ffd(c, d=0.4).fillna(0.0).clip(-0.5, 0.5)

    # 5. Multi-Timeframe D1 alinhado estritamente causal (disponível apenas após fechamento do dia anterior)
    for col in ("d1_return_1", "d1_return_5", "d1_ema20_dist", "d1_vol_14"):
        out[col] = 0.0

    if daily_df is not None and not daily_df.empty and "timestamp" in out.columns and "timestamp" in daily_df.columns:
        d1 = daily_df[["timestamp", "close"]].copy()
        d1["timestamp"] = pd.to_datetime(d1["timestamp"], utc=True, errors="coerce")
        d1["close"] = pd.to_numeric(d1["close"], errors="coerce")
        d1 = d1.dropna().sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
        if len(d1) >= 25:
            d1_c = d1["close"]
            d1["d1_return_1"] = d1_c.pct_change(1)
            d1["d1_return_5"] = d1_c.pct_change(5)
            d1_ema20 = d1_c.ewm(span=20, adjust=False).mean().replace(0, np.nan)
            d1["d1_ema20_dist"] = (d1_c / d1_ema20) - 1.0
            d1["d1_vol_14"] = d1_c.pct_change(1).rolling(14, min_periods=5).std()
            # Disponível apenas no dia seguinte (00:00 UTC + 24h) -> zero lookahead
            d1["avail_ts"] = (d1["timestamp"] + pd.Timedelta(days=1)).astype("datetime64[us, UTC]")
            d1_merge = d1[["avail_ts", "d1_return_1", "d1_return_5", "d1_ema20_dist", "d1_vol_14"]].dropna()
            if not d1_merge.empty:
                left_ts = pd.DataFrame({
                    "_ts": pd.to_datetime(out["timestamp"], utc=True, errors="coerce").astype("datetime64[us, UTC]")
                })
                merged = pd.merge_asof(
                    left_ts.sort_values("_ts"),
                    d1_merge.sort_values("avail_ts"),
                    left_on="_ts",
                    right_on="avail_ts",
                    direction="backward",
                )
                merged.index = left_ts.sort_values("_ts").index
                merged = merged.reindex(out.index)
                for col in ("d1_return_1", "d1_return_5", "d1_ema20_dist", "d1_vol_14"):
                    out[col] = merged[col].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.5, 0.5)

    added = list(V3_EXTRA_FEATURE_COLUMNS)
    for col in added:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    return out, added


def build_features_v3(
    df: pd.DataFrame,
    *,
    benchmark_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    daily_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Pipeline completo v3: features v2 + intermercado + volatilidade OHLC + MTF D1 + fracdiff."""
    base_df, base_cols = build_features(df, benchmark_dfs=benchmark_dfs)
    v3_df, extra_cols = add_v3_features(base_df, daily_df=daily_df)
    all_cols = list(base_cols) + [c for c in extra_cols if c not in base_cols]
    return v3_df, all_cols


def prune_correlated_features(
    X: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    max_corr: float = 0.94,
    keep_always: Sequence[str] = ("asset_id", "asset_class_id"),
) -> List[str]:
    """
    Remove features altamente colineares (`|r| > max_corr`) preservando a primeira ocorrência
    e sempre mantendo colunas estruturais em `keep_always`.
    """
    cols = [c for c in feature_cols if c in X.columns]
    if len(cols) <= 2:
        return cols
    keep_set = set(keep_always)
    sample = X[cols].iloc[: min(len(X), 25000)].astype(np.float32)
    corr = sample.corr().abs().fillna(0.0)
    dropped = set()
    kept: List[str] = []
    for i, c in enumerate(cols):
        if c in dropped:
            continue
        kept.append(c)
        if c in keep_set:
            continue
        for j in range(i + 1, len(cols)):
            c2 = cols[j]
            if c2 in keep_set or c2 in dropped:
                continue
            if float(corr.iat[i, j]) > max_corr:
                dropped.add(c2)
    return kept
