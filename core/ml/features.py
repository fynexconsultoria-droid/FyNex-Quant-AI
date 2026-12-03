"""
Engenharia de Features Quantitativas v2 — Swing 4h–2d (FyNex Quant AI)
======================================================================
Calcula 39 indicadores 100% causais, estacionários e invariantes à escala de preço
(somados às 6 features intermercado causais = 45 features no total):
- Momentum & Tendência: RSI 14, MACD norm., SMA 9/21, EMA 12/26, retornos 1/3/5/10/20
- Eficiência & Regime Institucional: Kaufman ER 14, Squeeze ATR 14/50, Z-Score 50,
  Sharpe Local 10/20, Canais Donchian 20/50, ADX 14, HTF EMA 48/104/200
- Fluxo Financeiro & Microestrutura: MFI 14 norm., OBV Slope 10, Volume Z-Score, corpo/pavios
- Sazonalidade Cíclica: Hora (sin/cos) + Dia da Semana (sin/cos para Swing 4h–2d)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

FEATURE_COLUMNS: Tuple[str, ...] = (
    "rsi_14",
    "macd_line",
    "macd_signal",
    "macd_diff",
    "atr_pct",
    "sma_ratio",
    "ema_trend_ratio",
    "bb_pos",
    "bb_width",
    "adx_14",
    "return_1",
    "return_3",
    "return_5",
    "return_10",
    "return_20",
    "volatility_10",
    "volume_change",
    "volume_zscore_20",
    "candle_body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "htf_ema_trend_ratio",
    "htf_ema_macro_ratio",
    "dist_high_24",
    "dist_low_24",
    "trend_regime_score",
    # --- Novas Features Quantitativas v2 (Microestrutura Swing 4h–2d) ---
    "kaufman_er_14",
    "atr_ratio_14_50",
    "price_zscore_50",
    "sharpe_10",
    "sharpe_20",
    "donchian_pos_20",
    "donchian_pos_50",
    "mfi_norm_14",
    "obv_slope_10",
)


def _extract_time_parts(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Extrai `(hours, day_of_week)` de timestamps datetime, epoch s/ms ou ISO sem lookahead."""
    if "timestamp" not in df.columns:
        zeros = pd.Series(0.0, index=df.index)
        return zeros, zeros
    ts_col = df["timestamp"]
    if pd.api.types.is_datetime64_any_dtype(ts_col):
        ts_dt = ts_col
    elif pd.api.types.is_numeric_dtype(ts_col):
        num_ts = pd.to_numeric(ts_col, errors="coerce")
        med_ts = float(num_ts.dropna().median()) if not num_ts.dropna().empty else 0.0
        ts_unit = "s" if 0 < med_ts < 100_000_000_000 else "ms"
        ts_dt = pd.to_datetime(num_ts, unit=ts_unit, errors="coerce")
    else:
        ts_dt = pd.to_datetime(ts_col, errors="coerce")
    hours = (ts_dt.dt.hour + ts_dt.dt.minute / 60.0).fillna(0.0)
    dow = ts_dt.dt.dayofweek.astype(float).fillna(0.0)
    return hours, dow


def build_features(
    df: pd.DataFrame,
    benchmark_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Calcula 39 features estacionárias v2 (+ 6 intermercado causais quando `benchmark_dfs` fornecido).
    100% causal (sem lookahead bias) e invariante à escala de preço.
    """
    df = df.copy()
    close = df["close"].replace(0, np.nan)
    high = df["high"]
    low = df["low"]
    vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0)

    # 1. RSI (14)
    df["rsi_14"] = RSIIndicator(close=df["close"], window=14).rsi()

    # 2. MACD (12, 26, 9) normalizado pelo preço
    macd_indicator = MACD(close=df["close"], window_slow=26, window_fast=12, window_sign=9)
    df["macd_line"] = macd_indicator.macd() / close
    df["macd_signal"] = macd_indicator.macd_signal() / close
    df["macd_diff"] = macd_indicator.macd_diff() / close

    # 3. ATR Normalizado (% do preço) + Compressão de Volatilidade (Squeeze ATR 14/50)
    atr_raw = AverageTrueRange(high=high, low=low, close=df["close"], window=14).average_true_range()
    df["atr_pct"] = atr_raw / close
    atr_50 = df["atr_pct"].rolling(50, min_periods=14).mean().replace(0, np.nan)
    df["atr_ratio_14_50"] = (df["atr_pct"] / atr_50).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.2, 3.5)

    # 4. Médias Móveis (SMA 9/21 e EMA 12/26)
    sma_9 = SMAIndicator(close=df["close"], window=9).sma_indicator()
    sma_21 = SMAIndicator(close=df["close"], window=21).sma_indicator()
    df["sma_ratio"] = (sma_9 / sma_21) - 1.0

    ema_12 = EMAIndicator(close=df["close"], window=12).ema_indicator()
    ema_26 = EMAIndicator(close=df["close"], window=26).ema_indicator()
    df["ema_trend_ratio"] = (ema_12 / ema_26) - 1.0

    # 5. Bandas de Bollinger (posição relativa %B e largura normalizada)
    bb = BollingerBands(close=df["close"], window=20, window_dev=2)
    bb_high = bb.bollinger_hband()
    bb_low = bb.bollinger_lband()
    bb_mid = bb.bollinger_mavg().replace(0, np.nan)
    bb_span_raw = bb_high - bb_low
    bb_span = bb_span_raw.replace(0, np.nan)
    bb_pos = ((df["close"] - bb_low) / bb_span).clip(-0.5, 1.5)
    flat_after_warmup = (bb_span_raw == 0) & bb_mid.notna()
    df["bb_pos"] = bb_pos.mask(flat_after_warmup, 0.5)
    df["bb_width"] = (bb_span_raw / bb_mid).mask(flat_after_warmup, 0.0)

    # 6. ADX 14 (força da tendência, normalizado em 0..1)
    if len(df) >= 28:
        adx_val = ADXIndicator(high=high, low=low, close=df["close"], window=14).adx()
        df["adx_14"] = (adx_val / 100.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    else:
        df["adx_14"] = 0.0

    # 7. Momentum multi-horizonte, volatilidade realizada & Sharpe local
    df["return_1"] = df["close"].pct_change(1)
    df["return_3"] = df["close"].pct_change(3)
    df["return_5"] = df["close"].pct_change(5)
    df["return_10"] = df["close"].pct_change(10)
    df["return_20"] = df["close"].pct_change(20).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.8, 1.5)
    df["volatility_10"] = df["return_1"].rolling(10).std()
    vol_20 = df["return_1"].rolling(20, min_periods=10).std().replace(0, np.nan)
    vol_10_safe = df["volatility_10"].replace(0, np.nan)
    df["sharpe_10"] = (df["return_10"] / (vol_10_safe * np.sqrt(10.0))).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-4.0, 4.0)
    df["sharpe_20"] = (df["return_20"] / (vol_20 * np.sqrt(20.0))).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-4.0, 4.0)

    # 8. Volume & Fluxo Financeiro (Volume Z-Score, MFI 14 norm., OBV Slope 10)
    df["volume_change"] = vol.pct_change(1).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-2.0, 5.0)
    vol_mean = vol.rolling(20).mean()
    vol_std = vol.rolling(20).std().replace(0, np.nan)
    df["volume_zscore_20"] = (
        ((vol - vol_mean) / vol_std)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(-3.0, 5.0)
    )

    typical_price = (high + low + df["close"]) / 3.0
    tp_diff = typical_price.diff(1).fillna(0.0)
    raw_mf = typical_price * vol
    pos_mf = raw_mf.where(tp_diff > 0.0, 0.0).rolling(14, min_periods=5).sum()
    neg_mf = raw_mf.where(tp_diff < 0.0, 0.0).rolling(14, min_periods=5).sum()
    mf_total = (pos_mf + neg_mf).replace(0, np.nan)
    df["mfi_norm_14"] = (((pos_mf / mf_total) * 2.0) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)

    obv_dir = np.sign(df["close"].diff(1).fillna(0.0))
    obv = (obv_dir * vol).cumsum()
    obv_scale = (vol.rolling(20, min_periods=5).mean() * 10.0).replace(0, np.nan)
    df["obv_slope_10"] = ((obv - obv.shift(10)) / obv_scale).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5.0, 5.0)

    # 9. Estrutura do candle (invariante à escala)
    candle_range = (high - low).replace(0, np.nan)
    body_top = np.maximum(df["open"], df["close"])
    body_bot = np.minimum(df["open"], df["close"])
    df["candle_body_pct"] = ((df["close"] - df["open"]) / candle_range).fillna(0.0).clip(-1.0, 1.0)
    df["upper_wick_pct"] = ((high - body_top) / candle_range).fillna(0.0).clip(0.0, 1.0)
    df["lower_wick_pct"] = ((body_bot - low) / candle_range).fillna(0.0).clip(0.0, 1.0)

    # 10. Sazonalidade cíclica (Hora + Dia da Semana)
    hours, dow = _extract_time_parts(df)
    df["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # 11. Contexto Multi-Timeframe, Eficiência de Tendência (Kaufman ER), Z-Score & Canais Donchian
    ema_48 = df["close"].ewm(span=48, adjust=False, min_periods=12).mean()
    ema_104 = df["close"].ewm(span=104, adjust=False, min_periods=20).mean().replace(0, np.nan)
    ema_200 = df["close"].ewm(span=200, adjust=False, min_periods=20).mean().replace(0, np.nan)
    df["htf_ema_trend_ratio"] = ((ema_48 / ema_104) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.25, 0.25)
    df["htf_ema_macro_ratio"] = ((close / ema_200) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.5, 0.5)

    roll_high_24 = high.rolling(24, min_periods=6).max().replace(0, np.nan)
    roll_low_24 = low.rolling(24, min_periods=6).min().replace(0, np.nan)
    df["dist_high_24"] = ((close / roll_high_24) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.3, 0.05)
    df["dist_low_24"] = ((close / roll_low_24) - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-0.05, 0.3)
    df["trend_regime_score"] = (df["adx_14"] * np.tanh(df["htf_ema_trend_ratio"] * 100.0)).fillna(0.0).clip(-1.0, 1.0)

    # Kaufman Efficiency Ratio 14 (separa tendência limpa ~1.0 de lateralização ruidosa ~0.1)
    net_move_14 = (df["close"] - df["close"].shift(14)).abs()
    sum_abs_14 = df["close"].diff(1).abs().rolling(14, min_periods=6).sum().replace(0, np.nan)
    df["kaufman_er_14"] = (net_move_14 / sum_abs_14).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)

    # Z-Score de preço vs média 50 (invariante à escala)
    sma_50 = df["close"].rolling(50, min_periods=15).mean()
    std_50 = df["close"].rolling(50, min_periods=15).std().replace(0, np.nan)
    df["price_zscore_50"] = ((df["close"] - sma_50) / std_50).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-4.0, 4.0)

    # Posição relativa em Canais Donchian (20 e 50 candles)
    for win in (20, 50):
        dh = high.rolling(win, min_periods=min(10, win)).max()
        dl = low.rolling(win, min_periods=min(10, win)).min()
        span = (dh - dl).replace(0, np.nan)
        df[f"donchian_pos_{win}"] = ((df["close"] - dl) / span).replace([np.inf, -np.inf], np.nan).fillna(0.5).clip(0.0, 1.0)

    feature_cols = list(FEATURE_COLUMNS)
    if benchmark_dfs:
        from core.ml.intermarket_features import append_intermarket_features

        df, im_cols = append_intermarket_features(df, benchmark_dfs)
        feature_cols = feature_cols + im_cols
    for col in feature_cols:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    return df, feature_cols
