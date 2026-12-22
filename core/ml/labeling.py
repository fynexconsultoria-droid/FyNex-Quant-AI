"""
Rotulagem Quantitativa v2 (Triple Barrier Custo-Consciente & Unicidade) — FyNex Quant AI
========================================================================================
Constrói a coluna `Target` binária 100% causal (sem look-ahead bias), suportando:
- Barreiras adaptativas por ATR com desconto de custo real (spread + taxas) na barreira TP;
- Ponderação de unicidade temporal & magnitude de retorno (López de Prado) para
  evitar sobreajuste em rótulos sobrepostos de Swing Trade (4h–2d).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def create_target(
    df: pd.DataFrame,
    mode: str = "next_candle_cost",
    take_profit_pct: float = 0.004,
    stop_loss_pct: float = 0.003,
    horizon_candles: int = 15,
    min_net_return_pct: float = 0.0,
    use_atr_barriers: bool = False,
    atr_tp_mult: float = 2.0,
    atr_sl_mult: float = 1.3,
    min_tp_pct: float = 0.008,
    max_tp_pct: float = 0.025,
    min_sl_pct: float = 0.005,
    max_sl_pct: float = 0.015,
    cost_buffer_pct: float = 0.0,
    side: str = "LONG",
) -> pd.DataFrame:
    """
    Constrói a variável dependente binária (`Target`) sem look-ahead bias:
    - `triple_barrier`: Target=1 se TP (acrescido de `cost_buffer_pct`) for atingido
      antes do SL dentro de `horizon_candles` (suporta `side='LONG'` e `side='SHORT'`).
      Grava também `_barrier_bars` (tempo até resolução) e `_barrier_ret` (retorno realizado)
      para ponderação v2 de unicidade.
    - `next_candle_cost`: Target=1 se o próximo fechamento superar o limiar na direção `side`.
    """
    df = df.copy()
    cost_buf = max(0.0, float(cost_buffer_pct))
    is_short = str(side or "LONG").strip().upper() == "SHORT"

    if mode == "triple_barrier":
        closes = df["close"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        atr_vals = df["atr_pct"].to_numpy(dtype=float) if (use_atr_barriers and "atr_pct" in df.columns) else None
        n = len(df)
        targets = np.full(n, np.nan, dtype=float)
        bars_to_hit = np.full(n, float(max(1, int(horizon_candles))), dtype=float)
        realized_ret = np.zeros(n, dtype=float)
        h = max(1, int(horizon_candles))

        for i in range(0, max(0, n - h)):
            entry = closes[i]
            if not (np.isfinite(entry) and entry > 0.0):
                continue
            fut_highs = highs[i + 1: i + h + 1]
            fut_lows = lows[i + 1: i + h + 1]
            if not (np.all(np.isfinite(fut_highs)) and np.all(np.isfinite(fut_lows))):
                continue
            if atr_vals is not None and np.isfinite(atr_vals[i]) and atr_vals[i] > 0:
                eff_tp = min(max(atr_vals[i] * atr_tp_mult, min_tp_pct), max_tp_pct)
                eff_sl = min(max(atr_vals[i] * atr_sl_mult, min_sl_pct), max_sl_pct)
            else:
                eff_tp = take_profit_pct
                eff_sl = stop_loss_pct
            if is_short:
                tp_level = entry * (1.0 - eff_tp - cost_buf)
                sl_level = entry * (1.0 + eff_sl)
                ret_val = (entry - closes[i + h]) / entry if np.isfinite(closes[i + h]) else 0.0
            else:
                tp_level = entry * (1.0 + eff_tp + cost_buf)
                sl_level = entry * (1.0 - eff_sl)
                ret_val = (closes[i + h] - entry) / entry if np.isfinite(closes[i + h]) else 0.0
            outcome = 0.0
            hit_bar = h
            for j in range(i + 1, i + h + 1):
                if is_short:
                    hit_sl = highs[j] >= sl_level
                    hit_tp = lows[j] <= tp_level
                else:
                    hit_sl = lows[j] <= sl_level
                    hit_tp = highs[j] >= tp_level
                if hit_sl and hit_tp:
                    outcome = 0.0
                    hit_bar = j - i
                    ret_val = -eff_sl
                    break
                if hit_sl:
                    outcome = 0.0
                    hit_bar = j - i
                    ret_val = -eff_sl
                    break
                if hit_tp:
                    outcome = 1.0
                    hit_bar = j - i
                    ret_val = eff_tp
                    break
            targets[i] = outcome
            bars_to_hit[i] = float(hit_bar)
            realized_ret[i] = float(ret_val)

        df["Target"] = targets
        df["_barrier_bars"] = bars_to_hit
        df["_barrier_ret"] = realized_ret
    else:
        if is_short:
            threshold = df["close"] * (1.0 - float(min_net_return_pct))
            df["Target"] = np.where(
                df["close"].shift(-1).isna(),
                np.nan,
                (df["close"].shift(-1) < threshold).astype(float),
            )
        else:
            threshold = df["close"] * (1.0 + float(min_net_return_pct))
            df["Target"] = np.where(
                df["close"].shift(-1).isna(),
                np.nan,
                (df["close"].shift(-1) > threshold).astype(float),
            )

    num_cols = list(df.select_dtypes(include=[np.number]).columns)
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    drop_subset = [c for c in num_cols if c != "spread"]
    if "Target" not in drop_subset:
        drop_subset.append("Target")
    df_clean = df.dropna(subset=drop_subset).copy()
    df_clean["Target"] = df_clean["Target"].astype(int)
    return df_clean


def compute_sample_uniqueness_weights(
    df: pd.DataFrame,
    horizon_candles: int = 12,
) -> np.ndarray:
    """
    Calcula pesos por unicidade temporal + magnitude de retorno (López de Prado, Cap. 4):
    - Rótulos que resolvem rápido e têm menor sobreposição com vizinhos ganham maior peso;
    - Em painéis cross-asset (`_asset_symbol`), calcula concorrência por ativo separadamente;
    - Normalizado para média 1.0 e limitado a [0.4, 2.2] para estabilidade numérica.
    """
    n = len(df)
    if n <= 2:
        return np.ones(max(1, n), dtype=float)

    h = max(1, int(horizon_candles))
    if "_barrier_bars" in df.columns:
        spans = np.clip(df["_barrier_bars"].to_numpy(dtype=float), 1.0, float(h)).astype(int)
    else:
        spans = np.full(n, h, dtype=int)

    concurrency = np.ones(n, dtype=float)
    if "_asset_symbol" in df.columns:
        syms = df["_asset_symbol"].astype(str).to_numpy()
        for sym in pd.unique(syms):
            pos_idx = np.flatnonzero(syms == sym)
            m = len(pos_idx)
            if m <= 1:
                continue
            sp = spans[pos_idx]
            local_h = int(max(1, np.max(sp)))
            diff = np.zeros(m + local_h + 2, dtype=float)
            idx = np.arange(m)
            np.add.at(diff, idx, 1.0)
            np.add.at(diff, np.minimum(idx + sp, m + local_h), -1.0)
            concurrency[pos_idx] = np.maximum(1.0, np.cumsum(diff)[:m])
    else:
        # Concorrência aproximada em O(n) via array de diferenças
        diff = np.zeros(n + h + 2, dtype=float)
        idx = np.arange(n)
        np.add.at(diff, idx, 1.0)
        np.add.at(diff, np.minimum(idx + spans, n + h), -1.0)
        concurrency = np.maximum(1.0, np.cumsum(diff)[:n])
    uniq_w = 1.0 / concurrency

    if "_barrier_ret" in df.columns:
        abs_ret = np.abs(df["_barrier_ret"].to_numpy(dtype=float))
        med = float(np.nanmedian(abs_ret)) if len(abs_ret) > 0 else 0.0
        if med > 1e-6:
            mag_w = 0.6 + 0.4 * np.clip(abs_ret / med, 0.25, 2.5)
        else:
            mag_w = np.ones(n, dtype=float)
    else:
        mag_w = np.ones(n, dtype=float)

    raw = np.clip(uniq_w * mag_w, 1e-4, None)
    mean_w = float(np.mean(raw))
    if mean_w > 0 and np.isfinite(mean_w):
        raw = raw / mean_w
    return np.clip(raw, 0.40, 2.20)


def create_target_for_profile(
    df: pd.DataFrame,
    profile: object,
    mode: str = "triple_barrier",
    *,
    take_profit_pct: float | None = None,
    stop_loss_pct: float | None = None,
    horizon_candles: int | None = None,
    cost_buffer_pct: float = 0.0,
    side: str = "LONG",
) -> pd.DataFrame:
    """Atalho para `create_target` preenchendo barreiras e ATR a partir de um `StrategyProfile`."""
    return create_target(
        df,
        mode=mode,
        take_profit_pct=float(profile.tp_pct if take_profit_pct is None else take_profit_pct),  # type: ignore[attr-defined]
        stop_loss_pct=float(profile.sl_pct if stop_loss_pct is None else stop_loss_pct),  # type: ignore[attr-defined]
        horizon_candles=int(profile.horizon_candles if horizon_candles is None else horizon_candles),  # type: ignore[attr-defined]
        use_atr_barriers=bool(profile.use_atr_barriers),  # type: ignore[attr-defined]
        atr_tp_mult=float(profile.atr_tp_mult),  # type: ignore[attr-defined]
        atr_sl_mult=float(profile.atr_sl_mult),  # type: ignore[attr-defined]
        min_tp_pct=float(profile.min_tp_pct),  # type: ignore[attr-defined]
        max_tp_pct=float(profile.max_tp_pct),  # type: ignore[attr-defined]
        min_sl_pct=float(profile.min_sl_pct),  # type: ignore[attr-defined]
        max_sl_pct=float(profile.max_sl_pct),  # type: ignore[attr-defined]
        cost_buffer_pct=cost_buffer_pct,
        side=side,
    )
