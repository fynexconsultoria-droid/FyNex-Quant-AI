"""
Dataset Global Multi-Ativo ("Pooled") — FyNex Quant AI (Fase 2)
===============================================================
Agrupa todos os ativos prioritários (Forex, Metais, Energia, Índices, Ações EUA, Cripto)
em um único dataset cronológico em `float32` com:
- `asset_id` e `asset_class_id` (para árvores/LightGBM e embeddings na rede neural)
- Features v3 (OHLC vol, MTF D1 causal, fracdiff, intermercado, ranking cross-seccional)
- Pesos de unicidade López de Prado por ativo
- Registro automático na tabela `datasets` (Fase 1) para reprodutibilidade
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.market_data import prepare_training_history
from core.ml.features_v3 import build_features_v3, prune_correlated_features
from core.ml.intermarket_features import load_intermarket_benchmarks
from core.ml.labeling import compute_sample_uniqueness_weights, create_target_for_profile
from core.ml.training import InsufficientLabelsError
from strategy_config import StrategyProfile, get_strategy_profile

ASSET_CLASS_MAP: Dict[str, int] = {
    "forex": 0,
    "metal": 1,
    "energy": 2,
    "index": 3,
    "stock": 4,
    "crypto": 5,
}

GLOBAL_DEFAULT_UNIVERSE: Tuple[str, ...] = (
    "XAU/USD",
    "US500/USD",
    "US100/USD",
    "OIL/USD",
    "BTC/USDT",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "NVDA/USD",
    "AAPL/USD",
    "MSFT/USD",
    "AMZN/USD",
    "GOOGL/USD",
    "TSLA/USD",
)


def infer_asset_class(symbol: str) -> str:
    s = str(symbol or "").upper()
    if any(k in s for k in ("BTC", "ETH", "SOL", "BNB", "XRP")):
        return "crypto"
    if any(k in s for k in ("XAU", "XAG", "XPT", "COPPER")):
        return "metal"
    if any(k in s for k in ("OIL", "BRENT", "NATGAS")):
        return "energy"
    if any(k in s for k in ("US500", "US100", "US30", "SPX", "VIX", "DXY")):
        return "index"
    if s in ("EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/BRL"):
        return "forex"
    return "stock"


def build_global_pooled_dataset(
    db: Any,
    *,
    symbols: Sequence[str] = GLOBAL_DEFAULT_UNIVERSE,
    timeframe: str = "4h",
    profile: Optional[StrategyProfile] = None,
    per_symbol_limit: int = 20000,
    prune_corr: float = 0.94,
    register_in_db: bool = True,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """
    Constrói dataset global multi-ativo em `float32`, estritamente ordenado por timestamp.
    Retorna `(df_global, feature_cols, metadata_dict)`.
    """
    prof = profile or get_strategy_profile(timeframe)
    bdfs = load_intermarket_benchmarks(db, timeframe=timeframe, limit=max(per_symbol_limit, 15000))

    panels: List[pd.DataFrame] = []
    used_symbols: List[str] = []
    symbol_to_id: Dict[str, int] = {}
    base_feature_cols: List[str] = []

    for sym in symbols:
        raw_df = db.get_recent_candles(sym, timeframe, limit=per_symbol_limit, include_spread=True)
        if raw_df is None or len(raw_df) < 150:
            continue
        clean_df = prepare_training_history(raw_df.copy(), timeframe, allow_weekend_gaps=True)
        if len(clean_df) < 120:
            continue

        d1_df = None
        if timeframe != "1d":
            d1_cand = db.get_recent_candles(sym, "1d", limit=5000)
            if d1_cand is not None and len(d1_cand) >= 30:
                d1_df = d1_cand

        feat_df, fcols = build_features_v3(
            clean_df,
            benchmark_dfs=bdfs if bdfs else None,
            daily_df=d1_df,
        )
        ds = create_target_for_profile(feat_df, prof, mode="triple_barrier")
        if ds.empty or len(ds) < 60:
            continue

        ds = ds.copy()
        aid = len(used_symbols)
        symbol_to_id[sym] = aid
        used_symbols.append(sym)
        ds["_asset_symbol"] = sym
        ds["asset_id"] = np.float32(aid)
        ds["asset_class_id"] = np.float32(ASSET_CLASS_MAP.get(infer_asset_class(sym), 4))

        # Peso de unicidade por ativo (corrige sobreposição de Triple Barrier)
        ds["_sample_weight"] = compute_sample_uniqueness_weights(
            ds, horizon_candles=prof.horizon_candles
        ).astype(np.float32)

        panels.append(ds)
        if not base_feature_cols:
            base_feature_cols = list(fcols)

    if not panels or not base_feature_cols:
        raise InsufficientLabelsError(
            f"Sem dados suficientes para construir dataset global ({timeframe}, {len(symbols)} ativos)."
        )

    combined = pd.concat(panels, ignore_index=True)
    combined = combined.sort_values(["timestamp", "_asset_symbol"]).reset_index(drop=True)

    # Feature cross-seccional causal no mesmo timestamp
    extra_cross: List[str] = []
    if "return_5" in combined.columns and len(used_symbols) >= 2:
        combined["cross_ret_5_rank"] = (
            combined.groupby("timestamp")["return_5"].rank(pct=True).fillna(0.5).clip(0.0, 1.0).astype(np.float32)
        )
        extra_cross.append("cross_ret_5_rank")
    if "atr_pct" in combined.columns and len(used_symbols) >= 2:
        combined["cross_vol_rank"] = (
            combined.groupby("timestamp")["atr_pct"].rank(pct=True).fillna(0.5).clip(0.0, 1.0).astype(np.float32)
        )
        extra_cross.append("cross_vol_rank")

    candidate_cols = base_feature_cols + extra_cross + ["asset_id", "asset_class_id"]
    candidate_cols = [c for c in candidate_cols if c in combined.columns]

    # Compacta features para float32 (economia de ~50% de RAM)
    for col in candidate_cols:
        combined[col] = (
            pd.to_numeric(combined[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype(np.float32)
        )

    if 0.0 < prune_corr < 1.0:
        selected_cols = prune_correlated_features(combined, candidate_cols, max_corr=prune_corr)
    else:
        selected_cols = candidate_cols

    ts_utc = pd.to_datetime(combined["timestamp"], utc=True, errors="coerce")
    start_ms = int(((ts_utc.min() - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1))) if not ts_utc.isna().all() else 0
    end_ms = int(((ts_utc.max() - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1))) if not ts_utc.isna().all() else 0

    sig_payload = json.dumps(
        {
            "tf": timeframe,
            "symbols": used_symbols,
            "rows": int(len(combined)),
            "start_ms": start_ms,
            "end_ms": end_ms,
            "features": selected_cols,
        },
        sort_keys=True,
    ).encode("utf-8")
    content_hash = hashlib.sha256(sig_payload).hexdigest()[:16]
    dataset_id = f"global_{timeframe}_{content_hash}"

    meta = {
        "dataset_id": dataset_id,
        "content_hash": content_hash,
        "timeframe": timeframe,
        "symbols": used_symbols,
        "symbol_to_id": symbol_to_id,
        "row_count": int(len(combined)),
        "feature_count": len(selected_cols),
        "dropped_correlated": len(candidate_cols) - len(selected_cols),
        "start_ts_ms": start_ms,
        "end_ts_ms": end_ms,
    }

    if register_in_db and hasattr(db, "register_dataset"):
        try:
            db.register_dataset(
                dataset_id=dataset_id,
                version="v3",
                content_hash=content_hash,
                timeframe=timeframe,
                symbols=used_symbols,
                start_ts_ms=start_ms,
                end_ts_ms=end_ms,
                row_count=int(len(combined)),
                feature_version="v3",
                notes=f"{len(used_symbols)} ativos | {len(selected_cols)} features (prune>{prune_corr})",
            )
        except Exception:
            pass

    return combined, selected_cols, meta
