"""
Modelo Cross-Asset Ranker ("Caçador de Oportunidades" — FyNex Quant AI)
=======================================================================
Agrupa históricos de múltiplos ativos da mesma classe (ex.: 16 Ações EUA ou
Commodities/Índices) com features 100% estacionárias + intermercado causais,
ordena estritamente por timestamp e aplica validação walk-forward com purge
escalado pelo número de ativos — eliminando vazamento temporal entre pares.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from core.logging_setup import DEFAULT_MODELS_DIR, logger
from core.market_data import prepare_training_history
from core.ml.features import build_features
from core.ml.intermarket_features import load_intermarket_benchmarks
from core.ml.labeling import create_target_for_profile
from core.ml.persistence import ModelPersistence
from core.ml.training import InsufficientLabelsError, train_model
from strategy_config import StrategyProfile

CROSS_STOCKS_SYMBOL = "CROSS/STOCKS"
CROSS_MACRO_SYMBOL = "CROSS/MACRO"
CROSS_CRYPTO_SYMBOL = "CROSS/CRYPTO"

CROSS_MACRO_UNIVERSE: Tuple[str, ...] = (
    "XAU/USD",
    "XAG/USD",
    "OIL/USD",
    "BRENT/USD",
    "COPPER/USD",
    "US500/USD",
    "US100/USD",
    "US30/USD",
)

CROSS_CRYPTO_UNIVERSE: Tuple[str, ...] = (
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
)


def build_cross_asset_dataset(
    db: Any,
    symbols: Sequence[str],
    timeframe: str,
    profile: StrategyProfile,
    *,
    per_symbol_limit: int = 3000,
    benchmark_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Constrói painel multi-ativo estritamente cronológico com features estacionárias
    + intermercado causais + ranking seccional (`cross_ret_5_rank`).
    Retorna `(dataset_ordenado, feature_cols, symbols_usados)`.
    """
    bdfs = benchmark_dfs if benchmark_dfs is not None else load_intermarket_benchmarks(db, timeframe=timeframe, limit=max(per_symbol_limit, 4000))
    panels: List[pd.DataFrame] = []
    used_symbols: List[str] = []
    feature_cols: List[str] = []

    for sym in symbols:
        raw_df = db.get_recent_candles(sym, timeframe, limit=per_symbol_limit)
        if raw_df is None or len(raw_df) < 120:
            continue
        clean_df = prepare_training_history(raw_df.copy(), timeframe, allow_weekend_gaps=True)
        if len(clean_df) < 100:
            continue
        feat_df, fcols = build_features(clean_df, benchmark_dfs=bdfs if bdfs else None)
        ds = create_target_for_profile(feat_df, profile, mode="triple_barrier")
        if ds.empty or len(ds) < 40:
            continue
        ds = ds.copy()
        ds["_asset_symbol"] = sym
        panels.append(ds)
        used_symbols.append(sym)
        if not feature_cols:
            feature_cols = list(fcols)

    if not panels or not feature_cols:
        raise InsufficientLabelsError(
            f"Sem dados suficientes para painel cross-asset ({timeframe}, {len(symbols)} ativos)."
        )

    combined = pd.concat(panels, ignore_index=True)
    combined = combined.sort_values(["timestamp", "_asset_symbol"]).reset_index(drop=True)

    # Feature cross-seccional causal: percentil do retorno 5-barras do ativo vs pares no MESMO timestamp
    if "return_5" in combined.columns and len(used_symbols) >= 2:
        combined["cross_ret_5_rank"] = (
            combined.groupby("timestamp")["return_5"]
            .rank(pct=True)
            .fillna(0.5)
            .clip(0.0, 1.0)
        )
        feature_cols = feature_cols + ["cross_ret_5_rank"]

    return combined, feature_cols, used_symbols


def train_cross_asset_ranker(
    db: Any,
    *,
    asset_class: str = "stocks",
    timeframe: str = "4h",
    symbols: Optional[Sequence[str]] = None,
    per_symbol_limit: int = 3000,
    candidates: Tuple[str, ...] = ("rf", "et", "hgb", "logit", "stack"),
    models_dir: str = DEFAULT_MODELS_DIR,
    save_winner: bool = True,
) -> Dict[str, Any]:
    """
    Treina um modelo único Cross-Asset Ranker v2 sobre todos os ativos da classe
    (`stocks` -> `CROSS/STOCKS`, `macro` -> `CROSS/MACRO`, `crypto` -> `CROSS/CRYPTO`),
    com purge cronológico escalado pelo número de ativos e persistência assinada SHA-256.
    """
    from core import stock_ai_trader
    import train_ai

    cls_u = (asset_class or "stocks").strip().lower()
    if cls_u == "stocks":
        canonical_symbol = CROSS_STOCKS_SYMBOL
        target_symbols = tuple(symbols) if symbols else stock_ai_trader.EXNESS_STOCK_SYMBOLS
        sample_sym = target_symbols[0] if target_symbols else "AAPL/USD"
    elif cls_u == "crypto":
        canonical_symbol = CROSS_CRYPTO_SYMBOL
        target_symbols = tuple(symbols) if symbols else CROSS_CRYPTO_UNIVERSE
        sample_sym = target_symbols[0] if target_symbols else "BTC/USDT"
    else:
        canonical_symbol = CROSS_MACRO_SYMBOL
        target_symbols = tuple(symbols) if symbols else CROSS_MACRO_UNIVERSE
        sample_sym = target_symbols[0] if target_symbols else "XAU/USD"

    profile = train_ai._resolve_training_profile(sample_sym, timeframe)
    fee_pct, slippage_pct = train_ai._resolve_transaction_costs(sample_sym)

    dataset, feature_cols, used_symbols = build_cross_asset_dataset(
        db,
        target_symbols,
        timeframe,
        profile,
        per_symbol_limit=per_symbol_limit,
    )

    storage = ModelPersistence(models_dir=models_dir)
    next_ver = storage.next_version(canonical_symbol, timeframe)
    # Purge proporcional ao nº de ativos no painel para garantir ausência de vazamento entre folds
    effective_horizon = int(profile.horizon_candles) * max(1, len(used_symbols))

    results: List[Dict[str, Any]] = []
    best_model: Optional[Any] = None
    best_entry: Optional[Dict[str, Any]] = None
    best_score: Tuple[int, float, float, float, float, float] = (-2, -1e9, -1e9, -1e9, -1e9, -1e9)

    for model_type in candidates:
        model, prec_buy = train_model(
            dataset,
            feature_cols,
            model_version=next_ver,
            horizon_candles=effective_horizon,
            tp_pct=profile.tp_pct,
            sl_pct=profile.sl_pct,
            confidence_threshold=profile.confidence,
            model_type=model_type,
            fee_pct=fee_pct,
            slippage_pct=slippage_pct,
        )
        m = getattr(model, "validation_metrics_", {})
        entry = {
            "engine_version": str(m.get("engine_version", "v2_quant_stack")),
            "model_type": model_type,
            "calibrator": str(m.get("calibrator", "none")),
            "precision_buy": float(m.get("precision_buy", prec_buy)),
            "holdout_precision_buy": float(m.get("holdout_precision_buy", 0.0)),
            "sim_pnl_pct": float(m.get("sim_pnl_pct", 0.0)),
            "profit_factor": float(m.get("profit_factor", 0.0)),
            "expectancy_pct": float(m.get("expectancy_pct", 0.0)),
            "sharpe_ratio": float(m.get("sharpe_ratio", 0.0)),
            "max_drawdown_pct": float(m.get("max_drawdown_pct", 0.0)),
            "roc_auc": float(m.get("roc_auc", 0.5)),
            "optimal_threshold": float(m.get("optimal_threshold", profile.confidence)),
            "brier_score": float(m.get("brier_score", 0.25)),
            "accuracy": float(m.get("accuracy", 0.5)),
            "buy_signals": int(m.get("buy_signals", 0)),
            "samples": int(m.get("samples", len(dataset))),
        }
        results.append(entry)

        if entry["buy_signals"] >= 10 and entry["sim_pnl_pct"] > 0:
            tier = 3
        elif entry["buy_signals"] > 0 and entry["sim_pnl_pct"] > 0:
            tier = 2
        elif entry["buy_signals"] == 0:
            tier = 1
        else:
            tier = 0
        score = (
            tier,
            entry["sharpe_ratio"],
            entry["sim_pnl_pct"],
            entry["profit_factor"],
            entry["roc_auc"],
            -entry["brier_score"],
        )
        if best_entry is None or score > best_score:
            best_score = score
            best_model = model
            best_entry = entry

    saved_path = None
    if save_winner and best_model is not None and best_entry is not None:
        best_auc = float(best_entry.get("roc_auc", 0.5) or 0.0)
        if best_auc < 0.51:
            logger.warning(
                f"⚠️ [CROSS-ASSET RANKER] {canonical_symbol} [{timeframe}] rejeitado por ROC-AUC baixo "
                f"({best_auc:.4f} < 0.5100) — modelo não salvo como 'latest'."
            )
        else:
            old_meta = storage.load_metadata(canonical_symbol, timeframe)
            if old_meta and old_meta.get("feature_cols") != feature_cols:
                storage.archive_incompatible_models(canonical_symbol, timeframe)
                next_ver = storage.next_version(canonical_symbol, timeframe)
            saved_path = storage.save_model(
                best_model,
                next_ver,
                best_entry["precision_buy"],
                feature_cols,
                canonical_symbol,
                timeframe,
                extra_meta={
                    "validation": getattr(best_model, "validation_metrics_", best_entry),
                    "cross_asset_class": cls_u,
                    "cross_asset_symbols": used_symbols,
                },
            )
            logger.info(
                f"🏆 [CROSS-ASSET RANKER] {canonical_symbol} [{timeframe}] v{next_ver} "
                f"({best_entry['model_type'].upper()}) salvo com {len(dataset)} amostras "
                f"de {len(used_symbols)} ativos | PF={best_entry['profit_factor']:.2f} | "
                f"AUC={best_entry['roc_auc']:.3f} | PnL={best_entry['sim_pnl_pct']:+.2f}%"
            )

    return {
        "symbol": canonical_symbol,
        "asset_class": cls_u,
        "timeframe": timeframe,
        "symbols_used": used_symbols,
        "samples": len(dataset),
        "features_count": len(feature_cols),
        "model_version": next_ver,
        "winner": best_entry,
        "candidates": results,
        "saved_path": saved_path,
    }
