"""
Treinamento Histórico Profundo da IA (FyNex Quant AI)
=====================================================
Baixa histórico longo de candles contíguos via Yahoo Finance / Exness MT5 (ex.: 3.000 a 5.000 candles),
salva no SQLite, compara arquiteturas (`rf`, `hgb`, `ensemble`) via validação
walk-forward com purge (Triple Barrier) e promove o melhor modelo para `models/`.

Uso:
    python train_ai.py --timeframe 5m --candles 5000
    python train_ai.py --timeframe 15m --candles 6000 --symbol BTC/USDT
    python train_ai.py --timeframe 1m --offline
"""

import argparse
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from core import error_learning, forex_market
from core.database import TradingDatabase
from core.logging_setup import DEFAULT_DB_PATH, DEFAULT_MODELS_DIR, setup_logging
from core.market_data import prepare_training_history
from core.ml import (
    InsufficientLabelsError,
    ModelPersistence,
    build_features,
    train_model,
)
from strategy_config import DEFAULT_TIMEFRAME, PAPER_FEE_PCT, PAPER_SLIPPAGE_PCT, StrategyProfile, get_strategy_profile


def _resolve_transaction_costs(symbol: str) -> Tuple[float, float]:
    """Retorna `(fee_pct, slippage_pct)` realista por classe de ativo (evita aplicar taxa Spot 0.24% em Forex/Ações)."""
    if forex_market.is_forex_symbol(symbol):
        inst = forex_market.MARKET_INSTRUMENTS.get(symbol.upper(), {})
        cat = str(inst.get("category", "forex")).lower()
        if cat == "forex":
            # Spread típico XTB/Exness em Forex major/minor: ~0.012% por lado (0.024% ida/volta)
            return 0.0, 0.00012
        if cat == "stocks":
            # CFDs de Ações EUA na Exness: spread típico ~0.05% por lado (~0.10% ida/volta)
            return 0.0, 0.0005
        # Metais, Energia & Índices (XAU/USD, OIL/USD, US500/USD): ~0.025% por lado (0.05% ida/volta)
        return 0.0, 0.00025
    return PAPER_FEE_PCT, PAPER_SLIPPAGE_PCT


def _resolve_training_profile(symbol: str, timeframe: str) -> StrategyProfile:
    """
    Perfis quantitativos v2 calibrados estritamente para Swing 4h–2d (`4h` = 12 candles / 48h, `1d` = 2 candles / 48h)
    por classe de ativo: Forex, Ações EUA, Commodities/Índices e Cripto.
    """
    tf = str(timeframe or DEFAULT_TIMEFRAME).strip().lower()
    if forex_market.is_forex_symbol(symbol):
        inst = forex_market.MARKET_INSTRUMENTS.get(symbol.upper(), {})
        cat = str(inst.get("category", "forex")).lower()
        if cat == "forex":
            if tf == "1d":
                return StrategyProfile(
                    timeframe="1d",
                    tp_pct=0.0140,
                    sl_pct=0.0085,
                    horizon_candles=2,
                    confidence=0.56,
                    retrain_every=3,
                    use_atr_barriers=True,
                    atr_tp_mult=1.9,
                    atr_sl_mult=1.25,
                    min_tp_pct=0.0070,
                    max_tp_pct=0.0300,
                    min_sl_pct=0.0045,
                    max_sl_pct=0.0180,
                )
            return StrategyProfile(
                timeframe=tf,
                tp_pct=0.0090,
                sl_pct=0.0055,
                horizon_candles=12,
                confidence=0.56,
                retrain_every=6,
                use_atr_barriers=True,
                atr_tp_mult=2.0,
                atr_sl_mult=1.35,
                min_tp_pct=0.0045,
                max_tp_pct=0.0220,
                min_sl_pct=0.0030,
                max_sl_pct=0.0130,
            )
        if cat == "stocks":
            if tf == "1d":
                return StrategyProfile(
                    timeframe="1d",
                    tp_pct=0.0320,
                    sl_pct=0.0185,
                    horizon_candles=2,
                    confidence=0.56,
                    retrain_every=3,
                    use_atr_barriers=True,
                    atr_tp_mult=1.9,
                    atr_sl_mult=1.25,
                    min_tp_pct=0.0140,
                    max_tp_pct=0.0650,
                    min_sl_pct=0.0085,
                    max_sl_pct=0.0350,
                )
            if tf == "4h":
                return StrategyProfile(
                    timeframe="4h",
                    tp_pct=0.0240,
                    sl_pct=0.0145,
                    horizon_candles=12,
                    confidence=0.56,
                    retrain_every=4,
                    use_atr_barriers=True,
                    atr_tp_mult=2.0,
                    atr_sl_mult=1.35,
                    min_tp_pct=0.0110,
                    max_tp_pct=0.0550,
                    min_sl_pct=0.0070,
                    max_sl_pct=0.0300,
                )
            return StrategyProfile(
                timeframe=tf,
                tp_pct=0.0180,
                sl_pct=0.0110,
                horizon_candles=12,
                confidence=0.56,
                retrain_every=4,
                use_atr_barriers=True,
                atr_tp_mult=1.9,
                atr_sl_mult=1.30,
                min_tp_pct=0.0090,
                max_tp_pct=0.0400,
                min_sl_pct=0.0055,
                max_sl_pct=0.0220,
            )
        # Metais, Energia & Índices (XAU/USD, OIL/USD, US500/USD, US100/USD) — calibrados para volatilidade REAL de 4h/1d!
        if tf == "1d":
            return StrategyProfile(
                timeframe="1d",
                tp_pct=0.0280,
                sl_pct=0.0165,
                horizon_candles=2,
                confidence=0.56,
                retrain_every=3,
                use_atr_barriers=True,
                atr_tp_mult=1.9,
                atr_sl_mult=1.25,
                min_tp_pct=0.0120,
                max_tp_pct=0.0600,
                min_sl_pct=0.0075,
                max_sl_pct=0.0350,
            )
        return StrategyProfile(
            timeframe=tf,
            tp_pct=0.0200,
            sl_pct=0.0120,
            horizon_candles=12,
            confidence=0.56,
            retrain_every=6,
            use_atr_barriers=True,
            atr_tp_mult=2.1,
            atr_sl_mult=1.35,
            min_tp_pct=0.0090,
            max_tp_pct=0.0450,
            min_sl_pct=0.0055,
            max_sl_pct=0.0250,
        )
    return get_strategy_profile(tf)


def download_deep_history(
    db: TradingDatabase,
    symbol: str = "AAPL/USD",
    timeframe: str = DEFAULT_TIMEFRAME,
    target_candles: int = 5000,
    prefer_mt5: bool = True,
) -> int:
    """
    Baixa histórico longo de velas fechadas e salva no SQLite.
    Quando `prefer_mt5=True` e o MetaTrader 5 Exness está conectado, prioriza
    velas reais direto da corretora (incluindo `spread` real); caso contrário, usa Yahoo Finance.
    """
    df = pd.DataFrame()
    if prefer_mt5 and symbol.upper() not in ("DXY/USD", "VIX/USD", "US10Y/USD"):
        try:
            from core import mt5 as mt5_broker

            mt5_df = mt5_broker.fetch_mt5_history_df(
                symbol=symbol,
                timeframe=timeframe,
                target_candles=target_candles,
            )
            if mt5_df is not None and len(mt5_df) >= 120:
                df = mt5_df
        except Exception:
            df = pd.DataFrame()
    if df.empty:
        df = forex_market.fetch_forex_history(symbol=symbol, timeframe=timeframe, target_candles=target_candles)
    if df.empty:
        return 0
    return db.save_candles(symbol, timeframe, df, drop_last_open=False)


def train_and_select_best_model(
    df: pd.DataFrame,
    symbol: str = "BTC/USDT",
    timeframe: str = DEFAULT_TIMEFRAME,
    candidates: Tuple[str, ...] = ("rf", "et", "hgb", "logit", "stack"),
    models_dir: str = DEFAULT_MODELS_DIR,
    save_winner: bool = True,
    progress_cb: Optional[Any] = None,
    db_path: Optional[str] = DEFAULT_DB_PATH,
    side: str = "LONG",
) -> Dict[str, Any]:
    """
    Motor de Treinamento ML v2 (`v2_quant_stack`):
    Compara 5 arquiteturas heterogêneas (`rf`, `et`, `hgb`, `logit`, `stack`) sobre 45 features
    causais + Triple Barrier custo-consciente + Unicidade López de Prado + Purged Walk-Forward
    com Embargo (5 folds), selecionando o campeão por Sharpe, PnL líquido, PF e ROC-AUC.
    """
    is_fx = forex_market.is_forex_symbol(symbol)
    profile = _resolve_training_profile(symbol, timeframe)
    fee_pct, slippage_pct = _resolve_transaction_costs(symbol)
    cost_buf = 2.0 * (fee_pct + slippage_pct)
    clean_df = prepare_training_history(df.copy(), timeframe, allow_weekend_gaps=is_fx)
    min_contiguous = max(120, min(600, int(len(df) * 0.5)))
    if len(clean_df) < min_contiguous and len(df) >= 120:
        clean_df = prepare_training_history(df.copy(), timeframe, allow_weekend_gaps=True)
    if len(clean_df) < 120:
        raise InsufficientLabelsError(
            f"Histórico insuficiente para treino ({len(clean_df)} candles < 120)."
        )

    bench_dfs = None
    if db_path:
        try:
            from core.ml.intermarket_features import load_intermarket_benchmarks

            bench_dfs = load_intermarket_benchmarks(
                TradingDatabase(db_path=db_path),
                timeframe=timeframe,
                limit=max(len(clean_df), 4000),
            )
            if not bench_dfs:
                bench_dfs = None
        except Exception:
            bench_dfs = None

    feat_df, feature_cols = build_features(clean_df, benchmark_dfs=bench_dfs)
    from core.ml.labeling import create_target_for_profile

    side_u = "SHORT" if str(side or "LONG").strip().upper() == "SHORT" else "LONG"
    storage_tf = f"{timeframe}_short" if side_u == "SHORT" else timeframe

    dataset = create_target_for_profile(
        feat_df,
        profile,
        mode="triple_barrier",
        cost_buffer_pct=cost_buf,
        side=side_u,
    )

    storage = ModelPersistence(models_dir=models_dir)
    next_ver = storage.next_version(symbol, storage_tf)
    hard_weights = error_learning.compute_hard_example_multipliers(
        dataset, db_path=db_path, symbol=symbol, timeframe=timeframe
    )

    results: List[Dict[str, Any]] = []
    best_model: Optional[Any] = None
    best_score: Tuple[int, float, float, float, float, float] = (-2, -1e9, -1e9, -1e9, -1e9, -1e9)
    best_entry: Optional[Dict[str, Any]] = None

    total_cands = max(1, len(candidates))
    for idx, model_type in enumerate(candidates, start=1):
        if callable(progress_cb):
            progress_cb(f"Treinando ML v2 {model_type.upper()} ({idx}/{total_cands})...", 35 + int(idx / total_cands * 55))

        model, prec_buy = train_model(
            dataset,
            feature_cols,
            model_version=next_ver,
            horizon_candles=profile.horizon_candles,
            tp_pct=profile.tp_pct,
            sl_pct=profile.sl_pct,
            confidence_threshold=profile.confidence,
            model_type=model_type,
            extra_sample_weights=hard_weights,
            fee_pct=fee_pct,
            slippage_pct=slippage_pct,
        )
        m = getattr(model, "validation_metrics_", {})
        entry = {
            "engine_version": str(m.get("engine_version", "v2_quant_stack")),
            "model_type": model_type,
            "calibrator": str(m.get("calibrator", "none")),
            "precision_buy": float(m.get("precision_buy", prec_buy)),
            "sim_pnl_pct": float(m.get("sim_pnl_pct", 0.0)),
            "profit_factor": float(m.get("profit_factor", 0.0)),
            "expectancy_pct": float(m.get("expectancy_pct", 0.0)),
            "sharpe_ratio": float(m.get("sharpe_ratio", 0.0)),
            "max_drawdown_pct": float(m.get("max_drawdown_pct", 0.0)),
            "roc_auc": float(m.get("roc_auc", 0.5)),
            "optimal_threshold": float(m.get("optimal_threshold", profile.confidence)),
            "optimal_sim_pnl_pct": float(m.get("optimal_sim_pnl_pct", m.get("sim_pnl_pct", 0.0))),
            "top_features": m.get("top_features", []),
            "brier_score": float(m.get("brier_score", 0.25)),
            "accuracy": float(m.get("accuracy", 0.5)),
            "buy_signals": int(m.get("buy_signals", 0)),
            "samples": int(m.get("samples", len(dataset))),
        }
        results.append(entry)

        if entry["buy_signals"] >= 5 and entry["sim_pnl_pct"] > 0:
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
        # Arquiva modelos antigos caso o schema de features tenha mudado
        old_meta = storage.load_metadata(symbol, storage_tf)
        if old_meta and old_meta.get("feature_cols") != feature_cols:
            storage.archive_incompatible_models(symbol, storage_tf)
            next_ver = storage.next_version(symbol, storage_tf)

        saved_path = storage.save_model(
            best_model,
            next_ver,
            best_entry["precision_buy"],
            feature_cols,
            symbol,
            storage_tf,
            extra_meta={
                "side": side_u,
                "validation": getattr(best_model, "validation_metrics_", best_entry),
            },
        )

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "storage_timeframe": storage_tf,
        "side": side_u,
        "model_version": next_ver,
        "candles_used": len(clean_df),
        "samples": len(dataset),
        "features_count": len(feature_cols),
        "winner": best_entry,
        "candidates": results,
        "saved_path": saved_path,
    }


def train_all_forex_models(
    db_path: str = DEFAULT_DB_PATH,
    timeframe: str = "4h",
    target_candles: int = 3000,
    models_dir: str = DEFAULT_MODELS_DIR,
    offline: bool = False,
    pairs: Optional[Tuple[str, ...]] = None,
) -> List[Dict[str, Any]]:
    """Baixa histórico de velas reais Forex/Commodities/Índices para o SQLite e treina ML para cada par."""
    from core import forex_ai_trader, macro_intelligence

    db = TradingDatabase(db_path=db_path)
    macro_store = macro_intelligence.MacroLearningStore(db_path=db_path)
    target_pairs = pairs or forex_ai_trader.FOREX_AI_PAIRS
    summaries: List[Dict[str, Any]] = []

    for sym in target_pairs:
        try:
            saved_c = 0
            if not offline:
                saved_c = download_deep_history(db, symbol=sym, timeframe=timeframe, target_candles=target_candles)
            df = db.get_recent_candles(sym, timeframe, limit=max(target_candles, 2000))
            if df.empty or len(df) < 120:
                summaries.append({"symbol": sym, "status": "skipped", "candles": len(df), "error": "Histórico < 120 candles"})
                continue
            summary = train_and_select_best_model(
                df,
                symbol=sym,
                timeframe=timeframe,
                models_dir=models_dir,
                save_winner=True,
                db_path=db_path,
            )
            winner = summary.get("winner") or {}
            try:
                macro_store.record_learning_cycle(
                    symbol=sym,
                    timeframe=timeframe,
                    model_version=int(summary.get("model_version", 1)),
                    model_type=str(winner.get("model_type", "ensemble")),
                    metrics=winner,
                    macro_score=0.0,
                    promoted=True,
                    notes=f"Treino ML Forex/XTB ({summary['candles_used']} candles no SQLite)",
                )
            except Exception:
                pass
            summaries.append({
                "symbol": sym,
                "status": "trained",
                "saved_candles": saved_c,
                "candles_used": summary["candles_used"],
                "model_version": summary["model_version"],
                "winner": winner,
                "saved_path": summary["saved_path"],
            })
        except Exception as exc:
            summaries.append({"symbol": sym, "status": "error", "error": str(exc)})
    return summaries


def train_all_stock_models(
    db_path: str = DEFAULT_DB_PATH,
    timeframes: Tuple[str, ...] = ("4h", "1d"),
    target_candles: int = 3000,
    models_dir: str = DEFAULT_MODELS_DIR,
    offline: bool = False,
    symbols: Optional[Tuple[str, ...]] = None,
) -> List[Dict[str, Any]]:
    """Baixa histórico real das Ações EUA (Exness) para o SQLite e treina ML em 1h (Intraday) e 1d (Swing Trade)."""
    from core import macro_intelligence, stock_ai_trader

    db = TradingDatabase(db_path=db_path)
    macro_store = macro_intelligence.MacroLearningStore(db_path=db_path)
    target_symbols = symbols or stock_ai_trader.EXNESS_STOCK_SYMBOLS
    summaries: List[Dict[str, Any]] = []

    for tf in timeframes:
        for sym in target_symbols:
            try:
                saved_c = 0
                if not offline:
                    saved_c = download_deep_history(db, symbol=sym, timeframe=tf, target_candles=target_candles)
                df = db.get_recent_candles(sym, tf, limit=max(target_candles, 2000))
                if df.empty or len(df) < 120:
                    summaries.append({
                        "symbol": sym,
                        "timeframe": tf,
                        "status": "skipped",
                        "candles": len(df),
                        "error": "Histórico < 120 candles",
                    })
                    continue
                summary = train_and_select_best_model(
                    df,
                    symbol=sym,
                    timeframe=tf,
                    models_dir=models_dir,
                    save_winner=True,
                    db_path=db_path,
                )
                winner = summary.get("winner") or {}
                try:
                    macro_store.record_learning_cycle(
                        symbol=sym,
                        timeframe=tf,
                        model_version=int(summary.get("model_version", 1)),
                        model_type=str(winner.get("model_type", "ensemble")),
                        metrics=winner,
                        macro_score=0.0,
                        promoted=True,
                        notes=f"Treino ML Ações Exness {tf} ({summary['candles_used']} candles no SQLite)",
                    )
                except Exception:
                    pass
                summaries.append({
                    "symbol": sym,
                    "timeframe": tf,
                    "status": "trained",
                    "saved_candles": saved_c,
                    "candles_used": summary["candles_used"],
                    "model_version": summary["model_version"],
                    "winner": winner,
                    "saved_path": summary["saved_path"],
                })
            except Exception as exc:
                summaries.append({"symbol": sym, "timeframe": tf, "status": "error", "error": str(exc)})
    return summaries


def train_all_opportunity_models(
    db_path: str = DEFAULT_DB_PATH,
    timeframe: str = "4h",
    target_candles: int = 3000,
    models_dir: str = DEFAULT_MODELS_DIR,
    offline: bool = False,
    include_stocks_daily: bool = True,
    include_forex: bool = False,
) -> List[Dict[str, Any]]:
    """
    Treina modelos ML focados nos ativos de maior potencial (Commodities, Índices,
    Ações EUA Exness e Cripto líder) e retorna ranking ordenado por qualidade OOS.
    """
    from core import forex_ai_trader, stock_ai_trader

    macro_priority: Tuple[str, ...] = tuple(
        sym for sym in forex_ai_trader.FOREX_AI_PAIRS
        if include_forex or str(forex_market.MARKET_INSTRUMENTS.get(sym, {}).get("category", "")).lower() != "forex"
    )
    all_results: List[Dict[str, Any]] = []
    macro_res = train_all_forex_models(
        db_path=db_path,
        timeframe=timeframe,
        target_candles=target_candles,
        models_dir=models_dir,
        offline=offline,
        pairs=macro_priority,
    )
    for item in macro_res:
        item.setdefault("timeframe", timeframe)
        all_results.append(item)

    stock_tfs: Tuple[str, ...] = ("1h", "1d") if include_stocks_daily else (timeframe,)
    stock_res = train_all_stock_models(
        db_path=db_path,
        timeframes=stock_tfs,
        target_candles=target_candles,
        models_dir=models_dir,
        offline=offline,
        symbols=stock_ai_trader.EXNESS_STOCK_SYMBOLS,
    )
    all_results.extend(stock_res)

    db = TradingDatabase(db_path=db_path)
    for crypto_sym in ("BTC/USDT",):
        try:
            saved_c = 0
            if not offline:
                saved_c = download_deep_history(db, symbol=crypto_sym, timeframe=timeframe, target_candles=target_candles)
            df = db.get_recent_candles(crypto_sym, timeframe, limit=max(target_candles, 2000))
            if df.empty or len(df) < 120:
                all_results.append({
                    "symbol": crypto_sym,
                    "timeframe": timeframe,
                    "status": "skipped",
                    "candles": len(df),
                    "error": "Histórico < 120 candles",
                })
                continue
            summary = train_and_select_best_model(
                df,
                symbol=crypto_sym,
                timeframe=timeframe,
                models_dir=models_dir,
                save_winner=True,
                db_path=db_path,
            )
            all_results.append({
                "symbol": crypto_sym,
                "timeframe": timeframe,
                "status": "trained",
                "saved_candles": saved_c,
                "candles_used": summary["candles_used"],
                "model_version": summary["model_version"],
                "winner": summary.get("winner") or {},
                "saved_path": summary["saved_path"],
            })
        except Exception as exc:
            all_results.append({"symbol": crypto_sym, "timeframe": timeframe, "status": "error", "error": str(exc)})

    def _rank_key(item: Dict[str, Any]) -> Tuple[int, float, float, float]:
        if item.get("status") != "trained":
            return (-1, -1e9, -1e9, -1e9)
        w = item.get("winner") or {}
        pnl = float(w.get("sim_pnl_pct", 0.0) or 0.0)
        pf = float(w.get("profit_factor", 0.0) or 0.0)
        auc = float(w.get("roc_auc", 0.5) or 0.5)
        sig = int(w.get("buy_signals", 0) or 0)
        validated = 1 if (sig >= 5 and pnl > 0.0 and pf >= 1.15 and auc >= 0.52) else 0
        return (validated, pnl, pf, auc)

    all_results.sort(key=_rank_key, reverse=True)
    return all_results


def archive_legacy_v1_models(models_dir: str = DEFAULT_MODELS_DIR) -> int:
    """Move todos os modelos legados (v1) para `models/archive/legacy_v1/` mantendo o diretório limpo para a safra v2."""
    import glob
    import os
    import shutil

    dst = os.path.join(models_dir, "archive", "legacy_v1")
    os.makedirs(dst, exist_ok=True)
    moved = 0
    for pattern in ("model_*.joblib", "metadata_*.json", "champion_*.json"):
        for path in glob.glob(os.path.join(models_dir, pattern)):
            if os.path.isfile(path):
                shutil.move(path, os.path.join(dst, os.path.basename(path)))
                moved += 1
    return moved


def rebuild_all_models_v2(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    archive_old: bool = True,
    per_symbol_limit: int = 3500,
) -> Dict[str, Any]:
    """
    Reconstrói DO ZERO toda a inteligência ML v2 (`v2_quant_stack`, 45 features causais,
    Stacking Cronológico Purgado + Calibração Híbrida) usando 100% da base histórica
    acumulada no `trading_data.db` (372k+ velas 4h/1d):
    1. Arquiva modelos v1 antigos em `models/archive/legacy_v1/`
    2. Treina Cross-Asset Rankers v2: `CROSS/STOCKS [4h/1d]`, `CROSS/MACRO [4h/1d]`, `CROSS/CRYPTO [4h]`
    3. Treina Líderes Especialistas v2 (`4h`)
    """
    from core.ml.cross_asset import train_cross_asset_ranker

    archived_count = archive_legacy_v1_models(models_dir=models_dir) if archive_old else 0
    db = TradingDatabase(db_path=db_path)

    cross_results: List[Dict[str, Any]] = []
    for cls_name, tf in (("stocks", "4h"), ("stocks", "1d"), ("macro", "4h"), ("macro", "1d"), ("crypto", "4h")):
        try:
            res = train_cross_asset_ranker(
                db,
                asset_class=cls_name,
                timeframe=tf,
                per_symbol_limit=per_symbol_limit,
                models_dir=models_dir,
                save_winner=True,
            )
            cross_results.append({"status": "trained", **res})
        except Exception as exc:
            cross_results.append({"status": "error", "symbol": f"CROSS/{cls_name.upper()}", "timeframe": tf, "error": str(exc)})

    leader_symbols = (
        "GOOGL/USD",
        "AAPL/USD",
        "MA/USD",
        "NVDA/USD",
        "TSLA/USD",
        "MSFT/USD",
        "AMZN/USD",
        "OIL/USD",
        "XAU/USD",
        "US500/USD",
        "US100/USD",
        "BTC/USDT",
    )
    leader_results: List[Dict[str, Any]] = []
    for sym in leader_symbols:
        try:
            df = db.get_recent_candles(sym, "4h", limit=per_symbol_limit)
            if df is None or len(df) < 120:
                leader_results.append({"status": "skipped", "symbol": sym, "timeframe": "4h", "error": "histórico < 120"})
                continue
            summ = train_and_select_best_model(
                df,
                symbol=sym,
                timeframe="4h",
                models_dir=models_dir,
                save_winner=True,
                db_path=db_path,
            )
            leader_results.append({"status": "trained", **summ})
        except Exception as exc:
            leader_results.append({"status": "error", "symbol": sym, "timeframe": "4h", "error": str(exc)})

    return {
        "engine_version": "v2_quant_stack",
        "archived_legacy_files": archived_count,
        "cross_rankers": cross_results,
        "leaders": leader_results,
    }


def main() -> None:
    setup_logging(console=True)

    parser = argparse.ArgumentParser(description="Motor de Treinamento Quantitativo ML v2 — FyNex Quant AI (Swing 4h–2d)")
    parser.add_argument("--symbol", type=str, default="BTC/USDT", help="Par negociado (ex: BTC/USDT, AAPL/USD, NVDA/USD, EUR/USD)")
    parser.add_argument("--rebuild-v2", action="store_true", help="Arquiva modelos v1 antigos e treina TODA a nova suíte ML v2 (4h/1d) usando a base SQLite existente")
    parser.add_argument("--all-forex", action="store_true", help="Baixa histórico e treina ML v2 para todos os pares Forex/Commodities/Índices")
    parser.add_argument("--all-stocks", action="store_true", help="Baixa histórico e treina ML v2 para todas as Ações EUA (Exness) em 4h e 1d")
    parser.add_argument("--all-opportunities", action="store_true", help="Treina e ranqueia todos os ativos de maior potencial (Commodities, Índices, Ações EUA e BTC)")
    parser.add_argument("--train-cross-asset", action="store_true", help="Treina modelos Cross-Asset Ranker v2 (CROSS/STOCKS, CROSS/MACRO e CROSS/CRYPTO)")
    parser.add_argument("--include-forex", action="store_true", help="Inclui pares Forex no modo --all-opportunities")
    parser.add_argument(
        "--timeframe",
        type=str,
        default=DEFAULT_TIMEFRAME,
        choices=["1m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"],
        help=f"Timeframe para treino (padrão: {DEFAULT_TIMEFRAME})",
    )
    parser.add_argument("--candles", type=int, default=5000, help="Quantidade de candles históricos a baixar (padrão: 5000)")
    parser.add_argument("--offline", action="store_true", help="Usa apenas os candles já salvos no SQLite (sem baixar da rede)")
    parser.add_argument("--side", type=str, default="long", choices=["long", "short", "both"], help="Direção do classificador (long, short ou both)")
    parser.add_argument("--db-path", type=str, default=DEFAULT_DB_PATH, help="Caminho do banco SQLite")
    args = parser.parse_args()

    if args.rebuild_v2:
        print("=" * 92)
        print("  FyNex Quant AI — RECONSTRUÇÃO COMPLETA ML v2 (v2_quant_stack • 45 Features • Swing 4h–2d)")
        print("=" * 92)
        rep = rebuild_all_models_v2(db_path=args.db_path, per_symbol_limit=args.candles)
        print(f"📦 Modelos v1 arquivados em models/archive/legacy_v1/: {rep['archived_legacy_files']}")
        print("\n[1/2] Cross-Asset Rankers v2:")
        for r in rep["cross_rankers"]:
            if r["status"] == "trained":
                w = r["winner"] or {}
                print(
                    f"  🏆 {r['symbol']:<13s} [{r['timeframe']}] v{r['model_version']} {str(w.get('model_type','?')).upper():<6s} ({w.get('calibrator','?')}) | "
                    f"Amostras: {r['samples']:5d} | Prec: {w.get('precision_buy',0)*100:5.1f}% ({w.get('buy_signals',0):3d}) | "
                    f"PF: {w.get('profit_factor',0):.2f} | Sharpe: {w.get('sharpe_ratio',0):+.2f} | AUC: {w.get('roc_auc',0):.3f} | PnL: {w.get('sim_pnl_pct',0):+6.2f}%"
                )
            else:
                print(f"  ⚠️ {r['symbol']:<13s} [{r['timeframe']}] -> {r.get('error')}")
        print("\n[2/2] Especialistas Líderes v2 (4h):")
        for r in rep["leaders"]:
            if r["status"] == "trained":
                w = r["winner"] or {}
                print(
                    f"  ✅ {r['symbol']:<13s} [{r['timeframe']}] v{r['model_version']} {str(w.get('model_type','?')).upper():<6s} ({w.get('calibrator','?')}) | "
                    f"Amostras: {r['samples']:5d} | Prec: {w.get('precision_buy',0)*100:5.1f}% ({w.get('buy_signals',0):3d}) | "
                    f"PF: {w.get('profit_factor',0):.2f} | Sharpe: {w.get('sharpe_ratio',0):+.2f} | AUC: {w.get('roc_auc',0):.3f} | PnL: {w.get('sim_pnl_pct',0):+6.2f}%"
                )
            else:
                print(f"  ⚠️ {r['symbol']:<13s} [{r['timeframe']}] -> {r.get('error')}")
        print("=" * 92)
        return

    if args.train_cross_asset:
        from core.ml.cross_asset import train_cross_asset_ranker

        db = TradingDatabase(db_path=args.db_path)
        print("=" * 84)
        print(f"  FyNex Quant AI - Treinamento Cross-Asset Rankers v2 ({args.timeframe})")
        print("=" * 84)
        for cls_name in ("stocks", "macro", "crypto"):
            try:
                res = train_cross_asset_ranker(
                    db,
                    asset_class=cls_name,
                    timeframe=args.timeframe,
                    per_symbol_limit=args.candles,
                    save_winner=True,
                )
                w = res["winner"] or {}
                print(
                    f"  🏆 {res['symbol']:<12s} [{args.timeframe}] v{res['model_version']} {str(w.get('model_type','?')).upper():<8s} | "
                    f"Ativos: {len(res['symbols_used']):2d} | Amostras: {res['samples']:5d} | "
                    f"Prec: {w.get('precision_buy',0)*100:5.1f}% ({w.get('buy_signals',0):3d}) | "
                    f"PF: {w.get('profit_factor',0):.2f} | AUC: {w.get('roc_auc',0):.3f} | PnL: {w.get('sim_pnl_pct',0):+6.2f}%"
                )
            except Exception as exc:
                print(f"  ⚠️ CROSS/{cls_name.upper()} [{args.timeframe}]: {exc}")
        print("=" * 84)
        return

    if args.all_opportunities:
        print("=" * 84)
        print(f"  FyNex Quant AI - Treinamento Multi-Ativos Foco em Maior Potencial ({args.timeframe})")
        print("=" * 84)
        res = train_all_opportunity_models(
            db_path=args.db_path,
            timeframe=args.timeframe,
            target_candles=args.candles,
            offline=args.offline,
            include_forex=args.include_forex,
        )
        for item in res:
            if item["status"] == "trained":
                w = item["winner"]
                valid = (
                    int(w.get("buy_signals", 0)) >= 5
                    and float(w.get("sim_pnl_pct", 0.0)) > 0.0
                    and float(w.get("profit_factor", 0.0)) >= 1.15
                    and float(w.get("roc_auc", 0.5)) >= 0.52
                )
                badge = "🏆" if valid else "✅"
                print(
                    f"  {badge} {item['symbol']:<11s} [{item.get('timeframe', args.timeframe)}] | v{item['model_version']} {w['model_type'].upper():<8s} | "
                    f"Candles: {item['candles_used']:4d} | Prec: {w['precision_buy']*100:5.1f}% ({w['buy_signals']:2d}) | "
                    f"PF: {w['profit_factor']:.2f} | AUC: {w['roc_auc']:.3f} | PnL: {w['sim_pnl_pct']:+6.2f}%"
                )
            else:
                print(f"  ⚠️ {item['symbol']:<11s} [{item.get('timeframe', args.timeframe)}] | {item['status']}: {item.get('error', '')}")
        print("=" * 84)
        return

    if args.all_stocks:
        tfs = (args.timeframe,) if args.timeframe in ("4h", "1d") else ("1h", "1d")
        print("=" * 72)
        print(f"  FyNex Quant AI - Treinamento ML em Lote Ações EUA Exness ({', '.join(tfs)})")
        print("=" * 72)
        res = train_all_stock_models(
            db_path=args.db_path,
            timeframes=tfs,
            target_candles=args.candles,
            offline=args.offline,
        )
        for item in res:
            if item["status"] == "trained":
                w = item["winner"]
                print(
                    f"  ✅ {item['symbol']:<10s} [{item['timeframe']}] | v{item['model_version']} {w['model_type'].upper():<8s} | "
                    f"Candles: {item['candles_used']:4d} | Prec: {w['precision_buy']*100:5.1f}% ({w['buy_signals']:2d}) | "
                    f"PF: {w['profit_factor']:.2f} | AUC: {w['roc_auc']:.3f} | PnL: {w['sim_pnl_pct']:+6.2f}%"
                )
            else:
                print(f"  ⚠️ {item['symbol']:<10s} [{item['timeframe']}] | {item['status']}: {item.get('error', '')}")
        print("=" * 72)
        return

    if args.all_forex:
        print("=" * 72)
        print(f"  FyNex Quant AI - Treinamento ML em Lote Forex/Commodities/Índices ({args.timeframe})")
        print("=" * 72)
        res = train_all_forex_models(
            db_path=args.db_path,
            timeframe=args.timeframe,
            target_candles=args.candles,
            offline=args.offline,
        )
        for item in res:
            if item["status"] == "trained":
                w = item["winner"]
                print(
                    f"  ✅ {item['symbol']:<11s} | v{item['model_version']} {w['model_type'].upper():<8s} | "
                    f"Candles: {item['candles_used']:4d} | Prec: {w['precision_buy']*100:5.1f}% ({w['buy_signals']:2d}) | "
                    f"PF: {w['profit_factor']:.2f} | AUC: {w['roc_auc']:.3f} | PnL: {w['sim_pnl_pct']:+6.2f}%"
                )
            else:
                print(f"  ⚠️ {item['symbol']:<11s} | {item['status']}: {item.get('error', '')}")
        print("=" * 72)
        return

    db = TradingDatabase(db_path=args.db_path)

    print("=" * 72)
    print(f"  FyNex Quant AI - Treinamento Histórico ({args.symbol} | {args.timeframe})")
    print("=" * 72)

    if not args.offline:
        src = "Yahoo Finance (Exness / Multi-Ativos)"
        print(f"[1/2] Baixando até {args.candles} candles de {src}...")
        saved = download_deep_history(db, symbol=args.symbol, timeframe=args.timeframe, target_candles=args.candles)
        print(f"      {saved} candles gravados/atualizados no banco.")
    else:
        print("[1/2] Modo offline: usando candles existentes no SQLite.")

    df = db.get_recent_candles(args.symbol, args.timeframe, limit=max(args.candles, 2000))
    sides_to_train = ["LONG", "SHORT"] if args.side == "both" else [args.side.upper()]
    for side_label in sides_to_train:
        print(f"[2/2] Treinando classificador {side_label} ML v2 (RF/ET/HGB/Logit/Stack)...")
        summary = train_and_select_best_model(
            df,
            symbol=args.symbol,
            timeframe=args.timeframe,
            db_path=args.db_path,
            side=side_label,
        )

        print(f"\nResultados Walk-Forward {side_label} (com purge e taxas):")
        for c in summary["candidates"]:
            mark = " <-- CAMPEÃO" if summary["winner"] and c["model_type"] == summary["winner"]["model_type"] else ""
            print(
                f"  - {c['model_type'].upper():<8s} | Precisão: {c['precision_buy']*100:5.1f}% "
                f"({c['buy_signals']:3d} sinais) | PF: {c['profit_factor']:.2f} | "
                f"AUC: {c['roc_auc']:.3f} | PnL Sim: {c['sim_pnl_pct']:+6.2f}% | "
                f"Brier: {c['brier_score']:.4f}{mark}"
            )
        print(f"\nModelo {side_label} salvo em: {summary['saved_path']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
