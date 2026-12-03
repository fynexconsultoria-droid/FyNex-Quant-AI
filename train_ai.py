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
    """Retorna perfil calibrado por classe de ativo: Cripto (Binance), Forex, Ações EUA (Exness) ou Commodities/Índices."""
    if forex_market.is_forex_symbol(symbol):
        inst = forex_market.MARKET_INSTRUMENTS.get(symbol.upper(), {})
        cat = str(inst.get("category", "forex")).lower()
        if cat == "forex":
            # Pares de moedas têm volatilidade 1h menor (~0.08–0.18% ATR): barreiras proporcionais ao ATR
            return StrategyProfile(
                timeframe=timeframe,
                tp_pct=0.0035,
                sl_pct=0.0024,
                horizon_candles=18 if timeframe == "1h" else 20,
                confidence=0.55,
                retrain_every=6,
                use_atr_barriers=True,
                atr_tp_mult=2.0,
                atr_sl_mult=1.4,
                min_tp_pct=0.0020,
                max_tp_pct=0.0120,
                min_sl_pct=0.0014,
                max_sl_pct=0.0080,
            )
        if cat == "stocks":
            # Ações EUA (CFDs Exness): perfis calibrados para Swing Trade (1d/4h) e Intraday (1h)
            if timeframe == "1d":
                return StrategyProfile(
                    timeframe="1d",
                    tp_pct=0.0450,
                    sl_pct=0.0260,
                    horizon_candles=10,
                    confidence=0.56,
                    retrain_every=3,
                    use_atr_barriers=True,
                    atr_tp_mult=2.2,
                    atr_sl_mult=1.4,
                    min_tp_pct=0.0200,
                    max_tp_pct=0.0900,
                    min_sl_pct=0.0120,
                    max_sl_pct=0.0450,
                )
            if timeframe == "4h":
                return StrategyProfile(
                    timeframe="4h",
                    tp_pct=0.0240,
                    sl_pct=0.0150,
                    horizon_candles=12,
                    confidence=0.56,
                    retrain_every=4,
                    use_atr_barriers=True,
                    atr_tp_mult=2.1,
                    atr_sl_mult=1.4,
                    min_tp_pct=0.0100,
                    max_tp_pct=0.0500,
                    min_sl_pct=0.0070,
                    max_sl_pct=0.0280,
                )
            return StrategyProfile(
                timeframe=timeframe,
                tp_pct=0.0140,
                sl_pct=0.0090,
                horizon_candles=14,
                confidence=0.56,
                retrain_every=6,
                use_atr_barriers=True,
                atr_tp_mult=2.0,
                atr_sl_mult=1.35,
                min_tp_pct=0.0060,
                max_tp_pct=0.0320,
                min_sl_pct=0.0040,
                max_sl_pct=0.0180,
            )
        # Metais, Energia & Índices (XAU/USD, OIL/USD, US500/USD, etc.)
        return StrategyProfile(
            timeframe=timeframe,
            tp_pct=0.0075,
            sl_pct=0.0050,
            horizon_candles=18 if timeframe == "1h" else 20,
            confidence=0.56,
            retrain_every=6,
            use_atr_barriers=True,
            atr_tp_mult=2.2,
            atr_sl_mult=1.5,
            min_tp_pct=0.0040,
            max_tp_pct=0.0220,
            min_sl_pct=0.0028,
            max_sl_pct=0.0130,
        )
    return get_strategy_profile(timeframe)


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
    candidates: Tuple[str, ...] = ("rf", "et", "hgb", "ensemble"),
    models_dir: str = DEFAULT_MODELS_DIR,
    save_winner: bool = True,
    progress_cb: Optional[Any] = None,
    db_path: Optional[str] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Treina cada arquitetura candidata sobre o mesmo dataset contíguo (Triple Barrier + purge
    + ponderação temporal + otimização de limiar), seleciona a de melhor desempenho fora da
    amostra (PnL simulado + Profit Factor + precisão de compra) e salva o vencedor em `models/`.
    """
    is_fx = forex_market.is_forex_symbol(symbol)
    profile = _resolve_training_profile(symbol, timeframe)
    clean_df = prepare_training_history(df.copy(), timeframe, allow_weekend_gaps=is_fx)
    if len(clean_df) < 120 and len(df) >= 120:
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

    dataset = create_target_for_profile(feat_df, profile, mode="triple_barrier")

    storage = ModelPersistence(models_dir=models_dir)
    next_ver = storage.next_version(symbol, timeframe)
    hard_weights = error_learning.compute_hard_example_multipliers(
        dataset, db_path=db_path, symbol=symbol, timeframe=timeframe
    )

    results: List[Dict[str, Any]] = []
    best_model: Optional[Any] = None
    best_score: Tuple[int, float, float, float, float, float] = (-2, -1e9, -1e9, -1e9, -1e9, -1e9)
    best_entry: Optional[Dict[str, Any]] = None

    total_cands = max(1, len(candidates))
    fee_pct, slippage_pct = _resolve_transaction_costs(symbol)
    for idx, model_type in enumerate(candidates, start=1):
        if callable(progress_cb):
            progress_cb(f"Treinando arquitetura {model_type.upper()} ({idx}/{total_cands})...", 35 + int(idx / total_cands * 55))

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
            "model_type": model_type,
            "precision_buy": float(m.get("precision_buy", prec_buy)),
            "sim_pnl_pct": float(m.get("sim_pnl_pct", 0.0)),
            "profit_factor": float(m.get("profit_factor", 0.0)),
            "expectancy_pct": float(m.get("expectancy_pct", 0.0)),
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

        # Critério quantitativo conservador (com custos reais por classe de ativo):
        # Tier 3: lucrativo com amostra sólida (>= 5 sinais)
        # Tier 2: lucrativo seletivo (1–4 sinais)
        # Tier 1: neutro/seletivo (0 sinais — melhor que sangrar prejuízo)
        # Tier 0: negativo com sinais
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
            entry["sim_pnl_pct"],
            entry["profit_factor"],
            entry["roc_auc"],
            entry["precision_buy"],
            -entry["brier_score"],
        )
        if best_entry is None or score > best_score:
            best_score = score
            best_model = model
            best_entry = entry

    saved_path = None
    if save_winner and best_model is not None and best_entry is not None:
        # Arquiva modelos antigos caso o schema de features tenha mudado
        old_meta = storage.load_metadata(symbol, timeframe)
        if old_meta and old_meta.get("feature_cols") != feature_cols:
            storage.archive_incompatible_models(symbol, timeframe)
            next_ver = storage.next_version(symbol, timeframe)

        saved_path = storage.save_model(
            best_model,
            next_ver,
            best_entry["precision_buy"],
            feature_cols,
            symbol,
            timeframe,
            extra_meta={"validation": getattr(best_model, "validation_metrics_", best_entry)},
        )

    return {
        "symbol": symbol,
        "timeframe": timeframe,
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


def main() -> None:
    setup_logging(console=True)

    parser = argparse.ArgumentParser(description="Treinamento Histórico Profundo da IA FyNex (Cripto, Forex & Ações Exness)")
    parser.add_argument("--symbol", type=str, default="BTC/USDT", help="Par negociado (ex: BTC/USDT, AAPL/USD, NVDA/USD, EUR/USD)")
    parser.add_argument("--all-forex", action="store_true", help="Baixa histórico e treina ML para todos os pares Forex/Commodities/Índices")
    parser.add_argument("--all-stocks", action="store_true", help="Baixa histórico e treina ML para todas as Ações EUA (Exness) em 1h e 1d")
    parser.add_argument("--all-opportunities", action="store_true", help="Treina e ranqueia todos os ativos de maior potencial (Commodities, Índices, Ações EUA e BTC)")
    parser.add_argument("--train-cross-asset", action="store_true", help="Treina modelos Cross-Asset Ranker (CROSS/STOCKS e CROSS/MACRO) sobre o painel consolidado")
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
    parser.add_argument("--db-path", type=str, default=DEFAULT_DB_PATH, help="Caminho do banco SQLite")
    args = parser.parse_args()

    if args.train_cross_asset:
        from core.ml.cross_asset import train_cross_asset_ranker

        db = TradingDatabase(db_path=args.db_path)
        print("=" * 84)
        print(f"  FyNex Quant AI - Treinamento Cross-Asset Opportunity Rankers ({args.timeframe})")
        print("=" * 84)
        for cls_name in ("stocks", "macro"):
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
    print(f"[2/2] Treinando e comparando arquiteturas (RF vs ExtraTrees vs HistGradientBoosting vs Ensemble)...")

    summary = train_and_select_best_model(df, symbol=args.symbol, timeframe=args.timeframe, db_path=args.db_path)

    print("\nResultados na Validação Walk-Forward (com purge e taxas):")
    for c in summary["candidates"]:
        mark = " <-- CAMPEÃO" if summary["winner"] and c["model_type"] == summary["winner"]["model_type"] else ""
        print(
            f"  - {c['model_type'].upper():<8s} | Prec.Compra: {c['precision_buy']*100:5.1f}% "
            f"({c['buy_signals']:3d} sinais) | PnL Sim: {c['sim_pnl_pct']:+6.2f}% | "
            f"Brier: {c['brier_score']:.4f}{mark}"
        )
    print(f"\nModelo salvo em: {summary['saved_path']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
