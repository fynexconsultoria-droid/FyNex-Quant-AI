"""
Benchmark Congelado da Suíte ML (FyNex Quant AI — Fase 0)
=========================================================
Executa avaliação CPCV purgada (com bootstrap de PF e Deflated Sharpe Ratio)
sobre os ativos prioritários no SQLite local e gera `models/benchmark_baseline.json`.

Uso:
    python evaluate_suite.py
    python evaluate_suite.py --symbols XAU/USD US500/USD OIL/USD NVDA/USD --timeframe 4h --fast
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

from core.database import TradingDatabase
from core.infra.utils import utc_now_str
from core.logging_setup import DEFAULT_DB_PATH, DEFAULT_MODELS_DIR
from core.ml.benchmark import evaluate_model_cpcv
from core.ml.features import build_features
from core.ml.intermarket_features import load_intermarket_benchmarks
from core.ml.labeling import create_target_for_profile
from core.ml.models import _build_estimator, configure_training_resources
from strategy_config import get_strategy_profile

DEFAULT_BENCHMARK_SYMBOLS: List[str] = [
    "XAU/USD",
    "US500/USD",
    "US100/USD",
    "OIL/USD",
    "BTC/USDT",
    "NVDA/USD",
    "AAPL/USD",
    "MSFT/USD",
    "AMZN/USD",
    "GOOGL/USD",
    "TSLA/USD",
]


def run_benchmark_suite(
    *,
    symbols: List[str],
    timeframe: str = "4h",
    model_type: str = "hgb",
    db_path: str = DEFAULT_DB_PATH,
    output_path: str = os.path.join(DEFAULT_MODELS_DIR, "benchmark_baseline.json"),
    fast: bool = False,
    max_threads: int = 3,
) -> Dict[str, Any]:
    configure_training_resources(max_threads=max_threads)
    db = TradingDatabase(db_path=db_path)
    profile = get_strategy_profile(timeframe)
    results: Dict[str, Any] = {}

    benchmarks = load_intermarket_benchmarks(db, timeframe)
    for sym in symbols:
        df_raw = db.get_recent_candles(sym, timeframe, limit=50000, include_spread=True)
        if df_raw is None or len(df_raw) < 400:
            results[sym] = {"status": "skipped", "reason": f"candles_insuficientes ({0 if df_raw is None else len(df_raw)})"}
            continue
        df_feat, feat_cols = build_features(df_raw, benchmark_dfs=benchmarks)
        df_lab = create_target_for_profile(df_feat, profile)
        feat_cols = [c for c in feat_cols if c in df_lab.columns]

        metrics = evaluate_model_cpcv(
            df_lab,
            feat_cols,
            lambda: _build_estimator(model_type, gap=profile.horizon_candles),
            n_groups=5 if fast else 6,
            k_test_groups=2,
            purge_bars=profile.horizon_candles,
            embargo_bars=profile.horizon_candles,
            max_splits=3 if fast else 6,
            confidence_threshold=profile.confidence,
            tp_pct=profile.tp_pct,
            sl_pct=profile.sl_pct,
            max_threads=max_threads,
        )
        metrics["status"] = "ok"
        metrics["timeframe"] = timeframe
        metrics["model_type"] = model_type
        results[sym] = metrics

    ok_items = [v for v in results.values() if v.get("status") == "ok"]
    summary = {
        "evaluated": len(ok_items),
        "passed_gate": sum(1 for v in ok_items if v.get("passed_benchmark_gate")),
        "mean_roc_auc": round(sum(v["roc_auc"] for v in ok_items) / len(ok_items), 4) if ok_items else 0.0,
        "mean_log_loss": round(sum(v["log_loss"] for v in ok_items) / len(ok_items), 4) if ok_items else 0.0,
        "mean_brier": round(sum(v["brier_score"] for v in ok_items) / len(ok_items), 4) if ok_items else 0.0,
    }
    report = {
        "generated_at": utc_now_str(),
        "timeframe": timeframe,
        "model_type": model_type,
        "fast": bool(fast),
        "summary": summary,
        "assets": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark congelado CPCV — FyNex Quant AI")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_BENCHMARK_SYMBOLS)
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--model-type", default="hgb", choices=["hgb", "rf", "et", "logit", "ensemble"])
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--output", default=os.path.join(DEFAULT_MODELS_DIR, "benchmark_baseline.json"))
    parser.add_argument("--fast", action="store_true", help="Usa 3 splits CPCV para execução rápida em CPU")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()

    report = run_benchmark_suite(
        symbols=args.symbols,
        timeframe=args.timeframe,
        model_type=args.model_type,
        db_path=args.db_path,
        output_path=args.output,
        fast=args.fast,
        max_threads=args.threads,
    )
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"Relatório salvo em: {args.output}")


if __name__ == "__main__":
    main()
