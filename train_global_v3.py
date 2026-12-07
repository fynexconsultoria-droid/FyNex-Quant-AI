"""
Treinamento & Benchmark do Modelo Global Multi-Ativo v3 (FyNex Quant AI — Fases 2 e 3)
======================================================================================
Constrói o dataset global `4h` com features v3 causais, opcionalmente otimiza LightGBM
via Optuna (CPCV purgado), avalia no benchmark CPCV global e por ativo, persiste o
artefato com SHA-256 e registra métricas em `model_registry` e `models/benchmark_global_v3.json`.

Uso:
    python train_global_v3.py
    python train_global_v3.py --tune-trials 20 --timeframe 4h
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from core.database import TradingDatabase
from core.infra.utils import utc_now_str
from core.logging_setup import DEFAULT_DB_PATH, DEFAULT_MODELS_DIR
from core.ml.benchmark import (
    bootstrap_profit_factor_ci,
    combinatorial_purged_splits,
    compute_deflated_sharpe_ratio,
    compute_trade_returns,
)
from core.ml.calibration import compute_equity_curve_stats
from core.ml.global_dataset import GLOBAL_DEFAULT_UNIVERSE, build_global_pooled_dataset
from core.ml.models import _base_lgbm, configure_training_resources
from core.ml.persistence import ModelPersistence
from core.ml.tuner import tune_lgbm_cpcv
from strategy_config import get_strategy_profile


def run_global_v3_training(
    *,
    symbols: List[str],
    timeframe: str = "4h",
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    output_path: str = os.path.join(DEFAULT_MODELS_DIR, "benchmark_global_v3.json"),
    tune_trials: int = 0,
    max_splits: int = 4,
    max_threads: int = 3,
    save_model: bool = True,
) -> Dict[str, Any]:
    configure_training_resources(max_threads=max_threads)
    db = TradingDatabase(db_path=db_path)
    profile = get_strategy_profile(timeframe)

    df_global, feat_cols, ds_meta = build_global_pooled_dataset(
        db,
        symbols=symbols,
        timeframe=timeframe,
        profile=profile,
        register_in_db=True,
    )

    n_assets = max(1, len(ds_meta["symbols"]))
    # Escala purge/embargo pelo número de ativos simultâneos no painel cronológico
    purge_rows = profile.horizon_candles * n_assets
    embargo_rows = profile.horizon_candles * n_assets

    best_params: Dict[str, Any] = {}
    tuning_info: Optional[Dict[str, Any]] = None
    if tune_trials > 0:
        tuning_info = tune_lgbm_cpcv(
            df_global,
            feat_cols,
            n_trials=tune_trials,
            n_groups=5,
            k_test_groups=2,
            purge_bars=purge_rows,
            embargo_bars=embargo_rows,
            max_splits=min(3, max_splits),
            max_threads=max_threads,
        )
        best_params = dict(tuning_info.get("best_params") or {})

    X = df_global[feat_cols].astype(np.float32)
    y = df_global["Target"].astype(int)
    w = df_global["_sample_weight"].to_numpy(dtype=np.float32)
    brets = df_global["_barrier_ret"].to_numpy(dtype=float) if "_barrier_ret" in df_global.columns else None
    bbars = df_global["_barrier_bars"].to_numpy(dtype=float) if "_barrier_bars" in df_global.columns else None
    syms_arr = df_global["_asset_symbol"].to_numpy()

    oof_y_list, oof_p_list, oof_sym_list = [], [], []
    oof_brets_list, oof_bbars_list = [], []
    splits = list(
        combinatorial_purged_splits(
            len(df_global),
            n_groups=5,
            k_test_groups=2,
            purge_bars=purge_rows,
            embargo_bars=embargo_rows,
            max_splits=max_splits,
        )
    )

    for tr_idx, te_idx in splits:
        y_tr = y.iloc[tr_idx]
        y_te = y.iloc[te_idx]
        if y_tr.nunique() < 2 or y_te.nunique() < 2:
            continue
        est = _base_lgbm(params=best_params)
        est.fit(X.iloc[tr_idx], y_tr, sample_weight=w[tr_idx])
        p_up = np.clip(est.predict_proba(X.iloc[te_idx])[:, 1], 1e-5, 1.0 - 1e-5)
        oof_y_list.append(y_te.to_numpy(dtype=int))
        oof_p_list.append(p_up)
        oof_sym_list.append(syms_arr[te_idx])
        if brets is not None:
            oof_brets_list.append(brets[te_idx])
        if bbars is not None:
            oof_bbars_list.append(bbars[te_idx])

    all_y = np.concatenate(oof_y_list)
    all_p = np.concatenate(oof_p_list)
    all_sym = np.concatenate(oof_sym_list)
    all_brets = np.concatenate(oof_brets_list) if oof_brets_list else None
    all_bbars = np.concatenate(oof_bbars_list) if oof_bbars_list else None

    def _eval_slice(mask: np.ndarray) -> Dict[str, Any]:
        yy = all_y[mask]
        pp = all_p[mask]
        br = all_brets[mask] if all_brets is not None else None
        bb = all_bbars[mask] if all_bbars is not None else None
        auc = float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else 0.5
        ll = float(log_loss(yy, np.column_stack([1.0 - pp, pp]), labels=[0, 1]))
        brier = float(brier_score_loss(yy, pp))
        bmask, trets = compute_trade_returns(
            yy,
            pp,
            confidence_threshold=profile.confidence,
            tp_pct=profile.tp_pct,
            sl_pct=profile.sl_pct,
            barrier_rets=br,
            barrier_bars=bb,
        )
        buys = int(bmask.sum())
        prec = float((yy[bmask] == 1).mean()) if buys > 0 else 0.0
        pf, pf_lo, pf_hi = bootstrap_profit_factor_ci(trets)
        pnl = float(np.sum(trets)) if len(trets) > 0 else 0.0
        sh, mdd = compute_equity_curve_stats(trets) if len(trets) > 0 else (0.0, 0.0)
        dsr = compute_deflated_sharpe_ratio(trets, n_trials=max(5, tune_trials or 5))
        return {
            "samples": int(mask.sum()),
            "roc_auc": round(auc, 4),
            "log_loss": round(ll, 4),
            "brier_score": round(brier, 4),
            "buy_signals": buys,
            "precision_buy": round(prec, 4),
            "profit_factor": pf,
            "pf_ci_low": pf_lo,
            "pf_ci_high": pf_hi,
            "sim_pnl_pct": round(pnl, 2),
            "sharpe_ratio": round(float(sh), 4),
            "deflated_sharpe": dsr,
            "max_drawdown_pct": round(float(mdd), 2),
            "passed_benchmark_gate": bool(auc >= 0.52 and buys >= 30 and pf >= 1.15 and pf_lo >= 1.0 and dsr > 0.0 and pnl > 0.0),
        }

    global_metrics = _eval_slice(np.ones(len(all_y), dtype=bool))
    per_asset: Dict[str, Any] = {}
    for sym in ds_meta["symbols"]:
        m = all_sym == sym
        if int(m.sum()) >= 50:
            per_asset[sym] = _eval_slice(m)

    saved_version = None
    if save_model:
        final_model = _base_lgbm(params=best_params)
        final_model.fit(X, y, sample_weight=w)
        final_model.validation_metrics_ = dict(global_metrics, model_type="lgbm", engine_version="v3_global_lgbm")
        storage = ModelPersistence(models_dir=models_dir)
        saved_version = storage.next_version("GLOBAL/MULTI", timeframe)
        storage.save_model(
            final_model,
            version=saved_version,
            accuracy=global_metrics["precision_buy"],
            feature_cols=feat_cols,
            symbol="GLOBAL/MULTI",
            timeframe=timeframe,
            extra_meta={
                "validation": final_model.validation_metrics_,
                "dataset_id": ds_meta["dataset_id"],
                "symbol_to_id": ds_meta["symbol_to_id"],
            },
        )
        db.register_model_entry(
            model_key=f"lgbm_GLOBAL_MULTI_{timeframe}",
            symbol="GLOBAL/MULTI",
            timeframe=timeframe,
            version=saved_version,
            architecture="lgbm_global_v3",
            dataset_id=ds_meta["dataset_id"],
            metrics=global_metrics,
            status="candidate",
        )

    report = {
        "generated_at": utc_now_str(),
        "architecture": "lgbm_global_v3",
        "timeframe": timeframe,
        "dataset": ds_meta,
        "tuning": tuning_info,
        "best_params": best_params,
        "saved_version": saved_version,
        "global_metrics": global_metrics,
        "per_asset": per_asset,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Treino & Benchmark Global LightGBM v3 — FyNex Quant AI")
    parser.add_argument("--symbols", nargs="+", default=list(GLOBAL_DEFAULT_UNIVERSE))
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output", default=os.path.join(DEFAULT_MODELS_DIR, "benchmark_global_v3.json"))
    parser.add_argument("--tune-trials", type=int, default=0, help="Trials Optuna (ex.: 15 ou 30)")
    parser.add_argument("--max-splits", type=int, default=4)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()

    rep = run_global_v3_training(
        symbols=args.symbols,
        timeframe=args.timeframe,
        db_path=args.db_path,
        models_dir=args.models_dir,
        output_path=args.output,
        tune_trials=args.tune_trials,
        max_splits=args.max_splits,
        max_threads=args.threads,
    )
    print(json.dumps({"dataset": rep["dataset"]["row_count"], "features": rep["dataset"]["feature_count"], "global_metrics": rep["global_metrics"]}, indent=2, ensure_ascii=False))
    print(f"Relatório salvo em: {args.output}")


if __name__ == "__main__":
    main()
