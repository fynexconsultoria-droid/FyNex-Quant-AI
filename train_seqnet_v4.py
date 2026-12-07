"""
Treinamento & Benchmark da Rede Neural FyNex-SeqNet (FyNex Quant AI — Fase 4)
=============================================================================
Treina a `FyNex-SeqNet` (TCN causal + embeddings + 3 cabeças multi-tarefa) sobre
o MESMO dataset global `4h` da Fase 2/3, avalia via CPCV purgado comparando contra
a régua do LightGBM (`benchmark_global_v3.json`), exporta para `.onnx` com SHA-256
e registra no `model_registry`.

Uso:
    python train_seqnet_v4.py
    python train_seqnet_v4.py --seq-len 32 --epochs 10 --max-splits 3 --threads 3
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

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
from core.ml.models import configure_training_resources
from core.ml.onnx_runtime import export_seqnet_to_onnx
from core.ml.seqnet import train_seqnet_fold
from strategy_config import get_strategy_profile


def run_seqnet_v4_training(
    *,
    symbols: List[str],
    timeframe: str = "4h",
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    output_path: str = os.path.join(DEFAULT_MODELS_DIR, "benchmark_seqnet_v4.json"),
    seq_len: int = 32,
    hidden_dim: int = 48,
    epochs: int = 10,
    batch_size: int = 256,
    max_splits: int = 3,
    max_threads: int = 3,
    export_onnx: bool = True,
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
    num_cols = [c for c in feat_cols if c not in ("asset_id", "asset_class_id")]
    n_assets = max(1, len(ds_meta["symbols"]))
    purge_rows = profile.horizon_candles * n_assets
    embargo_rows = profile.horizon_candles * n_assets

    y_all = df_global["Target"].to_numpy(dtype=int)
    brets_all = df_global["_barrier_ret"].to_numpy(dtype=float) if "_barrier_ret" in df_global.columns else None
    bbars_all = df_global["_barrier_bars"].to_numpy(dtype=float) if "_barrier_bars" in df_global.columns else None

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

    oof_y, oof_p, oof_brets, oof_bbars = [], [], [], []
    fold_infos: List[Dict[str, Any]] = []
    last_model = None
    last_scaler = None

    for fold_i, (tr_idx, te_idx) in enumerate(splits):
        model, scaler, val_orig, val_probs, info = train_seqnet_fold(
            df_global,
            num_cols,
            tr_idx,
            te_idx,
            seq_len=seq_len,
            hidden_dim=hidden_dim,
            epochs=epochs,
            batch_size=batch_size,
            max_threads=max_threads,
            seed=42 + fold_i,
        )
        if len(val_orig) == 0:
            continue
        yy = y_all[val_orig]
        pp = np.clip(val_probs.astype(float), 1e-5, 1.0 - 1e-5)
        oof_y.append(yy)
        oof_p.append(pp)
        if brets_all is not None:
            oof_brets.append(brets_all[val_orig])
        if bbars_all is not None:
            oof_bbars.append(bbars_all[val_orig])
        fold_ll = float(log_loss(yy, np.column_stack([1.0 - pp, pp]), labels=[0, 1]))
        fold_auc = float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else 0.5
        fold_infos.append(dict(info, fold=fold_i + 1, roc_auc=round(fold_auc, 4), log_loss=round(fold_ll, 4)))
        last_model = model
        last_scaler = scaler

    all_y = np.concatenate(oof_y)
    all_p = np.concatenate(oof_p)
    all_brets = np.concatenate(oof_brets) if oof_brets else None
    all_bbars = np.concatenate(oof_bbars) if oof_bbars else None

    auc = float(roc_auc_score(all_y, all_p)) if len(np.unique(all_y)) == 2 else 0.5
    ll = float(log_loss(all_y, np.column_stack([1.0 - all_p, all_p]), labels=[0, 1]))
    brier = float(brier_score_loss(all_y, all_p))
    bmask, trets = compute_trade_returns(
        all_y,
        all_p,
        confidence_threshold=profile.confidence,
        tp_pct=profile.tp_pct,
        sl_pct=profile.sl_pct,
        barrier_rets=all_brets,
        barrier_bars=all_bbars,
    )
    buys = int(bmask.sum())
    prec = float((all_y[bmask] == 1).mean()) if buys > 0 else 0.0
    pf, pf_lo, pf_hi = bootstrap_profit_factor_ci(trets)
    pnl = float(np.sum(trets)) if len(trets) > 0 else 0.0
    sh, mdd = compute_equity_curve_stats(trets) if len(trets) > 0 else (0.0, 0.0)
    dsr = compute_deflated_sharpe_ratio(trets, n_trials=5)

    global_metrics = {
        "samples": int(len(all_y)),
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

    # Compara contra a régua do LightGBM v3 (se existir)
    lgbm_cmp = None
    lgbm_path = os.path.join(models_dir, "benchmark_global_v3.json")
    if os.path.exists(lgbm_path):
        try:
            lgbm_rep = json.load(open(lgbm_path, encoding="utf-8"))
            lg_m = lgbm_rep.get("global_metrics") or {}
            lgbm_cmp = {
                "lgbm_roc_auc": lg_m.get("roc_auc"),
                "lgbm_log_loss": lg_m.get("log_loss"),
                "lgbm_profit_factor": lg_m.get("profit_factor"),
                "seqnet_beats_lgbm_logloss": bool(ll < float(lg_m.get("log_loss", 9.9))),
            }
        except Exception:
            pass

    onnx_manifest = None
    if export_onnx and last_model is not None and last_scaler is not None:
        onnx_path = os.path.join(models_dir, f"seqnet_GLOBAL_MULTI_{timeframe}.onnx")
        manifest_path = os.path.join(models_dir, f"seqnet_GLOBAL_MULTI_{timeframe}.json")
        onnx_manifest = export_seqnet_to_onnx(
            last_model,
            onnx_path=onnx_path,
            manifest_path=manifest_path,
            scaler_dict=last_scaler.to_dict(),
            feature_cols=num_cols,
            symbol_to_id=ds_meta["symbol_to_id"],
            seq_len=seq_len,
            timeframe=timeframe,
            validation_metrics=global_metrics,
            version=1,
        )
        db.register_model_entry(
            model_key=f"seqnet_GLOBAL_MULTI_{timeframe}",
            symbol="GLOBAL/MULTI",
            timeframe=timeframe,
            version=1,
            architecture="fynex_seqnet_tcn_onnx",
            dataset_id=ds_meta["dataset_id"],
            artifact_path=onnx_path,
            artifact_sha256=onnx_manifest["artifact_sha256"],
            metrics=global_metrics,
            status="candidate",
        )

    report = {
        "generated_at": utc_now_str(),
        "architecture": "fynex_seqnet_tcn",
        "timeframe": timeframe,
        "seq_len": seq_len,
        "hidden_dim": hidden_dim,
        "dataset": ds_meta,
        "folds": fold_infos,
        "global_metrics": global_metrics,
        "vs_lgbm_v3": lgbm_cmp,
        "onnx_manifest": onnx_manifest["onnx_file"] if onnx_manifest else None,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Treino & Benchmark Rede Neural FyNex-SeqNet — Fase 4")
    parser.add_argument("--symbols", nargs="+", default=list(GLOBAL_DEFAULT_UNIVERSE))
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output", default=os.path.join(DEFAULT_MODELS_DIR, "benchmark_seqnet_v4.json"))
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-splits", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()

    rep = run_seqnet_v4_training(
        symbols=args.symbols,
        timeframe=args.timeframe,
        db_path=args.db_path,
        models_dir=args.models_dir,
        output_path=args.output,
        seq_len=args.seq_len,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_splits=args.max_splits,
        max_threads=args.threads,
    )
    print(json.dumps({"global_metrics": rep["global_metrics"], "vs_lgbm_v3": rep["vs_lgbm_v3"], "onnx": rep["onnx_manifest"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
