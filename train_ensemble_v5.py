"""
Ensemble Híbrido v5 (LightGBM + FyNex-SeqNet ONNX + Meta-Labeling + Regime + Drift)
===================================================================================
Avalia o stacking híbrido (LightGBM Global v3 + Rede Neural SeqNet ONNX + Logit)
com limiar OOF otimizado, Meta-Labeling, filtro de regime de volatilidade e
diagnóstico de drift PSI/KS na base global `4h`.

Uso:
    python train_ensemble_v5.py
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
    compute_deflated_sharpe_ratio,
    compute_trade_returns,
)
from core.ml.calibration import compute_equity_curve_stats, optimize_confidence_threshold
from core.ml.drift_monitor import evaluate_champion_challenger_shadow, evaluate_feature_and_calibration_drift
from core.ml.ensemble_v3 import (
    HybridStackingV3,
    MetaLabelingFilter,
    VolatilityRegimeDetector,
)
from core.ml.global_dataset import GLOBAL_DEFAULT_UNIVERSE, build_global_pooled_dataset
from core.ml.models import _base_lgbm, _base_logit, configure_training_resources
from core.ml.onnx_runtime import OnnxSeqNetPredictor
from strategy_config import get_strategy_profile


def _batch_predict_seqnet_onnx(
    predictor: OnnxSeqNetPredictor,
    df_global: Any,
    eval_indices: np.ndarray,
    *,
    batch_size: int = 512,
) -> np.ndarray:
    """Executa inferência em lote via ONNX Runtime (zero PyTorch) para índices selecionados."""
    seq_len = predictor.seq_len
    feat_cols = predictor.feature_cols
    X_all = df_global[feat_cols].to_numpy(dtype=np.float32)
    X_scaled = predictor._scale(X_all)
    aids = df_global["asset_id"].to_numpy(dtype=np.int64)
    cids = df_global["asset_class_id"].to_numpy(dtype=np.int64)

    # Mapa de posições locais por ativo
    asset_pos: Dict[int, np.ndarray] = {}
    row_to_local: Dict[int, int] = {}
    for aid in np.unique(aids):
        pos = np.where(aids == int(aid))[0]
        asset_pos[int(aid)] = pos
        for local_i, global_i in enumerate(pos):
            row_to_local[int(global_i)] = local_i

    probs = np.full(len(eval_indices), 0.5, dtype=np.float32)
    valid_slots: List[int] = []
    windows: List[np.ndarray] = []
    batch_a: List[int] = []
    batch_c: List[int] = []

    def _flush() -> None:
        if not valid_slots:
            return
        x_in = np.stack(windows, axis=0).astype(np.float32)
        a_in = np.asarray(batch_a, dtype=np.int64)
        c_in = np.asarray(batch_c, dtype=np.int64)
        logits, _, _ = predictor.session.run(None, {"x_seq": x_in, "asset_id": a_in, "class_id": c_in})
        p = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits).reshape(-1), -20.0, 20.0)))
        for slot, val in zip(valid_slots, p):
            probs[slot] = float(val)
        valid_slots.clear()
        windows.clear()
        batch_a.clear()
        batch_c.clear()

    for slot, g_idx in enumerate(eval_indices):
        gi = int(g_idx)
        aid = int(aids[gi])
        li = row_to_local.get(gi, -1)
        if li < seq_len - 1:
            continue
        pos = asset_pos[aid]
        win_idx = pos[li - seq_len + 1 : li + 1]
        windows.append(X_scaled[win_idx])
        batch_a.append(aid)
        batch_c.append(int(cids[gi]))
        valid_slots.append(slot)
        if len(valid_slots) >= batch_size:
            _flush()
    _flush()
    return probs


def run_ensemble_v5_pipeline(
    *,
    symbols: List[str],
    timeframe: str = "4h",
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    output_path: str = os.path.join(DEFAULT_MODELS_DIR, "ensemble_v5_GLOBAL_MULTI_4h.json"),
    max_threads: int = 3,
) -> Dict[str, Any]:
    configure_training_resources(max_threads=max_threads)
    db = TradingDatabase(db_path=db_path)
    profile = get_strategy_profile(timeframe)

    df_global, feat_cols, ds_meta = build_global_pooled_dataset(
        db,
        symbols=symbols,
        timeframe=timeframe,
        profile=profile,
        register_in_db=False,
    )
    n = len(df_global)
    n_assets = max(1, len(ds_meta["symbols"]))
    purge = profile.horizon_candles * n_assets

    # Split cronológico rigoroso em 3 blocos: 55% treino base | 20% calibração/stack/meta | 25% holdout final
    tr_end = int(n * 0.55)
    cal_start = min(n - 1, tr_end + purge)
    cal_end = int(n * 0.75)
    te_start = min(n - 1, cal_end + purge)

    X_all = df_global[feat_cols].astype(np.float32)
    y_all = df_global["Target"].to_numpy(dtype=int)
    w_all = df_global["_sample_weight"].to_numpy(dtype=np.float32)
    brets = df_global["_barrier_ret"].to_numpy(dtype=float) if "_barrier_ret" in df_global.columns else None
    bbars = df_global["_barrier_bars"].to_numpy(dtype=float) if "_barrier_bars" in df_global.columns else None

    # 1. Treina LightGBM + Logit estritamente no bloco de treino
    lgbm = _base_lgbm()
    lgbm.fit(X_all.iloc[:tr_end], y_all[:tr_end], sample_weight=w_all[:tr_end])
    logit = _base_logit()
    logit.fit(X_all.iloc[:tr_end], y_all[:tr_end], clf__sample_weight=w_all[:tr_end])

    cal_idx = np.arange(cal_start, cal_end)
    te_idx = np.arange(te_start, n)

    p_lgbm_cal = np.clip(lgbm.predict_proba(X_all.iloc[cal_idx])[:, 1], 1e-5, 1.0 - 1e-5)
    p_logit_cal = np.clip(logit.predict_proba(X_all.iloc[cal_idx])[:, 1], 1e-5, 1.0 - 1e-5)
    p_lgbm_te = np.clip(lgbm.predict_proba(X_all.iloc[te_idx])[:, 1], 1e-5, 1.0 - 1e-5)
    p_logit_te = np.clip(logit.predict_proba(X_all.iloc[te_idx])[:, 1], 1e-5, 1.0 - 1e-5)

    # 2. Carrega FyNex-SeqNet via ONNX Runtime (se disponível)
    seqnet_manifest = os.path.join(models_dir, f"seqnet_GLOBAL_MULTI_{timeframe}.json")
    has_seqnet = os.path.exists(seqnet_manifest)
    if has_seqnet:
        predictor = OnnxSeqNetPredictor(seqnet_manifest, intra_op_threads=min(2, max_threads))
        p_seq_cal = _batch_predict_seqnet_onnx(predictor, df_global, cal_idx)
        p_seq_te = _batch_predict_seqnet_onnx(predictor, df_global, te_idx)
        P_cal = np.column_stack([p_lgbm_cal, p_seq_cal, p_logit_cal])
        P_te = np.column_stack([p_lgbm_te, p_seq_te, p_logit_te])
        sources = ["lgbm", "seqnet_onnx", "logit"]
    else:
        p_seq_cal = p_logit_cal
        p_seq_te = p_logit_te
        P_cal = np.column_stack([p_lgbm_cal, p_logit_cal])
        P_te = np.column_stack([p_lgbm_te, p_logit_te])
        sources = ["lgbm", "logit"]

    # 3. HybridStackingV3 ajustado exclusivamente no bloco de calibração
    stack = HybridStackingV3(C=0.5).fit(P_cal, y_all[cal_idx])
    p_ens_cal = stack.predict_proba(P_cal)[:, 1]
    p_ens_te = stack.predict_proba(P_te)[:, 1]

    # 4. Otimização do limiar OOF estritamente na calibração
    opt_th, _ = optimize_confidence_threshold(
        y_all[cal_idx],
        p_ens_cal,
        tp_pct=profile.tp_pct,
        sl_pct=profile.sl_pct,
        default_threshold=0.45,
        barrier_rets=brets[cal_idx] if brets is not None else None,
        barrier_bars=bbars[cal_idx] if bbars is not None else None,
    )
    opt_th = float(max(0.52, min(0.72, opt_th)))

    # 5. Meta-Labeling + Detector de Regime
    meta_X_cal = MetaLabelingFilter.build_meta_features(p_ens_cal, p_lgbm_cal, p_seq_cal, df_global.iloc[cal_idx])
    cand_cal = p_ens_cal >= opt_th
    meta_filter = MetaLabelingFilter(threshold=0.45)
    if int(cand_cal.sum()) >= 30:
        meta_filter.fit(meta_X_cal[cand_cal], y_all[cal_idx][cand_cal])

    meta_X_te = MetaLabelingFilter.build_meta_features(p_ens_te, p_lgbm_te, p_seq_te, df_global.iloc[te_idx])
    meta_ok_te = meta_filter.should_enter(meta_X_te)

    regime_det = VolatilityRegimeDetector()
    vol_te = df_global.iloc[te_idx]["vol_regime_pct_100"].to_numpy(dtype=float) if "vol_regime_pct_100" in df_global.columns else np.full(len(te_idx), 0.5)
    adx_te = df_global.iloc[te_idx]["adx_14"].to_numpy(dtype=float) if "adx_14" in df_global.columns else np.full(len(te_idx), 20.0)
    sp_te = df_global.iloc[te_idx]["spread_to_atr"].to_numpy(dtype=float) if "spread_to_atr" in df_global.columns else np.full(len(te_idx), 0.05)
    regime_ok_te = np.array(
        [regime_det.classify(vol_regime_pct=v, adx_14=a, spread_to_atr=s)["allow_entry"] for v, a, s in zip(vol_te, adx_te, sp_te)],
        dtype=bool,
    )

    # Probabilidade efetiva pós-meta-labeling e regime para simulação holdout
    p_effective_te = np.where(meta_ok_te & regime_ok_te, p_ens_te, 0.0)

    y_te = y_all[te_idx]
    auc = float(roc_auc_score(y_te, p_ens_te)) if len(np.unique(y_te)) == 2 else 0.5
    ll = float(log_loss(y_te, np.column_stack([1.0 - p_ens_te, p_ens_te]), labels=[0, 1]))
    brier = float(brier_score_loss(y_te, p_ens_te))

    bmask, trets = compute_trade_returns(
        y_te,
        p_effective_te,
        confidence_threshold=opt_th,
        tp_pct=profile.tp_pct,
        sl_pct=profile.sl_pct,
        barrier_rets=brets[te_idx] if brets is not None else None,
        barrier_bars=bbars[te_idx] if bbars is not None else None,
    )
    buys = int(bmask.sum())
    prec = float((y_te[bmask] == 1).mean()) if buys > 0 else 0.0
    pf, pf_lo, pf_hi = bootstrap_profit_factor_ci(trets)
    pnl = float(np.sum(trets)) if len(trets) > 0 else 0.0
    sh, mdd = compute_equity_curve_stats(trets) if len(trets) > 0 else (0.0, 0.0)
    dsr = compute_deflated_sharpe_ratio(trets, n_trials=5)

    holdout_metrics = {
        "samples": int(len(y_te)),
        "roc_auc": round(auc, 4),
        "log_loss": round(ll, 4),
        "brier_score": round(brier, 4),
        "optimal_threshold": round(opt_th, 4),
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

    # 6. Monitor de Drift (Fase 6): treino vs holdout recente
    drift_report = evaluate_feature_and_calibration_drift(
        df_global.iloc[:tr_end],
        df_global.iloc[te_idx],
        feat_cols[:15],
        baseline_brier=float(brier_score_loss(y_all[cal_idx], p_ens_cal)),
        recent_brier=brier,
    )

    # 7. Governança Champion × Challenger (Fase 6)
    lgbm_ref = None
    lgbm_path = os.path.join(models_dir, "benchmark_global_v3.json")
    if os.path.exists(lgbm_path):
        try:
            lgbm_ref = json.load(open(lgbm_path, encoding="utf-8")).get("global_metrics")
        except Exception:
            pass
    shadow_decision = evaluate_champion_challenger_shadow(holdout_metrics, lgbm_ref)

    db.register_model_entry(
        model_key=f"ensemble_v5_GLOBAL_MULTI_{timeframe}",
        symbol="GLOBAL/MULTI",
        timeframe=timeframe,
        version=1,
        architecture="hybrid_stack_v5_lgbm_seqnet_meta",
        dataset_id=ds_meta["dataset_id"],
        artifact_path=output_path,
        metrics=holdout_metrics,
        status="shadow_approved" if shadow_decision["promote_in_demo"] else "candidate",
    )

    report = {
        "generated_at": utc_now_str(),
        "architecture": "hybrid_stack_v5_lgbm_seqnet_meta",
        "timeframe": timeframe,
        "sources": sources,
        "stacking": stack.to_dict(),
        "holdout_metrics": holdout_metrics,
        "drift_monitor": drift_report,
        "shadow_governance": shadow_decision,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble Híbrido v5 + Meta-Labeling + Drift — FyNex Quant AI")
    parser.add_argument("--symbols", nargs="+", default=list(GLOBAL_DEFAULT_UNIVERSE))
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output", default=os.path.join(DEFAULT_MODELS_DIR, "ensemble_v5_GLOBAL_MULTI_4h.json"))
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()

    rep = run_ensemble_v5_pipeline(
        symbols=args.symbols,
        timeframe=args.timeframe,
        db_path=args.db_path,
        models_dir=args.models_dir,
        output_path=args.output,
        max_threads=args.threads,
    )
    print(json.dumps({
        "sources": rep["sources"],
        "stacking": rep["stacking"],
        "holdout_metrics": rep["holdout_metrics"],
        "drift_severity": rep["drift_monitor"]["severity"],
        "shadow_governance": rep["shadow_governance"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
