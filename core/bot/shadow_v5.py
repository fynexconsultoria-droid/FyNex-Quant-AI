"""
Motor de Observação em Modo Shadow — IA v5 (LightGBM Global v3 + FyNex-SeqNet ONNX)
===================================================================================
Roda em paralelo ao robô principal SEM interferir em nenhuma ordem:
- Carrega a Rede Neural via `OnnxSeqNetPredictor` (ZERO PyTorch em produção, ~500 MB menos RAM)
- Carrega o LightGBM Global v3 via `ModelPersistence` (SHA-256 verificado)
- Registra em `shadow_predictions` o que a nova IA faria em cada candle fechado
  para comparação transparente Champion × Challenger no Demo.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from core.logging_setup import DEFAULT_MODELS_DIR, logger
from core.ml.ensemble_v3 import VolatilityRegimeDetector
from core.ml.features_v3 import build_features_v3
from core.ml.global_dataset import ASSET_CLASS_MAP, infer_asset_class
from core.ml.intermarket_features import load_intermarket_benchmarks
from core.ml.onnx_runtime import OnnxSeqNetPredictor
from core.ml.persistence import ModelPersistence

_SHADOW_LOCK = threading.RLock()
_SHADOW_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_shadow_v5_cache() -> None:
    with _SHADOW_LOCK:
        _SHADOW_CACHE.clear()


def _load_shadow_bundle(timeframe: str, models_dir: str) -> Dict[str, Any]:
    key = f"{os.path.realpath(models_dir)}:{timeframe}"
    with _SHADOW_LOCK:
        if key in _SHADOW_CACHE:
            return _SHADOW_CACHE[key]

        bundle: Dict[str, Any] = {
            "lgbm": None,
            "lgbm_cols": [],
            "lgbm_qualified": False,
            "symbol_to_id": {},
            "seqnet": None,
            "weights": (0.50, 0.50),
            "threshold": 0.55,
        }

        # 1. LightGBM Global v3 (via ModelPersistence com SHA-256)
        try:
            storage = ModelPersistence(models_dir=models_dir)
            loaded = storage.load_latest_model("GLOBAL/MULTI", timeframe)
            meta = storage.load_metadata("GLOBAL/MULTI", timeframe) or {}
            if loaded is not None:
                model, _, _, cols = loaded
                bundle["lgbm"] = model
                bundle["lgbm_cols"] = list(cols)
                bundle["symbol_to_id"] = dict(meta.get("symbol_to_id") or {})
                lg_val = meta.get("validation") if isinstance(meta.get("validation"), dict) else {}
                lg_pf = float(lg_val.get("profit_factor", 0.0) or 0.0)
                lg_pnl = float(lg_val.get("sim_pnl_pct", 0.0) or 0.0)
                lg_auc = float(lg_val.get("roc_auc", 0.0) or 0.0)
                bundle["lgbm_qualified"] = bool(lg_pf >= 1.15 and lg_pnl > 0.0 and lg_auc >= 0.55)
        except Exception as exc:
            logger.debug(f"[SHADOW v5] LightGBM Global indisponível ({timeframe}): {exc}")

        # 2. Rede Neural FyNex-SeqNet via ONNX Runtime (sem PyTorch, SHA-256 fail-closed)
        try:
            manifest_path = os.path.join(models_dir, f"seqnet_GLOBAL_MULTI_{timeframe}.json")
            if os.path.exists(manifest_path):
                pred = OnnxSeqNetPredictor(manifest_path, intra_op_threads=1)
                bundle["seqnet"] = pred
                if not bundle["symbol_to_id"]:
                    bundle["symbol_to_id"] = dict(pred.symbol_to_id)
        except Exception as exc:
            logger.debug(f"[SHADOW v5] SeqNet ONNX indisponível ({timeframe}): {exc}")

        # 3. Pesos do Ensemble v5 (se existirem)
        try:
            ens_path = os.path.join(models_dir, f"ensemble_v5_GLOBAL_MULTI_{timeframe}.json")
            if os.path.exists(ens_path):
                ens_meta = json.load(open(ens_path, encoding="utf-8"))
                ws = (ens_meta.get("stacking") or {}).get("weights") or []
                if len(ws) >= 2:
                    w_lg, w_sq = float(ws[0]), float(ws[1])
                    s = w_lg + w_sq
                    if s > 0:
                        bundle["weights"] = (w_lg / s, w_sq / s)
                th = (ens_meta.get("holdout_metrics") or {}).get("optimal_threshold")
                if th is not None:
                    bundle["threshold"] = float(max(0.38, min(0.70, float(th))))
        except Exception:
            pass

        _SHADOW_CACHE[key] = bundle
        return bundle


def evaluate_and_log_shadow_v5(
    *,
    db: Any,
    symbol: str,
    timeframe: str,
    candle_timestamp: int,
    entry_price: float,
    champion_prob_up: float,
    tp_pct: Optional[float] = None,
    sl_pct: Optional[float] = None,
    horizon_candles: Optional[int] = None,
    models_dir: Optional[str] = None,
    log_event: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Executa inferência em modo Shadow (LightGBM Global v3 + FyNex-SeqNet ONNX)
    e persiste na tabela `shadow_predictions`. Nunca lança exceção para o caller.
    """
    if models_dir is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    mdir = models_dir or DEFAULT_MODELS_DIR

    try:
        bundle = _load_shadow_bundle(timeframe, mdir)
        if bundle["lgbm"] is None and bundle["seqnet"] is None:
            return None

        raw_df = db.get_recent_candles(symbol, timeframe, limit=220, include_spread=True)
        if raw_df is None or len(raw_df) < 80:
            return None

        d1_df = None
        if timeframe != "1d":
            d1_cand = db.get_recent_candles(symbol, "1d", limit=120)
            if d1_cand is not None and len(d1_cand) >= 30:
                d1_df = d1_cand

        bdfs = load_intermarket_benchmarks(db, timeframe=timeframe, limit=250)
        feat_df, _ = build_features_v3(raw_df, benchmark_dfs=bdfs if bdfs else None, daily_df=d1_df)
        if feat_df.empty:
            return None

        aid = int(bundle["symbol_to_id"].get(symbol, 0))
        cid = int(ASSET_CLASS_MAP.get(infer_asset_class(symbol), 4))
        feat_df["asset_id"] = np.float32(aid)
        feat_df["asset_class_id"] = np.float32(cid)
        if "cross_ret_5_rank" not in feat_df.columns:
            feat_df["cross_ret_5_rank"] = np.float32(0.5)
        if "cross_vol_rank" not in feat_df.columns:
            feat_df["cross_vol_rank"] = np.float32(0.5)

        prob_lgbm: Optional[float] = None
        if bundle["lgbm"] is not None and bundle["lgbm_cols"]:
            row_vals = {}
            last_row = feat_df.iloc[-1]
            for c in bundle["lgbm_cols"]:
                v = float(last_row[c]) if c in feat_df.columns and pd.notna(last_row[c]) else 0.0
                row_vals[c] = v if np.isfinite(v) else 0.0
            X_one = pd.DataFrame([row_vals], columns=bundle["lgbm_cols"]).astype(np.float32)
            p_lg = float(bundle["lgbm"].predict_proba(X_one)[0, 1])
            prob_lgbm = round(float(np.clip(p_lg, 1e-5, 1.0 - 1e-5)), 5)

        prob_seqnet: Optional[float] = None
        seq_extra: Dict[str, Optional[float]] = {"q10": None, "q50": None, "q90": None, "vol_pred": None}
        if bundle["seqnet"] is not None:
            pred_ort: OnnxSeqNetPredictor = bundle["seqnet"]
            if len(feat_df) >= pred_ort.seq_len:
                win_df = feat_df.iloc[-pred_ort.seq_len :].copy()
                for c in pred_ort.feature_cols:
                    if c not in win_df.columns:
                        win_df[c] = 0.0
                win_arr = win_df[pred_ort.feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
                out = pred_ort.predict_window(win_arr, asset_id=aid, class_id=cid)
                prob_seqnet = round(float(out["prob_up"]), 5)
                seq_extra = {
                    "q10": out["q10"],
                    "q50": out["q50"],
                    "q90": out["q90"],
                    "vol_pred": out["vol_pred"],
                }

        w_lg, w_sq = bundle["weights"]
        if prob_lgbm is not None and prob_seqnet is not None:
            prob_ens = round(w_lg * prob_lgbm + w_sq * prob_seqnet, 5)
        elif prob_lgbm is not None:
            prob_ens = prob_lgbm
        elif prob_seqnet is not None:
            prob_ens = prob_seqnet
        else:
            return None

        last_row = feat_df.iloc[-1]
        reg = VolatilityRegimeDetector().classify(
            vol_regime_pct=float(last_row.get("vol_regime_pct_100", 0.5) or 0.5),
            adx_14=float(last_row.get("adx_14", 20.0) or 20.0),
            spread_to_atr=float(last_row.get("spread_to_atr", 0.05) or 0.05),
        )
        th = float(bundle["threshold"])
        would_enter = bool(reg["allow_entry"] and prob_ens >= th)

        if hasattr(db, "record_shadow_prediction"):
            db.record_shadow_prediction(
                symbol=symbol,
                timeframe=timeframe,
                candle_timestamp=int(candle_timestamp),
                entry_price=float(entry_price),
                champion_prob_up=float(champion_prob_up),
                prob_lgbm=prob_lgbm,
                prob_seqnet=prob_seqnet,
                prob_ensemble=prob_ens,
                q10=seq_extra["q10"],
                q50=seq_extra["q50"],
                q90=seq_extra["q90"],
                vol_pred=seq_extra["vol_pred"],
                regime=str(reg["regime"]),
                risk_multiplier=float(reg["risk_multiplier"]),
                would_enter=would_enter,
                threshold_used=th,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                horizon_candles=horizon_candles,
            )

        if log_event:
            lg_s = f"{prob_lgbm:.1%}" if prob_lgbm is not None else "n/a"
            sq_s = f"{prob_seqnet:.1%}" if prob_seqnet is not None else "n/a"
            logger.info(
                f"   👻 [SHADOW v5 | {symbol} {timeframe}] Ensemble: {prob_ens:.1%} "
                f"(LGBM: {lg_s} | SeqNet ONNX: {sq_s}) • Regime: {reg['regime']} "
                f"• Ação Shadow: {'ENTRAR' if would_enter else 'AGUARDAR'} (th={th:.0%})"
            )

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "prob_lgbm": prob_lgbm,
            "lgbm_qualified": bool(bundle.get("lgbm_qualified", False)),
            "prob_seqnet": prob_seqnet,
            "prob_ensemble": prob_ens,
            "regime": reg["regime"],
            "risk_multiplier": reg["risk_multiplier"],
            "would_enter": would_enter,
            "threshold_used": th,
            **seq_extra,
        }
    except Exception as exc:
        logger.debug(f"[SHADOW v5] Falha silenciosa em {symbol} {timeframe}: {exc}")
        return None
