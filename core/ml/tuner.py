"""
Otimizador de Hiperparâmetros Causal com Optuna (FyNex Quant AI — Fase 3)
=========================================================================
Busca hiperparâmetros regularizados para LightGBM usando CPCV purgado,
minimizando `val_log_loss + overfit_penalty * max(0, val_log_loss - train_log_loss)`
com orçamento fixo de trials e threads limitadas para notebook CPU.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from core.ml.benchmark import combinatorial_purged_splits
from core.ml.models import _base_lgbm, configure_training_resources


def tune_lgbm_cpcv(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    n_trials: int = 15,
    n_groups: int = 5,
    k_test_groups: int = 2,
    purge_bars: int = 12,
    embargo_bars: int = 12,
    max_splits: int = 3,
    overfit_penalty: float = 0.35,
    max_threads: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Executa busca Optuna (TPE) para LightGBM sobre splits CPCV purgados.
    Retorna `{"best_params": dict, "best_score": float, "trials": int}`.
    """
    configure_training_resources(max_threads=max_threads)
    import optuna  # type: ignore

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    cols = [c for c in feature_cols if c in df.columns]
    X = df[cols].astype(np.float32)
    y = df["Target"].astype(int)
    w = df["_sample_weight"].to_numpy(dtype=np.float32) if "_sample_weight" in df.columns else None

    splits = list(
        combinatorial_purged_splits(
            len(df),
            n_groups=n_groups,
            k_test_groups=k_test_groups,
            purge_bars=purge_bars,
            embargo_bars=embargo_bars,
            max_splits=max_splits,
        )
    )
    if not splits:
        return {"best_params": {}, "best_score": 0.6931, "trials": 0}

    def objective(trial: Any) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 360, step=40),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 11, 31),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_samples": trial.suggest_int("min_child_samples", 40, 160, step=20),
            "subsample": trial.suggest_float("subsample", 0.65, 0.90),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.2, 6.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 2.0, 20.0, log=True),
            "n_jobs": max_threads,
        }
        val_losses = []
        tr_losses = []
        for tr_idx, te_idx in splits:
            y_tr = y.iloc[tr_idx]
            y_te = y.iloc[te_idx]
            if y_tr.nunique() < 2 or y_te.nunique() < 2:
                continue
            est = _base_lgbm(params=params)
            if w is not None:
                est.fit(X.iloc[tr_idx], y_tr, sample_weight=w[tr_idx])
            else:
                est.fit(X.iloc[tr_idx], y_tr)
            p_te = np.clip(est.predict_proba(X.iloc[te_idx])[:, 1], 1e-5, 1.0 - 1e-5)
            p_tr = np.clip(est.predict_proba(X.iloc[tr_idx])[:, 1], 1e-5, 1.0 - 1e-5)
            val_losses.append(float(log_loss(y_te, np.column_stack([1.0 - p_te, p_te]), labels=[0, 1])))
            tr_losses.append(float(log_loss(y_tr, np.column_stack([1.0 - p_tr, p_tr]), labels=[0, 1])))
        if not val_losses:
            return 1.0
        mean_val = float(np.mean(val_losses))
        mean_tr = float(np.mean(tr_losses))
        gap = max(0.0, mean_val - mean_tr)
        return mean_val + float(overfit_penalty) * gap

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=max(1, int(n_trials)), show_progress_bar=False)
    return {
        "best_params": dict(study.best_params),
        "best_score": round(float(study.best_value), 5),
        "trials": len(study.trials),
    }
