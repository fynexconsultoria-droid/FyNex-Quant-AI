"""
Estimadores e Pré-processadores Causais v2 (FyNex Quant AI)
===========================================================
Contém `CausalWinsorScaler`, builders base (`rf`, `et`, `hgb`, `logit`),
`ChronologicalStackingModel` e `_build_estimator`.
Re-exportados em `core.ml.training` para compatibilidade com artefatos `.joblib`.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


class CausalWinsorScaler(BaseEstimator, TransformerMixin):
    """
    Pré-processador 100% causal e serializável: aprende os percentis `[low_q, high_q]`
    e medianas exclusivamente no fold de treino, substituindo NaN/Inf e clipando outliers
    extremos (flash crashes / spikes de notícias) sem qualquer vazamento futuro.
    """

    def __init__(self, low_q: float = 0.005, high_q: float = 0.995):
        self.low_q = low_q
        self.high_q = high_q

    def fit(self, X: Any, y: Any = None) -> "CausalWinsorScaler":
        arr = np.asarray(X, dtype=float)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        self.medians_ = np.nanmedian(arr, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        filled = np.where(np.isnan(arr), self.medians_, arr)
        self.lows_ = np.quantile(filled, self.low_q, axis=0)
        self.highs_ = np.quantile(filled, self.high_q, axis=0)
        self.highs_ = np.maximum(self.highs_, self.lows_)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        filled = np.where(np.isnan(arr), self.medians_, arr)
        return np.clip(filled, self.lows_, self.highs_)



_TREE_JOBS = max(1, min(int(os.environ.get("FYNEX_ML_N_JOBS", "2") or 2), (os.cpu_count() or 2)))


def configure_training_resources(max_threads: int = 3) -> int:
    """
    Aplica orçamento seguro de CPU/threads para treino em notebooks (deixa folga para o robô e MT5).
    Retorna o número efetivo de threads configurado.
    """
    n = max(1, min(int(max_threads), os.cpu_count() or 1))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)
    try:
        import torch  # type: ignore

        torch.set_num_threads(n)
    except Exception:
        pass
    return n


def _base_rf(*, fast: bool = False) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=120 if fast else 220,
        max_depth=6,
        min_samples_split=20,
        min_samples_leaf=16,
        max_features="sqrt",
        max_samples=0.80,
        class_weight=None,
        random_state=42,
        n_jobs=_TREE_JOBS,
    )


def _base_et(*, fast: bool = False) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=120 if fast else 240,
        max_depth=7,
        min_samples_split=20,
        min_samples_leaf=16,
        max_features=0.5,
        bootstrap=True,
        max_samples=0.80,
        class_weight=None,
        random_state=42,
        n_jobs=_TREE_JOBS,
    )


def _base_hgb(*, fast: bool = False) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=130 if fast else 220,
        max_leaf_nodes=15,
        max_depth=4,
        learning_rate=0.035 if fast else 0.03,
        min_samples_leaf=35,
        l2_regularization=8.0,
        max_bins=128,
        max_features=0.75,
        class_weight=None,
        random_state=42,
    )


def _base_logit() -> Pipeline:
    return Pipeline(
        steps=[
            ("winsor", CausalWinsorScaler(low_q=0.005, high_q=0.995)),
            ("scaler", RobustScaler(quantile_range=(10.0, 90.0))),
            ("clf", LogisticRegression(C=0.35, solver="lbfgs", max_iter=1000)),
        ]
    )


def is_lightgbm_available() -> bool:
    try:
        import lightgbm  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def _base_lgbm(*, fast: bool = False, params: Optional[Dict[str, Any]] = None) -> Any:
    """
    LightGBM regularizado para séries financeiras em CPU (Fase 3):
    `min_child_samples` alto + regularização L1/L2 + subsampling de linhas e colunas
    para evitar memorização de ruído. Faz fallback seguro para HGB se `lightgbm` não existir.
    """
    try:
        from lightgbm import LGBMClassifier  # type: ignore
    except Exception:
        return _base_hgb(fast=fast)

    cfg: Dict[str, Any] = {
        "n_estimators": 180 if fast else 320,
        "learning_rate": 0.035 if fast else 0.025,
        "num_leaves": 15 if fast else 23,
        "max_depth": 4 if fast else 5,
        "min_child_samples": 60,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 8.0,
        "n_jobs": _TREE_JOBS,
        "random_state": 42,
        "verbose": -1,
    }
    if params:
        cfg.update(params)
    return LGBMClassifier(**cfg)


class ChronologicalStackingModel:
    """
    Meta-Stacking Cronológico Purgado v2 (100% serializável via joblib):
    1. Gera previsões OOF estritamente cronológicas com purge gap para 4 famílias heterogêneas
       (`hgb`, `rf`, `et`, `logit`).
    2. Ajusta um Meta-Learner L2 sobre os logits OOF para aprender os pesos ótimos por ativo.
    3. Reajusta as 4 famílias em 100% da janela de treino com pesos compostos.
    """

    def __init__(self, gap: int = 12):
        self.gap = max(0, int(gap))
        self.base_models_: Dict[str, Any] = {}
        self.meta_learner_: Optional[LogisticRegression] = None
        self.meta_weights_: np.ndarray = np.array([0.35, 0.25, 0.25, 0.15], dtype=float)
        self.model_order_: List[str] = ["hgb", "rf", "et", "logit"]
        self.classes_ = np.asarray([0, 1])

    @property
    def feature_names_in_(self):
        for name in self.model_order_:
            m = self.base_models_.get(name)
            if m is not None and hasattr(m, "feature_names_in_"):
                return m.feature_names_in_
        return None

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
        return np.log(clipped / (1.0 - clipped))

    def _make_member(self, name: str, *, fast: bool = False) -> Any:
        if name == "lgbm":
            return _base_lgbm(fast=fast)
        if name == "hgb":
            return _base_hgb(fast=fast)
        if name == "rf":
            return _base_rf(fast=fast)
        if name == "et":
            return _base_et(fast=fast)
        return _base_logit()

    def _fit_member(self, est: Any, X: Any, y: Any, weights: Optional[np.ndarray]) -> Any:
        if weights is not None and len(weights) == len(y):
            if isinstance(est, Pipeline):
                try:
                    est.fit(X, y, clf__sample_weight=weights)
                    return est
                except TypeError:
                    pass
            else:
                try:
                    est.fit(X, y, sample_weight=weights)
                    return est
                except TypeError:
                    pass
        est.fit(X, y)
        return est

    def fit(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> "ChronologicalStackingModel":
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_ser = y if isinstance(y, pd.Series) else pd.Series(y)
        n = len(y_ser)

        # 1. Meta-features cronológicas OOF com purge gap
        oof_meta_rows: List[np.ndarray] = []
        oof_y_rows: List[np.ndarray] = []
        min_stack_len = max(180, (self.gap + 25) * 4)

        if n >= min_stack_len and y_ser.nunique() >= 2:
            try:
                inner_splits = 2 if n >= 8000 else 3
                tscv = TimeSeriesSplit(n_splits=inner_splits, gap=self.gap)
                for tr_idx, va_idx in tscv.split(X_df):
                    y_tr = y_ser.iloc[tr_idx]
                    if y_tr.nunique() < 2 or len(va_idx) < 10:
                        continue
                    w_tr = sample_weight[tr_idx] if (sample_weight is not None and len(sample_weight) == n) else None
                    fold_cols = []
                    for name in self.model_order_:
                        m = self._fit_member(self._make_member(name, fast=True), X_df.iloc[tr_idx], y_tr, w_tr)
                        cls = list(getattr(m, "classes_", []))
                        if 1 in cls:
                            p_up = m.predict_proba(X_df.iloc[va_idx])[:, cls.index(1)]
                        else:
                            p_up = np.full(len(va_idx), 0.5, dtype=float)
                        fold_cols.append(self._to_logit(p_up))
                    oof_meta_rows.append(np.column_stack(fold_cols))
                    oof_y_rows.append(y_ser.iloc[va_idx].to_numpy(dtype=int))
            except Exception:
                oof_meta_rows = []

        self.meta_learner_ = None
        if oof_meta_rows:
            M_oof = np.vstack(oof_meta_rows)
            y_oof = np.concatenate(oof_y_rows)
            if len(np.unique(y_oof)) == 2 and len(y_oof) >= 40:
                try:
                    meta = LogisticRegression(C=0.4, solver="lbfgs", max_iter=1000)
                    meta.fit(M_oof, y_oof)
                    coefs = np.asarray(meta.coef_[0], dtype=float)
                    # Trava anti-inversão: aceita meta-learner apenas se soma dos pesos for estritamente positiva
                    if np.sum(coefs) > 0.10 and np.all(coefs > -0.35):
                        self.meta_learner_ = meta
                        pos_c = np.maximum(0.05, coefs)
                        self.meta_weights_ = pos_c / float(np.sum(pos_c))
                except Exception:
                    self.meta_learner_ = None

        # 2. Refit das 4 famílias base em 100% da janela de treino
        self.base_models_ = {}
        for name in self.model_order_:
            self.base_models_[name] = self._fit_member(self._make_member(name), X_df, y_ser, sample_weight)
        self.classes_ = np.asarray([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        probs_cols = []
        logit_cols = []
        for name in self.model_order_:
            m = self.base_models_[name]
            cls = list(getattr(m, "classes_", []))
            if 1 in cls:
                p_up = np.clip(m.predict_proba(X)[:, cls.index(1)], 1e-5, 1.0 - 1e-5)
            else:
                p_up = np.full(len(X), 0.5, dtype=float)
            probs_cols.append(p_up)
            logit_cols.append(self._to_logit(p_up))

        if self.meta_learner_ is not None:
            M = np.column_stack(logit_cols)
            meta_cls = list(self.meta_learner_.classes_)
            p_stack = self.meta_learner_.predict_proba(M)[:, meta_cls.index(1)] if 1 in meta_cls else np.mean(probs_cols, axis=0)
        else:
            P = np.column_stack(probs_cols)
            p_stack = P @ self.meta_weights_

        p_stack = np.clip(np.asarray(p_stack, dtype=float), 1e-5, 1.0 - 1e-5)
        return np.column_stack([1.0 - p_stack, p_stack])

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def named_estimators_(self) -> Dict[str, Any]:
        return self.base_models_


def _build_estimator(model_type: str = "ensemble", *, gap: int = 12, params: Optional[Dict[str, Any]] = None) -> Any:
    mt = str(model_type or "ensemble").strip().lower()
    if mt == "lgbm":
        return _base_lgbm(params=params)
    if mt == "rf":
        return _base_rf()
    if mt == "et":
        return _base_et()
    if mt == "hgb":
        return _base_hgb()
    if mt == "logit":
        return _base_logit()
    if mt in ("stack", "ensemble"):
        return ChronologicalStackingModel(gap=gap)
    return VotingClassifier(
        estimators=[("rf", _base_rf()), ("et", _base_et()), ("hgb", _base_hgb())],
        voting="soft",
        weights=[2, 2, 2],
    )

