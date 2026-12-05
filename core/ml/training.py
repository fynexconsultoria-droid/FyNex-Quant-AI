"""
Motor de Treinamento Quantitativo v2 — Stacking Cronológico & Validação Purgada (FyNex Quant AI)
================================================================================================
Refatoração completa de nova geração (`engine_version = "v2_quant_stack"`):
1. `CausalWinsorScaler`: clipagem winsorizada causal [0.5%, 99.5%] aprendida apenas no treino.
2. 5 arquiteturas heterogêneas v2:
   - `hgb`: HistGradientBoosting v2 (subsampling de colunas, max_leaf_nodes=15, L2=8.0)
   - `rf`: RandomForest v2 (subsampling 80%, baixa variância)
   - `et`: ExtraTrees v2 (bootstrap 80%, anti-ruído)
   - `logit`: Pipeline Linear Robusto (CausalWinsorScaler → RobustScaler → LogisticRegression L2)
   - `stack` / `ensemble`: `ChronologicalStackingModel` (Meta-Learner OOF cronológico purgado)
3. Ponderação composta: Recência Exponencial × Unicidade López de Prado × Hard-Examples reais.
4. Calibração Híbrida Cronológica (Platt vs. Isotonic monotônica, escolhe menor Brier OOF).
5. Validação Purged Walk-Forward com Embargo (5 folds), Sharpe Ratio e Max Drawdown OOF.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from core.logging_setup import logger
from core.ml.calibration import (
    IsotonicCalibratedModel,
    PlattCalibratedModel,
    compute_equity_curve_stats,
    deduplicate_signal_mask,
    optimize_confidence_threshold,
)
from core.ml.labeling import compute_sample_uniqueness_weights
from strategy_config import PAPER_FEE_PCT, PAPER_SLIPPAGE_PCT

ENGINE_VERSION = "v2_quant_stack"


class InsufficientLabelsError(ValueError):
    """Lançada quando o dataset de treino não possui exemplos suficientes das duas classes."""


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


def predict_prob_up(model: Any, X: Any) -> float:
    """Retorna a probabilidade da classe 1 (ALTA) de forma segura usando `model.classes_`."""
    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        return 0.0
    probs = model.predict_proba(X)[0]
    idx_up = classes.index(1)
    if idx_up >= len(probs):
        return 0.0
    return float(probs[idx_up])


def predict_signal(model: Any, X: Any) -> Tuple[int, float, float]:
    """Retorna `(pred, prob_down, prob_up)` em uma única passagem pelo modelo."""
    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        return 0, 1.0, 0.0
    prob_up = predict_prob_up(model, X)
    prob_down = max(0.0, min(1.0, 1.0 - prob_up))
    pred = 1 if prob_up >= 0.5 else 0
    return pred, prob_down, prob_up


_TREE_JOBS = max(1, min(4, (os.cpu_count() or 2)))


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
            ("clf", LogisticRegression(C=0.35, solver="lbfgs", max_iter=400)),
        ]
    )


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
                    meta = LogisticRegression(C=0.4, solver="lbfgs", max_iter=300)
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


def _build_estimator(model_type: str = "ensemble", *, gap: int = 12) -> Any:
    mt = str(model_type or "ensemble").strip().lower()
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


def _compute_recency_weights(n: int, decay_floor: float = 0.25) -> np.ndarray:
    """Pesos exponenciais crescentes (candles mais recentes recebem maior peso), normalizados para média 1."""
    if n <= 1:
        return np.ones(max(1, n), dtype=float)
    floor = max(0.05, min(1.0, float(decay_floor)))
    raw = np.geomspace(floor, 1.0, num=n)
    return raw / float(np.mean(raw))


def _fit_with_weights(estimator: Any, X: Any, y: Any, weights: Optional[np.ndarray]) -> Any:
    is_calibrated_voting = (
        isinstance(estimator, CalibratedClassifierCV)
        and isinstance(getattr(estimator, "estimator", None), VotingClassifier)
    )
    if weights is not None and len(weights) == len(y) and not is_calibrated_voting:
        if isinstance(estimator, Pipeline):
            try:
                estimator.fit(X, y, clf__sample_weight=weights)
                return estimator
            except TypeError:
                pass
        else:
            try:
                estimator.fit(X, y, sample_weight=weights)
                return estimator
            except TypeError:
                pass
    estimator.fit(X, y)
    return estimator


def _combine_sample_weights(
    n: int,
    extra_sample_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Combina ponderação temporal (recência) com reforço de unicidade/exemplos difíceis."""
    w = _compute_recency_weights(n)
    if extra_sample_weights is not None and len(extra_sample_weights) == n:
        ext = np.asarray(extra_sample_weights, dtype=float)
        ext = np.where(np.isfinite(ext) & (ext > 0.0), ext, 1.0)
        w = w * ext
        mean_w = float(np.mean(w))
        if mean_w > 0 and np.isfinite(mean_w):
            w = w / mean_w
    return w


def _fit_calibrated_pipeline(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    model_type: str = "ensemble",
    gap: int = 15,
    calibrate_probabilities: bool = True,
    extra_sample_weights: Optional[np.ndarray] = None,
) -> Any:
    """
    Ajusta o estimador v2 e aplica Calibração Híbrida Cronológica (Platt vs. Isotonic monotônica):
    escolhe a calibração com menor Brier Score estritamente fora da amostra (mantendo trava anti-inversão).
    """
    w_full = _combine_sample_weights(len(y_fit), extra_sample_weights)
    base_full = _build_estimator(model_type, gap=gap)
    _fit_with_weights(base_full, X_fit, y_fit, w_full)

    min_class_count = int(y_fit.value_counts().min()) if y_fit.nunique() >= 2 else 0
    cal_split = int(len(X_fit) * 0.8)
    cal_train_end = cal_split - max(0, int(gap))

    if (
        calibrate_probabilities
        and min_class_count >= 10
        and len(X_fit) >= max(80, (gap + 15) * 3)
        and cal_train_end >= 30
        and (len(X_fit) - cal_split) >= 20
    ):
        y_pre = y_fit.iloc[:cal_train_end]
        y_cal = y_fit.iloc[cal_split:]
        if y_pre.nunique() >= 2 and y_cal.nunique() >= 2 and int(y_cal.value_counts().min()) >= 3:
            try:
                pre_extra = (
                    extra_sample_weights[:cal_train_end]
                    if (extra_sample_weights is not None and len(extra_sample_weights) == len(y_fit))
                    else None
                )
                pre_model = _build_estimator(model_type, gap=gap)
                _fit_with_weights(
                    pre_model,
                    X_fit.iloc[:cal_train_end],
                    y_pre,
                    _combine_sample_weights(len(y_pre), pre_extra),
                )
                classes = list(getattr(pre_model, "classes_", []))
                if 1 in classes:
                    p_cal_raw = pre_model.predict_proba(X_fit.iloc[cal_split:])[:, classes.index(1)]
                    y_cal_arr = y_cal.to_numpy(dtype=int)

                    # P1-08: Sub-split cronológico 70/30 dentro da janela de calibração para escolher
                    # raw vs Platt vs Isotonic ESTRITAMENTE fora da amostra (evita overfitting do Isotonic).
                    n_cal = len(y_cal_arr)
                    sub_split = int(n_cal * 0.70)
                    use_oos_sub = (
                        n_cal >= 60
                        and len(np.unique(y_cal_arr[:sub_split])) >= 2
                        and len(np.unique(y_cal_arr[sub_split:])) >= 2
                    )
                    p_fit_cal = p_cal_raw[:sub_split] if use_oos_sub else p_cal_raw
                    y_fit_cal = y_cal_arr[:sub_split] if use_oos_sub else y_cal_arr
                    p_ev_cal = p_cal_raw[sub_split:] if use_oos_sub else p_cal_raw
                    y_ev_cal = y_cal_arr[sub_split:] if use_oos_sub else y_cal_arr

                    raw_brier = float(brier_score_loss(y_ev_cal, np.clip(p_ev_cal, 0.0, 1.0)))
                    best_cal_kind = "none"
                    best_cal_brier = raw_brier + 0.008

                    # 1. Candidato Platt (sigmoide paramétrica com trava estrita de inclinação positiva)
                    platt_eval = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200)
                    platt_eval.fit(PlattCalibratedModel._to_logit(p_fit_cal), y_fit_cal)
                    slope = float(platt_eval.coef_[0][0]) if getattr(platt_eval, "coef_", None) is not None else 0.0
                    if slope >= 0.15:
                        p_platt_ev = platt_eval.predict_proba(PlattCalibratedModel._to_logit(p_ev_cal))[:, list(platt_eval.classes_).index(1)]
                        platt_brier = float(brier_score_loss(y_ev_cal, p_platt_ev))
                        if platt_brier <= best_cal_brier:
                            best_cal_brier = platt_brier
                            best_cal_kind = "platt"

                    # 2. Candidato Isotonic monotônico (somente com sub-split OOS >= 160 amostras e melhora real OOS)
                    if use_oos_sub and n_cal >= 160 and slope >= 0.25:
                        try:
                            iso_eval = IsotonicRegression(y_min=0.02, y_max=0.95, out_of_bounds="clip", increasing=True)
                            iso_eval.fit(np.clip(p_fit_cal, 1e-6, 1.0 - 1e-6), y_fit_cal)
                            p_iso_ev = np.clip(iso_eval.predict(np.clip(p_ev_cal, 1e-6, 1.0 - 1e-6)), 1e-4, 1.0 - 1e-4)
                            iso_brier = float(brier_score_loss(y_ev_cal, p_iso_ev))
                            raw_ll = float(log_loss(y_ev_cal, np.column_stack([1.0 - np.clip(p_ev_cal, 1e-5, 1.0 - 1e-5), np.clip(p_ev_cal, 1e-5, 1.0 - 1e-5)]), labels=[0, 1]))
                            iso_ll = float(log_loss(y_ev_cal, np.column_stack([1.0 - p_iso_ev, p_iso_ev]), labels=[0, 1]))
                            if (iso_brier + 0.004 < best_cal_brier) and (iso_ll < raw_ll):
                                best_cal_brier = iso_brier
                                best_cal_kind = "isotonic"
                        except Exception:
                            pass

                    # Reajusta o calibrador vencedor em toda a janela de calibração OOF
                    if best_cal_kind == "platt":
                        platt_final = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200)
                        platt_final.fit(PlattCalibratedModel._to_logit(p_cal_raw), y_cal_arr)
                        if float(platt_final.coef_[0][0]) >= 0.15:
                            return PlattCalibratedModel(base_estimator=base_full, calibrator=platt_final)
                    elif best_cal_kind == "isotonic":
                        iso_final = IsotonicRegression(y_min=0.02, y_max=0.95, out_of_bounds="clip", increasing=True)
                        iso_final.fit(np.clip(p_cal_raw, 1e-6, 1.0 - 1e-6), y_cal_arr)
                        return IsotonicCalibratedModel(base_estimator=base_full, calibrator=iso_final)
            except Exception as exc:
                logger.warning(f"⚠️ Calibração híbrida cronológica falhou ({exc}); usando estimador base.")
    return base_full


def _compute_validation_metrics(
    y_true: np.ndarray,
    probs_up: np.ndarray,
    preds: np.ndarray,
    tp_pct: float = 0.008,
    sl_pct: float = 0.005,
    confidence_threshold: float = 0.55,
    fee_pct: float = PAPER_FEE_PCT,
    slippage_pct: float = PAPER_SLIPPAGE_PCT,
    barrier_rets: Optional[np.ndarray] = None,
    barrier_bars: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Calcula métricas orientadas a lucro e risco usando `_barrier_ret` e deduplicação de trades quando disponíveis."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs_up, dtype=float)
    pred_arr = np.asarray(preds, dtype=int)

    acc = float(accuracy_score(y_arr, pred_arr)) if len(y_arr) > 0 else 0.5
    brier = float(brier_score_loss(y_arr, np.clip(p_arr, 0.0, 1.0))) if len(y_arr) > 0 else 0.25

    raw_buy_mask = (pred_arr == 1) & (p_arr >= confidence_threshold)
    has_bars = barrier_bars is not None and len(barrier_bars) == len(y_arr)
    buy_mask = deduplicate_signal_mask(raw_buy_mask, barrier_bars) if has_bars else raw_buy_mask
    buy_signals = int(buy_mask.sum())
    if buy_signals > 0:
        selected_y = y_arr[buy_mask]
        buy_hits = int((selected_y == 1).sum())
        buy_misses = buy_signals - buy_hits
        prec_buy = float(buy_hits / buy_signals)
        roundtrip_cost = 2.0 * (fee_pct + slippage_pct)
        has_real_rets = barrier_rets is not None and len(barrier_rets) == len(y_arr)
        if has_real_rets:
            real_rets_raw = np.asarray(barrier_rets, dtype=float)[buy_mask]
            trade_rets = (real_rets_raw - roundtrip_cost) * 100.0
            trade_rets = np.where(np.isfinite(trade_rets), trade_rets, -(sl_pct + roundtrip_cost) * 100.0)
            gross_win = float(np.sum(trade_rets[trade_rets > 0]))
            gross_loss = float(abs(np.sum(trade_rets[trade_rets <= 0])))
            sim_pnl_pct = float(np.sum(trade_rets))
        else:
            net_win = (tp_pct - roundtrip_cost) * 100.0
            net_loss = (sl_pct + roundtrip_cost) * 100.0
            if net_win >= 0:
                gross_win = buy_hits * net_win
                gross_loss = buy_misses * net_loss
            else:
                gross_win = 0.0
                gross_loss = buy_misses * net_loss + buy_hits * abs(net_win)
            sim_pnl_pct = gross_win - gross_loss
            trade_rets = np.where(selected_y == 1, net_win, -net_loss)
        profit_factor = float(min(10.0, gross_win / gross_loss)) if gross_loss > 0 else (10.0 if gross_win > 0 else 0.0)
        expectancy_pct = float(sim_pnl_pct / buy_signals)
        sharpe_ratio, max_drawdown_pct = compute_equity_curve_stats(trade_rets)
    else:
        prec_buy = 0.0
        sim_pnl_pct = 0.0
        profit_factor = 0.0
        expectancy_pct = 0.0
        sharpe_ratio = 0.0
        max_drawdown_pct = 0.0

    ll = 0.693
    auc = 0.5
    if len(y_arr) > 0 and len(np.unique(y_arr)) == 2:
        p_clip = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
        probs_2d = np.column_stack([1.0 - p_clip, p_clip])
        ll = float(log_loss(y_arr, probs_2d, labels=[0, 1]))
        try:
            auc = float(roc_auc_score(y_arr, p_clip))
        except Exception:
            auc = 0.5

    return {
        "accuracy": acc,
        "precision_buy": prec_buy,
        "buy_signals": buy_signals,
        "brier_score": brier,
        "sim_pnl_pct": float(sim_pnl_pct),
        "profit_factor": round(profit_factor, 3),
        "expectancy_pct": round(expectancy_pct, 4),
        "sharpe_ratio": sharpe_ratio,
        "max_drawdown_pct": max_drawdown_pct,
        "roc_auc": round(auc, 4),
        "log_loss": ll,
    }


def _empty_validation_metrics(include_folds: bool = False) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "accuracy": 0.5,
        "precision_buy": 0.0,
        "buy_signals": 0,
        "brier_score": 0.25,
        "sim_pnl_pct": 0.0,
        "profit_factor": 0.0,
        "expectancy_pct": 0.0,
        "sharpe_ratio": 0.0,
        "max_drawdown_pct": 0.0,
        "roc_auc": 0.5,
        "log_loss": 0.693,
    }
    if include_folds:
        metrics["folds"] = 0
    return metrics


def evaluate_model_on_dataset(
    model: Any,
    df: pd.DataFrame,
    feature_cols: List[str],
    tp_pct: float = 0.008,
    sl_pct: float = 0.005,
    confidence_threshold: float = 0.55,
    fee_pct: float = PAPER_FEE_PCT,
    slippage_pct: float = PAPER_SLIPPAGE_PCT,
) -> Dict[str, float]:
    """Avalia um modelo já treinado em um dataset (usado para comparar campeão vs desafiante)."""
    if df.empty or "Target" not in df.columns:
        return _empty_validation_metrics()
    X = df[feature_cols]
    y = df["Target"].to_numpy(dtype=int)
    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        probs_up = np.zeros(len(X), dtype=float)
        preds = np.zeros(len(X), dtype=int)
    else:
        idx_up = classes.index(1)
        probs_up = model.predict_proba(X)[:, idx_up]
        preds = model.predict(X)
    b_rets = df["_barrier_ret"].to_numpy(dtype=float) if "_barrier_ret" in df.columns else None
    b_bars = df["_barrier_bars"].to_numpy(dtype=float) if "_barrier_bars" in df.columns else None
    return _compute_validation_metrics(
        y, probs_up, preds,
        tp_pct=tp_pct, sl_pct=sl_pct, confidence_threshold=confidence_threshold,
        fee_pct=fee_pct, slippage_pct=slippage_pct,
        barrier_rets=b_rets, barrier_bars=b_bars,
    )


def evaluate_walk_forward(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_splits: int = 5,
    horizon_candles: int = 12,
    tp_pct: float = 0.008,
    sl_pct: float = 0.005,
    confidence_threshold: float = 0.55,
    model_type: str = "ensemble",
    calibrate_probabilities: bool = True,
    extra_sample_weights: Optional[np.ndarray] = None,
    fee_pct: float = PAPER_FEE_PCT,
    slippage_pct: float = PAPER_SLIPPAGE_PCT,
) -> Dict[str, float]:
    """Validação cruzada temporal Purged Walk-Forward com Embargo (`gap = horizon + embargo`)."""
    X = df[feature_cols]
    y = df["Target"]
    embargo = max(1, int(horizon_candles) // 4) if horizon_candles > 0 else 0
    gap = max(0, int(horizon_candles) + embargo)

    min_needed = (gap + 15) * 3
    if len(df) < max(40, min_needed) or y.nunique() < 2:
        # Fallback sem embargo extra quando o dataset é compacto
        gap = max(0, int(horizon_candles))
        if len(df) < max(40, (gap + 15) * 3) or y.nunique() < 2:
            return _empty_validation_metrics(include_folds=True)

    max_possible_splits = max(2, (len(df) - gap - 10) // max(25, gap + 15))
    effective_splits = max(2, min(max(2, n_splits), max_possible_splits))

    try:
        tscv = TimeSeriesSplit(n_splits=effective_splits, gap=gap)
        splits = list(tscv.split(X))
    except ValueError:
        return _empty_validation_metrics(include_folds=True)

    oof_y: List[np.ndarray] = []
    oof_p: List[np.ndarray] = []
    oof_preds: List[np.ndarray] = []
    oof_brets: List[np.ndarray] = []
    oof_bbars: List[np.ndarray] = []
    has_bret = "_barrier_ret" in df.columns
    has_bbar = "_barrier_bars" in df.columns
    valid_folds = 0

    for train_idx, test_idx in splits:
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr = y.iloc[train_idx]
        if y_tr.nunique() < 2 or len(X_te) == 0:
            continue
        # P1-09: Pesos de unicidade calculados estritamente dentro de df.iloc[train_idx] (zero vazamento de teste)
        fold_uniq = compute_sample_uniqueness_weights(df.iloc[train_idx], horizon_candles=max(1, gap))
        if extra_sample_weights is not None and len(extra_sample_weights) == len(df):
            fold_extra = fold_uniq * np.asarray(extra_sample_weights, dtype=float)[train_idx]
        else:
            fold_extra = fold_uniq
        clf = _fit_calibrated_pipeline(
            X_tr,
            y_tr,
            model_type=model_type,
            gap=gap,
            calibrate_probabilities=calibrate_probabilities,
            extra_sample_weights=fold_extra,
        )
        classes = list(getattr(clf, "classes_", []))
        if 1 in classes:
            probs_up = clf.predict_proba(X_te)[:, classes.index(1)]
            preds = (probs_up >= 0.5).astype(int)
        else:
            probs_up = np.zeros(len(X_te), dtype=float)
            preds = np.zeros(len(X_te), dtype=int)
        oof_y.append(y.iloc[test_idx].to_numpy(dtype=int))
        oof_p.append(probs_up)
        oof_preds.append(preds)
        if has_bret:
            oof_brets.append(df["_barrier_ret"].iloc[test_idx].to_numpy(dtype=float))
        if has_bbar:
            oof_bbars.append(df["_barrier_bars"].iloc[test_idx].to_numpy(dtype=float))
        valid_folds += 1

    if valid_folds == 0 or not oof_y:
        return _empty_validation_metrics(include_folds=True)

    all_y = np.concatenate(oof_y)
    all_p = np.concatenate(oof_p)
    all_preds = np.concatenate(oof_preds)
    all_brets = np.concatenate(oof_brets) if oof_brets else None
    all_bbars = np.concatenate(oof_bbars) if oof_bbars else None

    agg = _compute_validation_metrics(
        all_y,
        all_p,
        all_preds,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        confidence_threshold=confidence_threshold,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        barrier_rets=all_brets,
        barrier_bars=all_bbars,
    )
    opt_th, opt_pnl = optimize_confidence_threshold(
        all_y,
        all_p,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        default_threshold=confidence_threshold,
        barrier_rets=all_brets,
        barrier_bars=all_bbars,
    )
    agg["optimal_threshold"] = opt_th
    agg["optimal_sim_pnl_pct"] = opt_pnl
    agg["folds"] = valid_folds
    return agg


def should_promote_challenger(
    challenger_metrics: Dict[str, float],
    champion_metrics: Optional[Dict[str, float]],
    min_precision_buy: float = 0.50,
    min_buy_signals: int = 20,
    min_profit_factor: float = 1.15,
) -> bool:
    """
    Decide se o modelo desafiante deve substituir o campeão atual usando comparação
    normalizada por trade (expectativa/trade + profit_factor + ROC-AUC), com travas
    anti-overfitting e anti-degeneração.
    """
    chal_prec = float(challenger_metrics.get("precision_buy", 0.0))
    chal_acc = float(challenger_metrics.get("accuracy", 0.5))

    if "sim_pnl_pct" in challenger_metrics:
        chal_pnl = float(challenger_metrics["sim_pnl_pct"])
        chal_buys = int(challenger_metrics.get("buy_signals", 0))
        chal_pf = float(challenger_metrics.get("profit_factor", 0.0) or 0.0)
        if chal_buys < min_buy_signals or chal_prec < min_precision_buy or chal_pnl <= 0.0:
            return False
        if "profit_factor" in challenger_metrics and chal_pf < min_profit_factor:
            return False
        if challenger_metrics.get("roc_auc") is not None and float(challenger_metrics["roc_auc"]) < 0.52:
            return False
        if (
            challenger_metrics.get("holdout_precision_buy") is not None
            and float(challenger_metrics["holdout_precision_buy"]) <= 0.0
        ):
            return False
        if not champion_metrics or "sim_pnl_pct" not in champion_metrics:
            return True
        champ_prec = float(champion_metrics.get("precision_buy", 0.0))
        champ_pnl = float(champion_metrics["sim_pnl_pct"])
        champ_buys = max(1, int(champion_metrics.get("buy_signals", 1) or 1))
        chal_exp = chal_pnl / max(1, chal_buys)
        champ_exp = champ_pnl / champ_buys
        return chal_exp > max(0.0, champ_exp) and chal_prec >= (champ_prec - 0.01)

    if chal_acc <= 0.05:
        return False
    if not champion_metrics:
        return True
    champ_prec = float(champion_metrics.get("precision_buy", 0.0))
    champ_acc = float(champion_metrics.get("accuracy", 0.5))
    chal_score = 0.6 * chal_prec + 0.4 * chal_acc
    champ_score = 0.6 * champ_prec + 0.4 * champ_acc
    return chal_score >= (champ_score - 0.005) and (chal_prec >= min_precision_buy or chal_score >= champ_score)


def _extract_top_features(final_model: Any, feature_cols: List[str]) -> Tuple[str, List[Dict[str, Any]]]:
    raw_final = getattr(final_model, "base_estimator", final_model)
    imp_vec: Optional[np.ndarray] = None
    if hasattr(raw_final, "feature_importances_"):
        imp_vec = np.asarray(raw_final.feature_importances_, dtype=float)
    elif isinstance(raw_final, Pipeline):
        clf = raw_final.named_steps.get("clf")
        if clf is not None and hasattr(clf, "coef_"):
            coef = np.abs(np.asarray(clf.coef_[0], dtype=float))
            s = float(np.sum(coef))
            if s > 0:
                imp_vec = coef / s
    elif hasattr(raw_final, "named_estimators_"):
        parts = []
        for name in ("rf", "et"):
            est = raw_final.named_estimators_.get(name)
            if est is not None and hasattr(est, "feature_importances_"):
                parts.append(np.asarray(est.feature_importances_, dtype=float))
        if parts:
            imp_vec = np.mean(parts, axis=0)

    if imp_vec is None or len(imp_vec) != len(feature_cols):
        return "N/A", []

    importances = pd.Series(imp_vec, index=feature_cols).sort_values(ascending=False)
    top_str = ", ".join([f"{k}: {v:.1%}" for k, v in importances.head(3).items()])
    top_list = [
        {"feature": str(k), "importance": round(float(v), 4)}
        for k, v in importances.head(6).items()
    ]
    return top_str, top_list


def train_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    model_version: int = 1,
    train_split_ratio: float = 0.8,
    calibrate_probabilities: bool = True,
    refit_full: bool = True,
    horizon_candles: int = 12,
    tp_pct: float = 0.008,
    sl_pct: float = 0.005,
    confidence_threshold: float = 0.55,
    min_pos_rate: float = 0.05,
    max_pos_rate: float = 0.95,
    check_balance: bool = True,
    model_type: str = "ensemble",
    run_walk_forward_eval: bool = True,
    extra_sample_weights: Optional[np.ndarray] = None,
    fee_pct: float = PAPER_FEE_PCT,
    slippage_pct: float = PAPER_SLIPPAGE_PCT,
) -> Tuple[Any, float]:
    """
    Treina/Retreina o classificador v2 (`stack`/`ensemble`, `hgb`, `et`, `rf` ou `logit`)
    com pesos de unicidade López de Prado, Purged Walk-Forward com Embargo e
    Calibração Híbrida Cronológica.
    """
    if df.empty or "Target" not in df.columns:
        raise InsufficientLabelsError("Dataset vazio ou sem coluna Target.")

    X = df[feature_cols]
    y = df["Target"]

    if y.nunique() < 2:
        raise InsufficientLabelsError(
            f"Dataset de treino possui apenas 1 classe ({list(y.unique())}) em {len(df)} amostras. "
            f"Treinamento abortado para evitar modelo degenerado."
        )

    pos_rate = float(y.mean())
    if check_balance and (pos_rate < min_pos_rate or pos_rate > max_pos_rate):
        raise InsufficientLabelsError(
            f"Taxa de rótulos positivos fora da faixa aceitável ({pos_rate:.1%}, exigido "
            f"{min_pos_rate:.0%}–{max_pos_rate:.0%}) em {len(df)} amostras. "
            f"Revise TP/SL/horizonte do timeframe."
        )

    gap = max(0, int(horizon_candles))
    split_index = max(1, int(len(df) * train_split_ratio))
    if gap > 0 and split_index <= gap + 15:
        raise InsufficientLabelsError(
            f"Dataset curto demais para manter purge gap={gap} ({len(df)} amostras)."
        )
    train_end = max(1, split_index - gap)

    X_train, X_test = X.iloc[:train_end], X.iloc[split_index:]
    y_train = y.iloc[:train_end]

    if y_train.nunique() < 2:
        raise InsufficientLabelsError(
            f"Split de treino possui apenas 1 classe ({list(y_train.unique())}). "
            f"Ajuste os parâmetros de alvo ou aguarde mais dados."
        )

    # P1-09: Pesos de unicidade calculados separadamente por split (sem vazamento do holdout/teste)
    uniq_w_train = compute_sample_uniqueness_weights(df.iloc[:train_end], horizon_candles=max(1, gap))
    uniq_w_full = compute_sample_uniqueness_weights(df, horizon_candles=max(1, gap))
    has_extra_w = extra_sample_weights is not None and len(extra_sample_weights) == len(df)
    combined_fit_extra = (
        uniq_w_full * np.asarray(extra_sample_weights, dtype=float)
        if has_extra_w
        else uniq_w_full
    )

    if run_walk_forward_eval:
        base_eval_model = _fit_calibrated_pipeline(
            X_train,
            y_train,
            model_type=model_type,
            gap=gap,
            calibrate_probabilities=calibrate_probabilities,
            extra_sample_weights=uniq_w_train,
        )
        holdout_m = (
            evaluate_model_on_dataset(
                base_eval_model, df.iloc[split_index:], feature_cols,
                tp_pct=tp_pct, sl_pct=sl_pct, confidence_threshold=confidence_threshold,
                fee_pct=fee_pct, slippage_pct=slippage_pct,
            )
            if len(X_test) > 0
            else _empty_validation_metrics()
        )
        wf_splits = 3 if len(df) >= 12000 else 5
        wf_metrics = evaluate_walk_forward(
            df, feature_cols, n_splits=wf_splits, horizon_candles=gap,
            tp_pct=tp_pct, sl_pct=sl_pct, confidence_threshold=confidence_threshold,
            model_type=model_type,
            calibrate_probabilities=calibrate_probabilities,
            extra_sample_weights=None,
            fee_pct=fee_pct,
            slippage_pct=slippage_pct,
        )
    else:
        holdout_m = _empty_validation_metrics()
        wf_metrics = _empty_validation_metrics(include_folds=True)

    use_wf = wf_metrics["folds"] > 0
    src = wf_metrics if use_wf else holdout_m
    accuracy = src["accuracy"]
    precision_buy = src["precision_buy"]
    brier_score = src["brier_score"]
    sim_pnl_pct = src["sim_pnl_pct"]
    buy_signals = src["buy_signals"]
    profit_factor = src.get("profit_factor", holdout_m["profit_factor"])
    expectancy_pct = src.get("expectancy_pct", holdout_m["expectancy_pct"])
    sharpe_ratio = src.get("sharpe_ratio", holdout_m.get("sharpe_ratio", 0.0))
    max_drawdown_pct = src.get("max_drawdown_pct", holdout_m.get("max_drawdown_pct", 0.0))
    roc_auc = src.get("roc_auc", holdout_m["roc_auc"])
    optimal_threshold = wf_metrics.get("optimal_threshold", confidence_threshold)
    optimal_sim_pnl_pct = wf_metrics.get("optimal_sim_pnl_pct", sim_pnl_pct)

    X_fit = X if refit_full else X_train
    y_fit = y if refit_full else y_train
    fit_extra = combined_fit_extra if refit_full else uniq_w_train

    final_model = _fit_calibrated_pipeline(
        X_fit,
        y_fit,
        model_type=model_type,
        gap=gap,
        calibrate_probabilities=calibrate_probabilities,
        extra_sample_weights=fit_extra,
    )

    top_feats, top_features_list = _extract_top_features(final_model, feature_cols)
    calibrator_kind = (
        "isotonic"
        if isinstance(final_model, IsotonicCalibratedModel)
        else ("platt" if isinstance(final_model, PlattCalibratedModel) else "none")
    )

    final_model.validation_metrics_ = {
        "engine_version": ENGINE_VERSION,
        "model_type": model_type,
        "calibrator": calibrator_kind,
        "accuracy": float(accuracy),
        "holdout_accuracy": float(holdout_m["accuracy"]),
        "precision_buy": float(precision_buy),
        "holdout_precision_buy": float(holdout_m["precision_buy"]),
        "buy_signals": int(buy_signals),
        "brier_score": float(brier_score),
        "sim_pnl_pct": float(sim_pnl_pct),
        "profit_factor": float(profit_factor),
        "expectancy_pct": float(expectancy_pct),
        "sharpe_ratio": float(sharpe_ratio),
        "max_drawdown_pct": float(max_drawdown_pct),
        "roc_auc": float(roc_auc),
        "optimal_threshold": float(optimal_threshold),
        "optimal_sim_pnl_pct": float(optimal_sim_pnl_pct),
        "top_features": top_features_list,
        "log_loss": float(src.get("log_loss", 0.693)),
        "folds": int(wf_metrics.get("folds", 0)),
        "samples": int(len(df)),
        "positive_rate": float(pos_rate),
    }

    if run_walk_forward_eval:
        logger.info(
            f"⚡ [ML v2 #{model_version} | {model_type.upper()} | {calibrator_kind}] Amostras: {len(df)} (Pos: {pos_rate:.1%}) | "
            f"Prec: {precision_buy * 100:.1f}% ({buy_signals} sinais) | PF: {profit_factor:.2f} | "
            f"Sharpe: {sharpe_ratio:.2f} | MaxDD: {max_drawdown_pct:.1f}% | AUC: {roc_auc:.3f} | "
            f"PnL: {sim_pnl_pct:+.2f}% | Th Ótimo: {optimal_threshold:.0%}"
        )
        logger.info(f"   Top Features: {top_feats}")

    return final_model, float(precision_buy)
