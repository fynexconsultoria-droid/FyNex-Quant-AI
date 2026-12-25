"""
Ensemble Híbrido v3, Meta-Labeling, Regime & Kelly Fracionado (FyNex Quant AI — Fase 5)
=======================================================================================
Combina as previsões das famílias heterogêneas (LightGBM Global v3 + FyNex-SeqNet ONNX + Logit)
com 4 camadas causais orientadas a risco:

1. `HybridStackingV3`: Meta-Learner L2 sobre logits OOF com trava anti-inversão.
2. `MetaLabelingFilter` (López de Prado): segundo classificador leve que decide
   "entrar ou pular" um sinal primário usando concordância entre modelos, regime e custo.
3. `VolatilityRegimeDetector`: classifica o mercado em `calm_trend`, `normal` ou `extreme_chaos`
   e aplica fator de proteção de risco.
4. `compute_fractional_kelly_multiplier`: dimensiona o risco proporcionalmente à probabilidade
   calibrada e ao payoff TP/SL (com teto conservador pelo RiskManager).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def _to_logit(p: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(p, dtype=float), 1e-5, 1.0 - 1e-5)
    return np.log(c / (1.0 - c))


class HybridStackingV3:
    """
    Combina probabilidades OOF de `lgbm`, `seqnet` (e opcionalmente `logit`) via
    Regressão Logística L2 com trava anti-inversão (todos os pesos finais >= 0 e soma = 1).
    """

    def __init__(self, C: float = 0.5):
        self.C = float(C)
        self.weights_: np.ndarray = np.array([0.55, 0.45], dtype=float)
        self.intercept_: float = 0.0
        self.meta_model_: Optional[LogisticRegression] = None
        self.n_sources_: int = 2

    def fit(self, probs_matrix: np.ndarray, y: np.ndarray) -> "HybridStackingV3":
        P = np.asarray(probs_matrix, dtype=float)
        if P.ndim != 2 or P.shape[1] < 2:
            raise ValueError("probs_matrix deve ter shape (N, K) com K >= 2.")
        self.n_sources_ = P.shape[1]
        y_arr = np.asarray(y, dtype=int)
        logits = _to_logit(P)

        if len(np.unique(y_arr)) == 2 and len(y_arr) >= 40:
            lr = LogisticRegression(C=self.C, solver="lbfgs", max_iter=1000)
            lr.fit(logits, y_arr)
            coefs = np.asarray(lr.coef_[0], dtype=float)
            # Trava anti-inversão: aceita meta-learner apenas se todos os pesos forem não-negativos relevantes
            if float(np.sum(coefs)) > 0.15 and np.all(coefs > -0.25):
                self.meta_model_ = lr
                pos = np.maximum(0.05, coefs)
                self.weights_ = pos / float(np.sum(pos))
                self.intercept_ = float(lr.intercept_[0])
                return self

        self.meta_model_ = None
        self.weights_ = np.full(self.n_sources_, 1.0 / self.n_sources_, dtype=float)
        self.intercept_ = 0.0
        return self

    def predict_proba(self, probs_matrix: np.ndarray) -> np.ndarray:
        P = np.asarray(probs_matrix, dtype=float)
        if self.meta_model_ is not None:
            logits = _to_logit(P)
            p_up = self.meta_model_.predict_proba(logits)[:, 1]
        else:
            p_up = P @ self.weights_
        p_up = np.clip(np.asarray(p_up, dtype=float), 1e-5, 1.0 - 1e-5)
        return np.column_stack([1.0 - p_up, p_up])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": [round(float(w), 5) for w in self.weights_],
            "intercept": round(float(self.intercept_), 5),
            "used_meta_learner": self.meta_model_ is not None,
        }


class MetaLabelingFilter:
    """
    Meta-Labeling (López de Prado, Cap. 3):
    Treinado APENAS sobre os sinais candidatos gerados pelo modelo primário,
    prevendo `P(trade vencedor | sinal primário, concordância, regime, custo)`.
    """

    META_COLS: Tuple[str, ...] = (
        "p_primary",
        "model_agreement",
        "model_spread",
        "vol_regime_pct_100",
        "spread_to_atr",
        "adx_14",
        "kaufman_er_14",
    )

    def __init__(self, threshold: float = 0.50, C: float = 0.4):
        self.threshold = float(threshold)
        self.C = float(C)
        self.clf_: Optional[LogisticRegression] = None
        self.medians_: np.ndarray = np.zeros(len(self.META_COLS), dtype=float)
        self.scales_: np.ndarray = np.ones(len(self.META_COLS), dtype=float)

    @classmethod
    def build_meta_features(
        cls,
        p_primary: np.ndarray,
        p_lgbm: np.ndarray,
        p_seqnet: np.ndarray,
        context_df: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        n = len(p_primary)
        p_prim = np.asarray(p_primary, dtype=float)
        p_lg = np.asarray(p_lgbm, dtype=float)
        p_sq = np.asarray(p_seqnet, dtype=float)
        spread = np.abs(p_lg - p_sq)
        agreement = 1.0 - spread

        def _col(name: str, default: float) -> np.ndarray:
            if context_df is not None and name in context_df.columns:
                arr = pd.to_numeric(context_df[name], errors="coerce").fillna(default).to_numpy(dtype=float)
                if len(arr) == n:
                    return np.where(np.isfinite(arr), arr, default)
            return np.full(n, default, dtype=float)

        return np.column_stack([
            p_prim,
            agreement,
            spread,
            _col("vol_regime_pct_100", 0.5),
            _col("spread_to_atr", 0.05),
            _col("adx_14", 20.0),
            _col("kaufman_er_14", 0.3),
        ])

    def fit(self, meta_X: np.ndarray, y_trade_win: np.ndarray) -> "MetaLabelingFilter":
        X = np.asarray(meta_X, dtype=float)
        y = np.asarray(y_trade_win, dtype=int)
        if len(y) < 30 or len(np.unique(y)) < 2:
            self.clf_ = None
            return self
        self.medians_ = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        X_f = np.where(np.isfinite(X), X, self.medians_)
        std = np.std(X_f, axis=0)
        self.scales_ = np.where(std > 1e-6, std, 1.0)
        X_sc = np.clip((X_f - self.medians_) / self.scales_, -5.0, 5.0)
        lr = LogisticRegression(C=self.C, solver="lbfgs", max_iter=1000)
        lr.fit(X_sc, y)
        self.clf_ = lr
        return self

    def predict_meta_prob(self, meta_X: np.ndarray) -> np.ndarray:
        X = np.asarray(meta_X, dtype=float)
        if self.clf_ is None:
            return np.full(len(X), 0.5, dtype=float)
        X_f = np.where(np.isfinite(X), X, self.medians_)
        X_sc = np.clip((X_f - self.medians_) / self.scales_, -5.0, 5.0)
        return np.clip(self.clf_.predict_proba(X_sc)[:, 1], 1e-4, 1.0 - 1e-4)

    def should_enter(self, meta_X: np.ndarray) -> np.ndarray:
        if self.clf_ is None:
            return np.ones(len(meta_X), dtype=bool)
        return self.predict_meta_prob(meta_X) >= self.threshold


class VolatilityRegimeDetector:
    """
    Detector causal de regime de mercado baseado em quantil de volatilidade e força de tendência (ADX).
    Reduz ou pausa risco em regimes de caos extremo onde modelos direcionais perdem edge.
    """

    def __init__(
        self,
        chaos_vol_pct: float = 0.93,
        elevated_vol_pct: float = 0.80,
        min_trend_adx: float = 18.0,
    ):
        self.chaos_vol_pct = float(chaos_vol_pct)
        self.elevated_vol_pct = float(elevated_vol_pct)
        self.min_trend_adx = float(min_trend_adx)

    def classify(
        self,
        *,
        vol_regime_pct: float,
        adx_14: float = 20.0,
        spread_to_atr: float = 0.05,
    ) -> Dict[str, Any]:
        vp = float(vol_regime_pct) if math.isfinite(vol_regime_pct) else 0.5
        adx = float(adx_14) if math.isfinite(adx_14) else 20.0
        sp_atr = float(spread_to_atr) if math.isfinite(spread_to_atr) else 0.05

        if vp >= self.chaos_vol_pct or sp_atr >= 0.45:
            return {"regime": "extreme_chaos", "risk_multiplier": 0.0, "allow_entry": False}
        if vp >= self.elevated_vol_pct:
            return {"regime": "high_volatility", "risk_multiplier": 0.65, "allow_entry": True}
        if adx >= self.min_trend_adx:
            return {"regime": "calm_trend", "risk_multiplier": 1.0, "allow_entry": True}
        return {"regime": "chop_range", "risk_multiplier": 0.80, "allow_entry": True}


def compute_fractional_kelly_multiplier(
    prob_win: float,
    *,
    tp_pct: float,
    sl_pct: float,
    kelly_fraction: float = 0.25,
    min_mult: float = 0.25,
    max_mult: float = 1.0,
) -> float:
    """
    Calcula multiplicador de tamanho [0.0 .. max_mult] via Kelly Fracionado:
        f* = (p * b - q) / b,  onde b = tp_pct / sl_pct
    Retorna 0.0 se a expectativa matemática for <= 0 (proteção fail-closed).
    """
    p = float(np.clip(prob_win, 0.0, 1.0))
    tp = max(1e-6, float(tp_pct))
    sl = max(1e-6, float(sl_pct))
    b = tp / sl
    q = 1.0 - p
    full_kelly = (p * b - q) / b
    if not math.isfinite(full_kelly) or full_kelly <= 0.0:
        return 0.0
    frac = full_kelly * max(0.05, min(1.0, float(kelly_fraction)))
    # Normaliza para multiplicador sobre o lote-base do RiskManager (25% full Kelly -> ~1.0x teto)
    scaled = frac / 0.10
    return round(float(min(max_mult, max(min_mult, scaled))), 3)
