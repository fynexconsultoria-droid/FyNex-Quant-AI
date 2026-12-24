"""
Calibração Híbrida v2 & Otimizador Multi-Objetivo de Limiar (FyNex Quant AI)
=============================================================================
- PlattCalibratedModel: calibração Platt cronológica (100% serializável via joblib)
- IsotonicCalibratedModel: calibração isotônica monotônica cronológica (serializável)
- DynamicCalibrator: ajuste adaptativo do filtro de confiança pela precisão viva
- optimize_confidence_threshold: otimização OOF multi-objetivo (Expectancy, Sharpe,
  Profit Factor e penalização de Max Drawdown + baixa contagem de sinais)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from strategy_config import PAPER_FEE_PCT, PAPER_SLIPPAGE_PCT


class PlattCalibratedModel:
    """
    Calibrador Platt cronológico (100% serializável via joblib) que:
    1. Aprende o mapeamento sigmoide em previsões estritamente fora-da-amostra (sem vazamento).
    2. Mantém o estimador base treinado em 100% da janela mais recente com pesos compostos.
    """

    def __init__(self, base_estimator: Any, calibrator: Optional[LogisticRegression] = None):
        self.base_estimator = base_estimator
        self.calibrator = calibrator
        self.classes_ = np.asarray(getattr(base_estimator, "classes_", [0, 1]))

    @property
    def feature_names_in_(self):
        return getattr(self.base_estimator, "feature_names_in_", None)

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def predict_proba(self, X: Any) -> np.ndarray:
        raw_probs = self.base_estimator.predict_proba(X)
        classes = list(self.classes_)
        if self.calibrator is None or 1 not in classes or raw_probs.shape[1] < 2:
            return raw_probs
        idx_up = classes.index(1)
        p_up_raw = raw_probs[:, idx_up]
        cal_probs = self.calibrator.predict_proba(self._to_logit(p_up_raw))
        cal_classes = list(self.calibrator.classes_)
        p_up_cal = cal_probs[:, cal_classes.index(1)] if 1 in cal_classes else p_up_raw
        p_up_cal = np.clip(p_up_cal, 1e-6, 1.0 - 1e-6)
        out = np.zeros((len(p_up_cal), len(classes)), dtype=float)
        out[:, idx_up] = p_up_cal
        other_idx = 1 - idx_up if len(classes) == 2 else 0
        out[:, other_idx] = 1.0 - p_up_cal
        return out

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        classes = list(self.classes_)
        if 1 not in classes:
            return np.zeros(len(probs), dtype=int)
        return (probs[:, classes.index(1)] >= 0.5).astype(int)


class IsotonicCalibratedModel:
    """
    Calibrador Isotônico Monotônico cronológico (v2, 100% serializável via joblib).
    Ideal para ensembles não-lineares (HGB/Stacking) quando há >= 120 amostras de calibração.
    """

    def __init__(self, base_estimator: Any, calibrator: Optional[IsotonicRegression] = None):
        self.base_estimator = base_estimator
        self.calibrator = calibrator
        self.classes_ = np.asarray(getattr(base_estimator, "classes_", [0, 1]))

    @property
    def feature_names_in_(self):
        return getattr(self.base_estimator, "feature_names_in_", None)

    def predict_proba(self, X: Any) -> np.ndarray:
        raw_probs = self.base_estimator.predict_proba(X)
        classes = list(self.classes_)
        if self.calibrator is None or 1 not in classes or raw_probs.shape[1] < 2:
            return raw_probs
        idx_up = classes.index(1)
        p_up_raw = np.clip(raw_probs[:, idx_up], 1e-6, 1.0 - 1e-6)
        p_up_cal = np.clip(self.calibrator.predict(p_up_raw), 1e-4, 1.0 - 1e-4)
        out = np.zeros((len(p_up_cal), len(classes)), dtype=float)
        out[:, idx_up] = p_up_cal
        other_idx = 1 - idx_up if len(classes) == 2 else 0
        out[:, other_idx] = 1.0 - p_up_cal
        return out

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        classes = list(self.classes_)
        if 1 not in classes:
            return np.zeros(len(probs), dtype=int)
        return (probs[:, classes.index(1)] >= 0.5).astype(int)


class DynamicCalibrator:
    """
    Ajusta dinamicamente o rigor de probabilidade priorizando a PRECISÃO REAL
    dos sinais de compra (classe 1). Nunca afrouxa o limiar usando acurácia global
    em datasets desbalanceados antes de acumular amostra mínima de compras.
    """

    @staticmethod
    def get_calibration(
        rolling_accuracy: float,
        evaluated_count: int,
        base_threshold: float = 0.55,
        buy_precision_pct: Optional[float] = None,
        buy_evaluated_count: Optional[int] = None,
        min_samples: int = 12,
    ) -> Dict[str, Any]:
        if buy_evaluated_count is not None:
            if buy_evaluated_count < min_samples or buy_precision_pct is None:
                return {
                    "threshold": base_threshold,
                    "mode": "CALIBRAÇÃO INICIAL",
                    "badge": "ℹ️",
                    "description": (
                        f"Coletando compras avaliadas ({buy_evaluated_count}/{min_samples}). "
                        f"Régua padrão de {base_threshold:.0%}."
                    ),
                }
            metric = float(buy_precision_pct)
            count = int(buy_evaluated_count)
        else:
            metric = float(rolling_accuracy)
            count = int(evaluated_count)
            if count < min_samples:
                return {
                    "threshold": base_threshold,
                    "mode": "CALIBRAÇÃO INICIAL",
                    "badge": "ℹ️",
                    "description": f"Coletando amostras ({count}/{min_samples}). Régua padrão de {base_threshold:.0%}.",
                }

        if metric < 45.0:
            return {
                "threshold": max(0.65, base_threshold + 0.08),
                "mode": "PROTEÇÃO ATIVA",
                "badge": "🛡️",
                "description": f"Mercado errático (Precisão {metric:.1f}%). Exigência elevada para evitar armadilhas.",
            }
        if metric < 55.0:
            return {
                "threshold": base_threshold,
                "mode": "REGIME NEUTRO",
                "badge": "⚖️",
                "description": f"Precisão em {metric:.1f}%. Operando com confiança padrão de {base_threshold:.0%}.",
            }

        if buy_evaluated_count is None:
            return {
                "threshold": base_threshold,
                "mode": "REGIME FAVORÁVEL",
                "badge": "🚀",
                "description": f"Sincronia positiva ({metric:.1f}%). Mantendo filtro seguro de {base_threshold:.0%}.",
            }

        optimized_th = max(0.55, base_threshold - 0.02)
        return {
            "threshold": optimized_th,
            "mode": "REGIME FAVORÁVEL",
            "badge": "🚀",
            "description": f"Alta sincronia (Precisão {metric:.1f}%). Confiança otimizada para {optimized_th:.0%}.",
        }


def compute_equity_curve_stats(trade_returns_pct: np.ndarray) -> Tuple[float, float]:
    """Calcula `(sharpe_ratio, max_drawdown_pct)` a partir da sequência cronológica de retornos (%)."""
    if len(trade_returns_pct) == 0:
        return 0.0, 0.0
    arr = np.asarray(trade_returns_pct, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 0.0
    # Drawdown relativo composto (nunca ultrapassa 100%)
    equity = np.cumprod(1.0 + np.clip(arr / 100.0, -0.95, 5.0))
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    dd_pct = np.where(running_peak > 0, (running_peak - equity) / running_peak * 100.0, 0.0)
    max_dd = float(np.max(dd_pct)) if len(dd_pct) > 0 else 0.0
    mean_ret = float(np.mean(arr))
    if len(arr) >= 2:
        std = float(np.std(arr, ddof=1))
        if std > 1e-9:
            # Sharpe por trade (mean / std), sem inflação artificial por sqrt(N)
            sharpe = float(mean_ret / std)
        else:
            sharpe = 3.0 if mean_ret > 0 else (-10.0 if mean_ret < 0 else 0.0)
    else:
        sharpe = 1.0 if arr[0] > 0 else (-1.0 if arr[0] < 0 else 0.0)
    return round(float(np.clip(sharpe, -10.0, 15.0)), 3), round(min(100.0, max(0.0, max_dd)), 2)


def deduplicate_signal_mask(
    mask: np.ndarray,
    barrier_bars: Optional[np.ndarray] = None,
    default_hold_bars: int = 1,
) -> np.ndarray:
    """Evita contagem múltipla de trades sobrepostos enquanto uma posição simulada ainda está aberta."""
    m = np.asarray(mask, dtype=bool)
    if len(m) == 0 or not m.any():
        return m
    if barrier_bars is None and default_hold_bars <= 1:
        return m
    out = np.zeros(len(m), dtype=bool)
    bars_arr = np.asarray(barrier_bars, dtype=float) if barrier_bars is not None else None
    next_free = 0
    for i in range(len(m)):
        if m[i] and i >= next_free:
            out[i] = True
            span = int(max(1, round(float(bars_arr[i])))) if (bars_arr is not None and i < len(bars_arr) and math.isfinite(float(bars_arr[i]))) else max(1, int(default_hold_bars))
            next_free = i + span
    return out


def optimize_confidence_threshold(
    y_true: np.ndarray,
    probs_up: np.ndarray,
    tp_pct: float = 0.008,
    sl_pct: float = 0.005,
    fee_pct: float = PAPER_FEE_PCT,
    slippage_pct: float = PAPER_SLIPPAGE_PCT,
    default_threshold: float = 0.55,
    min_signals: int = 5,
    barrier_rets: Optional[np.ndarray] = None,
    barrier_bars: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Otimizador v2 fora da amostra (OOF): encontra o limiar de probabilidade que maximiza
    o score ajustado ao risco usando retornos reais das barreiras (quando fornecidos) e
    deduplicação de posições sobrepostas.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs_up, dtype=float)
    if len(y_arr) == 0:
        return float(default_threshold), 0.0

    roundtrip_cost = 2.0 * (fee_pct + slippage_pct)
    net_win = (tp_pct - roundtrip_cost) * 100.0
    net_loss = (sl_pct + roundtrip_cost) * 100.0
    has_real_rets = barrier_rets is not None and len(barrier_rets) == len(y_arr)
    brets_arr = np.asarray(barrier_rets, dtype=float) if has_real_rets else None
    bbars_arr = np.asarray(barrier_bars, dtype=float) if (barrier_bars is not None and len(barrier_bars) == len(y_arr)) else None

    # Grade adaptativa: inclui limiares calibrados abaixo de 0.50 quando o modelo usa
    # barreiras assimétricas (TP > SL) e calibração Platt em ativos de baixa taxa base
    base_grid = [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72, 0.75]
    be_prob = (net_loss / (net_win + net_loss)) if (net_win + net_loss) > 0 and net_win > 0 else 0.50
    adaptive_floor = max(0.35, min(0.50, round(be_prob + 0.015, 2)))
    low_grid = [round(v, 2) for v in (0.35, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48) if v >= adaptive_floor]
    # Adiciona quantis superiores das probabilidades OOF para nunca ficar sem candidatos
    valid_p = p_arr[np.isfinite(p_arr)]
    quantile_ths = []
    if len(valid_p) >= max(20, min_signals * 2):
        for q in (0.75, 0.80, 0.85, 0.90, 0.94):
            qv = round(float(np.quantile(valid_p, q)), 2)
            if adaptive_floor <= qv <= 0.78:
                quantile_ths.append(qv)
    grid = sorted(set(low_grid + base_grid + quantile_ths))

    best_th = float(default_threshold)
    best_score = (-1e9, -1e9)
    best_pnl = 0.0

    for th in grid:
        raw_mask = p_arr >= th
        mask = deduplicate_signal_mask(raw_mask, bbars_arr) if bbars_arr is not None else raw_mask
        n_sig = int(mask.sum())
        if n_sig < min_signals:
            continue
        if brets_arr is not None:
            trade_rets = (brets_arr[mask] - roundtrip_cost) * 100.0
            trade_rets = trade_rets[np.isfinite(trade_rets)]
            if len(trade_rets) < min_signals:
                continue
            n_sig = len(trade_rets)
            gross_win = float(np.sum(trade_rets[trade_rets > 0]))
            gross_loss = float(abs(np.sum(trade_rets[trade_rets <= 0])))
            pnl_pct = float(np.sum(trade_rets))
        else:
            selected_y = y_arr[mask]
            trade_rets = np.where(selected_y == 1, net_win, -net_loss)
            pnl_pct = float(np.sum(trade_rets))
            hits = int((selected_y == 1).sum())
            misses = n_sig - hits
            gross_win = max(0.0, hits * net_win)
            gross_loss = max(0.0, misses * net_loss)
        pf = min(4.0, gross_win / gross_loss) if gross_loss > 0 else (4.0 if gross_win > 0 else 0.0)
        # Limiares abaixo de 0.50 só são aceitos se comprovarem expectativa positiva e PF >= 1.15 fora da amostra
        if th < 0.50 and (pnl_pct <= 0.0 or pf < 1.15):
            continue
        expectancy = pnl_pct / n_sig
        sharpe, max_dd = compute_equity_curve_stats(trade_rets)
        risk_adj_score = (expectancy * math.sqrt(n_sig) * max(0.25, min(2.5, pf))) + (0.25 * sharpe) - (0.20 * max_dd)
        candidate = (risk_adj_score, pnl_pct)
        if candidate > best_score:
            best_score = candidate
            best_th = float(th)
            best_pnl = pnl_pct

    return round(best_th, 2), round(best_pnl, 2)
