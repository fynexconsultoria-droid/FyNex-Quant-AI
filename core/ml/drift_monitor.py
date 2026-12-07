"""
Monitor de Drift & Governança Champion × Challenger (FyNex Quant AI — Fase 6)
=============================================================================
Detecta degradação silenciosa dos modelos em produção e coordena retreino
seguro sem jamais contornar o gate quantitativo nem a aprovação humana Live:

1. `compute_psi`: Population Stability Index por feature (referência vs janela recente).
2. `compute_ks_stat`: estatística Kolmogorov-Smirnov 2-amostras (puro NumPy).
3. `evaluate_feature_and_calibration_drift`: combina drift de features + delta de Brier Score
   em previsões resolvidas para recomendar retreino antecipado.
4. `evaluate_champion_challenger_shadow`: decide promoção de challenger em shadow no Demo.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def compute_psi(
    expected: Sequence[float],
    actual: Sequence[float],
    *,
    bins: int = 10,
) -> float:
    """
    Population Stability Index (PSI):
    - < 0.10: distribuição estável
    - 0.10 a 0.25: mudança moderada (atenção)
    - >= 0.25: drift severo (recomenda retreino)
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 20 or len(act) < 20:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, max(3, int(bins)) + 1)
    edges = np.quantile(exp, quantiles)
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    eps = 1e-4
    exp_pct = np.clip(exp_counts / float(len(exp)), eps, 1.0)
    act_pct = np.clip(act_counts / float(len(act)), eps, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 5)


def compute_ks_stat(expected: Sequence[float], actual: Sequence[float]) -> float:
    """Estatística Kolmogorov-Smirnov 2-amostras [0, 1] implementada em NumPy puro."""
    a = np.sort(np.asarray(expected, dtype=float))
    b = np.sort(np.asarray(actual, dtype=float))
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 10 or len(b) < 10:
        return 0.0
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / float(len(a))
    cdf_b = np.searchsorted(b, grid, side="right") / float(len(b))
    return round(float(np.max(np.abs(cdf_a - cdf_b))), 5)


def evaluate_feature_and_calibration_drift(
    reference_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    baseline_brier: Optional[float] = None,
    recent_brier: Optional[float] = None,
    psi_warn: float = 0.15,
    psi_critical: float = 0.25,
    brier_delta_critical: float = 0.035,
) -> Dict[str, Any]:
    """
    Avalia drift nas features (PSI + KS) e degradação de calibração (Brier Score).
    Retorna diagnóstico pronto para o agendador de retreino e para o Dashboard.
    """
    per_feature: List[Dict[str, Any]] = []
    for col in feature_cols:
        if col not in reference_df.columns or col not in recent_df.columns:
            continue
        psi = compute_psi(reference_df[col].to_numpy(), recent_df[col].to_numpy())
        ks = compute_ks_stat(reference_df[col].to_numpy(), recent_df[col].to_numpy())
        per_feature.append({"feature": str(col), "psi": psi, "ks": ks})

    per_feature.sort(key=lambda x: x["psi"], reverse=True)
    critical_feats = [f for f in per_feature if f["psi"] >= psi_critical]
    warn_feats = [f for f in per_feature if psi_warn <= f["psi"] < psi_critical]
    max_psi = per_feature[0]["psi"] if per_feature else 0.0
    mean_psi = round(float(np.mean([f["psi"] for f in per_feature])), 5) if per_feature else 0.0

    brier_delta = None
    brier_degraded = False
    if baseline_brier is not None and recent_brier is not None:
        brier_delta = round(float(recent_brier) - float(baseline_brier), 5)
        brier_degraded = brier_delta >= brier_delta_critical

    if len(critical_feats) >= 2 or max_psi >= (psi_critical * 1.4) or brier_degraded:
        severity = "critical"
        retrain_recommended = True
    elif len(critical_feats) == 1 or len(warn_feats) >= 3:
        severity = "warn"
        retrain_recommended = True
    else:
        severity = "ok"
        retrain_recommended = False

    return {
        "severity": severity,
        "retrain_recommended": retrain_recommended,
        "features_checked": len(per_feature),
        "max_psi": max_psi,
        "mean_psi": mean_psi,
        "critical_feature_count": len(critical_feats),
        "warn_feature_count": len(warn_feats),
        "top_drifted_features": per_feature[:5],
        "brier_delta": brier_delta,
        "brier_degraded": brier_degraded,
    }


def evaluate_champion_challenger_shadow(
    challenger_metrics: Dict[str, Any],
    champion_metrics: Optional[Dict[str, Any]],
    *,
    min_shadow_trades: int = 30,
    min_roc_auc: float = 0.52,
    min_profit_factor: float = 1.15,
    require_human_approval_for_live: bool = True,
) -> Dict[str, Any]:
    """
    Avalia se um Challenger (ex.: SeqNet ONNX ou Ensemble v5) superou o Champion
    em shadow mode no Demo sob o gate estatístico rígido.
    """
    reasons: List[str] = []
    auc = float(challenger_metrics.get("roc_auc", 0.5) or 0.5)
    ll = float(challenger_metrics.get("log_loss", 1.0) or 1.0)
    pf = float(challenger_metrics.get("profit_factor", 0.0) or 0.0)
    pf_lo = float(challenger_metrics.get("pf_ci_low", 0.0) or 0.0)
    dsr = float(challenger_metrics.get("deflated_sharpe", 0.0) or 0.0)
    trades = int(challenger_metrics.get("buy_signals", 0) or 0)
    pnl = float(challenger_metrics.get("sim_pnl_pct", 0.0) or 0.0)

    if auc < min_roc_auc:
        reasons.append(f"roc_auc={auc:.4f} < {min_roc_auc}")
    if trades < min_shadow_trades:
        reasons.append(f"trades={trades} < {min_shadow_trades}")
    if pf < min_profit_factor:
        reasons.append(f"profit_factor={pf:.2f} < {min_profit_factor}")
    if pf_lo < 1.0:
        reasons.append(f"pf_ci_low={pf_lo:.2f} < 1.00")
    if dsr <= 0.0:
        reasons.append(f"deflated_sharpe={dsr:.3f} <= 0")
    if pnl <= 0.0:
        reasons.append(f"sim_pnl_pct={pnl:+.2f}% <= 0%")

    beats_champion = True
    if champion_metrics:
        champ_ll = float(champion_metrics.get("log_loss", 1.0) or 1.0)
        champ_pf = float(champion_metrics.get("profit_factor", 0.0) or 0.0)
        if ll > champ_ll + 0.005 and pf <= champ_pf:
            beats_champion = False
            reasons.append(f"nao_superou_campeao(ll={ll:.4f} vs {champ_ll:.4f}, pf={pf:.2f} vs {champ_pf:.2f})")

    approved_demo = (len(reasons) == 0) and beats_champion
    return {
        "promote_in_demo": approved_demo,
        "eligible_for_live_proposal": approved_demo,
        "requires_human_approval_for_live": bool(require_human_approval_for_live),
        "reasons": reasons,
    }
