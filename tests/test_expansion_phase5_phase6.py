"""
Testes Automatizados — Fase 5 (Ensemble v3, Meta-Labeling, Regime, Kelly) e Fase 6 (Drift + Champion-Challenger)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.ml.drift_monitor import (
    compute_ks_stat,
    compute_psi,
    evaluate_champion_challenger_shadow,
    evaluate_feature_and_calibration_drift,
)
from core.ml.ensemble_v3 import (
    HybridStackingV3,
    MetaLabelingFilter,
    VolatilityRegimeDetector,
    compute_fractional_kelly_multiplier,
)


def test_hybrid_stacking_v3_learns_positive_weights():
    rng = np.random.default_rng(7)
    n = 400
    y = rng.integers(0, 2, size=n)
    p1 = np.clip(0.30 + 0.45 * y + rng.normal(0, 0.12, size=n), 0.02, 0.98)
    p2 = np.clip(0.35 + 0.35 * y + rng.normal(0, 0.14, size=n), 0.02, 0.98)
    P = np.column_stack([p1, p2])

    stack = HybridStackingV3().fit(P, y)
    assert stack.meta_model_ is not None
    assert np.all(stack.weights_ > 0.0)
    assert abs(float(np.sum(stack.weights_)) - 1.0) < 1e-6

    out = stack.predict_proba(P)
    assert out.shape == (n, 2)
    assert np.all((out >= 0.0) & (out <= 1.0))


def test_meta_labeling_and_kelly_and_regime():
    rng = np.random.default_rng(19)
    n = 160
    p_prim = rng.uniform(0.55, 0.80, size=n)
    p_lg = p_prim + rng.normal(0, 0.05, size=n)
    p_sq = p_prim + rng.normal(0, 0.05, size=n)
    ctx = pd.DataFrame({
        "vol_regime_pct_100": rng.uniform(0.1, 0.9, size=n),
        "spread_to_atr": rng.uniform(0.01, 0.2, size=n),
        "adx_14": rng.uniform(12, 35, size=n),
        "kaufman_er_14": rng.uniform(0.1, 0.7, size=n),
    })
    y_win = ((p_prim - 0.5 * ctx["spread_to_atr"] + rng.normal(0, 0.05, size=n)) > 0.62).astype(int).to_numpy()
    mX = MetaLabelingFilter.build_meta_features(p_prim, p_lg, p_sq, ctx)
    mf = MetaLabelingFilter(threshold=0.50).fit(mX, y_win)
    probs = mf.predict_meta_prob(mX)
    assert probs.shape == (n,)
    assert np.all((probs > 0.0) & (probs < 1.0))

    # Kelly fracionado: edge negativo -> 0.0; edge positivo -> (0, 1.0]
    assert compute_fractional_kelly_multiplier(0.25, tp_pct=0.01, sl_pct=0.01) == 0.0
    k_pos = compute_fractional_kelly_multiplier(0.65, tp_pct=0.02, sl_pct=0.01)
    assert 0.25 <= k_pos <= 1.0

    # Regime detector
    det = VolatilityRegimeDetector()
    chaos = det.classify(vol_regime_pct=0.96, adx_14=30.0, spread_to_atr=0.05)
    assert chaos["allow_entry"] is False and chaos["risk_multiplier"] == 0.0
    calm = det.classify(vol_regime_pct=0.40, adx_14=24.0, spread_to_atr=0.05)
    assert calm["allow_entry"] is True and calm["risk_multiplier"] == 1.0


def test_drift_psi_ks_and_champion_challenger_governance():
    rng = np.random.default_rng(99)
    ref = pd.DataFrame({"f1": rng.normal(0, 1, size=500), "f2": rng.normal(0, 1, size=500)})
    same = pd.DataFrame({"f1": rng.normal(0, 1, size=300), "f2": rng.normal(0, 1, size=300)})
    shifted = pd.DataFrame({"f1": rng.normal(2.5, 1.5, size=300), "f2": rng.normal(-2.0, 1.0, size=300)})

    assert compute_psi(ref["f1"], same["f1"]) < 0.10
    assert compute_psi(ref["f1"], shifted["f1"]) > 0.25
    assert compute_ks_stat(ref["f1"], shifted["f1"]) > 0.50

    ok_rep = evaluate_feature_and_calibration_drift(ref, same, ["f1", "f2"], baseline_brier=0.18, recent_brier=0.185)
    assert ok_rep["severity"] == "ok" and ok_rep["retrain_recommended"] is False

    crit_rep = evaluate_feature_and_calibration_drift(ref, shifted, ["f1", "f2"], baseline_brier=0.18, recent_brier=0.25)
    assert crit_rep["severity"] == "critical" and crit_rep["retrain_recommended"] is True

    champ = {"roc_auc": 0.62, "log_loss": 0.52, "profit_factor": 1.30, "pf_ci_low": 1.05, "deflated_sharpe": 0.30, "buy_signals": 45, "sim_pnl_pct": 18.0}
    better = {"roc_auc": 0.67, "log_loss": 0.48, "profit_factor": 1.65, "pf_ci_low": 1.15, "deflated_sharpe": 0.55, "buy_signals": 60, "sim_pnl_pct": 35.0}
    weak = {"roc_auc": 0.50, "log_loss": 0.68, "profit_factor": 0.90, "pf_ci_low": 0.50, "deflated_sharpe": -0.40, "buy_signals": 12, "sim_pnl_pct": -5.0}

    dec_ok = evaluate_champion_challenger_shadow(better, champ)
    assert dec_ok["promote_in_demo"] is True
    assert dec_ok["requires_human_approval_for_live"] is True

    dec_no = evaluate_champion_challenger_shadow(weak, champ)
    assert dec_no["promote_in_demo"] is False
    assert len(dec_no["reasons"]) >= 3
