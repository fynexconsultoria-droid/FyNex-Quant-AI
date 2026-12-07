"""
Benchmark Quantitativo Congelado & Validação Estatística (FyNex Quant AI — Fase 0)
==================================================================================
Fornece a régua justa e determinística para comparar qualquer família de modelos
(árvores, boosting, redes neurais e ensembles) sob o mesmo conjunto de ativos,
custos e regras estatísticas:

1. Combinatorial Purged Cross-Validation (CPCV) com purge e embargo explícitos.
2. Intervalo de Confiança por Bootstrap para Profit Factor (`bootstrap_profit_factor_ci`).
3. Deflated Sharpe Ratio (`compute_deflated_sharpe_ratio`, Bailey & López de Prado).
4. Avaliação padronizada (`evaluate_model_cpcv`) com gate mínimo de trades (>= 30).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from core.ml.calibration import compute_equity_curve_stats, deduplicate_signal_mask
from core.ml.models import configure_training_resources
from strategy_config import PAPER_FEE_PCT, PAPER_SLIPPAGE_PCT

MIN_BENCHMARK_TRADES = 30


def _norm_cdf(x: float) -> float:
    """CDF da Normal padrão sem dependência de SciPy."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf_approx(p: float) -> float:
    """Aproximação de Beasley-Springer-Moro para quantil da Normal padrão (0 < p < 1)."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def combinatorial_purged_splits(
    n_samples: int,
    *,
    n_groups: int = 6,
    k_test_groups: int = 2,
    purge_bars: int = 12,
    embargo_bars: int = 12,
    max_splits: Optional[int] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Gera pares `(train_idx, test_idx)` via Combinatorial Purged Cross-Validation (CPCV).
    Remove `purge_bars` imediatamente antes de cada bloco de teste e `embargo_bars`
    imediatamente depois de cada bloco de teste para zerar vazamento de Triple Barrier.
    """
    n = int(n_samples)
    if n < 20 or n_groups < 2 or k_test_groups < 1 or k_test_groups >= n_groups:
        return

    bounds = np.linspace(0, n, n_groups + 1, dtype=int)
    groups = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_groups)]
    combos = list(itertools.combinations(range(n_groups), k_test_groups))
    if max_splits is not None and max_splits > 0 and len(combos) > max_splits:
        step = np.linspace(0, len(combos) - 1, max_splits, dtype=int)
        combos = [combos[i] for i in sorted(set(step.tolist()))]

    all_idx = np.arange(n, dtype=int)
    purge = max(0, int(purge_bars))
    embargo = max(0, int(embargo_bars))

    for test_group_ids in combos:
        test_mask = np.zeros(n, dtype=bool)
        exclude_mask = np.zeros(n, dtype=bool)
        for gid in test_group_ids:
            start, end = groups[gid]
            test_mask[start:end] = True
            p_start = max(0, start - purge)
            e_end = min(n, end + embargo)
            exclude_mask[p_start:e_end] = True
        train_idx = all_idx[~exclude_mask]
        test_idx = all_idx[test_mask]
        if len(train_idx) >= 20 and len(test_idx) >= 10:
            yield train_idx, test_idx


def bootstrap_profit_factor_ci(
    trade_returns: Sequence[float],
    *,
    n_bootstrap: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
    cap: float = 10.0,
) -> Tuple[float, float, float]:
    """
    Calcula `(pf_point, pf_ci_low, pf_ci_high)` por bootstrap vetorizado sobre retornos de trades.
    Retorna `(0.0, 0.0, 0.0)` se houver menos de 2 trades.
    """
    arr = np.asarray(trade_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0

    def _pf(x: np.ndarray) -> float:
        wins = float(np.sum(x[x > 0.0]))
        losses = float(abs(np.sum(x[x <= 0.0])))
        if losses > 0.0:
            return float(min(cap, wins / losses))
        return float(cap) if wins > 0.0 else 0.0

    pf_point = _pf(arr)
    if n < 2 or n_bootstrap < 10:
        return round(pf_point, 4), round(pf_point, 4), round(pf_point, 4)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    samples = arr[idx]
    wins = np.sum(np.where(samples > 0.0, samples, 0.0), axis=1)
    losses = np.abs(np.sum(np.where(samples <= 0.0, samples, 0.0), axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        pfs = np.where(losses > 0.0, np.minimum(cap, wins / losses), np.where(wins > 0.0, cap, 0.0))

    lo = float(np.quantile(pfs, alpha / 2.0))
    hi = float(np.quantile(pfs, 1.0 - alpha / 2.0))
    return round(pf_point, 4), round(lo, 4), round(hi, 4)


def compute_deflated_sharpe_ratio(
    trade_returns: Sequence[float],
    *,
    n_trials: int = 5,
) -> float:
    """
    Deflated Sharpe Ratio (Bailey & López de Prado, 2014):
    probabilidade [0, 1] de o Sharpe observado superar o máximo esperado sob múltiplos testes,
    corrigido por assimetria e curtose. Convertido para escore centrado em 0 (`dsr - 0.5`)
    apenas quando necessário — esta função retorna o DSR clássico em `[-1, 1]` onde
    valores `> 0.0` indicam Sharpe estatisticamente acima do limiar de múltiplos testes
    (equivalente a `prob_sr > 0.5`).
    """
    arr = np.asarray(trade_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return 0.0
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return 0.0
    mean = float(np.mean(arr))
    sr = mean / std

    # Assimetria e curtose (excesso + 3 = curtose bruta)
    z = (arr - mean) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    # Sharpe máximo esperado sob N trials (aprox. Euler-Mascheroni)
    trials = max(1, int(n_trials))
    if trials <= 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = _norm_ppf_approx(1.0 - 1.0 / trials)
        z2 = _norm_ppf_approx(1.0 - 1.0 / (trials * math.e))
        sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(max(1, n - 1))

    denom_sq = max(1e-9, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2))
    z_stat = (sr - sr_star) * math.sqrt(max(1, n - 1)) / math.sqrt(denom_sq)
    prob = _norm_cdf(z_stat)
    # Retorna escore centrado em 0: > 0 significa > 50% de confiança acima do ruído de múltiplos testes
    return round(float(prob - 0.5) * 2.0, 4)


def compute_trade_returns(
    y_true: np.ndarray,
    probs_up: np.ndarray,
    *,
    confidence_threshold: float = 0.55,
    tp_pct: float = 0.008,
    sl_pct: float = 0.005,
    fee_pct: float = PAPER_FEE_PCT,
    slippage_pct: float = PAPER_SLIPPAGE_PCT,
    barrier_rets: Optional[np.ndarray] = None,
    barrier_bars: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extrai `(buy_mask, trade_rets_pct)` aplicando deduplicação e custos reais."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs_up, dtype=float)
    raw_mask = p_arr >= float(confidence_threshold)
    has_bars = barrier_bars is not None and len(barrier_bars) == len(y_arr)
    buy_mask = deduplicate_signal_mask(raw_mask, barrier_bars) if has_bars else raw_mask
    if int(buy_mask.sum()) == 0:
        return buy_mask, np.asarray([], dtype=float)

    roundtrip_cost = 2.0 * (float(fee_pct) + float(slippage_pct))
    if barrier_rets is not None and len(barrier_rets) == len(y_arr):
        raw = np.asarray(barrier_rets, dtype=float)[buy_mask]
        trade_rets = (raw - roundtrip_cost) * 100.0
        trade_rets = np.where(np.isfinite(trade_rets), trade_rets, -(sl_pct + roundtrip_cost) * 100.0)
    else:
        net_win = (tp_pct - roundtrip_cost) * 100.0
        net_loss = (sl_pct + roundtrip_cost) * 100.0
        selected_y = y_arr[buy_mask]
        trade_rets = np.where(selected_y == 1, net_win, -net_loss)
    return buy_mask, trade_rets


def evaluate_model_cpcv(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_factory: Callable[[], Any],
    *,
    n_groups: int = 6,
    k_test_groups: int = 2,
    purge_bars: int = 12,
    embargo_bars: int = 12,
    max_splits: int = 6,
    confidence_threshold: float = 0.55,
    tp_pct: float = 0.008,
    sl_pct: float = 0.005,
    fee_pct: float = PAPER_FEE_PCT,
    slippage_pct: float = PAPER_SLIPPAGE_PCT,
    n_trials: int = 5,
    max_threads: int = 3,
) -> Dict[str, Any]:
    """
    Avalia um estimador (via `model_factory`) em CPCV estritamente purgado com embargo,
    calculando ROC-AUC, Log-Loss, Brier, PF com IC por bootstrap e Deflated Sharpe Ratio.
    """
    configure_training_resources(max_threads=max_threads)
    feat_list = [c for c in feature_cols if c in df.columns]
    X = df[feat_list].astype(np.float32)
    y = df["Target"].astype(int)
    brets = df["_barrier_ret"].to_numpy(dtype=float) if "_barrier_ret" in df.columns else None
    bbars = df["_barrier_bars"].to_numpy(dtype=float) if "_barrier_bars" in df.columns else None

    oof_y: List[np.ndarray] = []
    oof_p: List[np.ndarray] = []
    oof_brets: List[np.ndarray] = []
    oof_bbars: List[np.ndarray] = []
    fold_aucs: List[float] = []
    fold_lls: List[float] = []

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
    for tr_idx, te_idx in splits:
        y_tr = y.iloc[tr_idx]
        y_te = y.iloc[te_idx]
        if y_tr.nunique() < 2 or y_te.nunique() < 2:
            continue
        est = model_factory()
        est.fit(X.iloc[tr_idx], y_tr)
        classes = list(getattr(est, "classes_", []))
        if 1 not in classes:
            continue
        p_up = np.clip(est.predict_proba(X.iloc[te_idx])[:, classes.index(1)], 1e-5, 1.0 - 1e-5)
        y_te_arr = y_te.to_numpy(dtype=int)
        oof_y.append(y_te_arr)
        oof_p.append(p_up)
        if brets is not None:
            oof_brets.append(brets[te_idx])
        if bbars is not None:
            oof_bbars.append(bbars[te_idx])
        fold_aucs.append(float(roc_auc_score(y_te_arr, p_up)))
        fold_lls.append(float(log_loss(y_te_arr, np.column_stack([1.0 - p_up, p_up]), labels=[0, 1])))

    if not oof_y:
        return {
            "samples": int(len(df)),
            "splits": 0,
            "roc_auc": 0.5,
            "log_loss": 0.6931,
            "brier_score": 0.25,
            "buy_signals": 0,
            "precision_buy": 0.0,
            "profit_factor": 0.0,
            "pf_ci_low": 0.0,
            "pf_ci_high": 0.0,
            "sim_pnl_pct": 0.0,
            "sharpe_ratio": 0.0,
            "deflated_sharpe": 0.0,
            "max_drawdown_pct": 0.0,
            "passed_benchmark_gate": False,
            "gate_reasons": ["no_valid_cpcv_splits"],
        }

    all_y = np.concatenate(oof_y)
    all_p = np.concatenate(oof_p)
    all_brets = np.concatenate(oof_brets) if oof_brets else None
    all_bbars = np.concatenate(oof_bbars) if oof_bbars else None

    auc = float(roc_auc_score(all_y, all_p)) if len(np.unique(all_y)) == 2 else 0.5
    ll = float(log_loss(all_y, np.column_stack([1.0 - all_p, all_p]), labels=[0, 1]))
    brier = float(brier_score_loss(all_y, all_p))

    buy_mask, trade_rets = compute_trade_returns(
        all_y,
        all_p,
        confidence_threshold=confidence_threshold,
        tp_pct=tp_pct,
        sl_pct=sl_pct,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        barrier_rets=all_brets,
        barrier_bars=all_bbars,
    )
    buy_signals = int(buy_mask.sum())
    prec_buy = float((all_y[buy_mask] == 1).mean()) if buy_signals > 0 else 0.0
    pf, pf_lo, pf_hi = bootstrap_profit_factor_ci(trade_rets)
    sim_pnl = float(np.sum(trade_rets)) if len(trade_rets) > 0 else 0.0
    sharpe, max_dd = compute_equity_curve_stats(trade_rets) if len(trade_rets) > 0 else (0.0, 0.0)
    dsr = compute_deflated_sharpe_ratio(trade_rets, n_trials=n_trials)

    reasons: List[str] = []
    if auc < 0.52:
        reasons.append(f"roc_auc={auc:.4f} < 0.52")
    if buy_signals < MIN_BENCHMARK_TRADES:
        reasons.append(f"buy_signals={buy_signals} < {MIN_BENCHMARK_TRADES}")
    if pf < 1.15:
        reasons.append(f"profit_factor={pf:.2f} < 1.15")
    if pf_lo < 1.0:
        reasons.append(f"pf_ci_low={pf_lo:.2f} < 1.00")
    if dsr <= 0.0:
        reasons.append(f"deflated_sharpe={dsr:.3f} <= 0")
    if sim_pnl <= 0.0:
        reasons.append(f"sim_pnl_pct={sim_pnl:+.2f}% <= 0%")

    return {
        "samples": int(len(df)),
        "splits": len(fold_aucs),
        "roc_auc": round(auc, 4),
        "roc_auc_mean_fold": round(float(np.mean(fold_aucs)), 4),
        "log_loss": round(ll, 4),
        "brier_score": round(brier, 4),
        "buy_signals": buy_signals,
        "precision_buy": round(prec_buy, 4),
        "profit_factor": pf,
        "pf_ci_low": pf_lo,
        "pf_ci_high": pf_hi,
        "sim_pnl_pct": round(sim_pnl, 2),
        "sharpe_ratio": round(float(sharpe), 4),
        "deflated_sharpe": dsr,
        "max_drawdown_pct": round(float(max_dd), 2),
        "passed_benchmark_gate": len(reasons) == 0,
        "gate_reasons": reasons,
    }
