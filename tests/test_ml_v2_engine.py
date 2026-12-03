"""
Testes do Novo Motor de Treinamento Quantitativo ML v2 (FyNex Quant AI)
=======================================================================
Valida:
- Causalidade estrita das 39 features estacionárias v2 (sem vazamento futuro);
- `CausalWinsorScaler`, `ChronologicalStackingModel`, `logit`, `IsotonicCalibratedModel`;
- Ponderação de unicidade López de Prado (`compute_sample_uniqueness_weights`);
- Serialização `ModelPersistence` + SHA-256 + métricas v2 (`engine_version`, `sharpe_ratio`, `max_drawdown_pct`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.ml import (
    ENGINE_VERSION,
    FEATURE_COLUMNS,
    CausalWinsorScaler,
    ChronologicalStackingModel,
    ModelPersistence,
    build_features,
    compute_sample_uniqueness_weights,
    create_target,
    optimize_confidence_threshold,
    predict_signal,
    train_model,
)


def _make_synthetic_ohlcv(n: int = 360, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01 00:00:00", periods=n, freq="4h")
    # Série com ciclos de tendência e reversão para gerar ambas classes no Triple Barrier
    drift = 0.0012 * np.sin(np.linspace(0, 14, n))
    rets = drift + rng.normal(0.0, 0.011, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.002, 0.012, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.002, 0.012, size=n))
    vol = rng.uniform(500.0, 3500.0, size=n)
    return pd.DataFrame({
        "timestamp": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
    })


def test_v2_features_count_and_strict_causality():
    df_full = _make_synthetic_ohlcv(220)
    assert len(FEATURE_COLUMNS) == 39

    feat_full, cols_full = build_features(df_full)
    assert cols_full == list(FEATURE_COLUMNS)

    # Altera drasticamente os últimos 30 candles (futuro) -> passado até índice 160 deve ser idêntico!
    df_mut = df_full.copy()
    df_mut.loc[df_mut.index[170:], "close"] *= 3.5
    df_mut.loc[df_mut.index[170:], "high"] *= 3.5
    df_mut.loc[df_mut.index[170:], "volume"] *= 10.0

    feat_mut, _ = build_features(df_mut)
    past_a = feat_full.iloc[60:160][cols_full].to_numpy(dtype=float)
    past_b = feat_mut.iloc[60:160][cols_full].to_numpy(dtype=float)
    assert np.allclose(past_a, past_b, equal_nan=True, atol=1e-12)


def test_causal_winsor_scaler_clips_outliers():
    rng = np.random.default_rng(1)
    X_tr = rng.normal(0.0, 1.0, size=(200, 4))
    scaler = CausalWinsorScaler(low_q=0.01, high_q=0.99).fit(X_tr)

    X_ext = np.array([[1e6, -1e6, np.nan, np.inf]])
    out = scaler.transform(X_ext)
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) < 10.0


def test_uniqueness_weights_and_v2_stack_logit_persistence(tmp_path):
    df = _make_synthetic_ohlcv(340, seed=19)
    feat_df, fcols = build_features(df)
    ds = create_target(
        feat_df,
        mode="triple_barrier",
        take_profit_pct=0.018,
        stop_loss_pct=0.012,
        horizon_candles=10,
        cost_buffer_pct=0.001,
    )
    assert "_barrier_bars" in ds.columns and "_barrier_ret" in ds.columns

    w = compute_sample_uniqueness_weights(ds, horizon_candles=10)
    assert len(w) == len(ds)
    assert 0.8 <= float(np.mean(w)) <= 1.2
    assert float(np.min(w)) >= 0.40 and float(np.max(w)) <= 2.20

    # Testa arquiteturas v2: `stack` e `logit`
    for mtype in ("logit", "stack"):
        model, prec = train_model(
            ds,
            fcols,
            model_version=1,
            horizon_candles=10,
            tp_pct=0.018,
            sl_pct=0.012,
            confidence_threshold=0.55,
            model_type=mtype,
        )
        m = model.validation_metrics_
        assert m["engine_version"] == ENGINE_VERSION
        assert m["model_type"] == mtype
        assert "sharpe_ratio" in m and "max_drawdown_pct" in m
        pred, p_dn, p_up = predict_signal(model, ds[fcols].iloc[-1:])
        assert pred in (0, 1)
        assert 0.0 <= p_up <= 1.0 and abs((p_up + p_dn) - 1.0) < 1e-6

        if mtype == "stack":
            raw_base = getattr(model, "base_estimator", model)
            assert isinstance(raw_base, ChronologicalStackingModel)
            # Verifica persistência + assinatura SHA-256 + reload limpo
            store = ModelPersistence(models_dir=str(tmp_path / "models_v2"))
            store.save_model(model, 1, prec, fcols, "BTC/USDT", "4h", extra_meta={"validation": m})
            loaded = store.load_latest_model("BTC/USDT", "4h")
            assert loaded is not None
            lm, lver, _, lcols = loaded
            assert lver == 1 and lcols == fcols
            _, _, p_up_reloaded = predict_signal(lm, ds[fcols].iloc[-1:])
            assert abs(p_up_reloaded - p_up) < 1e-9


def test_v2_threshold_optimizer_prefers_risk_adjusted_edge():
    y = np.array([0] * 40 + [1] * 20)
    p = np.concatenate([np.linspace(0.20, 0.58, 40), np.linspace(0.60, 0.85, 20)])
    th, pnl = optimize_confidence_threshold(y, p, tp_pct=0.025, sl_pct=0.014, min_signals=5)
    assert th >= 0.58
    assert pnl > 0.0
