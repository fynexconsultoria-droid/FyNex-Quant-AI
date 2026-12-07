"""
Testes Automatizados — Fase 2 (Features v3 + Dataset Global) e Fase 3 (LightGBM + Optuna)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.database import TradingDatabase
from core.ml.features_v3 import (
    V3_EXTRA_FEATURE_COLUMNS,
    build_features_v3,
    compute_fracdiff_ffd,
    prune_correlated_features,
)
from core.ml.global_dataset import build_global_pooled_dataset
from core.ml.models import _build_estimator, is_lightgbm_available
from core.ml.tuner import tune_lgbm_cpcv


def _synth_ohlcv(n: int = 220, step_hours: int = 4, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    ts = [base + timedelta(hours=step_hours * i) for i in range(n)]
    rets = rng.normal(0.0005, 0.008, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.002, 0.002, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.002, 0.002, size=n)))
    vol = rng.uniform(50.0, 500.0, size=n)
    spread = np.full(n, 0.0002)
    return pd.DataFrame({
        "timestamp": pd.to_datetime(ts),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "spread": spread,
    })


def test_features_v3_and_strict_mtf_causality():
    df_4h = _synth_ohlcv(240, step_hours=4, seed=1)
    df_1d = _synth_ohlcv(50, step_hours=24, seed=2)

    out1, cols1 = build_features_v3(df_4h, daily_df=df_1d)
    for c in V3_EXTRA_FEATURE_COLUMNS:
        assert c in cols1
        assert c in out1.columns
        assert np.all(np.isfinite(out1[c].to_numpy()))

    # Teste estrito de causalidade: alterar o ÚLTIMO candle D1 não pode mudar linhas 4h anteriores
    df_1d_mut = df_1d.copy()
    df_1d_mut.loc[df_1d_mut.index[-1], "close"] *= 2.5
    out2, _ = build_features_v3(df_4h, daily_df=df_1d_mut)
    assert np.allclose(out1["d1_return_1"].iloc[:180].to_numpy(), out2["d1_return_1"].iloc[:180].to_numpy())


def test_fracdiff_is_causal():
    s = pd.Series(np.linspace(100.0, 150.0, 80))
    fd1 = compute_fracdiff_ffd(s, d=0.4)
    s_mut = s.copy()
    s_mut.iloc[-1] = 999.0
    fd2 = compute_fracdiff_ffd(s_mut, d=0.4)
    assert np.allclose(fd1.iloc[:-1].dropna().to_numpy(), fd2.iloc[:-1].dropna().to_numpy())


def test_prune_correlated_keeps_ids_and_drops_duplicates():
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, size=200)
    df = pd.DataFrame({
        "a": x,
        "a_dup": x * 1.001 + rng.normal(0, 0.001, size=200),
        "b": rng.normal(0, 1, size=200),
        "asset_id": np.zeros(200),
        "asset_class_id": np.ones(200),
    })
    kept = prune_correlated_features(df, list(df.columns), max_corr=0.94)
    assert "a" in kept
    assert "a_dup" not in kept
    assert "b" in kept
    assert "asset_id" in kept and "asset_class_id" in kept


def test_global_pooled_dataset_and_db_registration(tmp_path):
    db = TradingDatabase(db_path=str(tmp_path / "global_v3.db"))
    for idx, sym in enumerate(["XAU/USD", "EUR/USD"]):
        db.save_candles(sym, "4h", _synth_ohlcv(260, step_hours=4, seed=10 + idx))
        db.save_candles(sym, "1d", _synth_ohlcv(60, step_hours=24, seed=20 + idx))

    df_g, fcols, meta = build_global_pooled_dataset(
        db,
        symbols=["XAU/USD", "EUR/USD"],
        timeframe="4h",
        register_in_db=True,
    )
    assert len(df_g) > 200
    assert "asset_id" in fcols and "asset_class_id" in fcols
    assert meta["row_count"] == len(df_g)
    assert df_g[fcols[0]].dtype == np.float32


def test_lgbm_estimator_and_optuna_tuner():
    assert is_lightgbm_available() is True
    est = _build_estimator("lgbm")
    assert est.__class__.__name__ == "LGBMClassifier"

    rng = np.random.default_rng(42)
    n = 320
    x1 = rng.normal(0, 1, size=n).astype(np.float32)
    x2 = rng.normal(0, 1, size=n).astype(np.float32)
    y = (x1 - 0.5 * x2 + rng.normal(0, 0.7, size=n) > 0).astype(int)
    df = pd.DataFrame({"f1": x1, "f2": x2, "Target": y, "_sample_weight": np.ones(n, dtype=np.float32)})

    est.fit(df[["f1", "f2"]], y)
    probs = est.predict_proba(df[["f1", "f2"]])
    assert probs.shape == (n, 2)

    tuned = tune_lgbm_cpcv(df, ["f1", "f2"], n_trials=2, n_groups=4, k_test_groups=1, purge_bars=4, embargo_bars=4, max_splits=2)
    assert tuned["trials"] == 2
    assert isinstance(tuned["best_params"], dict) and len(tuned["best_params"]) > 0
