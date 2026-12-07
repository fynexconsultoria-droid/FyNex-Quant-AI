"""
Testes Unitários — Modo Shadow v5 (LightGBM Global v3 + FyNex-SeqNet ONNX)
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.bot.shadow_v5 import clear_shadow_v5_cache, evaluate_and_log_shadow_v5
from core.database import TradingDatabase
from core.logging_setup import DEFAULT_MODELS_DIR


def _synth_ohlcv(n: int = 160, step_hours: int = 4, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ts = [base + timedelta(hours=step_hours * i) for i in range(n)]
    close = 2600.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.005, size=n)))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * 1.003
    low = np.minimum(open_, close) * 0.997
    return pd.DataFrame({
        "timestamp": pd.to_datetime(ts),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": rng.uniform(50.0, 400.0, size=n),
        "spread": np.full(n, 0.0002),
    })


def test_shadow_v5_runs_with_real_onnx_and_lgbm_and_persists(tmp_path):
    clear_shadow_v5_cache()
    db = TradingDatabase(db_path=str(tmp_path / "shadow.db"))
    db.save_candles("XAU/USD", "4h", _synth_ohlcv(160, step_hours=4, seed=1))
    db.save_candles("XAU/USD", "1d", _synth_ohlcv(60, step_hours=24, seed=2))

    # Usa os artefatos reais exportados em models/ (ONNX + LightGBM Global v3)
    res = evaluate_and_log_shadow_v5(
        db=db,
        symbol="XAU/USD",
        timeframe="4h",
        candle_timestamp=1_796_000_000_000,
        entry_price=2650.0,
        champion_prob_up=0.61,
        models_dir=DEFAULT_MODELS_DIR,
        log_event=False,
    )
    if os.path.exists(os.path.join(DEFAULT_MODELS_DIR, "seqnet_GLOBAL_MULTI_4h.json")):
        assert res is not None
        assert 0.0 < res["prob_seqnet"] < 1.0
        assert 0.0 < res["prob_lgbm"] < 1.0
        assert 0.0 < res["prob_ensemble"] < 1.0
        assert res["regime"] in ("calm_trend", "chop_range", "high_volatility", "extreme_chaos")

        rows = db.get_shadow_summary(symbol="XAU/USD", timeframe="4h")
        assert len(rows) == 1
        assert abs(rows[0]["prob_ensemble"] - res["prob_ensemble"]) < 1e-5
        assert abs(rows[0]["champion_prob_up"] - 0.61) < 1e-5


def test_shadow_v5_fails_silently_when_models_missing(tmp_path):
    clear_shadow_v5_cache()
    db = TradingDatabase(db_path=str(tmp_path / "shadow_empty.db"))
    db.save_candles("XAU/USD", "4h", _synth_ohlcv(120, step_hours=4, seed=3))
    empty_dir = str(tmp_path / "no_models")
    os.makedirs(empty_dir, exist_ok=True)
    res = evaluate_and_log_shadow_v5(
        db=db,
        symbol="XAU/USD",
        timeframe="4h",
        candle_timestamp=1_796_000_000_000,
        entry_price=2650.0,
        champion_prob_up=0.55,
        models_dir=empty_dir,
        log_event=False,
    )
    assert res is None
