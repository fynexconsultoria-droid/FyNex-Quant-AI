"""Testes unitários para módulos extraídos de `core/` (macro, labeling, error_learning, oco)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from core import macro_intelligence, mt5, news_feed
from core.error_learning.profile import build_adaptive_profile, deduplicate_postmortem_rows
from core.mt5 import client as mt5_client
from core.ml.labeling import create_target, create_target_for_profile
from strategy_config import get_strategy_profile


def test_macro_facade_monkeypatch_propagates_to_providers(monkeypatch):
    macro_intelligence.clear_macro_cache()
    monkeypatch.setattr(macro_intelligence, "_fetch_yahoo_change", lambda ticker: (100.0, 0.5))
    monkeypatch.setattr(macro_intelligence, "_fetch_fear_and_greed", lambda timeout=4.0: (60, "Greed"))
    monkeypatch.setattr(news_feed, "fetch_live_news", lambda **kw: {"items": [], "stale": False})

    snap = macro_intelligence.fetch_macro_snapshot(ttl_seconds=0.0)
    assert snap["available"] is True
    assert snap["dxy_price"] == 100.0
    assert snap["fear_greed_value"] == 60
    macro_intelligence.clear_macro_cache()


def test_create_target_for_profile_matches_create_target():
    n = 60
    prices = 100.0 + np.cumsum(np.sin(np.linspace(0, 6, n)) * 0.5)
    df = pd.DataFrame({
        "close": prices,
        "high": prices * 1.01,
        "low": prices * 0.99,
        "atr_pct": np.full(n, 0.012),
    })
    profile = get_strategy_profile("1h")
    a = create_target_for_profile(df, profile, mode="triple_barrier")
    b = create_target(
        df,
        mode="triple_barrier",
        take_profit_pct=profile.tp_pct,
        stop_loss_pct=profile.sl_pct,
        horizon_candles=profile.horizon_candles,
        use_atr_barriers=profile.use_atr_barriers,
        atr_tp_mult=profile.atr_tp_mult,
        atr_sl_mult=profile.atr_sl_mult,
        min_tp_pct=profile.min_tp_pct,
        max_tp_pct=profile.max_tp_pct,
        min_sl_pct=profile.min_sl_pct,
        max_sl_pct=profile.max_sl_pct,
    )
    pd.testing.assert_frame_equal(a, b)


def test_error_learning_profile_pure_helpers():
    rows = [
        {
            "id": 1,
            "created_at": "2026-11-27 10:00:00",
            "source": "PREDICTION_MISS",
            "candle_timestamp": 1000,
            "severity": 1.5,
            "causes_json": json.dumps([{"code": "SL_TOO_TIGHT", "weight": 1.0}]),
        },
        {
            "id": 2,
            "created_at": "2026-11-27 10:05:00",
            "source": "TRADE_LOSS",
            "candle_timestamp": 1000,
            "severity": 2.0,
            "causes_json": json.dumps([{"code": "SL_TOO_TIGHT", "weight": 1.0}]),
        },
        {
            "id": 3,
            "created_at": "2026-11-27 11:00:00",
            "source": "TRADE_LOSS",
            "candle_timestamp": 2000,
            "severity": 1.5,
            "causes_json": json.dumps([{"code": "SL_TOO_TIGHT", "weight": 1.0}]),
        },
    ]
    dedup = deduplicate_postmortem_rows(rows)
    assert len(dedup) == 2
    assert dedup[0]["id"] == 3 and dedup[1]["id"] == 2

    profile = build_adaptive_profile(
        symbol="BTC/USDT",
        timeframe="1h",
        lookback_days=14,
        dedup_rows=dedup,
        recovery_wins=0,
    )
    assert profile["sl_atr_boost"] == 1.15
    assert "SL_TOO_TIGHT" in profile["recurring_causes"]


def test_mt5_module_reexported():
    assert mt5.execute_mt5_market_order is mt5_client.execute_mt5_market_order
    assert mt5.close_mt5_position is mt5_client.close_mt5_position
    assert mt5.modify_mt5_position_sl_tp is mt5_client.modify_mt5_position_sl_tp
