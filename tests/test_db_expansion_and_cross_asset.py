"""
Testes das 5 fases de ampliação do banco de dados & Cross-Asset Opportunity Ranker.
100% offline e determinísticos.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from core.database import TradingDatabase
from core.error_learning import ErrorLearningStore
from core.markets.xtb_desk import XTBDeskStore
from core.ml import (
    CROSS_STOCKS_SYMBOL,
    INTERMARKET_FEATURE_COLUMNS,
    ModelPersistence,
    build_cross_asset_dataset,
    build_features,
    train_cross_asset_ranker,
)
from strategy_config import get_strategy_profile


def _synth_ohlcv(n: int = 160, start_price: float = 100.0, drift: float = 0.001, seed: int = 42, freq: str = "1h") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-01 00:00:00", periods=n, freq=freq)
    rets = rng.normal(drift, 0.008, n)
    closes = start_price * np.cumprod(1.0 + rets)
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.001, 0.006, n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.001, 0.006, n))
    vols = rng.uniform(1000.0, 5000.0, n)
    return pd.DataFrame({
        "timestamp": ts,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    })


def test_spread_persistence_and_preservation(tmp_path):
    db = TradingDatabase(db_path=str(tmp_path / "spread.db"))
    df_mt5 = _synth_ohlcv(n=10, start_price=2500.0)
    df_mt5["spread"] = 0.00025
    db.save_candles("XAU/USD", "1h", df_mt5)

    # Atualização posterior sem spread (ex.: Yahoo Finance) NÃO deve zerar o spread real MT5
    df_yahoo = df_mt5.drop(columns=["spread"]).copy()
    db.save_candles("XAU/USD", "1h", df_yahoo)

    loaded = db.get_recent_candles("XAU/USD", "1h", limit=10, include_spread=True)
    assert "spread" in loaded.columns
    assert loaded["spread"].iloc[-1] == pytest.approx(0.00025)

    # Modo padrão preserva contrato original sem coluna spread
    loaded_default = db.get_recent_candles("XAU/USD", "1h", limit=10)
    assert "spread" not in loaded_default.columns


def test_market_events_upsert_and_upcoming_filter(tmp_path):
    db = TradingDatabase(db_path=str(tmp_path / "events.db"))
    now = datetime(2026, 12, 2, 14, 0, 0, tzinfo=timezone.utc)
    ev_soon_ms = int((now + timedelta(minutes=45)).timestamp() * 1000)
    ev_far_ms = int((now + timedelta(hours=10)).timestamp() * 1000)

    n = db.upsert_market_events([
        {"event_ts_ms": ev_soon_ms, "symbol": "USD", "category": "macro_cpi", "title": "US CPI YoY", "impact": "HIGH"},
        {"event_ts_ms": ev_soon_ms, "symbol": "AAPL/USD", "category": "earnings", "title": "AAPL Q4 Earnings", "impact": "HIGH"},
        {"event_ts_ms": ev_far_ms, "symbol": "ALL", "category": "macro_fomc", "title": "FOMC Rate", "impact": "HIGH"},
    ])
    assert n == 3

    # XAU/USD (cotado em USD) enxerga o evento USD CPI próximo
    near_xau = db.get_upcoming_events("XAU/USD", now_utc=now, hours_before=2.0, min_impact="HIGH")
    assert any(e["title"] == "US CPI YoY" for e in near_xau)
    assert not any(e["title"] == "AAPL Q4 Earnings" for e in near_xau)
    assert not any(e["title"] == "FOMC Rate" for e in near_xau)

    # AAPL/USD enxerga tanto Earnings quanto USD CPI
    near_aapl = db.get_upcoming_events("AAPL/USD", now_utc=now, hours_before=2.0, min_impact="HIGH")
    titles = {e["title"] for e in near_aapl}
    assert {"US CPI YoY", "AAPL Q4 Earnings"}.issubset(titles)
    db.optimize_database()


def test_intermarket_features_strictly_causal_no_lookahead():
    asset = _synth_ohlcv(n=90, start_price=180.0, seed=1)
    sp500 = _synth_ohlcv(n=90, start_price=5500.0, seed=2)
    dxy = _synth_ohlcv(n=90, start_price=104.0, seed=3)
    vix = _synth_ohlcv(n=90, start_price=18.0, seed=4)

    f1, cols1 = build_features(asset, benchmark_dfs={"US500/USD": sp500, "DXY/USD": dxy, "VIX/USD": vix})
    for col in INTERMARKET_FEATURE_COLUMNS:
        assert col in cols1
        assert col in f1.columns

    # Mutação extrema no futuro (últimas 15 velas) NÃO pode alterar NENHUMA feature até o índice 60!
    sp_mut = sp500.copy()
    vix_mut = vix.copy()
    sp_mut.loc[sp_mut.index[70:], "close"] *= 3.5
    vix_mut.loc[vix_mut.index[70:], "close"] *= 4.0

    f2, _ = build_features(asset, benchmark_dfs={"US500/USD": sp_mut, "DXY/USD": dxy, "VIX/USD": vix_mut})
    for col in INTERMARKET_FEATURE_COLUMNS:
        assert np.allclose(f1[col].iloc[:65].to_numpy(), f2[col].iloc[:65].to_numpy(), atol=1e-12)


def test_cross_asset_ranker_build_and_train(tmp_path):
    db_path = str(tmp_path / "cross.db")
    models_dir = str(tmp_path / "models")
    db = TradingDatabase(db_path=db_path)

    for idx, sym in enumerate(("AAPL/USD", "GOOGL/USD", "MSFT/USD")):
        db.save_candles(sym, "1h", _synth_ohlcv(n=180, start_price=150.0 + idx * 20, seed=10 + idx))
    db.save_candles("US500/USD", "1h", _synth_ohlcv(n=180, start_price=5400.0, seed=99))
    db.save_candles("VIX/USD", "1h", _synth_ohlcv(n=180, start_price=17.0, seed=100))

    prof = get_strategy_profile("1h")
    ds, fcols, used = build_cross_asset_dataset(db, ("AAPL/USD", "GOOGL/USD", "MSFT/USD"), "1h", prof)
    assert len(used) == 3
    assert "cross_ret_5_rank" in fcols
    assert "rel_strength_5" in fcols
    assert ds["timestamp"].is_monotonic_increasing

    summary = train_cross_asset_ranker(
        db,
        asset_class="stocks",
        timeframe="1h",
        symbols=("AAPL/USD", "GOOGL/USD", "MSFT/USD"),
        candidates=("rf", "et"),
        models_dir=models_dir,
        save_winner=True,
    )
    assert summary["symbol"] == CROSS_STOCKS_SYMBOL
    assert summary["samples"] > 200
    meta = ModelPersistence(models_dir=models_dir).load_metadata(CROSS_STOCKS_SYMBOL, "1h")
    assert meta is not None
    assert meta.get("artifact_sha256")


def test_xtb_desk_loss_enriches_error_postmortem_from_snapshot(tmp_path):
    db_path = str(tmp_path / "el_xtb.db")
    TradingDatabase(db_path=db_path)
    el = ErrorLearningStore(db_path=db_path)
    el.save_decision_snapshot(
        symbol="XAU/USD",
        timeframe="4h",
        features_row={"rsi_14": 74.5, "adx_14": 0.14, "atr_pct": 0.015, "bb_pos": 0.96, "ema_trend_ratio": -0.004},
        prob_up=0.58,
        extra={"side": "BUY", "score": 82.0},
    )

    desk = XTBDeskStore(db_path=db_path)
    pos = desk.open_position(
        symbol="XAU/USD",
        side="BUY",
        lots=0.05,
        leverage=20,
        quote_override={"price": 2650.0, "bid": 2649.8, "ask": 2650.0},
    )
    desk.close_position(
        pos["id"],
        reason="STOP_LOSS",
        quote_override={"price": 2620.0, "bid": 2620.0, "ask": 2620.2},
    )

    report = el.get_error_learning_report(symbol="XAU/USD", timeframe="4h")
    rows = report.get("recent_errors") or []
    assert len(rows) >= 1
    assert rows[0]["source"] == "XTB_TRADE_LOSS"
    assert rows[0]["primary_cause"] != "MARKET_NOISE"
