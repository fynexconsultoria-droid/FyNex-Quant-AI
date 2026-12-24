"""Testes unitários do classificador SHORT dedicado e do Warm-Start Walk-Forward OOF."""

from __future__ import annotations

import threading

import numpy as np
import pandas as pd

from core.bot import inference as bot_inference
from core.bot.model_lifecycle import load_or_reload_short_model
from core.database import TradingDatabase
from core.infra.sqlite import connect_sqlite
from core.intelligence.walkforward_warmstart import run_walkforward_warmstart
from core.ml.labeling import create_target
from core.ml.persistence import ModelPersistence, short_timeframe_key


def test_triple_barrier_short_labels_down_move_as_positive():
    """No modo SHORT, queda até TP gera Target=1 e alta até SL gera Target=0."""
    # Cenário 1: queda forte logo após o candle 0 -> SHORT ganha (Target=1), LONG perde (Target=0)
    df_down = pd.DataFrame(
        {
            "open": [100.0, 99.5, 97.0, 96.0, 95.0],
            "high": [100.2, 99.8, 97.5, 96.5, 95.5],
            "low": [99.8, 97.5, 96.0, 95.0, 94.0],
            "close": [100.0, 98.0, 96.5, 95.5, 94.5],
        }
    )
    out_short = create_target(df_down, mode="triple_barrier", take_profit_pct=0.02, stop_loss_pct=0.01, horizon_candles=3, side="SHORT")
    out_long = create_target(df_down, mode="triple_barrier", take_profit_pct=0.02, stop_loss_pct=0.01, horizon_candles=3, side="LONG")
    assert int(out_short["Target"].iloc[0]) == 1
    assert float(out_short["_barrier_ret"].iloc[0]) > 0
    assert int(out_long["Target"].iloc[0]) == 0

    # Cenário 2: alta forte logo após o candle 0 -> SHORT perde (Target=0), LONG ganha (Target=1)
    df_up = pd.DataFrame(
        {
            "open": [100.0, 100.5, 102.5, 103.5, 104.0],
            "high": [100.2, 102.5, 103.5, 104.5, 105.0],
            "low": [99.8, 100.2, 102.0, 103.0, 103.5],
            "close": [100.0, 102.0, 103.0, 104.0, 104.5],
        }
    )
    out_short_up = create_target(df_up, mode="triple_barrier", take_profit_pct=0.02, stop_loss_pct=0.01, horizon_candles=3, side="SHORT")
    out_long_up = create_target(df_up, mode="triple_barrier", take_profit_pct=0.02, stop_loss_pct=0.01, horizon_candles=3, side="LONG")
    assert int(out_short_up["Target"].iloc[0]) == 0
    assert int(out_long_up["Target"].iloc[0]) == 1


def test_dedicated_short_model_inference_opens_sell(tmp_path, monkeypatch):
    """Quando runner.short_model está carregado, run_inference dispara SELL dedicado sem depender de inversão."""
    db_path = str(tmp_path / "bot_short.db")
    db = TradingDatabase(db_path=db_path)
    now_ms = 1_797_900_000_000
    rows = [
        {
            "timestamp": pd.Timestamp(now_ms + i * 14_400_000, unit="ms"),
            "open": 45000.0 - i * 10.0,
            "high": 45020.0 - i * 10.0,
            "low": 44980.0 - i * 10.0,
            "close": 44995.0 - i * 10.0,
            "volume": 100.0 + i,
        }
        for i in range(60)
    ]
    db.save_candles("BTC/USDT", "4h", pd.DataFrame(rows))

    opened = []

    class _DummyErrorLearning:
        def evaluate_setup_against_lessons(self, **kw):
            return {"sl_atr_boost": 1.0, "confidence_penalty": 0.0, "size_multiplier": 1.0, "matched_lessons": []}

        def save_decision_snapshot(self, **kw):
            return None

    class _DummyPositions:
        in_position = False
        trade_amount_usdt = 50.0
        risk = None

        def try_open(self, price, ver, prob, **kw):
            opened.append((price, ver, prob, kw.get("side")))

    class _DummyProfile:
        tp_pct = 0.015
        sl_pct = 0.010
        max_sl_pct = 0.030
        use_atr_barriers = False

    long_sentinel = object()
    short_sentinel = object()

    class _DummyRunner:
        symbol = "BTC/USDT"
        timeframe = "4h"
        account = "demo"
        final_mode = "paper"
        horizon_candles = 6
        active_confidence = 0.60
        retrain_every_n_candles = 5
        candles_since_retrain = 0
        observation_mode = False
        model = long_sentinel
        feature_cols = ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"]
        model_version = 8
        champion_metrics = {"optimal_threshold": 0.60}
        short_model = short_sentinel
        short_feature_cols = ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"]
        short_model_version = 1
        short_champion_metrics = {"optimal_threshold": 0.52}
        last_macro = {"available": False, "confidence_adjustment": 0.0}
        model_lock = threading.Lock()
        profile = _DummyProfile()
        positions = _DummyPositions()
        error_learning = _DummyErrorLearning()

        def __init__(self, database):
            self.db = database

        def _hot_reload_newer_disk_model(self):
            return None

    runner = _DummyRunner(db)
    monkeypatch.setattr(bot_inference, "_tb_attr", lambda name, default: default)
    monkeypatch.setattr(
        bot_inference,
        "build_bot_features",
        lambda r, fn, df: (
            pd.DataFrame([{"atr_pct": 0.01, "ema_trend_ratio": -0.01, "htf_ema_trend_ratio": -0.01}]),
            ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"],
        ),
    )
    monkeypatch.setattr(
        bot_inference,
        "predict_signal",
        lambda m, x: (0, 0.80, 0.20) if m is long_sentinel else (1, 0.35, 0.65),
    )
    monkeypatch.setattr(
        "core.macro_intelligence.fetch_macro_snapshot",
        lambda: {"available": False, "confidence_adjustment": 0.0, "regime": "NEUTRO"},
    )
    monkeypatch.setattr(
        "core.intelligence.intermarket.evaluate_intermarket_and_policy",
        lambda sym, macro: {"regime": "NEUTRO", "confidence_adj": 0.0, "intermarket_score": 0, "policy_score": 0, "drivers": []},
    )
    monkeypatch.setattr("core.entry_guard.evaluate_short_entry_safety", lambda **kw: (True, []))
    monkeypatch.setattr("core.entry_guard.compute_safe_position_size", lambda **kw: (50.0, 1.0, []))
    monkeypatch.setattr(
        "core.trading.broker_equity.compute_exness_dynamic_order_amount",
        lambda **kw: {"allowed": True, "equity_usd": None, "amount_usdt": 50.0},
    )

    bot_inference.run_inference(runner, now_ms + 59 * 14_400_000, 44405.0, 44405.0)
    assert len(opened) == 1
    assert opened[0][3] == "SELL"
    assert opened[0][2] == 0.65


def test_load_or_reload_short_model_live_fail_closed(tmp_path):
    """Em Conta Real, modelo SHORT sem campeão promovido não é carregado (fail-closed)."""
    from sklearn.dummy import DummyClassifier

    storage = ModelPersistence(models_dir=str(tmp_path))
    clf = DummyClassifier(strategy="uniform", random_state=42)
    clf.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    short_tf = short_timeframe_key("4h")
    storage.save_model(
        clf,
        1,
        0.58,
        ["f1"],
        "BTC/USDT",
        short_tf,
        extra_meta={"side": "SHORT", "validation": {"roc_auc": 0.56, "precision_buy": 0.58}},
    )

    class _RunnerStub:
        symbol = "BTC/USDT"
        timeframe = "4h"
        model_lock = threading.Lock()
        short_model = None
        short_model_version = 0
        short_feature_cols = []
        short_champion_metrics = None

        def __init__(self, acc, st):
            self.account = acc
            self.model_storage = st

    demo_runner = _RunnerStub("demo", storage)
    load_or_reload_short_model(demo_runner)
    assert demo_runner.short_model is not None
    assert demo_runner.short_model_version == 1

    live_runner = _RunnerStub("live", storage)
    load_or_reload_short_model(live_runner)
    assert live_runner.short_model is None


def test_walkforward_warmstart_populates_adaptive_memory_and_is_idempotent(tmp_path):
    """Warm-Start OOF alimenta ai_experience_episodes e é idempotente em reexecuções."""
    db_path = str(tmp_path / "warmstart.db")
    db = TradingDatabase(db_path=db_path)

    rng = np.random.default_rng(7)
    n = 360
    start_ms = 1_750_000_000_000
    price = 100.0
    rows = []
    for i in range(n):
        drift = 0.004 if (i % 40) < 20 else -0.004
        ret = drift + rng.normal(0.0, 0.006)
        o = price
        c = max(10.0, price * (1.0 + ret))
        h = max(o, c) * (1.0 + abs(rng.normal(0.0, 0.003)))
        lo = min(o, c) * (1.0 - abs(rng.normal(0.0, 0.003)))
        rows.append(
            {
                "timestamp": pd.Timestamp(start_ms + i * 14_400_000, unit="ms"),
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": float(1000.0 + rng.uniform(0, 500)),
            }
        )
        price = c
    db.save_candles("BTC/USDT", "4h", pd.DataFrame(rows))

    res1 = run_walkforward_warmstart(
        "BTC/USDT",
        timeframe="4h",
        sides=("LONG", "SHORT"),
        db_path=db_path,
        n_splits=3,
        model_type="rf",
        prob_threshold=0.48,
    )
    assert res1["status"] == "ok"
    assert res1["sides"]["LONG"]["status"] == "completed"
    assert res1["sides"]["SHORT"]["status"] == "completed"

    with connect_sqlite(db_path) as conn:
        ep_count = int(conn.execute("SELECT COUNT(1) FROM ai_experience_episodes").fetchone()[0])
    assert ep_count > 0

    # Segunda execução sem force=True deve ser idempotente (não duplica episódios)
    res2 = run_walkforward_warmstart(
        "BTC/USDT",
        timeframe="4h",
        sides=("LONG", "SHORT"),
        db_path=db_path,
        n_splits=3,
        model_type="rf",
        prob_threshold=0.48,
    )
    assert res2["sides"]["LONG"]["status"] == "already_replayed"
    assert res2["sides"]["SHORT"]["status"] == "already_replayed"
    with connect_sqlite(db_path) as conn:
        ep_count_after = int(conn.execute("SELECT COUNT(1) FROM ai_experience_episodes").fetchone()[0])
    assert ep_count_after == ep_count


def test_forex_opportunity_uses_dedicated_short_ml_model():
    """evaluate_forex_opportunity deve incorporar o modelo SHORT dedicado no score de venda."""
    from core.forex_ai_trader import evaluate_forex_opportunity

    n = 80
    px = 2600.0
    rows = []
    start = pd.Timestamp("2026-11-01 00:00:00", tz="UTC")
    for i in range(n):
        # Tendência de baixa muito suave alternada (mantém RSI ~45-48 e bb_pos ~0.35-0.55)
        ret = -0.0006 if (i % 2 == 0) else 0.00045
        o = px
        c = max(100.0, o * (1.0 + ret))
        rows.append(
            {
                "timestamp": start + pd.Timedelta(hours=4 * i),
                "open": o,
                "high": max(o, c) * 1.002,
                "low": min(o, c) * 0.998,
                "close": c,
                "volume": 1000.0,
            }
        )
        px = c
    df = pd.DataFrame(rows)

    class _FakeShortModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, X):
            return np.tile(np.array([[0.38, 0.62]]), (len(X), 1))

    opp = evaluate_forex_opportunity(
        "XAU/USD",
        df,
        short_ml_model=_FakeShortModel(),
        short_ml_feature_cols=["rsi_14", "atr_pct"],
    )
    assert opp is not None
    assert opp["ml_prob_short"] == 0.62
    assert opp["ml_active"] is True
    assert "ML SHORT 62%" in opp["reason"] or opp["side"] == "SELL"
