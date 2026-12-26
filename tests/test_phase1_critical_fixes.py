"""Testes unitários das correções críticas da Fase 1 (limiar OOF, anti-colapso, Breakeven MT5)."""

from __future__ import annotations

import types

import numpy as np
import pandas as pd

from core.bot import inference as bot_inference
from core.database import TradingDatabase
from core.markets.xtb_desk import XTBDeskStore
from core.ml.calibration import IsotonicCalibratedModel
from core.ml.training import _fit_calibrated_pipeline, should_promote_challenger
from core.mt5 import orders as mt5_orders


def test_should_promote_challenger_dethrones_degenerate_champion():
    """Campeão com holdout_precision_buy=0 ou poucos sinais deve ser destronado por desafiante válido."""
    degenerate_champ = {
        "precision_buy": 0.50,
        "holdout_precision_buy": 0.0,
        "buy_signals": 6,
        "sim_pnl_pct": 1.53,
        "profit_factor": 1.25,
        "roc_auc": 0.54,
    }
    valid_challenger = {
        "precision_buy": 0.56,
        "holdout_precision_buy": 0.55,
        "buy_signals": 35,
        "sim_pnl_pct": 5.20,  # exp/trade = 0.148% < champ's artificial 1.53/6 = 0.255%
        "profit_factor": 1.38,
        "roc_auc": 0.57,
    }
    assert should_promote_challenger(valid_challenger, degenerate_champ) is True


def test_should_promote_challenger_keeps_healthy_stronger_champion():
    """Campeão saudável com maior expectativa por trade deve ser mantido."""
    healthy_champ = {
        "precision_buy": 0.62,
        "holdout_precision_buy": 0.60,
        "buy_signals": 30,
        "sim_pnl_pct": 9.0,
        "profit_factor": 1.60,
        "roc_auc": 0.61,
    }
    weaker_challenger = {
        "precision_buy": 0.55,
        "holdout_precision_buy": 0.52,
        "buy_signals": 30,
        "sim_pnl_pct": 4.0,
        "profit_factor": 1.25,
        "roc_auc": 0.55,
    }
    assert should_promote_challenger(weaker_challenger, healthy_champ) is False


def test_isotonic_collapsed_calibrator_is_rejected(monkeypatch):
    """Se IsotonicRegression colapsar em poucos degraus planos, não deve ser selecionado."""
    rng = np.random.default_rng(42)
    n = 420
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "f3": rng.normal(size=n),
        }
    )
    logits = 0.6 * X["f1"].to_numpy() - 0.3 * X["f2"].to_numpy()
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = pd.Series((rng.random(n) < probs).astype(int))

    class _CollapsedIsotonic:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, x, y_fit):
            return self

        def predict(self, x):
            arr = np.asarray(x, dtype=float)
            return np.where(arr >= 0.5, 0.22, 0.16)

    monkeypatch.setattr("core.ml.training.IsotonicRegression", _CollapsedIsotonic)
    model = _fit_calibrated_pipeline(X, y, model_type="rf", gap=2)
    assert not isinstance(model, IsotonicCalibratedModel)


def test_modify_mt5_sl_tp_no_changes_and_market_closed(monkeypatch):
    """modify_mt5_position_sl_tp trata SL/TP idêntico, retcode=10025 e retcode=10018 corretamente."""

    class _FakePos:
        symbol = "XAUUSDm"
        sl = 2600.50
        tp = 2650.00
        type = 0

    class _FakeSymInfo:
        digits = 2
        trade_stops_level = 0
        point = 0.01

    class _FakeTick:
        bid = 2630.0
        ask = 2630.2

    class _FakeMT5:
        POSITION_TYPE_BUY = 0
        TRADE_ACTION_SLTP = 6
        TRADE_RETCODE_DONE = 10009
        TRADE_RETCODE_NO_CHANGES = 10025
        TRADE_RETCODE_MARKET_CLOSED = 10018

        def __init__(self, retcode):
            self._retcode = retcode
            self.order_send_calls = 0

        def positions_get(self, ticket=0):
            return [_FakePos()]

        def symbol_info(self, sym):
            return _FakeSymInfo()

        def symbol_info_tick(self, sym):
            return _FakeTick()

        def order_send(self, req):
            self.order_send_calls += 1
            return types.SimpleNamespace(retcode=self._retcode)

    monkeypatch.setattr(mt5_orders, "load_mt5_config", lambda env_path=None: {"account_mode": "demo"})
    monkeypatch.setattr(mt5_orders, "_check_live_safety_guard", lambda mt5, cfg, allow_close_on_stop=True: (True, "ok"))

    # 1. Pré-checagem: SL/TP idênticos ao atual -> sucesso sem chamar order_send
    fake_same = _FakeMT5(10009)
    monkeypatch.setattr(mt5_orders, "connect_mt5", lambda env_path=None: (fake_same, None))
    res_same = mt5_orders.modify_mt5_position_sl_tp(123, sl_price=2600.50, tp_price=2650.00)
    assert res_same["success"] is True
    assert res_same.get("no_changes") is True
    assert fake_same.order_send_calls == 0

    # 2. retcode=10025 (NO_CHANGES) -> sucesso idempotente
    fake_10025 = _FakeMT5(10025)
    monkeypatch.setattr(mt5_orders, "connect_mt5", lambda env_path=None: (fake_10025, None))
    res_10025 = mt5_orders.modify_mt5_position_sl_tp(123, sl_price=2610.00, tp_price=2650.00)
    assert res_10025["success"] is True
    assert res_10025.get("no_changes") is True
    assert res_10025["retcode"] == 10025

    # 3. retcode=10018 (MARKET_CLOSED) -> market_closed=True
    fake_10018 = _FakeMT5(10018)
    monkeypatch.setattr(mt5_orders, "connect_mt5", lambda env_path=None: (fake_10018, None))
    res_10018 = mt5_orders.modify_mt5_position_sl_tp(123, sl_price=2610.00, tp_price=2650.00)
    assert res_10018["success"] is False
    assert res_10018.get("market_closed") is True
    assert res_10018["retcode"] == 10018


def test_xtb_desk_breakeven_reconciles_when_mt5_not_found(tmp_path, monkeypatch):
    """Se modify_mt5_position_sl_tp retornar not_found=True, o desk reconcilia a posição imediatamente."""
    db_path = str(tmp_path / "desk.db")
    desk = XTBDeskStore(db_path=db_path)
    with desk._connect(write_immediate=True) as conn:
        conn.execute(
            """
            INSERT INTO xtb_positions
            (symbol, category, side, lots, contract_size, leverage, entry_price, sl_price, tp_price, margin_usd, mt5_ticket, status, opened_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', '2026-12-20 10:00:00')
            """,
            ("EUR/USD", "forex", "BUY", 0.01, 100000.0, 100, 1.1000, 1.0950, 1.1100, 10.0, 999888),
        )

    from core import mt5 as mt5_broker

    monkeypatch.setattr(
        mt5_broker,
        "modify_mt5_position_sl_tp",
        lambda ticket, sl_price=None, tp_price=None: {"success": False, "not_found": True, "message": "not found"},
    )
    monkeypatch.setattr(
        mt5_broker,
        "close_mt5_position",
        lambda ticket, **kw: {"success": True, "already_closed": True, "close_price": 1.1070},
    )

    summary = desk.get_account_snapshot(
        live_prices={"EUR/USD": {"price": 1.1070, "bid": 1.1070, "ask": 1.1071, "source": "mt5"}},
        read_only=False,
    )
    assert len(summary["open_positions"]) == 0
    assert any(t.get("reason") == "MT5_SL_TP" for t in summary["recent_trades"])


def test_anti_collapse_and_optimal_threshold_from_champion_metrics(tmp_path, monkeypatch):
    """Valida leitura de optimal_threshold via champion_metrics e reação ativa do anti-colapso."""
    db_path = str(tmp_path / "bot.db")
    db = TradingDatabase(db_path=db_path)
    now_ms = 1_797_900_000_000
    rows = []
    for i in range(60):
        px = 45000.0 + i * 10.0
        rows.append(
            {
                "timestamp": pd.Timestamp(now_ms + i * 14_400_000, unit="ms"),
                "open": px - 5.0,
                "high": px + 15.0,
                "low": px - 15.0,
                "close": px,
                "volume": 100.0 + i,
            }
        )
    db.save_candles("BTC/USDT", "4h", pd.DataFrame(rows))

    # Insere 4 previsões anteriores idênticas (0.208413); a 5a disparará o anti-colapso
    for k in range(4):
        db.record_prediction(
            symbol="BTC/USDT",
            timeframe="4h",
            model_version=7,
            candle_timestamp=now_ms + k * 14_400_000,
            prediction=0,
            prob_up=0.208413,
            prob_down=1.0 - 0.208413,
            entry_price=45000.0,
        )

    import threading

    retrain_triggered = {"called": False}
    tg_alerts: list[str] = []

    class _DummyErrorLearning:
        def evaluate_setup_against_lessons(self, **kw):
            return {"sl_atr_boost": 1.0, "confidence_penalty": 0.0, "size_multiplier": 1.0, "matched_lessons": []}

        def save_decision_snapshot(self, **kw):
            return None

    class _DummyPositions:
        in_position = False
        trade_amount_usdt = 50.0
        risk = None

    class _DummyProfile:
        tp_pct = 0.015
        sl_pct = 0.010
        max_sl_pct = 0.030
        use_atr_barriers = False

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
        model = object()
        feature_cols = ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"]
        model_version = 7
        champion_metrics = {"optimal_threshold": 0.48}
        last_macro = {"available": False, "confidence_adjustment": 0.0}
        model_lock = threading.Lock()
        profile = _DummyProfile()
        positions = _DummyPositions()
        error_learning = _DummyErrorLearning()

        def __init__(self, database):
            self.db = database

        def _hot_reload_newer_disk_model(self):
            return None

        def _maybe_trigger_retrain(self):
            retrain_triggered["called"] = True

    runner = _DummyRunner(db)

    monkeypatch.setattr(bot_inference, "_tb_attr", lambda name, default: default)
    monkeypatch.setattr(
        bot_inference,
        "build_bot_features",
        lambda r, fn, df: (
            pd.DataFrame([{"atr_pct": 0.01, "ema_trend_ratio": 0.01, "htf_ema_trend_ratio": 0.01}]),
            ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"],
        ),
    )
    monkeypatch.setattr(bot_inference, "predict_signal", lambda m, x: (0, 1.0 - 0.208413, 0.208413))
    monkeypatch.setattr(
        "core.macro_intelligence.fetch_macro_snapshot",
        lambda: {"available": False, "confidence_adjustment": 0.0, "regime": "NEUTRO"},
    )
    monkeypatch.setattr(
        "core.notifications.telegram.send_telegram_message",
        lambda text, **kw: (tg_alerts.append(text), {"sent": True})[1],
    )

    bot_inference.run_inference(runner, now_ms + 59 * 14_400_000, 45590.0, 45590.0)
    assert runner.observation_mode is True
    assert retrain_triggered["called"] is True
    assert runner.candles_since_retrain >= runner.retrain_every_n_candles
    assert len(tg_alerts) == 1


def test_optimal_threshold_from_champion_metrics_applied_in_inference(tmp_path, monkeypatch):
    """optimal_threshold em runner.champion_metrics deve reduzir base_conf e aprovar entrada em 0.52 (< active_confidence 0.60)."""
    import threading

    db_path = str(tmp_path / "bot_opt.db")
    db = TradingDatabase(db_path=db_path)
    now_ms = 1_797_900_000_000
    rows = [
        {
            "timestamp": pd.Timestamp(now_ms + i * 14_400_000, unit="ms"),
            "open": 45000.0 + i * 10.0,
            "high": 45020.0 + i * 10.0,
            "low": 44980.0 + i * 10.0,
            "close": 45005.0 + i * 10.0,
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
            opened.append((price, ver, prob))

    class _DummyProfile:
        tp_pct = 0.015
        sl_pct = 0.010
        max_sl_pct = 0.030
        use_atr_barriers = False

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
        model = object()
        feature_cols = ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"]
        model_version = 8
        champion_metrics = {"optimal_threshold": 0.48}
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
            pd.DataFrame([{"atr_pct": 0.01, "ema_trend_ratio": 0.01, "htf_ema_trend_ratio": 0.01}]),
            ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"],
        ),
    )
    monkeypatch.setattr(bot_inference, "predict_signal", lambda m, x: (1, 0.48, 0.52))
    monkeypatch.setattr(
        "core.macro_intelligence.fetch_macro_snapshot",
        lambda: {"available": False, "confidence_adjustment": 0.0, "regime": "NEUTRO"},
    )
    monkeypatch.setattr(
        "core.intelligence.intermarket.evaluate_intermarket_and_policy",
        lambda sym, macro: {"regime": "NEUTRO", "confidence_adj": 0.0, "intermarket_score": 0, "policy_score": 0, "drivers": []},
    )
    monkeypatch.setattr(
        "core.entry_guard.evaluate_entry_safety",
        lambda **kw: (True, []),
    )
    monkeypatch.setattr(
        "core.entry_guard.compute_safe_position_size",
        lambda **kw: (50.0, 1.0, []),
    )
    monkeypatch.setattr(
        "core.trading.broker_equity.compute_exness_dynamic_order_amount",
        lambda **kw: {"allowed": True, "equity_usd": None, "amount_usdt": 50.0},
    )

    bot_inference.run_inference(runner, now_ms + 59 * 14_400_000, 45590.0, 45590.0)
    assert len(opened) == 1
    assert opened[0][2] == 0.52


def test_inference_caps_stacked_penalties_and_evaluates_buy_side(tmp_path, monkeypatch):
    """Filtros empilhados devem ser limitados a +/-8% e sempre consultados com side='BUY' para o limiar BUY."""
    import threading

    db_path = str(tmp_path / "bot_cap.db")
    db = TradingDatabase(db_path=db_path)
    now_ms = 1_797_900_000_000
    rows = [
        {
            "timestamp": pd.Timestamp(now_ms + i * 14_400_000, unit="ms"),
            "open": 45000.0 + i * 10.0,
            "high": 45020.0 + i * 10.0,
            "low": 44980.0 + i * 10.0,
            "close": 45005.0 + i * 10.0,
            "volume": 100.0 + i,
        }
        for i in range(60)
    ]
    db.save_candles("BTC/USDT", "4h", pd.DataFrame(rows))

    opened = []
    seen_sides: list[str] = []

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
            opened.append((price, ver, prob))

    class _DummyProfile:
        tp_pct = 0.030
        sl_pct = 0.017
        max_sl_pct = 0.030
        use_atr_barriers = False

    class _DummyRunner:
        symbol = "BTC/USDT"
        timeframe = "4h"
        account = "demo"
        final_mode = "paper"
        horizon_candles = 6
        active_confidence = 0.52
        retrain_every_n_candles = 5
        candles_since_retrain = 0
        observation_mode = False
        model = object()
        feature_cols = ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"]
        model_version = 9
        champion_metrics = {"optimal_threshold": 0.48}
        last_macro = {"available": True, "confidence_adjustment": 0.06}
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
            pd.DataFrame([{"atr_pct": 0.01, "ema_trend_ratio": 0.01, "htf_ema_trend_ratio": 0.01}]),
            ["atr_pct", "ema_trend_ratio", "htf_ema_trend_ratio"],
        ),
    )
    # pred=0 mesmo com prob_up=0.58 (modelo interno pode usar cutoff > 0.58)
    monkeypatch.setattr(bot_inference, "predict_signal", lambda m, x: (0, 0.42, 0.58))
    monkeypatch.setattr(
        "core.macro_intelligence.fetch_macro_snapshot",
        lambda: {"available": True, "confidence_adjustment": 0.06, "regime": "CAUTELA"},
    )
    monkeypatch.setattr(
        "core.intelligence.intermarket.evaluate_intermarket_and_policy",
        lambda sym, macro: {"regime": "RISK_OFF", "confidence_adj": 0.06, "intermarket_score": -10, "policy_score": 0, "drivers": []},
    )

    class _FakeExp:
        def __init__(self, *a, **kw):
            pass

        def evaluate_contextual_edge(self, *, symbol, side, **kw):
            seen_sides.append(f"exp:{side}")
            return {"confidence_adj": 0.06, "reason": "test"}

    class _FakeMktCtx:
        def __init__(self, *a, **kw):
            pass

        def refresh_symbol_from_candles(self, *a, **kw):
            return None

        def evaluate_entry_context(self, *, symbol, side, **kw):
            seen_sides.append(f"ctx:{side}")
            return {
                "confidence_adj": 0.06,
                "size_multiplier": 1.0,
                "expected_open": "NEUTRO",
                "open_bias_score": 0.0,
                "open_up_prob": 0.5,
                "valuation_state": "NEUTRO",
                "notes": [],
            }

    monkeypatch.setattr("core.intelligence.adaptive_memory.AdaptiveExperienceEngine", _FakeExp)
    monkeypatch.setattr("core.intelligence.market_context.MarketContextStore", _FakeMktCtx)
    monkeypatch.setattr("core.entry_guard.evaluate_entry_safety", lambda **kw: (True, []))
    monkeypatch.setattr("core.entry_guard.compute_safe_position_size", lambda **kw: (50.0, 1.0, []))
    monkeypatch.setattr(
        "core.trading.broker_equity.compute_exness_dynamic_order_amount",
        lambda **kw: {"allowed": True, "equity_usd": None, "amount_usdt": 50.0},
    )

    bot_inference.run_inference(runner, now_ms + 59 * 14_400_000, 45590.0, 45590.0)
    assert seen_sides == ["exp:BUY", "ctx:BUY"]
    # Sem o teto de +0.08, effective_confidence seria 0.48 + 0.24 = 0.72 e bloquearia prob_up=0.58;
    # com o teto de +0.08, effective_confidence = 0.56 <= 0.58 -> entrada aprovada!
    assert len(opened) == 1
    assert opened[0][2] == 0.58
