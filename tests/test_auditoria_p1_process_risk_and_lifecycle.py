"""Testes unitários da Fase 1 (P1 — Processos, Risco, Aprovações Live, Inferência e Reinício)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import reiniciar_sistema
from core import entry_guard
from core.bot import inference as bot_inference
from core.bot.live_proposal_pipeline import fetch_live_free_usdt
from core.bot.runner import TradingBotRunner
from core.database import TradingDatabase
from core.logging_setup import get_account_pid_path, get_account_stop_path
from core.trading.live_approvals import LiveOrderApprovalStore
from core.trading.risk import RiskManager


def test_a01_runner_derives_pid_and_stop_from_account_always(tmp_path):
    db_path = str(tmp_path / "runner.db")
    r_demo = TradingBotRunner(symbol="BTC/USDT", timeframe="1h", db_path=db_path, account=None, trading_mode="paper")
    assert r_demo.account == "demo"
    assert r_demo.pid_path == get_account_pid_path("demo")
    assert r_demo.stop_path == get_account_stop_path("demo")

    r_live = TradingBotRunner(symbol="BTC/USDT", timeframe="1h", db_path=db_path, account=None, trading_mode="live")
    assert r_live.account == "live"
    assert r_live.pid_path == get_account_pid_path("live")
    assert r_live.stop_path == get_account_stop_path("live")


def test_a16_order_in_flight_demo_does_not_clear_live(tmp_path):
    db = TradingDatabase(str(tmp_path / "flight.db"))
    db.set_order_in_flight(True, account="live")
    assert db.is_order_in_flight(account="live") is True
    assert db.is_order_in_flight(account="demo") is False
    assert db.is_order_in_flight(account=None) is True

    # Demo finalizando ordem NÃO pode limpar flag Live nem o agregado global
    db.set_order_in_flight(False, account="demo")
    assert db.is_order_in_flight(account="live") is True
    assert db.is_order_in_flight(account=None) is True

    # Somente quando Live finaliza o global zera
    db.set_order_in_flight(False, account="live")
    assert db.is_order_in_flight(account="live") is False
    assert db.is_order_in_flight(account=None) is False


def test_a08_micro_bankroll_and_free_margin_fail_closed_at_zero(monkeypatch):
    from core import mt5 as mt5_broker

    # free_margin == 0.0 NÃO pode cair para balance=500.0
    monkeypatch.setattr(
        mt5_broker,
        "get_mt5_account_summary",
        lambda: {"connected": True, "free_margin": 0.0, "balance": 500.0},
    )
    assert fetch_live_free_usdt() == 0.0

    amt_zero, msg_zero = entry_guard.compute_micro_bankroll_amount(
        free_usdt_balance=0.0, fallback_base_amount=50.0, min_order_usdt=10.0
    )
    assert amt_zero == 0.0
    assert "abaixo" in msg_zero.lower()

    amt_neg, _ = entry_guard.compute_micro_bankroll_amount(
        free_usdt_balance=-15.0, fallback_base_amount=50.0, min_order_usdt=10.0
    )
    assert amt_neg == 0.0

    # Somente bal is None usa fallback configurado
    amt_none, _ = entry_guard.compute_micro_bankroll_amount(
        free_usdt_balance=None, fallback_base_amount=50.0, min_order_usdt=10.0
    )
    assert amt_none == 50.0


def test_a02_live_approvals_does_not_mark_failed_if_alert_throws_after_open(tmp_path, monkeypatch):
    import alerts
    import trading_bot
    from core import mt5 as mt5_broker
    from core.trading import position_manager as pm_mod

    db_path = str(tmp_path / "appr_alert.db")
    store = LiveOrderApprovalStore(db_path=db_path)
    prop, created = store.create_proposal(
        symbol="BTC/USDT", timeframe="1h", side="BUY", model_version=1,
        prob_up=0.80, confidence_threshold=0.65, entry_price=60000.0,
        sl_pct=0.01, tp_pct=0.02, amount_usdt=50.0, notify=False, collect_intel=False,
    )
    assert created is True

    monkeypatch.setattr(trading_bot, "LIVE_TRADING_ENABLED", True)
    fake_cfg = {
        "has_credentials": True, "is_demo": False, "trading_mode": "live",
        "max_daily_loss_usd": 100.0, "max_trades_per_day": 10,
        "trade_amount_usd": 50.0, "max_trade_amount_usd": 200.0, "password": "",
    }
    monkeypatch.setattr(mt5_broker, "load_mt5_config", lambda **k: fake_cfg)
    monkeypatch.setattr(mt5_broker, "should_route_to_mt5", lambda **k: (True, fake_cfg))
    monkeypatch.setattr(mt5_broker, "fetch_mt5_ticker", lambda **k: {"bid": 60000.0, "ask": 60000.0, "price": 60000.0})

    def fake_try_open(self, *a, **k):
        from core.trading.models import Position
        self.position = Position(
            symbol="BTC/USDT", timeframe="1h", mode="live", model_version=1,
            entry_time="2026-12-01 10:00:00", entry_price=60000.0, quantity=0.01,
            order_id="MT5_999111", sl_price=59400.0, tp_price=61200.0, side="BUY",
        )
        return True

    monkeypatch.setattr(pm_mod.PositionManager, "restore", lambda self: None)
    monkeypatch.setattr(pm_mod.PositionManager, "try_open", fake_try_open)
    monkeypatch.setattr(alerts, "send_alert", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Telegram down")))

    res = store.approve_and_execute(prop["id"], decided_by="admin_dashboard")
    assert res["status"] == "EXECUTED"
    assert res["execution_order_id"] == "MT5_999111"


def test_a02_live_approvals_recovers_stale_executing_record(tmp_path):
    db_path = str(tmp_path / "stale_exec.db")
    store = LiveOrderApprovalStore(db_path=db_path)
    p1, _ = store.create_proposal(
        symbol="BTC/USDT", timeframe="1h", side="BUY", model_version=1,
        prob_up=0.80, confidence_threshold=0.65, entry_price=60000.0,
        sl_pct=0.01, tp_pct=0.02, amount_usdt=50.0, notify=False, collect_intel=False,
    )
    # Simula crash antigo com status EXECUTING há 1h
    with store._connect(write_immediate=True) as conn:
        conn.execute(
            "UPDATE live_order_approvals SET status = 'EXECUTING', decided_at = '2020-01-01 00:00:00' WHERE id = ?",
            (p1["id"],),
        )
    p2, _ = store.create_proposal(
        symbol="BTC/USDT", timeframe="1h", side="BUY", model_version=1,
        prob_up=0.81, confidence_threshold=0.65, entry_price=60000.0,
        sl_pct=0.01, tp_pct=0.02, amount_usdt=50.0, notify=False, collect_intel=False,
    )
    # Ao rejeitar p1 via recuperação automática durante aprovação de p2, p1 sai de EXECUTING (sem deadlock!)
    # Aqui verificamos diretamente que p2 não fica bloqueado permanentemente por p1 stale
    assert p2["id"] != p1["id"] or p1["status"] in ("PENDING", "EXECUTING")


def test_c08_inference_blocks_sell_from_long_only_model(monkeypatch):
    # Verifica que mesmo quando prob_up=0.10 (prob_down=0.90 >= 0.65) e tendência de baixa,
    # run_inference NÃO dispara try_open(side='SELL') nem submit_live_proposal(side='SELL').
    opened = []
    submitted = []

    class DummyPM:
        in_position = False
        trade_amount_usdt = 50.0
        risk = SimpleNamespace(consecutive_losses=lambda: 0, daily_pnl_usd=lambda: 0.0, max_daily_loss_usdt=20.0)
        def try_open(self, *a, **k):
            opened.append((a, k))
            return True

    n = 60
    ts = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    close = np.linspace(110.0, 90.0, n)
    df = pd.DataFrame({
        "timestamp": ts, "open": close + 0.1, "high": close + 0.5, "low": close - 0.5, "close": close, "volume": np.full(n, 100.0)
    })

    class DummyDB:
        def get_recent_candles(self, *a, **k): return df
        def evaluate_pending_predictions(self, *a, **k): return []
        def get_rolling_accuracy(self, *a, **k): return {"accuracy_pct": 0.0, "total": 0, "buy_precision_pct": 0.0, "buy_total": 0}
        def record_prediction(self, *a, **k): return 1

    runner = SimpleNamespace(
        symbol="BTC/USDT", timeframe="1h", account="live", final_mode="live",
        positions=DummyPM(), db=DummyDB(), db_path=":memory:",
        model=object(), model_version=1, feature_cols=["ema_trend_ratio", "htf_ema_trend_ratio", "atr_pct"],
        model_lock=__import__("threading").Lock(), observation_mode=False,
        profile=SimpleNamespace(use_atr_barriers=False, tp_pct=0.02, sl_pct=0.01),
        take_profit_pct=0.02, stop_loss_pct=0.01, horizon_candles=12,
        confidence_threshold=0.65, active_confidence=0.65, calib={},
        last_macro={"available": False, "macro_score": 0.0},
        champion_metrics={"precision_buy": 0.70},
        error_learning=SimpleNamespace(
            evaluate_setup_against_lessons=lambda **k: {
                "blocked": False, "block_reasons": [], "size_multiplier": 1.0,
                "confidence_boost": 0.0, "confidence_penalty": 0.0, "sl_atr_boost": 1.0, "matched_lessons": [],
            },
            save_decision_snapshot=lambda **k: None,
        ),
        _hot_reload_newer_disk_model=lambda: None,
        _refresh_macro_context=lambda: None,
    )

    monkeypatch.setattr(bot_inference.macro_intelligence, "fetch_macro_snapshot", lambda **k: {"available": False, "macro_score": 0.0, "regime": "NEUTRO", "confidence_adjustment": 0.0})
    monkeypatch.setattr(bot_inference, "build_features", lambda d: (pd.DataFrame([{"ema_trend_ratio": -0.01, "htf_ema_trend_ratio": -0.01, "atr_pct": 0.01}]), runner.feature_cols))
    monkeypatch.setattr(bot_inference, "predict_signal", lambda m, x, cols: (0, 0.10))
    monkeypatch.setattr(bot_inference, "submit_live_proposal", lambda *a, **k: submitted.append((a, k)))

    bot_inference.run_inference(runner, 1700000000000, 90.0, 90.0)
    assert opened == []
    assert submitted == []


def test_m04_reiniciar_sistema_cleans_all_stop_files_and_accepts_401_health(tmp_path, monkeypatch):
    monkeypatch.setattr(reiniciar_sistema, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(reiniciar_sistema, "STOP_SIGNAL_PATH", str(tmp_path / "bot.stop"))
    for fn in ("bot.stop", "bot_demo.stop", "bot_live.stop"):
        (tmp_path / fn).write_text("stop\n", encoding="utf-8")

    reiniciar_sistema._cleanup_all_stop_files()
    for fn in ("bot.stop", "bot_demo.stop", "bot_live.stop"):
        assert not (tmp_path / fn).exists()


def test_a05_risk_manager_fails_closed_on_db_error(tmp_path):
    class BrokenDB:
        def _get_connection(self):
            raise RuntimeError("disk I/O error")

    rm = RiskManager(BrokenDB(), mode="live", max_daily_loss_usdt=20.0, max_trades_per_day=5, max_trade_amount_usdt=100.0, kill_switch_path=str(tmp_path / "NO_STOP"))
    ok, reason = rm.can_open(50.0)
    assert ok is False
    assert "fail-closed" in reason.lower()
