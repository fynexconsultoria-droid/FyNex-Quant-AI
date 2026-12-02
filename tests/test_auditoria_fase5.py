"""
Testes da Auditoria - Fase 5 (Segurança da execução: M5, M6, M7, M9, B10).
"""

import os
import sys
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from core import mt5 as mt5_broker  # noqa: E402
import position_manager as pm  # noqa: E402
from trading_bot import TradingDatabase  # noqa: E402


def test_failed_mt5_close_keeps_position_open_in_sqlite(tmp_path, monkeypatch):
    db = TradingDatabase(db_path=str(tmp_path / "m5.db"))

    monkeypatch.setattr(
        mt5_broker, "close_mt5_position",
        lambda *a, **k: {"success": False, "message": "network error"},
    )
    monkeypatch.setattr(
        mt5_broker, "get_mt5_account_summary",
        lambda *a, **k: {"connected": True, "positions_ok": True, "positions": [{"ticket": 12345}]},
    )

    manager = pm.PositionManager(
        db, None, mode="live", symbol="BTC/USDT", timeframe="1h",
        stop_loss_pct=0.01, take_profit_pct=0.02, trade_amount_usdt=50.0,
        use_exchange_oco=False,
    )
    manager.position = pm.Position(
        "BTC/USDT", "1h", "live", 1, "2026-01-01 00:00:00",
        100_000.0, 0.01, "MT5_12345", 99_000.0, 102_000.0,
    )

    assert manager.close("STOP_LOSS_FALLBACK", 98_000.0) is False
    assert manager.in_position
    assert manager.consecutive_sell_failures == 1


def test_paper_stop_loss_gap_fills_at_worse_current_price(tmp_path):
    db = TradingDatabase(db_path=str(tmp_path / "m7.db"))
    manager = pm.PositionManager(
        db, object(), mode="paper", symbol="BTC/USDT", timeframe="5m",
        stop_loss_pct=0.01, take_profit_pct=0.02, trade_amount_usdt=50.0,
        use_exchange_oco=False,
    )
    assert manager.try_open(100_000.0, model_version=1, confidence=0.6)
    # Gap violento abaixo do SL ($99,000 -> $95,000)
    manager.check_exits(95_000.0)
    assert not manager.in_position
    with db._get_connection() as conn:
        row = conn.execute("SELECT exit_price, pnl_pct FROM simulated_trades").fetchone()
    # Deve preencher perto de $95,000 (com slippage), nunca otimisticamente em $99,000
    assert row["exit_price"] < 95_100.0
    assert row["pnl_pct"] < -5.0


def test_risk_manager_counts_unrealized_loss(tmp_path):
    db = TradingDatabase(db_path=str(tmp_path / "m9.db"))
    risk = pm.RiskManager(
        db, mode="paper", max_daily_loss_usdt=20.0,
        max_trades_per_day=10, max_trade_amount_usdt=200.0,
        kill_switch_path=str(tmp_path / "STOP"),
    )
    ok_before, _ = risk.can_open(50.0, unrealized_pnl_usd=-5.0)
    assert ok_before is True

    ok_blocked, reason = risk.can_open(50.0, unrealized_pnl_usd=-25.0)
    assert ok_blocked is False
    assert "perda diária" in reason


def test_restore_reconciles_mt5_closed_position_with_history_deal(tmp_path, monkeypatch):
    db = TradingDatabase(db_path=str(tmp_path / "b10.db"))
    monkeypatch.setattr(
        mt5_broker, "get_mt5_account_summary",
        lambda *a, **k: {"connected": True, "positions_ok": True, "positions": []},
    )
    monkeypatch.setattr(
        mt5_broker, "get_mt5_position_close_deal",
        lambda ticket, **k: {"ticket": ticket, "exit_price": 99_000.0, "net_pnl_usd": -10.0, "reason": "MT5_STOP_LOSS"},
    )

    store = pm.PositionStore(db)
    store.save(pm.Position(
        "BTC/USDT", "1h", "live", 1, "2026-01-01 00:00:00",
        100_000.0, 0.01, "MT5_98765", 99_000.0, 102_000.0,
    ))
    manager = pm.PositionManager(
        db, None, mode="live", symbol="BTC/USDT", timeframe="1h",
        stop_loss_pct=0.01, take_profit_pct=0.02, trade_amount_usdt=50.0,
        use_exchange_oco=False,
    )
    manager.restore()
    assert not manager.in_position
    with db._get_connection() as conn:
        t = dict(conn.execute("SELECT reason, exit_price, pnl_usd FROM simulated_trades ORDER BY id DESC LIMIT 1").fetchone())
    assert t["reason"] == "MT5_STOP_LOSS"
    assert t["pnl_usd"] == pytest.approx(-10.0)
