"""
Testes da Fase 1 (Segurança do dinheiro — portados para Exness MT5).
Rodar com:  python -m pytest -q
Nenhum teste acessa a rede: as chamadas ao MT5 são substituídas por mocks.
"""
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from core import mt5 as mt5_broker  # noqa: E402
from core.mt5 import config as mt5_cfg  # noqa: E402
import position_manager as pm  # noqa: E402
from trading_bot import TradingDatabase  # noqa: E402


# ----------------------------------------------------------------- fixtures
@pytest.fixture
def db(tmp_path):
    return TradingDatabase(db_path=str(tmp_path / "test.db"))


@pytest.fixture
def no_kill_switch(tmp_path):
    return str(tmp_path / "STOP")


def make_risk(db, mode="paper", kill_path=None, **kw):
    return pm.RiskManager(
        db, mode=mode,
        max_daily_loss_usdt=kw.get("max_loss", 20.0),
        max_trades_per_day=kw.get("max_trades", 10),
        max_trade_amount_usdt=kw.get("max_amount", 200.0),
        kill_switch_path=kill_path,
    )


def make_pm(db, mode="paper", risk=None, use_oco=False, exchange=None):
    return pm.PositionManager(
        db, exchange or object(), mode=mode, symbol="BTC/USDT", timeframe="1m",
        stop_loss_pct=0.015, take_profit_pct=0.03, trade_amount_usdt=50.0,
        use_exchange_oco=use_oco, risk=risk,
    )


def trades(db):
    with db._get_connection() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM simulated_trades").fetchall()]


# ------------------------------------------------- 1.1 modo x ambiente MT5 (C2)
def test_mt5_demo_mode_never_routes_live_and_live_never_routes_demo(tmp_path):
    demo_env = str(tmp_path / "demo.env")
    mt5_cfg.save_mt5_config(
        login="12345", password="SecretPassword123", server="Exness-MT5Trial",
        is_demo=True, trading_mode="demo", env_path=demo_env,
    )
    assert mt5_broker.should_route_to_mt5(account_mode="demo", env_path=demo_env)[0] is True
    assert mt5_broker.should_route_to_mt5(account_mode="live", env_path=demo_env)[0] is False

    live_env = str(tmp_path / "live.env")
    mt5_cfg.save_mt5_config(
        login="67890", password="RealPassword123", server="Exness-MT5Real",
        is_demo=False, trading_mode="live", env_path=live_env,
    )
    assert mt5_broker.should_route_to_mt5(account_mode="live", env_path=live_env)[0] is True
    assert mt5_broker.should_route_to_mt5(account_mode="demo", env_path=live_env)[0] is False


# ----------------------------------------------------- 1.7 validação .env (A6)
def test_save_mt5_config_rejects_newline_injection_and_keeps_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("TRADING_MODE=paper\n", encoding="utf-8")
    with pytest.raises(ValueError):
        mt5_cfg.save_mt5_config(
            login="12345", password="Secret\nTRADING_MODE=live",
            server="Exness-MT5Trial", env_path=str(env),
        )
    assert env.read_text(encoding="utf-8") == "TRADING_MODE=paper\n"


# ----------------------------------------------------------- paper trading
def test_paper_open_and_take_profit_pnl_matches_position_size(db, no_kill_switch):
    manager = make_pm(db, risk=make_risk(db, kill_path=no_kill_switch))
    assert manager.try_open(100_000.0, model_version=1, confidence=0.6)
    assert manager.position.quantity == pytest.approx(50.0 / 100_000.0)
    manager.check_exits(103_000.0)
    assert not manager.in_position
    t = trades(db)[0]
    assert t["reason"] == "TAKE_PROFIT"
    # 3% de $50 = $1.50 bruto; menos slippage (0.02%) e taxas Spot (0.1% entrada + 0.1% saída)
    assert 1.35 < t["pnl_usd"] < 1.50
    assert 2.70 < t["pnl_pct"] < 3.00


# ----------------------------------------------- 1.4 posição persistida (C5)
def test_position_survives_restart(db, no_kill_switch):
    first = make_pm(db, risk=make_risk(db, kill_path=no_kill_switch))
    first.try_open(100_000.0, 1, 0.6)
    second = make_pm(db)  # "reinício" do processo
    assert not second.in_position
    second.restore()
    assert second.in_position
    assert second.position.entry_price == pytest.approx(100_000.0)
    assert second.position.sl_price == pytest.approx(98_500.0)


# ------------------------------------------------- 1.2 fechamento robusto MT5 (C3)
def test_failed_close_keeps_position_open_and_records_nothing(db, monkeypatch):
    monkeypatch.setattr(
        mt5_broker, "close_mt5_position",
        lambda *a, **k: {"success": False, "message": "market closed"},
    )
    monkeypatch.setattr(
        mt5_broker, "get_mt5_account_summary",
        lambda *a, **k: {"connected": True, "positions_ok": True, "positions": [{"ticket": 1001}]},
    )
    manager = make_pm(db, mode="live")
    manager.position = pm.Position("BTC/USDT", "1m", "live", 1, "2026-01-01 00:00:00",
                                   100_000.0, 0.01, "MT5_1001", 98_500.0, 103_000.0)
    assert manager.close("STOP_LOSS", 98_000.0) is False
    assert manager.in_position
    assert trades(db) == []
    assert manager.consecutive_sell_failures == 1


def test_successful_close_records_real_exit_price(db, monkeypatch):
    monkeypatch.setattr(
        mt5_broker, "close_mt5_position",
        lambda *a, **k: {"success": True, "close_price": 98_400.0, "ticket": 1002},
    )
    manager = make_pm(db, mode="live")
    manager.position = pm.Position("BTC/USDT", "1m", "live", 1, "2026-01-01 00:00:00",
                                   100_000.0, 0.01, "MT5_1002", 98_500.0, 103_000.0)
    assert manager.close("STOP_LOSS", 98_450.0) is True
    assert not manager.in_position
    t = trades(db)[0]
    assert t["exit_price"] == pytest.approx(98_400.0)
    assert t["pnl_pct"] == pytest.approx(-1.6)


# ---------------------------------------------------------------- 1.5 SL/TP nativo MT5
def test_mt5_native_sl_tp_fill_is_recorded_as_exit(db, monkeypatch):
    monkeypatch.setattr(
        mt5_broker, "get_mt5_account_summary",
        lambda *a, **k: {"connected": True, "positions_ok": True, "positions": []},
    )
    monkeypatch.setattr(
        mt5_broker, "get_mt5_position_close_deal",
        lambda ticket, **k: {"ticket": ticket, "exit_price": 103_000.0, "net_pnl_usd": 30.0, "reason": "MT5_TAKE_PROFIT"},
    )
    manager = make_pm(db, mode="live")
    manager.position = pm.Position("BTC/USDT", "1m", "live", 1, "2026-01-01 00:00:00",
                                   100_000.0, 0.01, "MT5_77", 98_500.0, 103_000.0)
    manager.check_exits(103_100.0)
    assert not manager.in_position
    assert trades(db)[0]["reason"] == "MT5_TAKE_PROFIT"


def test_active_mt5_position_prevents_bot_side_wick_close(db, monkeypatch):
    monkeypatch.setattr(
        mt5_broker, "get_mt5_account_summary",
        lambda *a, **k: {"connected": True, "positions_ok": True, "positions": [{"ticket": 77}]},
    )
    monkeypatch.setattr(
        mt5_broker, "fetch_mt5_ticker",
        lambda *a, **k: {"bid": 99_500.0, "ask": 99_505.0, "price": 99_500.0},
    )
    called = []
    monkeypatch.setattr(mt5_broker, "close_mt5_position", lambda *a, **k: called.append(1))
    manager = make_pm(db, mode="live")
    manager.position = pm.Position("BTC/USDT", "1m", "live", 1, "2026-01-01 00:00:00",
                                   100_000.0, 0.01, "MT5_77", 98_500.0, 103_000.0)
    manager.check_exits(98_490.0, candle_low=98_000.0, candle_high=100_000.0)
    assert manager.in_position and called == []


def test_restore_detects_mt5_sl_filled_while_offline(db, monkeypatch):
    monkeypatch.setattr(
        mt5_broker, "get_mt5_account_summary",
        lambda *a, **k: {"connected": True, "positions_ok": True, "positions": []},
    )
    monkeypatch.setattr(
        mt5_broker, "get_mt5_position_close_deal",
        lambda ticket, **k: {"ticket": ticket, "exit_price": 98_400.0, "net_pnl_usd": -16.0, "reason": "MT5_STOP_LOSS"},
    )
    store = pm.PositionStore(db)
    store.save(pm.Position("BTC/USDT", "1m", "live", 1, "2026-01-01 00:00:00",
                           100_000.0, 0.01, "MT5_77", 98_500.0, 103_000.0))
    manager = make_pm(db, mode="live")
    manager.restore()
    assert not manager.in_position
    assert trades(db)[0]["reason"] == "MT5_STOP_LOSS"


# ----------------------------------------------------- 1.8 limites de risco
def test_kill_switch_blocks_entries(db, tmp_path):
    kill = tmp_path / "STOP"
    kill.write_text("")
    manager = make_pm(db, risk=make_risk(db, kill_path=str(kill)))
    assert not manager.try_open(100_000.0, 1, 0.6)


def test_daily_loss_limit_blocks_entries(db, no_kill_switch):
    today = pm.utc_now_str()
    db.record_trade("BTC/USDT", "1m", 1, today, 100.0, today, 50.0, "STOP_LOSS", -50.0, -25.0, mode="paper")
    ok, reason = make_risk(db, kill_path=no_kill_switch).can_open(50.0)
    assert not ok and "perda diária" in reason


def test_max_trades_per_day_blocks_entries(db, no_kill_switch):
    today = pm.utc_now_str()
    for _ in range(3):
        db.record_trade("BTC/USDT", "1m", 1, today, 100.0, today, 101.0, "TAKE_PROFIT", 1.0, 0.5, mode="paper")
    ok, _ = make_risk(db, kill_path=no_kill_switch, max_trades=3).can_open(50.0)
    assert not ok


def test_trade_amount_above_max_is_blocked(db, no_kill_switch):
    ok, _ = make_risk(db, kill_path=no_kill_switch, max_amount=100.0).can_open(150.0)
    assert not ok


def test_limits_are_per_mode(db, no_kill_switch):
    today = pm.utc_now_str()
    db.record_trade("BTC/USDT", "1m", 1, today, 100.0, today, 50.0, "STOP_LOSS", -50.0, -25.0, mode="testnet")
    ok, _ = make_risk(db, mode="paper", kill_path=no_kill_switch).can_open(50.0)
    assert ok


# ----------------------------------------------------- 0.4 trava do modo live
def test_live_trading_is_locked():
    import trading_bot
    assert trading_bot.LIVE_TRADING_ENABLED is False
