import os
import sys
import pytest
from fastapi import HTTPException

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.bot.live_proposal_pipeline import is_live_auto_execute_enabled
from core.database import TradingDatabase
from core.markets.xtb_desk import XTBDeskStore
from core.mt5 import client as mt5_client
from core.trading.live_approvals import LiveOrderApprovalStore
from core.trading.models import Position
from core.trading.position_manager import PositionManager
from core.trading.risk import RiskManager
from dashboard import bot_controller
from dashboard.routers import broker as broker_router
from dashboard.schemas import BrokerOrderPayload


def test_mt5_logger_inherits_from_quant_trading_bot():
    assert mt5_client.logger.name == "QuantTradingBot.MT5"
    assert mt5_client.logger.parent is not None
    assert mt5_client.logger.parent.name == "QuantTradingBot"


def test_mt5_demo_exit_uses_contract_size_not_spot_paper_math(tmp_path):
    db_path = str(tmp_path / "mt5_demo_pnl.db")
    db = TradingDatabase(db_path=db_path)
    risk = RiskManager(db, mode="demo", max_daily_loss_usdt=100.0, max_trades_per_day=10, max_trade_amount_usdt=500.0)
    pm = PositionManager(
        db,
        None,
        mode="demo",
        symbol="EUR/USD",
        timeframe="1h",
        stop_loss_pct=0.005,
        take_profit_pct=0.01,
        trade_amount_usdt=50.0,
        risk=risk,
        horizon_candles=12,
    )
    pm.position = Position(
        symbol="EUR/USD",
        timeframe="1h",
        mode="demo",
        entry_price=1.0800,
        quantity=0.01,  # 0.01 lote = 1.000 EUR (contract_size=100_000)
        entry_time="2026-12-01 10:00:00",
        tp_price=1.0900,
        sl_price=1.0750,
        model_version=1,
        order_id="MT5_987654",
        side="BUY",
    )

    rec = pm._record_exit(exit_price=1.0900, reason="TAKE_PROFIT")
    # 0.01 lote * 100_000 * (1.0900 - 1.0800) = +$10.00 (não +$0.0001 de spot paper!)
    assert rec["pnl_usd"] == pytest.approx(10.0, abs=0.01)
    assert rec["exit_price"] == pytest.approx(1.0900, abs=1e-6)
    assert pm.position is None


def test_live_auto_execute_defaults_to_false_fail_closed(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("MT5_LOGIN=12345\n", encoding="utf-8")
    assert is_live_auto_execute_enabled(env_path=str(env_file)) is False

    env_file.write_text("LIVE_AUTO_EXECUTE=true\n", encoding="utf-8")
    assert is_live_auto_execute_enabled(env_path=str(env_file)) is True


def test_bot_start_live_without_account_enforces_live_validation(monkeypatch):
    called = []
    monkeypatch.setattr(
        bot_controller,
        "_validate_live_account_start",
        lambda: (called.append(True), (_ for _ in ()).throw(HTTPException(status_code=403, detail="Live travada")))[1],
    )
    with pytest.raises(HTTPException) as exc:
        bot_controller.start_bot_process(symbol="BTC/USDT", timeframe="1h", trading_mode="live", account=None)
    assert exc.value.status_code == 403
    assert called == [True]


def test_broker_order_blocks_real_account_when_live_lock_disabled(monkeypatch):
    import trading_bot
    from core import mt5 as mt5_broker

    monkeypatch.setattr(mt5_broker, "load_mt5_config", lambda: {"is_demo": False, "trading_mode": "live"})
    monkeypatch.setattr(trading_bot, "LIVE_TRADING_ENABLED", False)

    payload = BrokerOrderPayload(symbol="EUR/USD", side="BUY", lots=0.01)
    with pytest.raises(HTTPException) as exc:
        broker_router.open_broker_order(payload)
    assert exc.value.status_code == 403

    with pytest.raises(HTTPException) as exc2:
        broker_router.close_broker_order(12345)
    assert exc2.value.status_code == 403


def test_live_approvals_validates_sl_tp_and_blocks_concurrent_executing(tmp_path):
    db_path = str(tmp_path / "approvals.db")
    store = LiveOrderApprovalStore(db_path=db_path)

    with pytest.raises(ValueError, match="Stop Loss"):
        store.create_proposal(
            symbol="BTC/USDT", timeframe="1h", side="BUY", model_version=1,
            prob_up=0.75, confidence_threshold=0.65, entry_price=60000.0,
            sl_pct=-0.01, tp_pct=0.02, amount_usdt=50.0, notify=False, collect_intel=False,
        )

    prop1, created1 = store.create_proposal(
        symbol="BTC/USDT", timeframe="1h", side="BUY", model_version=1,
        prob_up=0.75, confidence_threshold=0.65, entry_price=60000.0,
        sl_pct=0.01, tp_pct=0.02, amount_usdt=50.0, notify=False, collect_intel=False,
    )
    assert created1 is True

    # Marca prop1 como EXECUTING e verifica que nova proposta BUY é deduplicada
    with store._connect(write_immediate=True) as conn:
        conn.execute("UPDATE live_order_approvals SET status = 'EXECUTING' WHERE id = ?", (prop1["id"],))

    prop_dup, created_dup = store.create_proposal(
        symbol="BTC/USDT", timeframe="1h", side="BUY", model_version=1,
        prob_up=0.76, confidence_threshold=0.65, entry_price=60000.0,
        sl_pct=0.01, tp_pct=0.02, amount_usdt=50.0, notify=False, collect_intel=False,
    )
    assert created_dup is False
    assert prop_dup["id"] == prop1["id"]


def test_xtb_desk_auto_close_and_breakeven_sync_mt5_ticket(tmp_path, monkeypatch):
    db_path = str(tmp_path / "xtb_sync.db")
    store = XTBDeskStore(db_path=db_path)

    pos = store.open_position(
        symbol="EUR/USD",
        side="BUY",
        lots=0.01,
        leverage=30,
        sl_price=1.0700,
        tp_price=1.0900,
        quote_override={"price": 1.0800, "bid": 1.0800, "ask": 1.0800},
    )
    assert store.attach_mt5_ticket(pos["id"], 555111) is True

    modified_calls = []
    closed_calls = []

    from core import mt5 as mt5_broker

    monkeypatch.setattr(
        mt5_broker,
        "modify_mt5_position_sl_tp",
        lambda ticket, sl_price=None, tp_price=None: (
            modified_calls.append((ticket, sl_price, tp_price)) or {"success": True}
        ),
    )
    monkeypatch.setattr(
        mt5_broker,
        "close_mt5_position",
        lambda ticket: (closed_calls.append(ticket) or {"success": True}),
    )

    # 0) Cotação Yahoo (não-MT5) NÃO deve alterar SL nem fechar ticket MT5 (evita liquidação por Futuros vs Spot)
    monkeypatch.setattr(
        "core.markets.xtb_desk._resolve_fetch_any_quote",
        lambda: (lambda sym: {"price": 1.0905, "bid": 1.0905, "ask": 1.0906, "source": "yahoo"}),
    )
    snap0 = store.get_account_snapshot()
    assert len(snap0["open_positions"]) == 1
    assert modified_calls == []
    assert closed_calls == []

    # 1) Preço MT5 atinge 70% do caminho até o TP (1.0870) -> deve acionar Breakeven e sincronizar MT5
    monkeypatch.setattr(
        "core.markets.xtb_desk._resolve_fetch_any_quote",
        lambda: (lambda sym: {"price": 1.0870, "bid": 1.0870, "ask": 1.0871, "source": "mt5"}),
    )
    snap1 = store.get_account_snapshot()
    assert len(snap1["open_positions"]) == 1
    assert len(modified_calls) == 1
    assert modified_calls[0][0] == 555111
    assert modified_calls[0][1] > 1.0800

    # 2) Preço MT5 bate o TP (1.0905) -> auto-fechamento DEVE fechar o ticket no MT5
    monkeypatch.setattr(
        "core.markets.xtb_desk._resolve_fetch_any_quote",
        lambda: (lambda sym: {"price": 1.0905, "bid": 1.0905, "ask": 1.0906, "source": "mt5"}),
    )
    snap2 = store.get_account_snapshot()
    assert len(snap2["open_positions"]) == 0
    assert closed_calls == [555111]


def test_xtb_desk_checks_margin_before_mt5_and_blocks_live_by_default(tmp_path, monkeypatch):
    db_path = str(tmp_path / "xtb_margin.db")
    store = XTBDeskStore(db_path=db_path)

    mt5_orders = []
    from core import mt5 as mt5_broker

    monkeypatch.setattr(
        "core.markets.xtb_desk._resolve_fetch_any_quote",
        lambda: (lambda sym: {"price": 1.0800, "bid": 1.0800, "ask": 1.0800}),
    )
    monkeypatch.setattr(
        mt5_broker,
        "should_route_to_mt5",
        lambda account_mode="demo": (account_mode == "live", {}),
    )
    monkeypatch.setattr(
        mt5_broker,
        "execute_mt5_market_order",
        lambda **kwargs: (mt5_orders.append(kwargs) or {"success": True, "order_id": "999", "price": 1.08, "lots": 0.01}),
    )

    # 1) Margem insuficiente deve falhar ANTES de chamar execute_mt5_market_order
    with pytest.raises(ValueError, match="Margem livre insuficiente"):
        store.open_position(symbol="EUR/USD", side="BUY", lots=50.0, leverage=1)
    assert mt5_orders == []

    # 2) allow_mt5_live=False (padrão) não deve rotear para conta Live mesmo se should_route_to_mt5("live") == True
    pos = store.open_position(symbol="EUR/USD", side="BUY", lots=0.01, leverage=30)
    assert pos["mt5_ticket"] == 0
    assert mt5_orders == []
