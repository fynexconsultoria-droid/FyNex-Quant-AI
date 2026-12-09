"""Testes unitários para a integração MetaTrader 5 (corretora internacional multi-ativos)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from core.mt5 import client as mt5_client
from core.mt5 import config as mt5_cfg
from dashboard import server


def test_resolve_mt5_symbol_multi_asset_and_suffix():
    broker_syms = ["EURUSDm", "BTCUSDm", "XAUUSDm", "US500.cash", "GBPUSD"]
    assert mt5_cfg.resolve_mt5_symbol("EUR/USD", broker_syms) == "EURUSDm"
    assert mt5_cfg.resolve_mt5_symbol("BTC/USDT", broker_syms) == "BTCUSDm"
    assert mt5_cfg.resolve_mt5_symbol("XAU/USD", broker_syms) == "XAUUSDm"
    assert mt5_cfg.resolve_mt5_symbol("US500/USD", broker_syms) == "US500.cash"
    assert mt5_cfg.resolve_mt5_symbol("GBP/USD", broker_syms) == "GBPUSD"
    assert mt5_cfg.resolve_mt5_symbol("ETH/USDT", suffix="m") == "ETHUSDm"


def test_save_and_load_mt5_config_and_validation(tmp_path):
    env_file = str(tmp_path / ".env")
    saved = mt5_cfg.save_mt5_config(
        login="12345678",
        password="SecretPassword123",
        server="Exness-MT5Trial",
        is_demo=True,
        trading_mode="demo",
        default_lot=0.05,
        env_path=env_file,
    )
    assert saved["broker_provider"] == "mt5"
    assert saved["login"] == 12345678
    assert saved["server"] == "Exness-MT5Trial"
    assert saved["is_demo"] is True
    assert saved["default_lot"] == 0.05
    assert saved["has_credentials"] is True

    # Mantém senha salva quando usuário envia vazio
    updated = mt5_cfg.save_mt5_config(
        login="12345678",
        password="",
        server="Exness-MT5Trial",
        is_demo=True,
        trading_mode="demo",
        default_lot=0.10,
        env_path=env_file,
    )
    assert updated["password"] == "SecretPassword123"
    assert updated["default_lot"] == 0.10

    # Bloqueia login inválido e injeção de linha
    with pytest.raises(ValueError):
        mt5_cfg.save_mt5_config(login="abc", password="x", server="Srv", env_path=env_file)
    with pytest.raises(ValueError):
        mt5_cfg.save_mt5_config(login="12345", password="x\nEVIL=1", server="Srv", env_path=env_file)


class _FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    POSITION_TYPE_BUY = 0
    TRADE_ACTION_DEAL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_RETCODE_DONE = 10009
    TIMEFRAME_H1 = 16385

    def __init__(self):
        self.sent_requests = []

    def initialize(self, **kwargs):
        return True

    def login(self, login, password="", server=""):
        return True

    def account_info(self):
        return SimpleNamespace(
            company="Exness Technologies Ltd",
            server="Exness-MT5Trial",
            login=12345678,
            name="Demo User",
            trade_mode=self.ACCOUNT_TRADE_MODE_DEMO,
            currency="USD",
            balance=10000.0,
            equity=10025.5,
            margin_free=9900.0,
            margin=125.5,
            margin_level=7988.4,
            leverage=200,
            trade_allowed=True,
        )

    def symbols_get(self):
        return [SimpleNamespace(name="BTCUSDm"), SimpleNamespace(name="EURUSDm"), SimpleNamespace(name="XAUUSDm")]

    def symbol_select(self, sym, enable):
        return sym in ("BTCUSDm", "EURUSDm", "XAUUSDm")

    def symbol_info(self, sym):
        return SimpleNamespace(volume_min=0.01, volume_max=50.0, volume_step=0.01, digits=2, filling_mode=2)

    def symbol_info_tick(self, sym):
        if "EUR" in sym:
            return SimpleNamespace(bid=1.0800, ask=1.0802, last=1.0801)
        return SimpleNamespace(bid=60000.0, ask=60005.0, last=60002.0)

    def order_send(self, req):
        self.sent_requests.append(req)
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=777001, deal=888001, price=req["price"], comment="Done")

    def positions_get(self, ticket=None, symbol=None):
        return [
            SimpleNamespace(
                ticket=777001,
                symbol="BTCUSDm",
                type=self.POSITION_TYPE_BUY,
                volume=0.02,
                price_open=60005.0,
                price_current=60200.0,
                sl=59000.0,
                tp=62000.0,
                profit=3.9,
                swap=0.0,
                comment="FyNex Quant AI",
            )
        ]


def test_mt5_client_connection_order_and_close_with_mock(monkeypatch, tmp_path):
    fake = _FakeMT5()
    env_file = str(tmp_path / ".env")
    mt5_cfg.save_mt5_config(
        login="12345678",
        password="SecretPassword123",
        server="Exness-MT5Trial",
        is_demo=True,
        trading_mode="demo",
        default_lot=0.02,
        env_path=env_file,
    )
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake)
    mt5_client._MT5_HEALTH_CACHE.clear()

    conn = mt5_client.test_mt5_connection(env_path=env_file)
    assert conn["success"] is True
    assert conn["account_type"] == "DEMO"
    assert conn["balance"] == 10000.0
    assert conn["symbols_count"] == 3

    order = mt5_client.execute_mt5_market_order(
        symbol="BTC/USDT",
        side="BUY",
        volume_lots=0.02,
        sl_price=59000.0,
        tp_price=62000.0,
        env_path=env_file,
    )
    assert order["success"] is True
    assert order["mt5_symbol"] == "BTCUSDm"
    assert order["order_id"] == "777001"
    assert fake.sent_requests[0]["sl"] == 59000.0
    assert fake.sent_requests[0]["tp"] == 62000.0

    closed = mt5_client.close_mt5_position(777001, env_path=env_file)
    assert closed["success"] is True
    assert closed["ticket"] == 777001


def test_broker_api_endpoints_config_test_save_and_order(monkeypatch, tmp_path):
    fake = _FakeMT5()
    env_file = str(tmp_path / ".env")
    monkeypatch.setattr(mt5_cfg, "ENV_PATH", env_file)
    monkeypatch.setattr(server, "DB_PATH", str(tmp_path / "broker_api.db"))
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake)
    mt5_client._MT5_HEALTH_CACHE.clear()

    client = TestClient(server.app)
    headers = {"X-CSRF-Token": server.CSRF_TOKEN}

    r_cfg = client.get("/api/broker/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["broker_provider"] == "mt5"
    assert len(r_cfg.json()["popular_brokers"]) >= 5

    r_save = client.post(
        "/api/broker/save",
        headers=headers,
        json={
            "login": "12345678",
            "password": "SecretPassword123",
            "server": "Exness-MT5Trial",
            "is_demo": True,
            "trading_mode": "demo",
            "default_lot": 0.02,
        },
    )
    assert r_save.status_code == 200
    assert r_save.json()["test_result"]["success"] is True

    r_ord = client.post(
        "/api/broker/order",
        headers=headers,
        json={"symbol": "EUR/USD", "side": "BUY", "lots": 0.05, "sl_price": 1.07, "tp_price": 1.10},
    )
    assert r_ord.status_code == 200
    assert r_ord.json()["mt5_symbol"] == "EURUSDm"


def test_mt5_routing_isolation_and_position_manager_auto_execution(monkeypatch, tmp_path):
    from core import mt5 as mt5_pkg
    from core.database import TradingDatabase
    from core.trading.position_manager import PositionManager

    demo_env = str(tmp_path / "demo.env")
    mt5_cfg.save_mt5_config(
        login="12345678",
        password="SecretPassword123",
        server="MetaQuotes-Demo",
        is_demo=True,
        trading_mode="demo",
        default_lot=0.02,
        env_path=demo_env,
    )
    assert mt5_client.should_route_to_mt5(account_mode="demo", env_path=demo_env)[0] is True
    assert mt5_client.should_route_to_mt5(account_mode="live", env_path=demo_env)[0] is False

    real_env = str(tmp_path / "real.env")
    mt5_cfg.save_mt5_config(
        login="87654321",
        password="RealPassword123",
        server="Exness-MT5Real",
        is_demo=False,
        trading_mode="live",
        default_lot=0.01,
        env_path=real_env,
    )
    assert mt5_client.should_route_to_mt5(account_mode="live", env_path=real_env)[0] is True
    assert mt5_client.should_route_to_mt5(account_mode="demo", env_path=real_env)[0] is False

    # PositionManager em modo Demo (paper) roteia automaticamente para MT5 Demo e fecha ticket na saída
    fake = _FakeMT5()
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake)
    monkeypatch.setattr(
        mt5_pkg,
        "should_route_to_mt5",
        lambda account_mode, env_path=None: mt5_client.should_route_to_mt5(
            account_mode=account_mode, env_path=demo_env
        ),
    )

    db = TradingDatabase(str(tmp_path / "pm_mt5.db"))
    # Alocação abaixo do lote mínimo da corretora ($50 em BTC @ $60k = 0.00083 < 0.01) deve ser bloqueada (fail-closed)
    pm_too_small = PositionManager(
        db,
        exchange=None,
        mode="paper",
        symbol="BTC/USDT",
        timeframe="1h",
        stop_loss_pct=0.01,
        take_profit_pct=0.02,
        trade_amount_usdt=50.0,
        use_exchange_oco=False,
    )
    assert pm_too_small.try_open(60000.0, model_version=3, confidence=0.78) is False
    assert len(fake.sent_requests) == 0

    # Alocação compatível com o lote mínimo (0.01 BTC @ $60k ≈ $600) roteia e fecha normalmente na MT5 Demo
    pm = PositionManager(
        db,
        exchange=None,
        mode="paper",
        symbol="BTC/USDT",
        timeframe="1h",
        stop_loss_pct=0.01,
        take_profit_pct=0.02,
        trade_amount_usdt=700.0,
        use_exchange_oco=False,
    )
    assert pm.try_open(60000.0, model_version=3, confidence=0.78) is True
    assert pm.position is not None
    assert pm.position.order_id == "MT5_777001"
    assert len(fake.sent_requests) == 1
    assert fake.sent_requests[0]["symbol"] == "BTCUSDm"

    assert pm.close("TAKE_PROFIT", 61200.0) is True
    assert len(fake.sent_requests) == 2
    assert fake.sent_requests[1]["position"] == 777001
