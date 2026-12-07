"""Testes de regressão da Fase 0 (P0 — Contenção e Travas de Dinheiro Real)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from sklearn.dummy import DummyClassifier

from core.database import TradingDatabase
from core.markets.xtb_desk import XTBDeskStore
from core.ml.persistence import ModelPersistence
from core.mt5 import client as mt5_client
from core.mt5 import config as mt5_cfg
from core.trading.models import Position
from core.trading.position_manager import PositionManager
from core.trading.risk import RiskManager
from dashboard.routers import broker as broker_router
from dashboard.schemas import BrokerOrderPayload


class _StrictFakeMT5:
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_TRADE_MODE_REAL = 2
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    POSITION_TYPE_BUY = 0
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_SLTP = 6
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    SYMBOL_TRADE_MODE_FULL = 4
    SYMBOL_TRADE_MODE_DISABLED = 0
    DEAL_ENTRY_OUT = 1
    DEAL_REASON_SL = 4
    DEAL_REASON_TP = 5

    def __init__(self, *, trade_mode=2, terminal_connected=True, positions_raw=None, deals=None):
        self._trade_mode = trade_mode
        self._terminal_connected = terminal_connected
        self._positions_raw = positions_raw
        self._deals = deals
        self.sent_requests = []

    def initialize(self, **kwargs):
        return True

    def login(self, login, password="", server=""):
        return True

    def terminal_info(self):
        return SimpleNamespace(connected=self._terminal_connected)

    def account_info(self):
        return SimpleNamespace(
            company="Exness",
            server="Exness-MT5Real",
            login=99999,
            name="Real User",
            trade_mode=self._trade_mode,
            currency="USD",
            balance=1000.0,
            equity=1000.0,
            margin_free=900.0,
            margin=100.0,
            margin_level=1000.0,
            leverage=200,
            trade_allowed=True,
        )

    def symbols_get(self):
        return [SimpleNamespace(name="XAUUSDm"), SimpleNamespace(name="EURUSDm"), SimpleNamespace(name="BTCUSDm")]

    def symbol_select(self, sym, enable):
        return True

    def symbol_info(self, sym):
        cs = 100.0 if "XAU" in sym else (1.0 if "BTC" in sym else 100_000.0)
        return SimpleNamespace(
            trade_contract_size=cs,
            volume_min=0.01,
            volume_max=50.0,
            volume_step=0.01,
            digits=2,
            point=0.01,
            trade_stops_level=0,
            trade_mode=self.SYMBOL_TRADE_MODE_FULL,
            filling_mode=2,
        )

    def symbol_info_tick(self, sym):
        return SimpleNamespace(bid=2600.0, ask=2600.5, last=2600.25)

    def positions_get(self, ticket=None, symbol=None):
        return self._positions_raw

    def history_deals_get(self, position=None):
        return self._deals

    def order_send(self, req):
        self.sent_requests.append(req)
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=424242, deal=525252, price=req["price"], volume=req.get("volume", 0.01), comment="Done")


def test_c01_mt5_blocks_real_terminal_when_config_is_demo_or_live_disabled(monkeypatch, tmp_path):
    env_file = str(tmp_path / ".env")
    mt5_cfg.save_mt5_config(
        login="99999",
        password="SecretPassword123",
        server="Exness-MT5Trial",
        is_demo=True,
        trading_mode="demo",
        env_path=env_file,
    )
    fake_real = _StrictFakeMT5(trade_mode=_StrictFakeMT5.ACCOUNT_TRADE_MODE_REAL)
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake_real)

    # Mesmo com MT5_DEMO=true no .env, o terminal conectado em conta REAL deve ser bloqueado
    res = mt5_client.execute_mt5_market_order(symbol="XAU/USD", side="BUY", volume_lots=0.01, env_path=env_file)
    assert res["success"] is False
    assert "REAL" in res["message"]
    assert fake_real.sent_requests == []

    # Mesmo trocando is_demo=False e trading_mode=live, se LIVE_TRADING_ENABLED=False deve bloquear
    import trading_bot
    mt5_cfg.save_mt5_config(
        login="99999",
        password="SecretPassword123",
        server="Exness-MT5Real",
        is_demo=False,
        trading_mode="live",
        env_path=env_file,
    )
    monkeypatch.setattr(trading_bot, "LIVE_TRADING_ENABLED", False)
    res2 = mt5_client.execute_mt5_market_order(symbol="XAU/USD", side="BUY", volume_lots=0.01, env_path=env_file)
    assert res2["success"] is False
    assert "LIVE_TRADING_ENABLED" in res2["message"]
    assert fake_real.sent_requests == []


def test_c04_ipc_none_positions_does_not_false_reconcile_position(monkeypatch, tmp_path):
    # positions_get() retornando None (erro de IPC) -> positions_ok=False -> PositionManager NÃO pode apagar posição!
    fake = _StrictFakeMT5(
        trade_mode=_StrictFakeMT5.ACCOUNT_TRADE_MODE_DEMO,
        terminal_connected=True,
        positions_raw=None,
    )
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake)
    summary = mt5_client.get_mt5_account_summary()
    assert summary["connected"] is True
    assert summary["positions_ok"] is False

    db = TradingDatabase(str(tmp_path / "recon.db"))
    pm = PositionManager(
        db, None, mode="live", symbol="XAU/USD", timeframe="1h",
        stop_loss_pct=0.01, take_profit_pct=0.02, trade_amount_usdt=50.0,
    )
    pos = Position(
        symbol="XAU/USD", timeframe="1h", mode="live", entry_price=2600.0, quantity=0.01,
        entry_time="2026-12-01 10:00:00", tp_price=2652.0, sl_price=2574.0,
        model_version=1, order_id="MT5_777001", side="BUY",
    )
    pm.position = pos
    pm.store.save(pos)

    assert pm.check_exits(2550.0, tf_seconds=3600) is None
    assert pm.position is not None
    assert pm.store.load("XAU/USD", "1h", "live") is not None


def test_c05_compute_mt5_lots_refuses_below_min_lot_without_clamping_up(monkeypatch, tmp_path):
    fake = _StrictFakeMT5(trade_mode=_StrictFakeMT5.ACCOUNT_TRADE_MODE_REAL)
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake)

    db = TradingDatabase(str(tmp_path / "lots.db"))
    risk = RiskManager(db, mode="live", max_daily_loss_usdt=20.0, max_trades_per_day=10, max_trade_amount_usdt=200.0)
    pm = PositionManager(
        db, None, mode="live", symbol="XAU/USD", timeframe="1h",
        stop_loss_pct=0.01, take_profit_pct=0.02, trade_amount_usdt=50.0, risk=risk,
    )
    # 0.01 lote XAU/USD @ $2600 (cs=100) = $2.600 nocional -> $50 deve retornar None em modo strict (nunca clamp para 0.01!)
    lots = pm._compute_mt5_lots(50.0, 2600.0, 0.01, sl_pct=0.01, side="BUY", strict=True)
    assert lots is None


def test_c07_xtb_desk_close_keeps_position_open_when_mt5_close_fails(monkeypatch, tmp_path):
    store = XTBDeskStore(str(tmp_path / "xtb_fail.db"))
    pos = store.open_position(
        symbol="EUR/USD", side="BUY", lots=0.01, leverage=30,
        sl_price=1.07, tp_price=1.09,
        quote_override={"price": 1.08, "bid": 1.08, "ask": 1.08, "source": "mt5"},
    )
    store.attach_mt5_ticket(pos["id"], 987654)

    from core import mt5 as mt5_broker
    monkeypatch.setattr(
        mt5_broker, "close_mt5_position",
        lambda ticket: {"success": False, "message": "Market closed (10018)"},
    )

    with pytest.raises(RuntimeError, match="Falha ao fechar"):
        store.close_position(
            pos["id"], reason="MANUAL",
            quote_override={"price": 1.081, "bid": 1.081, "ask": 1.081, "source": "mt5"},
        )

    # Posição DEVE permanecer aberta e com status='OPEN' no SQLite (não órfã!)
    snap = store.get_account_snapshot(
        live_prices={"EUR/USD": {"price": 1.081, "bid": 1.081, "ask": 1.081}},
        read_only=True,
    )
    assert len(snap["open_positions"]) == 1
    assert snap["open_positions"][0]["id"] == pos["id"]


def test_c09_and_a09_promote_to_live_blocks_losing_model_and_preserves_zero_precision(tmp_path):
    storage = ModelPersistence(models_dir=str(tmp_path))
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    losing_metrics = {
        "model_type": "et",
        "accuracy": 0.7152,
        "precision_buy": 0.0,
        "holdout_precision_buy": 0.0,
        "buy_signals": 1,
        "sim_pnl_pct": -1.34,
        "profit_factor": 0.0,
        "roc_auc": 0.4721,
    }
    clf.validation_metrics_ = losing_metrics
    storage.save_model(clf, 46, 0.0, ["f1"], "BTC/USDT", "1h", extra_meta={"validation": losing_metrics})

    # Sem force=True, modelo perdedor v46 deve ser rejeitado
    with pytest.raises(ValueError, match="rejeitado pelo gate da Conta Real"):
        storage.promote_to_live("BTC/USDT", "1h", version=46, promoted_by="auto")

    # Com force=True, precision_buy=0.0 NÃO pode ser mascarado para accuracy=0.7152
    champ = storage.promote_to_live("BTC/USDT", "1h", version=46, promoted_by="manual", force=True)
    assert champ["accuracy"] == 0.0
    assert champ["precision_buy"] == 0.0
    assert champ["artifact_sha256"]

    # Adulterar artefato campeão deve bloquear carregamento (fail-closed)
    champ_path = tmp_path / champ["file"]
    champ_path.write_bytes(champ_path.read_bytes() + b"CORRUPT")
    assert storage.load_live_champion_model("BTC/USDT", "1h", allow_fallback_to_latest=False) is None


def test_c10_parar_ia_bat_imports_from_logging_setup():
    import inspect
    from core import process as proc_mod

    bat_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "parar_ia.bat")
    content = open(bat_path, "r", encoding="utf-8").read()
    assert "-m core.process stop" in content
    assert "from core.process import get_account_pid_path" not in content
    assert "if errorlevel 1" in content
    src = inspect.getsource(proc_mod.stop_all_running_bots)
    assert "from core.logging_setup import get_account_pid_path, get_account_stop_path" in src


def test_a07_try_open_saves_decision_snapshot_without_name_error(tmp_path):
    db_path = str(tmp_path / "snap.db")
    db = TradingDatabase(db_path=db_path)
    pm = PositionManager(
        db, None, mode="paper", symbol="BTC/USDT", timeframe="1h",
        stop_loss_pct=0.01, take_profit_pct=0.02, trade_amount_usdt=50.0,
    )
    ok = pm.try_open(
        60000.0, model_version=2, confidence=0.77, side="BUY",
        entry_context={"features": {"rsi_14": 55.0}, "candle_timestamp": 1700000000000},
    )
    assert ok is True
    from core import error_learning
    snap = error_learning.ErrorLearningStore(db_path).get_snapshot("BTC/USDT", "1h", order_id=pm.position.order_id)
    assert snap is not None
    assert snap["prob_up"] == pytest.approx(0.77)


def test_c02_broker_order_blocks_paper_and_direct_live_without_flag(monkeypatch):
    import trading_bot
    from core import mt5 as mt5_broker

    # Modo PAPER bloqueado
    monkeypatch.setattr(mt5_broker, "load_mt5_config", lambda: {"is_demo": True, "trading_mode": "paper"})
    with pytest.raises(HTTPException) as exc:
        broker_router.open_broker_order(BrokerOrderPayload(symbol="EUR/USD", side="BUY", lots=0.01))
    assert exc.value.status_code == 403

    # Modo LIVE mesmo com LIVE_TRADING_ENABLED=True bloqueia sem FYNEX_ALLOW_DIRECT_LIVE_BROKER_API=true
    monkeypatch.setattr(mt5_broker, "load_mt5_config", lambda: {"is_demo": False, "trading_mode": "live"})
    monkeypatch.setattr(trading_bot, "LIVE_TRADING_ENABLED", True)
    monkeypatch.delenv("FYNEX_ALLOW_DIRECT_LIVE_BROKER_API", raising=False)
    with pytest.raises(HTTPException) as exc2:
        broker_router.open_broker_order(BrokerOrderPayload(symbol="EUR/USD", side="BUY", lots=0.01))
    assert exc2.value.status_code == 403


def test_a04_spread_safety_is_fail_closed():
    assert mt5_client.check_mt5_spread_safety("EUR/USD", 0.0, 1.08)[0] is False
    assert mt5_client.check_mt5_spread_safety("EUR/USD", 1.09, 1.08)[0] is False
    assert mt5_client.check_mt5_spread_safety("EUR/USD", float("nan"), 1.08)[0] is False
    assert mt5_client.check_mt5_spread_safety("EUR/USD", 1.0800, 1.0802)[0] is True
