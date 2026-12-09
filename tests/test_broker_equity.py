"""Testes da sincronização unificada de saldo Exness MT5 (Demo e Real)."""

from __future__ import annotations

from core.database import TradingDatabase
from core.trading import broker_equity as be


def test_exness_demo_live_equity_and_isolation(tmp_path, monkeypatch):
    db_path = str(tmp_path / "eq_demo.db")
    TradingDatabase(db_path)
    be.clear_exness_equity_cache()

    monkeypatch.setattr(
        be.mt5_broker,
        "load_mt5_config",
        lambda: {"has_credentials": True, "is_demo": True, "server": "Exness-MT5Trial"},
    )
    monkeypatch.setattr(
        be.mt5_broker,
        "get_mt5_account_summary",
        lambda: {
            "connected": True,
            "account_type": "DEMO",
            "currency": "USD",
            "equity": 500.0,
            "balance": 490.0,
            "free_margin": 420.0,
            "equity_usd": 500.0,
            "balance_usd": 490.0,
            "free_margin_usd": 420.0,
            "login": 123456,
            "server": "Exness-MT5Trial",
        },
    )

    demo_snap = be.fetch_exness_account_equity("demo", db_path=db_path, allow_live_mt5_in_pytest=True)
    assert demo_snap["live_synced"] is True
    assert demo_snap["equity_usd"] == 500.0
    assert demo_snap["free_margin_usd"] == 420.0
    assert demo_snap["source"] == "exness_mt5_demo"

    # Isolamento estrito: terminal em DEMO não pode vazar saldo para account="live"
    live_snap = be.fetch_exness_account_equity("live", db_path=db_path, allow_live_mt5_in_pytest=True)
    assert live_snap["live_synced"] is False
    assert live_snap["equity_usd"] is None

    # Com Micro-Caixa ativo em R$ 300 (US$ 52.63) em conta Standard USD, BTC 0.01 ($10 de risco = 19%) é bloqueado
    blocked_micro = be.compute_exness_dynamic_order_amount(
        account="demo",
        symbol="BTC/USDT",
        entry_price=50000.0,
        sl_pct=0.02,
        tp_pct=0.04,
        fallback_amount_usdt=10.0,
        db_path=db_path,
        equity_snapshot=demo_snap,
    )
    assert blocked_micro["allowed"] is False

    # Sem Micro-Caixa (conta escalada $500 equity, $420 livre): dimensionamento dinâmico proporcional
    from core.trading.micro_bankroll import MicroBankrollManager

    MicroBankrollManager(db_path=db_path, account="demo").update_config(enabled=False)
    sizing = be.compute_exness_dynamic_order_amount(
        account="demo",
        symbol="BTC/USDT",
        entry_price=50000.0,
        sl_pct=0.02,
        tp_pct=0.04,
        fallback_amount_usdt=10.0,
        db_path=db_path,
        equity_snapshot=demo_snap,
    )
    assert sizing["allowed"] is True
    assert 10.0 <= sizing["amount_usdt"] <= 125.0  # 25% cap of $500
    assert sizing["equity_usd"] == 500.0


def test_exness_real_cent_account_conversion_and_micro_bankroll(tmp_path, monkeypatch):
    db_path = str(tmp_path / "eq_cent.db")
    TradingDatabase(db_path)
    be.clear_exness_equity_cache()

    monkeypatch.setattr(
        be.mt5_broker,
        "load_mt5_config",
        lambda: {"has_credentials": True, "is_demo": False, "server": "Exness-MT5Real"},
    )
    monkeypatch.setattr(
        be.mt5_broker,
        "get_mt5_account_summary",
        lambda: {
            "connected": True,
            "account_type": "REAL",
            "currency": "USC",
            "equity": 2632.0,  # 2632 cents = $26.32 (~R$ 150)
            "balance": 2632.0,
            "free_margin": 2632.0,
            "login": 999888,
            "server": "Exness-MT5Real",
        },
    )

    snap = be.fetch_exness_account_equity("live", db_path=db_path, allow_live_mt5_in_pytest=True)
    assert snap["live_synced"] is True
    assert snap["is_cent_account"] is True
    assert snap["equity_usd"] == 26.32
    assert snap["free_margin_usd"] == 26.32

    sizing = be.compute_exness_dynamic_order_amount(
        account="live",
        symbol="AAPL/USD",
        entry_price=220.0,
        sl_pct=0.015,
        tp_pct=0.030,
        fallback_amount_usdt=50.0,
        db_path=db_path,
        equity_snapshot=snap,
    )
    assert sizing["allowed"] is True
    assert 0.0 < sizing["amount_usdt"] <= 26.32 * 0.85


def test_exness_persisted_cache_fallback_and_low_margin_block(tmp_path, monkeypatch):
    db_path = str(tmp_path / "eq_cache.db")
    TradingDatabase(db_path)
    be.clear_exness_equity_cache()

    monkeypatch.setattr(
        be.mt5_broker,
        "load_mt5_config",
        lambda: {"has_credentials": True, "is_demo": True, "server": "Exness-MT5Trial"},
    )
    monkeypatch.setattr(
        be.mt5_broker,
        "get_mt5_account_summary",
        lambda: {
            "connected": True,
            "account_type": "DEMO",
            "currency": "USD",
            "equity": 75.5,
            "balance": 75.5,
            "free_margin": 68.0,
        },
    )
    first = be.fetch_exness_account_equity("demo", db_path=db_path, allow_live_mt5_in_pytest=True)
    assert first["equity_usd"] == 75.5

    # Simula MT5 momentaneamente offline -> recupera último saldo salvo no SQLite
    be.clear_exness_equity_cache()
    monkeypatch.setattr(be.mt5_broker, "get_mt5_account_summary", lambda: {"connected": False})
    cached = be.fetch_exness_account_equity("demo", db_path=db_path, allow_live_mt5_in_pytest=True)
    assert cached["source"] == "exness_cached_db"
    assert cached["equity_usd"] == 75.5
    assert cached["free_margin_usd"] == 68.0

    # Margem livre esgotada (< $1) -> bloqueia nova entrada
    blocked = be.compute_exness_dynamic_order_amount(
        account="demo",
        symbol="BTC/USDT",
        entry_price=50000.0,
        sl_pct=0.02,
        tp_pct=0.04,
        fallback_amount_usdt=25.0,
        db_path=db_path,
        equity_snapshot={"equity_usd": 50.0, "free_margin_usd": 0.40, "currency": "USD", "source": "exness_mt5_demo"},
    )
    assert blocked["allowed"] is False
    assert blocked["amount_usdt"] == 0.0


def test_usd_account_never_applies_cent_divisor_and_blocks_oversized_us500_msft(tmp_path):
    """Regressão crítica: conta USD Standard nunca pode aplicar ÷100 (Cent) mesmo com config antiga 'cent'."""
    from core.trading.micro_bankroll import MicroBankrollManager

    db_path = str(tmp_path / "eq_usd_guard.db")
    TradingDatabase(db_path)
    mbm = MicroBankrollManager(db_path=db_path, account="demo")
    mbm.update_config(account_type="cent", initial_brl=300.0)

    # US500/USD na Exness Standard USD: contract_size=1.0, volume_min=0.14 => min notional $1.020, SL 0.87% => risco $8.87 (> 5.5% de $52.63)
    res_us500 = mbm.compute_micro_order_sizing(
        symbol="US500/USD",
        entry_price=7288.39,
        sl_pct=0.0087,
        tp_pct=0.016,
        current_equity_usd=52.63,
        mt5_spec={"trade_contract_size": 1.0, "volume_min": 0.14, "volume_step": 0.01},
        broker_currency="USD",
        free_margin_usd=52.63,
        leverage=100,
    )
    assert res_us500["allowed"] is False
    assert "STANDARD" in res_us500["reason"].upper()

    # MSFT/USD na Exness Standard USD: contract_size=100.0, volume_min=0.01 => 1 ação $452.64, SL 2.4% => risco $10.86 (> 5.5% de $52.63)
    res_msft = mbm.compute_micro_order_sizing(
        symbol="MSFT/USD",
        entry_price=452.64,
        sl_pct=0.024,
        tp_pct=0.048,
        current_equity_usd=52.63,
        mt5_spec={"trade_contract_size": 100.0, "volume_min": 0.01, "volume_step": 0.01},
        broker_currency="USD",
        free_margin_usd=52.63,
        leverage=20,
    )
    assert res_msft["allowed"] is False
    assert "STANDARD" in res_msft["reason"].upper()


def test_xtb_desk_pre_order_exness_guard_blocks_1_lot_us500_before_mt5(tmp_path, monkeypatch):
    """Trava final no XTBDeskStore impede envio ao MT5 se margem/risco real exceder saldo na Exness."""
    import pytest
    from core import mt5 as mt5_broker
    from core.markets.xtb_desk import XTBDeskStore

    db_path = str(tmp_path / "desk_guard.db")
    TradingDatabase(db_path)
    desk = XTBDeskStore(db_path=db_path)

    mt5_called = {"count": 0}
    monkeypatch.setattr(mt5_broker, "should_route_to_mt5", lambda account_mode="demo": (True, "demo"))
    monkeypatch.setattr(
        mt5_broker,
        "get_mt5_symbol_spec",
        lambda sym: {"trade_contract_size": 1.0, "volume_min": 0.14, "volume_step": 0.01},
    )
    monkeypatch.setattr(mt5_broker, "calc_mt5_margin", lambda sym, side, vol, price: 72.88 * float(vol))

    def _fake_exec(**kwargs):
        mt5_called["count"] += 1
        return {"success": True, "order_id": "999999", "price": 7288.39, "lots": kwargs["volume_lots"]}

    monkeypatch.setattr(mt5_broker, "execute_mt5_market_order", _fake_exec)
    monkeypatch.setattr(
        be,
        "fetch_exness_account_equity",
        lambda account="demo", db_path=db_path, force_refresh=False: {
            "account": "demo",
            "connected": True,
            "live_synced": True,
            "source": "exness_mt5_demo",
            "currency": "USD",
            "is_cent_account": False,
            "leverage": 100,
            "equity_usd": 77.48,
            "balance_usd": 77.48,
            "free_margin_usd": 77.48,
        },
    )

    with pytest.raises(ValueError, match="TRAVA EXNESS"):
        desk.open_position(
            symbol="US500/USD",
            side="SELL",
            lots=1.0,
            leverage=20,
            sl_price=7351.58,
            tp_price=7172.19,
            quote_override={"bid": 7288.39, "ask": 7288.50, "price": 7288.39, "stale": False},
            route_mt5=True,
            account="demo",
            account_type="cent",  # Mesmo tentando forçar 'cent', moeda USD da Exness prevalece e bloqueia!
        )
    assert mt5_called["count"] == 0


def test_bidirectional_account_type_sync_switches_cent_to_standard_on_usd(tmp_path):
    """Sincronização bidirecional corrige automaticamente micro_demo_account_type de 'cent' para 'standard' em conta USD."""
    from core.trading.micro_bankroll import MicroBankrollManager

    db_path = str(tmp_path / "eq_bidir.db")
    TradingDatabase(db_path)
    mbm = MicroBankrollManager(db_path=db_path, account="demo")
    mbm.update_config(account_type="cent", initial_brl=300.0)
    assert mbm.get_config()["account_type"] == "cent"

    be.compute_exness_dynamic_order_amount(
        account="demo",
        symbol="BTC/USDT",
        entry_price=50000.0,
        sl_pct=0.02,
        tp_pct=0.04,
        fallback_amount_usdt=10.0,
        db_path=db_path,
        equity_snapshot={
            "account": "demo",
            "connected": True,
            "live_synced": True,
            "source": "exness_mt5_demo",
            "currency": "USD",
            "is_cent_account": False,
            "leverage": 100,
            "equity_usd": 52.63,
            "balance_usd": 52.63,
            "free_margin_usd": 52.63,
        },
    )
    assert mbm.get_config()["account_type"] == "standard"


def test_floating_profit_never_triggers_cycle_rollover_above_300_brl(tmp_path):
    """Lucro flutuante em posição aberta nunca pode inflar a base de R$ 300 para R$ 714+."""
    from core.trading.micro_bankroll import MicroBankrollManager

    db_path = str(tmp_path / "eq_no_float_rollover.db")
    TradingDatabase(db_path)
    mbm = MicroBankrollManager(db_path=db_path, account="demo")
    mbm.update_config(enabled=True, initial_brl=300.0, account_type="standard", auto_advance_cycle=True, reset_cycle=True)

    # Equity flutuante $125 (> meta $105.26), mas saldo realizado ainda é $77.48 e há posição aberta
    plan = mbm.get_plan_status(
        current_equity_usd=125.0,
        realized_balance_usd=77.48,
        allow_cycle_advance=False,
    )
    assert plan["cycle_advanced_now"] is False
    assert mbm.get_config()["initial_brl"] == 300.0
    assert mbm.get_config()["cycles_completed"] == 0


def test_native_mt5_execute_guard_protects_live_and_demo_usd_and_allows_valid_cent(tmp_path, monkeypatch):
    """Última linha de defesa nativa em execute_mt5_market_order() protege Conta Real e Demo contra lotes grandes."""
    from types import SimpleNamespace
    import trading_bot
    from core.mt5 import client as mt5_client
    from core.mt5 import config as mt5_cfg
    from core.trading.micro_bankroll import MicroBankrollManager

    db_path = str(tmp_path / "mt5_native_guard.db")
    TradingDatabase(db_path)
    MicroBankrollManager(db_path=db_path, account="live").update_config(enabled=True, initial_brl=300.0, reset_cycle=True)
    MicroBankrollManager(db_path=db_path, account="demo").update_config(enabled=True, initial_brl=300.0, reset_cycle=True)

    class _FakeExnessMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_REAL = 2
        ORDER_TYPE_BUY = 0
        ORDER_TYPE_SELL = 1
        TRADE_ACTION_DEAL = 1
        ORDER_TIME_GTC = 0
        ORDER_FILLING_IOC = 1
        TRADE_RETCODE_DONE = 10009
        SYMBOL_TRADE_MODE_FULL = 4

        def __init__(self, *, trade_mode, currency, balance, margin_per_lot, sl_loss_per_lot):
            self.trade_mode = trade_mode
            self.currency = currency
            self.balance = balance
            self.margin_per_lot = margin_per_lot
            self.sl_loss_per_lot = sl_loss_per_lot
            self.sent = []

        def initialize(self, *a, **k): return True
        def login(self, *a, **k): return True
        def terminal_info(self): return SimpleNamespace(connected=True)
        def account_info(self):
            return SimpleNamespace(
                company="Exness", server="Exness-MT5", login=777, name="Test",
                trade_mode=self.trade_mode, currency=self.currency,
                balance=self.balance, equity=self.balance, margin_free=self.balance,
                margin=0.0, leverage=100, trade_allowed=True,
            )
        def symbols_get(self): return [SimpleNamespace(name="US500m"), SimpleNamespace(name="EURUSDc")]
        def symbol_select(self, s, e): return True
        def symbol_info(self, s):
            return SimpleNamespace(
                trade_contract_size=1.0, volume_min=0.01, volume_max=50.0, volume_step=0.01,
                digits=2, point=0.01, trade_stops_level=0, trade_mode=self.SYMBOL_TRADE_MODE_FULL, filling_mode=2,
            )
        def symbol_info_tick(self, s): return SimpleNamespace(bid=7288.0, ask=7288.5, last=7288.2)
        def order_calc_margin(self, otype, sym, vol, px): return self.margin_per_lot * float(vol)
        def order_calc_profit(self, otype, sym, vol, px, sl): return -abs(self.sl_loss_per_lot * float(vol))
        def order_send(self, req):
            self.sent.append(req)
            return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=12345, deal=67890, price=req["price"], volume=req["volume"], comment="OK")

    # 1. CONTA REAL (USD $52.63): sem SL => bloqueia; margem grande => bloqueia; risco SL > 6.5% => bloqueia
    env_live = str(tmp_path / ".env.live")
    mt5_cfg.save_mt5_config(login="77777", password="SecretPassword123", server="Exness-MT5Real", is_demo=False, trading_mode="live", env_path=env_live)
    monkeypatch.setattr(trading_bot, "LIVE_TRADING_ENABLED", True)

    fake_live_usd = _FakeExnessMT5(trade_mode=2, currency="USD", balance=52.63, margin_per_lot=72.88, sl_loss_per_lot=63.19)
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake_live_usd)

    res_no_sl = mt5_client.execute_mt5_market_order(symbol="US500/USD", side="SELL", volume_lots=0.01, sl_price=None, db_path=db_path, env_path=env_live)
    assert res_no_sl["success"] is False
    assert "Stop Loss obrigatório" in res_no_sl["message"]

    res_big_margin = mt5_client.execute_mt5_market_order(symbol="US500/USD", side="SELL", volume_lots=1.0, sl_price=7350.0, db_path=db_path, env_path=env_live)
    assert res_big_margin["success"] is False
    assert "TRAVA MT5 LIVE" in res_big_margin["message"]
    assert fake_live_usd.sent == []

    # 2. CONTA REAL STANDARD CENT (USC 5263 = $52.63): ordem proporcional (margem 450 USC = $4.50, risco SL 130 USC = $1.30 = 2.47%) PASSA!
    fake_live_cent = _FakeExnessMT5(trade_mode=2, currency="USC", balance=5263.0, margin_per_lot=4500.0, sl_loss_per_lot=1300.0)
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake_live_cent)

    res_cent_ok = mt5_client.execute_mt5_market_order(symbol="US500/USD", side="SELL", volume_lots=0.10, sl_price=7350.0, db_path=db_path, env_path=env_live)
    assert res_cent_ok["success"] is True
    assert len(fake_live_cent.sent) == 1

    # 3. CONTA DEMO (USD $100.00): respeita referência R$ 300 ($52.63) e bloqueia risco SL $10 (19% > 6.5%)
    env_demo = str(tmp_path / ".env.demo")
    mt5_cfg.save_mt5_config(login="77777", password="SecretPassword123", server="Exness-MT5Trial", is_demo=True, trading_mode="demo", env_path=env_demo)
    fake_demo_usd = _FakeExnessMT5(trade_mode=0, currency="USD", balance=100.0, margin_per_lot=100.0, sl_loss_per_lot=100.0)
    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake_demo_usd)

    res_demo_block = mt5_client.execute_mt5_market_order(symbol="US500/USD", side="SELL", volume_lots=0.10, sl_price=7350.0, db_path=db_path, env_path=env_demo)
    assert res_demo_block["success"] is False
    assert "TRAVA MT5 DEMO" in res_demo_block["message"]
    assert fake_demo_usd.sent == []


def test_cent_account_positions_and_close_deal_convert_usc_to_usd(tmp_path, monkeypatch):
    """Em conta Standard Cent (USC), profit_usd / swap_usd / net_pnl_usd devem dividir por 100 (nunca 100x inflados)."""
    from types import SimpleNamespace
    from core.mt5 import client as mt5_client
    from core.mt5 import orders as mt5_orders

    class _FakeCentMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_REAL = 2
        POSITION_TYPE_BUY = 0
        DEAL_ENTRY_OUT = 1
        DEAL_REASON_TP = 5

        def initialize(self, *a, **k): return True
        def login(self, *a, **k): return True
        def terminal_info(self): return SimpleNamespace(connected=True)
        def account_info(self):
            return SimpleNamespace(
                company="Exness", server="Exness-MT5Real", login=88888, name="Cent",
                trade_mode=2, currency="USC", balance=5263.0, equity=5763.0,
                margin_free=5100.0, margin=163.0, margin_level=3500.0, leverage=200, trade_allowed=True,
            )
        def positions_get(self, **k):
            return [SimpleNamespace(
                ticket=55501, symbol="EURUSDc", type=0, volume=0.5,
                price_open=1.08, price_current=1.09, sl=1.07, tp=1.10,
                profit=500.0, swap=-20.0, comment="CentTest",
            )]
        def history_deals_get(self, position=None, **k):
            return [SimpleNamespace(
                ticket=99901, entry=1, volume=0.5, price=1.09,
                profit=500.0, swap=-20.0, commission=-10.0, fee=0.0, reason=5,
            )]

    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: _FakeCentMT5())
    summary = mt5_orders.get_mt5_account_summary()
    assert summary["connected"] is True
    assert summary["positions"][0]["profit_usd"] == 5.0
    assert summary["positions"][0]["swap_usd"] == -0.2
    assert summary["floating_pnl_usd"] == 4.8

    open_list = mt5_orders.list_mt5_open_positions()
    assert open_list[0]["profit_usd"] == 5.0

    deal = mt5_orders.get_mt5_position_close_deal(55501)
    assert deal is not None
    assert deal["net_pnl_usd"] == 4.7  # (500 - 20 - 10) * 0.01 = $4.70


def test_xtb_desk_close_position_preserves_live_account_and_switch_invalidates_cache(tmp_path, monkeypatch):
    """Fechamento no XTBDeskStore preserva coluna `account='live'` e troca de login sincroniza moeda automaticamente."""
    import sqlite3
    from core.markets.xtb_desk import XTBDeskStore
    from core.trading.micro_bankroll import MicroBankrollManager

    db_path = str(tmp_path / "audit_switch.db")
    TradingDatabase(db_path)
    desk = XTBDeskStore(db_path=db_path)

    pos = desk.open_position(
        "EUR/USD", "BUY", lots=0.05, leverage=30,
        quote_override={"price": 1.08, "bid": 1.08, "ask": 1.08},
        route_mt5=False, account="live", account_type="cent",
    )
    desk.close_position(
        pos["id"], reason="MANUAL",
        quote_override={"price": 1.085, "bid": 1.085, "ask": 1.085},
        sync_mt5=False,
    )
    conn = sqlite3.connect(db_path)
    acc_saved = conn.execute("SELECT account FROM xtb_trades ORDER BY id DESC LIMIT 1").fetchone()[0]
    conn.close()
    assert acc_saved == "live"

    # Simula troca de login no MT5: login 11111 (USD) -> login 22222 (USC Cent)
    be.clear_exness_equity_cache()
    mbm = MicroBankrollManager(db_path=db_path, account="demo")
    mbm.update_config(account_type="standard")
    monkeypatch.setattr(be.mt5_broker, "load_mt5_config", lambda: {"has_credentials": True, "is_demo": True, "server": "Exness-MT5Trial"})
    monkeypatch.setattr(
        be.mt5_broker, "get_mt5_account_summary",
        lambda: {"connected": True, "account_type": "DEMO", "currency": "USD", "equity": 100.0, "balance": 100.0, "free_margin": 100.0, "login": 11111},
    )
    s1 = be.fetch_exness_account_equity("demo", db_path=db_path, force_refresh=True, allow_live_mt5_in_pytest=True)
    assert s1["login"] == 11111
    assert mbm.get_config()["account_type"] == "standard"

    monkeypatch.setattr(
        be.mt5_broker, "get_mt5_account_summary",
        lambda: {"connected": True, "account_type": "DEMO", "currency": "USC", "equity": 5263.0, "balance": 5263.0, "free_margin": 5263.0, "login": 22222},
    )
    s2 = be.fetch_exness_account_equity("demo", db_path=db_path, force_refresh=True, allow_live_mt5_in_pytest=True)
    assert s2["login"] == 22222
    assert s2["is_cent_account"] is True
    assert mbm.get_config()["account_type"] == "cent"

    be.invalidate_exness_account_cache("demo", db_path=db_path)
    monkeypatch.setattr(be.mt5_broker, "get_mt5_account_summary", lambda: {"connected": False})
    s3 = be.fetch_exness_account_equity("demo", db_path=db_path, force_refresh=True, allow_live_mt5_in_pytest=True)
    assert s3["source"] == "fallback_local"
