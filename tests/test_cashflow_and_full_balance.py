"""Testes do modo Saldo Total Demo e do rastreador automático de Depósitos/Saques."""

from __future__ import annotations

from core.database import TradingDatabase
from core.trading import broker_equity as be
from core.trading.cashflow_tracker import AccountCashflowTracker
from core.trading.micro_bankroll import MicroBankrollManager


def test_cashflow_deposit_and_withdrawal_rebalance_bankroll(tmp_path):
    db_path = str(tmp_path / "cf_rebal.db")
    TradingDatabase(db_path)

    mbm = MicroBankrollManager(db_path=db_path, account="demo")
    mbm.update_config(initial_brl=570.0, usd_brl_rate=5.70, use_full_broker_balance=True)
    cfg0 = mbm.get_config()
    assert cfg0["initial_usd"] == 100.0
    assert cfg0["use_full_broker_balance"] is True

    tracker = AccountCashflowTracker(db_path=db_path)

    # 1. Depósito de +$400 aumenta a base de $100 para $500 sem disparar ciclo fake de 2x
    dep = tracker.record_cashflow(
        account="demo",
        flow_type="DEPOSIT",
        amount_usd=400.0,
        deal_ticket="D-1001",
        login="480815810",
        balance_after_usd=500.0,
        comment="Topup Demo",
        notify_telegram=False,
    )
    assert dep["inserted"] is True
    cfg1 = mbm.get_config()
    assert cfg1["initial_usd"] == 500.0
    assert cfg1["high_water_usd"] == 500.0
    assert cfg1["cycles_completed"] == 0

    # Idempotência: repetir o mesmo ticket não duplica nem soma novamente
    dup = tracker.record_cashflow(
        account="demo",
        flow_type="DEPOSIT",
        amount_usd=400.0,
        deal_ticket="D-1001",
        login="480815810",
        balance_after_usd=500.0,
        notify_telegram=False,
    )
    assert dup["inserted"] is False
    assert mbm.get_config()["initial_usd"] == 500.0

    # 2. Saque de -$200 reduz a base proporcionalmente ($500 -> $300) sem acionar falso bloqueio de piso
    wit = tracker.record_cashflow(
        account="demo",
        flow_type="WITHDRAWAL",
        amount_usd=200.0,
        deal_ticket="W-1002",
        login="480815810",
        balance_after_usd=330.0,
        comment="Retirada parcial",
        notify_telegram=False,
    )
    assert wit["inserted"] is True
    cfg2 = mbm.get_config()
    assert cfg2["initial_usd"] == 300.0
    assert cfg2["ratchet_floor_usd"] <= 330.0 * 0.90

    # Resumo calcula PnL real de trading: equity $330 - líquido investido ($400 - $200 = $200) = +$130 (+65%)
    summary = tracker.get_summary(account="demo", current_equity_usd=330.0)
    assert summary["total_deposited_usd"] == 400.0
    assert summary["total_withdrawn_usd"] == 200.0
    assert summary["net_invested_usd"] == 200.0
    assert summary["true_trading_pnl_usd"] == 130.0
    assert summary["true_roi_pct"] == 65.0


def test_sync_from_mt5_backfill_then_live_deposit(tmp_path, monkeypatch):
    from core import mt5 as mt5_broker

    db_path = str(tmp_path / "cf_mt5.db")
    TradingDatabase(db_path)
    mbm = MicroBankrollManager(db_path=db_path, account="demo")
    mbm.update_config(initial_brl=570.0, usd_brl_rate=5.70)

    deals = [
        {
            "deal_ticket": "101",
            "login": "480815810",
            "flow_type": "DEPOSIT",
            "amount_usd": 100.0,
            "signed_amount_usd": 100.0,
            "amount_raw": 100.0,
            "currency": "USD",
            "comment": "Initial Demo Deposit",
            "occurred_at": "2026-12-01 10:00:00 UTC",
            "timestamp_sec": 1796119200,
        }
    ]
    monkeypatch.setattr(mt5_broker, "fetch_mt5_balance_operations", lambda days_back=120: list(deals))

    tracker = AccountCashflowTracker(db_path=db_path)
    # 1ª sincronização = carga inicial (não dobra a base já configurada)
    r1 = tracker.sync_from_mt5("demo", current_equity_usd=118.52, notify_telegram=False)
    assert r1["initial_backfill"] is True
    assert r1["new_flows"] == 1
    assert mbm.get_config()["initial_usd"] == 100.0

    # 2ª sincronização com novo depósito na corretora -> rebalanceia automaticamente para $600!
    deals.append(
        {
            "deal_ticket": "102",
            "login": "480815810",
            "flow_type": "DEPOSIT",
            "amount_usd": 500.0,
            "signed_amount_usd": 500.0,
            "amount_raw": 500.0,
            "currency": "USD",
            "comment": "New Deposit",
            "occurred_at": "2026-12-26 15:00:00 UTC",
            "timestamp_sec": 1798297200,
        }
    )
    r2 = tracker.sync_from_mt5("demo", current_equity_usd=618.52, notify_telegram=False)
    assert r2["initial_backfill"] is False
    assert r2["new_flows"] == 1
    assert mbm.get_config()["initial_usd"] == 600.0


def test_full_broker_balance_scales_orders_and_enforces_daily_loss_cap(tmp_path):
    db_path = str(tmp_path / "full_bal.db")
    TradingDatabase(db_path)
    be.clear_exness_equity_cache()

    mbm = MicroBankrollManager(db_path=db_path, account="demo")
    mbm.update_config(enabled=True, initial_brl=300.0, use_full_broker_balance=True)

    snap = {
        "account": "demo",
        "connected": True,
        "live_synced": True,
        "source": "exness_mt5_demo",
        "currency": "USD",
        "is_cent_account": False,
        "leverage": 100,
        "equity_usd": 1000.0,
        "balance_usd": 1000.0,
        "free_margin_usd": 950.0,
    }

    # Com saldo total $1.000 habilitado, não fica preso em R$ 300 ($52.63) nem em $100
    res = be.compute_exness_dynamic_order_amount(
        account="demo",
        symbol="BTC/USDT",
        entry_price=50000.0,
        sl_pct=0.017,
        tp_pct=0.030,
        fallback_amount_usdt=50.0,
        db_path=db_path,
        equity_snapshot=snap,
    )
    assert res["allowed"] is True
    assert res["amount_usdt"] > 100.0
    assert res["amount_usdt"] <= 250.0  # teto de 25% do equity ($1.000)

    # Limite diário de perda (-5% = -$50 em $1.000) bloqueia novas entradas!
    blocked = be.compute_exness_dynamic_order_amount(
        account="demo",
        symbol="BTC/USDT",
        entry_price=50000.0,
        sl_pct=0.017,
        tp_pct=0.030,
        fallback_amount_usdt=50.0,
        db_path=db_path,
        today_pnl_usd=-55.0,
        equity_snapshot=snap,
    )
    assert blocked["allowed"] is False
    assert "Limite diário" in blocked["reason"]


def test_dashboard_cashflows_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from dashboard import server

    db_path = str(tmp_path / "dash_cf.db")
    TradingDatabase(db_path)
    monkeypatch.setattr("dashboard.routers.ai._db_path", lambda: db_path)

    client = TestClient(server.app)
    resp = client.get("/api/ai/cashflows?account=demo")
    assert resp.status_code == 200
    data = resp.json()
    assert data["account"] == "demo"
    assert "net_invested_usd" in data
    assert "use_full_broker_balance" in data
