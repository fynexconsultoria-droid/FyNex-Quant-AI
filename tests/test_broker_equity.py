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

    # Dimensionamento dinâmico em cima do saldo real Demo ($500 equity, $420 livre)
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
