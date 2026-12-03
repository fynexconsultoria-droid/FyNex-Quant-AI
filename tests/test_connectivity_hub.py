"""
Testes da Central Unificada de Conexões, Auto-Healing, Failover de Feeds
e Reconexão Resiliente MT5 (FyNex Quant AI).
"""

from __future__ import annotations

from types import SimpleNamespace

from core.database import TradingDatabase
from core.infra import connectivity_hub as chub
from core.markets import yahoo_feed
from core.mt5 import client as mt5_client
from core.notifications import telegram_assistant as tga


def test_connectivity_hub_scores_all_links_and_auto_heals(tmp_path, monkeypatch):
    db_path = str(tmp_path / "hub.db")
    TradingDatabase(db_path=db_path)

    monkeypatch.setattr("dashboard.bot_controller.is_bot_running", lambda **k: (True, 4321))
    monkeypatch.setattr("core.mt5.load_mt5_config", lambda **k: {"has_credentials": False, "is_demo": True, "server": ""})

    hub = chub.collect_connectivity_hub(db_path=db_path, probe_network=False)
    assert hub["health_score"] == 100
    assert hub["overall_ok"] is True
    assert "api" in hub and "site" in hub and "feeds" in hub and "mt5" in hub and "database" in hub
    assert hub["database"]["ok"] is True

    # Auto-heal limpa caches e retorna novo hub válido
    res = chub.run_auto_heal(db_path=db_path, probe_network=False)
    assert "hub" in res
    assert any(a["component"] == "market_feeds" and a["ok"] for a in res["actions"])
    assert len(chub.get_connectivity_events(limit=5)) >= 1


def test_yahoo_quote_failover_to_mt5_and_stale_cache(monkeypatch):
    yahoo_feed.clear_forex_caches()

    # 1. Yahoo falha -> failover automático busca cotação ao vivo via Exness MT5!
    from core import forex_market as fm_mod

    monkeypatch.setattr(
        yahoo_feed,
        "_fetch_yahoo_chart",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Yahoo 429 rate limit")),
    )
    monkeypatch.setattr(
        fm_mod,
        "_fetch_yahoo_chart",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Yahoo 429 rate limit")),
    )
    monkeypatch.setattr(
        "core.mt5.fetch_mt5_ticker",
        lambda sym: {"price": 2655.50, "bid": 2655.30, "ask": 2655.70, "latency_ms": 18.0},
    )

    q_mt5 = yahoo_feed.fetch_forex_quote("XAU/USD", ttl_seconds=1.0)
    assert q_mt5["price"] == 2655.50
    assert q_mt5["source_mirror"] == "exness-mt5-failover"

    # 2. Tanto Yahoo quanto MT5 falham após TTL expirar -> fallback seguro para cache stale!
    monkeypatch.setattr("core.mt5.fetch_mt5_ticker", lambda sym: None)
    q_stale = yahoo_feed.fetch_forex_quote("XAU/USD", ttl_seconds=0.0)
    assert q_stale["price"] == 2655.50
    assert q_stale.get("stale") is True
    assert "stale-fallback" in q_stale["source_mirror"]


def test_mt5_reconnect_session_retries_with_backoff(monkeypatch):
    calls = {"n": 0}
    fake_mt5 = SimpleNamespace(shutdown=lambda: True)

    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: fake_mt5)
    monkeypatch.setattr(
        mt5_client,
        "load_mt5_config",
        lambda env_path=None: {"has_credentials": True, "server": "Exness-MT5Trial11", "is_demo": True},
    )

    def _fake_test(env_path=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"success": False, "connected": False, "error": "Transient IPC drop"}
        return {"success": True, "connected": True, "server": "Exness-MT5Trial11"}

    monkeypatch.setattr(mt5_client, "test_mt5_connection", _fake_test)
    monkeypatch.setattr(mt5_client.time, "sleep", lambda s: None)

    res = mt5_client.reconnect_mt5_session(max_attempts=2)
    assert res["connected"] is True
    assert res["attempts"] == 2
    assert "latency_ms" in res


def test_telegram_reconectar_command_and_expanded_servidor_report(tmp_path):
    db_path = str(tmp_path / "tg_heal.db")
    TradingDatabase(db_path=db_path)

    msg_srv, markup, intent_srv = tga.handle_telegram_admin_message("/servidor", db_path=db_path, probe_network=False)
    assert intent_srv == "cmd:servidor"
    assert "SAÚDE" in msg_srv
    assert "Yahoo Finance" in msg_srv
    assert "Binance Mirrors" in msg_srv
    assert markup is not None

    msg_heal, _, intent_heal = tga.handle_telegram_admin_message("/reconectar", db_path=db_path, probe_network=False)
    assert intent_heal == "cmd:reconectar"
    assert "AUTO-HEALING" in msg_heal
