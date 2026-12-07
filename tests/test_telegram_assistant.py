"""
Testes da Central Interativa Telegram, Monitor de Conectividade API/Site
e Alertas Proativos de IA e Mercado (FyNex Quant AI).
"""

from __future__ import annotations

from core.database import TradingDatabase
from core.notifications import telegram as tg_mod
from core.notifications import telegram_assistant as tga
from core.trading.live_approvals import LiveOrderApprovalStore


def test_telegram_commands_callbacks_and_natural_language(tmp_path):
    db_path = str(tmp_path / "tg_cmd.db")
    TradingDatabase(db_path=db_path)

    for cmd in ("/menu", "/status", "/metas", "/microcaixa", "/operacoes", "/servidor", "/pendentes"):
        reply, markup, intent = tga.handle_telegram_admin_message(
            cmd, db_path=db_path, models_dir=str(tmp_path / "models"), probe_network=False
        )
        assert len(reply) > 30
        assert markup is not None and "inline_keyboard" in markup
        assert intent.startswith("cmd:")

    # Pergunta livre sobre servidor/site cai no diagnóstico de conectividade
    reply_srv, _, intent_srv = tga.handle_telegram_admin_message(
        "o servidor da api e o site estao no ar?", db_path=db_path, probe_network=False
    )
    assert intent_srv == "connectivity_qa"
    assert "API Local" in reply_srv
    assert "Site Público" in reply_srv

    # Pergunta livre sobre micro-caixa delega ao ai_chat
    reply_mc, _, intent_mc = tga.handle_telegram_admin_message(
        "como esta meu microcaixa de 50 dolares?", db_path=db_path, probe_network=False
    )
    assert intent_mc == "micro_bankroll"
    assert "285.00" in reply_mc

    # Callback de botão inline
    cb = tga.handle_telegram_callback_command("cmd:metas", db_path=db_path, probe_network=False)
    assert cb is not None
    assert "METAS INFINITAS" in cb[0]


def test_poll_telegram_replies_authorized_and_blocks_unauthorized(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tg_poll.db")
    TradingDatabase(db_path=db_path)
    store = LiveOrderApprovalStore(db_path=db_path)

    sent_messages = []
    answered_callbacks = []

    monkeypatch.setattr(
        "core.trading.live_approvals.fetch_telegram_updates",
        lambda offset=0: {
            "ok": True,
            "chat_id": "999888777",
            "updates": [
                # Chat NÃO autorizado -> DEVE ser ignorado!
                {"update_id": 100, "message": {"chat": {"id": "111222333"}, "text": "/servidor"}},
                # Chat autorizado perguntando status da API/Site
                {"update_id": 101, "message": {"chat": {"id": "999888777"}, "text": "/servidor"}},
                # Chat autorizado clicando no botão inline `cmd:microcaixa`
                {
                    "update_id": 102,
                    "callback_query": {
                        "id": "cb_42",
                        "data": "cmd:microcaixa",
                        "message": {"chat": {"id": "999888777"}},
                    },
                },
            ],
        },
    )
    monkeypatch.setattr(
        "core.trading.live_approvals.send_telegram_message",
        lambda text, **kw: sent_messages.append((text, kw)) or {"sent": True, "error": None},
    )
    monkeypatch.setattr(
        "core.trading.live_approvals.answer_telegram_callback",
        lambda cb_id, text="": answered_callbacks.append((cb_id, text)) or True,
    )
    monkeypatch.setattr(
        tga,
        "probe_http_endpoint",
        lambda url, timeout=4.0: {
            "configured": True, "online": True, "url": url, "http_status": 200, "latency_ms": 12.5, "error": None
        },
    )
    monkeypatch.setattr("core.mt5.get_mt5_account_summary", lambda: {"connected": False})

    actions = store.poll_telegram_admin_commands()
    assert len(actions) == 2
    assert len(sent_messages) == 2
    assert "Servidor API Local" in sent_messages[0][0]
    assert "MICRO-CAIXA" in sent_messages[1][0]
    assert answered_callbacks and answered_callbacks[0][0] == "cb_42"


def test_proactive_monitor_detects_site_down_recovery_and_regime_change(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tg_mon.db")
    TradingDatabase(db_path=db_path)

    sent = []
    monkeypatch.setattr(
        tga,
        "get_telegram_assistant_preferences",
        lambda db_path=db_path: {
            "configured": True,
            "assistant_enabled": True,
            "connectivity_alerts_enabled": True,
            "market_pulse_enabled": True,
            "market_pulse_minutes": 60,
            "public_site_url": "https://fynex-site.example.com",
        },
    )
    monkeypatch.setattr(
        tga,
        "send_telegram_message",
        lambda text, **kw: sent.append(text) or {"sent": True, "error": None},
    )

    # Reseta estado interno do monitor para o teste determinístico
    with tga._MONITOR_LOCK:
        tga._MONITOR_STATE["last_api_online"] = None
        tga._MONITOR_STATE["last_site_online"] = None
        tga._MONITOR_STATE["last_regime"] = None
        tga._MONITOR_STATE["last_pulse_ts"] = 0.0

    site_state = {"online": True}
    regime_state = {"regime": "TRANSITION"}

    monkeypatch.setattr(
        tga,
        "check_connectivity_status",
        lambda **kw: {
            "overall_ok": site_state["online"],
            "checked_at": "2026-12-02 21:00:00 UTC",
            "api": {"configured": True, "online": True, "url": "http://127.0.0.1:8000/healthz", "http_status": 200, "latency_ms": 5.0, "error": None},
            "site": {
                "configured": True,
                "online": site_state["online"],
                "url": "https://fynex-site.example.com",
                "http_status": 200 if site_state["online"] else None,
                "latency_ms": 42.0,
                "error": None if site_state["online"] else "Connection refused",
            },
            "bots": {"demo_running": True, "demo_pid": 1234, "live_running": False, "live_pid": None},
            "mt5": {"configured": False, "connected": False, "mode": "demo", "server": ""},
            "database": {"ok": True, "size_mb": 10.0, "candles": 1000},
        },
    )
    monkeypatch.setattr(
        "core.intelligence.ai_goals.evaluate_goal_posture",
        lambda **kw: {
            "mode": "HUNTER",
            "label": "🎯 Caçador Ativo",
            "score_delta": -2.0,
            "regime": {"regime": regime_state["regime"], "label": regime_state["regime"], "symbol": "US500/USD", "adx_14": 28.0},
            "drift": {"drift_detected": False},
            "stagnation": {"stagnation_detected": False},
        },
    )

    # Tick 1: baseline (sem falsos alertas)
    ev1 = tga.run_proactive_monitor_tick(db_path=db_path, models_dir=str(tmp_path / "m"), now_ts=1000.0)
    assert ev1 == []

    # Tick 2: Site cai + regime muda para TRENDING_BULL -> 2 alertas imediatos!
    site_state["online"] = False
    regime_state["regime"] = "TRENDING_BULL"
    ev2 = tga.run_proactive_monitor_tick(db_path=db_path, models_dir=str(tmp_path / "m"), now_ts=1060.0)
    ev2_types = {e["event"] for e in ev2}
    assert "site_down" in ev2_types
    assert "regime_changed" in ev2_types
    assert any("FORA DO AR" in m for m in sent)
    assert any("MUDANÇA DE REGIME" in m for m in sent)

    # Tick 3: Site volta + 61 minutos depois -> alerta de recuperação + boletim periódico!
    site_state["online"] = True
    ev3 = tga.run_proactive_monitor_tick(db_path=db_path, models_dir=str(tmp_path / "m"), now_ts=4700.0)
    ev3_types = {e["event"] for e in ev3}
    assert "site_recovered" in ev3_types
    assert "market_pulse_sent" in ev3_types
    assert any("VOLTOU ONLINE" in m for m in sent)
    assert any("BOLETIM 4H" in m for m in sent)


def test_save_telegram_config_persists_public_site_url(tmp_path):
    env_file = str(tmp_path / ".env")
    cfg = tg_mod.save_telegram_config(
        bot_token="123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZ1234",
        chat_id="987654321",
        env_path=env_file,
        public_site_url="fynex-ai.up.railway.app/",
    )
    assert cfg["configured"] is True
    assert cfg["public_site_url"] == "https://fynex-ai.up.railway.app"
