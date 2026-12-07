"""
Testes Automatizados — Blindagem de Segurança (API, Telegram Admin Único e Trilha de Auditoria)
"""

from __future__ import annotations

from unittest.mock import patch

from fastapi.responses import JSONResponse

from core.database import TradingDatabase
from core.notifications.telegram_remote_control import execute_remote_control_command
from core.trading.live_approvals import LiveOrderApprovalStore
from dashboard import security as dash_sec


def test_api_security_headers_and_mutation_rate_limit(monkeypatch):
    resp = dash_sec._apply_security_headers(JSONResponse({"ok": True}), is_api=True)
    assert "Permissions-Policy" in resp.headers
    assert resp.headers["Cross-Origin-Opener-Policy"] == "same-origin"
    assert resp.headers["X-Frame-Options"] == "DENY"
    assert resp.headers["Cache-Control"] == "no-store, max-age=0"

    # Testa o rate limiter mutável simulando modo produção (fora do bypass de pytest)
    monkeypatch.setattr(dash_sec, "_is_pytest_mode", lambda: False)
    dash_sec._MUTATION_TRACKER.clear()
    ip = "198.51.100.42"
    for _ in range(dash_sec._MUTATION_MAX_PER_MIN):
        assert dash_sec._is_mutation_rate_limited(ip) is False
    # Próxima requisição no mesmo minuto deve ser bloqueada (429)
    assert dash_sec._is_mutation_rate_limited(ip) is True


def test_telegram_single_admin_blocks_intruders_and_logs_audit(tmp_path, monkeypatch):
    db_path = str(tmp_path / "sec_tg.db")
    db = TradingDatabase(db_path=db_path)
    store = LiveOrderApprovalStore(db_path=db_path)

    fake_updates = {
        "ok": True,
        "chat_id": "999888777",
        "updates": [
            # 1. Outro chat_id -> BLOQUEADO
            {
                "update_id": 101,
                "message": {"chat": {"id": 111222333, "type": "private"}, "from": {"id": 111222333}, "text": "/pausar"},
            },
            # 2. Bot tentando enviar comando -> BLOQUEADO
            {
                "update_id": 102,
                "message": {"chat": {"id": 999888777, "type": "private"}, "from": {"id": 999888777, "is_bot": True}, "text": "/pausar"},
            },
            # 3. Chat de grupo (não privado) -> BLOQUEADO
            {
                "update_id": 103,
                "message": {"chat": {"id": 999888777, "type": "group"}, "from": {"id": 999888777}, "text": "/pausar"},
            },
            # 4. Outro user_id no mesmo chat -> BLOQUEADO
            {
                "update_id": 104,
                "message": {"chat": {"id": 999888777, "type": "private"}, "from": {"id": 555666777}, "text": "/pausar"},
            },
        ],
    }

    monkeypatch.setenv("TELEGRAM_ADMIN_USER_ID", "999888777")
    monkeypatch.setenv("TELEGRAM_STRICT_PRIVATE_ONLY", "true")

    with patch("core.trading.live_approvals.fetch_telegram_updates", return_value=fake_updates), \
         patch("core.trading.live_approvals.send_telegram_message") as m_send:
        actions = store.poll_telegram_admin_commands()
        assert actions == []
        m_send.assert_not_called()

    blocked = db.list_security_events(limit=10, only_blocked=True)
    assert len(blocked) == 4
    blocked_actions = {b["action"] for b in blocked}
    assert blocked_actions == {
        "unauthorized_chat",
        "bot_sender_blocked",
        "non_private_chat_blocked",
        "unauthorized_user_id",
    }

    # Relatório /seguranca deve listar as tentativas bloqueadas
    env_path = str(tmp_path / ".env")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("TELEGRAM_ADMIN_USER_ID=999888777\nTELEGRAM_STRICT_PRIVATE_ONLY=true\nFYNEX_ALLOW_DIRECT_LIVE_BROKER_API=false\n")
    msg, _ = execute_remote_control_command("seguranca", db_path=db_path, env_path=env_path)
    assert "AUDITORIA DE SEGURANÇA" in msg
    assert "unauthorized_chat" in msg
