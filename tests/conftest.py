"""
Configuração global de testes (Fase 4 - M2):
- Impede envio de alertas reais via Telegram durante pytest.
- Garante que nenhum teste escreva no `trading_bot.log` de produção.
"""

import os
import sys
import logging
from logging.handlers import RotatingFileHandler
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import alerts  # noqa: E402


@pytest.fixture(autouse=True)
def isolate_alerts_and_logs(monkeypatch, tmp_path):
    # Desliga credenciais reais de Telegram, WhatsApp e MT5 para todos os testes (nenhuma requisição externa)
    iso_env = str(tmp_path / ".env.pytest_isolated")
    monkeypatch.setattr(alerts, "_load_telegram_credentials", lambda *a, **k: ("", ""))
    monkeypatch.setattr(alerts, "ENV_PATH", iso_env)
    try:
        from core.notifications import telegram as tg_mod
        from core.notifications import whatsapp as wa_mod
        monkeypatch.setattr(tg_mod, "ENV_PATH", iso_env)
        monkeypatch.setattr(wa_mod, "ENV_PATH", iso_env)
    except Exception:
        pass
    try:
        from core.mt5 import config as mt5_cfg_mod
        monkeypatch.setattr(mt5_cfg_mod, "ENV_PATH", iso_env)
    except Exception:
        pass
    try:
        from dashboard import security as dash_sec_mod
        monkeypatch.setattr(dash_sec_mod, "ENV_PATH", iso_env)
    except Exception:
        pass
    for env_key in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "WHATSAPP_PHONE",
        "WHATSAPP_CALLMEBOT_APIKEY",
        "WHATSAPP_ENABLED",
        "WHATSAPP_DAILY_REPORT_HOUR",
        "MT5_LOGIN",
        "MT5_PASSWORD",
        "MT5_SERVER",
        "LIVE_AUTO_EXECUTE",
        "FYNEX_ALLOW_DIRECT_LIVE_BROKER_API",
    ):
        monkeypatch.delenv(env_key, raising=False)
    yield
    # Remove eventuais file handlers temporários adicionados por testes
    bot_logger = logging.getLogger("QuantTradingBot")
    for h in list(bot_logger.handlers):
        if isinstance(h, RotatingFileHandler):
            bot_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass


@pytest.fixture
def temp_db(tmp_path):
    """Instancia um TradingDatabase SQLite isolado em diretório temporário."""
    from core.database import TradingDatabase

    db_path = str(tmp_path / "test_trading.db")
    return TradingDatabase(db_path=db_path)


@pytest.fixture
def isolated_env_path(tmp_path):
    """Retorna um caminho `.env` isolado para testes de configuração/broker."""
    return str(tmp_path / ".env")


@pytest.fixture
def csrf_headers():
    """Headers com o token CSRF válido do servidor FastAPI."""
    from dashboard import security as dash_sec

    return {"X-CSRF-Token": dash_sec.CSRF_TOKEN}
