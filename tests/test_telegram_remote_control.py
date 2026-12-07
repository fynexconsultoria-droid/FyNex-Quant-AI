"""
Testes Unitários — Central de Controle Remoto & Relatórios IA v5 no Telegram
"""

from __future__ import annotations

import os

from core.database import TradingDatabase
from core.infra.env_store import get_env_value, read_env_file
from core.notifications import telegram_assistant as tga
from core.notifications.telegram_remote_control import (
    build_v5_intelligence_report,
    execute_remote_control_command,
)


def test_telegram_v5_report_and_menu_routing(tmp_path):
    db_path = str(tmp_path / "tg_v5.db")
    db = TradingDatabase(db_path=db_path)
    db.record_shadow_prediction(
        symbol="BTC/USDT",
        timeframe="4h",
        candle_timestamp=1_796_000_000_000,
        entry_price=95000.0,
        champion_prob_up=0.22,
        prob_lgbm=0.31,
        prob_seqnet=0.41,
        prob_ensemble=0.36,
        regime="high_volatility",
        risk_multiplier=0.65,
        would_enter=False,
        threshold_used=0.55,
    )

    rep = build_v5_intelligence_report(db_path=db_path, models_dir=str(tmp_path))
    assert "CENTRAL IA v5" in rep
    assert "PLACAR MODO SHADOW" in rep
    assert "BTC/USDT" in rep

    # Testa roteamento via comando /v5 e callback cmd:controle
    msg, kb, intent = tga.handle_telegram_admin_message("/v5", db_path=db_path, models_dir=str(tmp_path), probe_network=False)
    assert intent == "cmd:v5"
    assert "CENTRAL IA v5" in msg
    assert kb is not None

    cb = tga.handle_telegram_callback_command("cmd:controle", db_path=db_path, models_dir=str(tmp_path), probe_network=False)
    assert cb is not None
    assert "PAINEL DE CONTROLE REMOTO" in cb[0]


def test_telegram_killswitch_and_live_auto_execute_2step(tmp_path):
    db_path = str(tmp_path / "tg_ctrl.db")
    TradingDatabase(db_path=db_path)
    env_path = str(tmp_path / ".env")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("LIVE_AUTO_EXECUTE=false\n")

    # 1. Pausar ativa STOP; retomar remove STOP
    msg_p, _ = execute_remote_control_command("pausar", db_path=db_path, base_dir=str(tmp_path), env_path=env_path)
    assert "KILL-SWITCH ATIVADO" in msg_p
    assert os.path.exists(os.path.join(str(tmp_path), "STOP"))

    msg_r, _ = execute_remote_control_command("retomar", db_path=db_path, base_dir=str(tmp_path), env_path=env_path)
    assert "REMOVIDO" in msg_r
    assert not os.path.exists(os.path.join(str(tmp_path), "STOP"))

    # 2. Live Auto-Exec exige confirmação em 2 etapas e grava no .env
    msg_menu, kb_menu = execute_remote_control_command("live_auto_menu", db_path=db_path, base_dir=str(tmp_path), env_path=env_path)
    assert "DESATIVADO" in msg_menu
    assert any("live_auto_confirm_on" in btn["callback_data"] for row in kb_menu["inline_keyboard"] for btn in row)

    execute_remote_control_command("live_auto_confirm_on", db_path=db_path, base_dir=str(tmp_path), env_path=env_path)
    assert get_env_value(read_env_file(env_path), "LIVE_AUTO_EXECUTE") == "true"

    execute_remote_control_command("live_auto_confirm_off", db_path=db_path, base_dir=str(tmp_path), env_path=env_path)
    assert get_env_value(read_env_file(env_path), "LIVE_AUTO_EXECUTE") == "false"
