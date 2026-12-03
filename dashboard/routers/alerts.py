"""Rotas de Configuração e Disparo de Alertas (Telegram Interativo, WhatsApp CallMeBot e Resumo Diário)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

import alerts
from core.notifications.telegram import (
    save_telegram_config,
    send_telegram_message,
    set_telegram_bot_commands,
)
from core.notifications.telegram_assistant import (
    MENU_INLINE_KEYBOARD,
    TELEGRAM_BOT_COMMANDS,
    build_menu_message,
    check_connectivity_status,
    get_telegram_monitor_status,
    save_telegram_assistant_preferences,
    send_telegram_report_now,
)
from dashboard.schemas import TelegramConfigPayload, TelegramReportPayload, WhatsAppConfigPayload
from dashboard.security import require_csrf
from dashboard.services.runtime import get_db_path as _db_path

router = APIRouter(tags=["alerts"])


@router.get("/api/alerts/telegram/status")
def get_telegram_assistant_status(probe: bool = True):
    """Retorna status da Central Telegram, comandos suportados e saúde da API/Site/MT5/Robôs."""
    db_p = _db_path()
    mon = get_telegram_monitor_status(db_path=db_p)
    conn = check_connectivity_status(db_path=db_p, probe_network=probe)
    return {
        **mon,
        "connectivity": conn,
    }


@router.post("/api/alerts/telegram/config", dependencies=[Depends(require_csrf)])
def save_telegram_assistant_config(payload: TelegramConfigPayload):
    """Salva credenciais Telegram, URL pública do site monitorado e preferências do assistente 24/7."""
    db_p = _db_path()
    try:
        cfg = save_telegram_config(
            bot_token=payload.bot_token,
            chat_id=payload.chat_id,
            public_site_url=payload.public_site_url,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Falha ao salvar configuração do Telegram.")

    prefs = save_telegram_assistant_preferences(
        assistant_enabled=payload.assistant_enabled,
        connectivity_alerts_enabled=payload.connectivity_alerts_enabled,
        market_pulse_enabled=payload.market_pulse_enabled,
        market_pulse_minutes=payload.market_pulse_minutes,
        db_path=db_p,
    )
    if cfg.get("configured"):
        try:
            set_telegram_bot_commands(TELEGRAM_BOT_COMMANDS)
        except Exception:
            pass

    test_result = None
    if payload.send_test and cfg.get("configured"):
        test_result = send_telegram_message(
            "✅ FyNex Quant AI — Central Interativa Telegram Ativada!\n\n" + build_menu_message(),
            reply_markup=MENU_INLINE_KEYBOARD,
        )
    return {
        "status": "saved",
        "telegram": cfg,
        "preferences": prefs,
        "test_result": test_result,
    }


@router.post("/api/alerts/telegram/send-report", dependencies=[Depends(require_csrf)])
def send_telegram_report_endpoint(payload: TelegramReportPayload):
    """Envia imediatamente um relatório (servidor/site, status IA, mercado, metas, microcaixa, resumo) no Telegram."""
    res = send_telegram_report_now(payload.kind, db_path=_db_path(), probe_network=True)
    return {
        "status": "sent" if res.get("sent") else "failed",
        **res,
    }


@router.post("/api/alerts/telegram/poll", dependencies=[Depends(require_csrf)])
def poll_telegram_assistant_now():
    """Força verificação imediata de comandos/perguntas e aprovações enviadas no Telegram."""
    from core.trading.live_approvals import LiveOrderApprovalStore

    actions = LiveOrderApprovalStore(db_path=_db_path()).poll_telegram_admin_commands()
    return {
        "status": "polled",
        "actions_count": len(actions),
        "actions": actions,
    }


@router.get("/api/alerts/whatsapp")
def get_whatsapp_alert_config():
    return alerts.get_whatsapp_config()


@router.post("/api/alerts/whatsapp", dependencies=[Depends(require_csrf)])
def save_whatsapp_alert_config(payload: WhatsAppConfigPayload):
    try:
        cfg = alerts.save_whatsapp_config(
            phone=payload.phone,
            apikey=payload.apikey,
            enabled=payload.enabled,
            daily_report_hour=payload.daily_report_hour,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Falha ao salvar configuração do WhatsApp.")

    test_result = None
    if payload.send_test and cfg.get("enabled"):
        test_result = alerts.send_whatsapp_message(
            "✅ FyNex Quant AI conectada ao seu WhatsApp via CallMeBot!\n"
            "Você receberá alertas de entradas, saídas (lucro/prejuízo), falhas e resumo diário às "
            f"{cfg['daily_report_hour']:02d}:00 (Brasília)."
        )
    return {"status": "saved", "whatsapp": cfg, "test_result": test_result}


@router.post("/api/alerts/whatsapp/daily-summary", dependencies=[Depends(require_csrf)])
def send_whatsapp_daily_summary_now():
    summary = alerts.build_daily_summary(db_path=_db_path())
    send_res = alerts.send_whatsapp_message(f"[FyNex IA • RESUMO DO DIA]\n{summary['message']}")
    return {"status": "sent" if send_res.get("sent") else "failed", "summary": summary, "send_result": send_res}
