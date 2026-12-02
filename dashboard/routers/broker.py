"""
Rotas da Corretora Internacional Multi-Ativos (MetaTrader 5 — FyNex Quant AI)
=============================================================================
Unifica configuração, teste de conexão, leitura de conta/posições e execução
de ordens em Forex, Criptomoedas, Metais Preciosos, Energia e Índices Globais.
"""

from __future__ import annotations

import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from core import mt5 as mt5_broker
from dashboard.bot_controller import _check_is_bot_running, allow_forced_refresh
from dashboard.schemas import (
    SYMBOL_PATTERN,
    BrokerConfigPayload,
    BrokerOrderPayload,
    BrokerTestPayload,
)
from dashboard.security import require_csrf

router = APIRouter(tags=["broker"])
_SYMBOL_RE = re.compile(SYMBOL_PATTERN)


@router.get("/api/broker/config")
def get_broker_config():
    """Retorna configuração atual da corretora MetaTrader 5 (sem expor a senha)."""
    cfg = mt5_broker.load_mt5_config()
    return {
        "broker_provider": cfg["broker_provider"],
        "has_credentials": cfg["has_credentials"],
        "login": cfg["login_str"],
        "password_masked": cfg["password_masked"],
        "server": cfg["server"],
        "terminal_path": cfg["terminal_path"],
        "symbol_suffix": cfg["symbol_suffix"],
        "is_demo": cfg["is_demo"],
        "trading_mode": cfg["trading_mode"],
        "default_lot": cfg["default_lot"],
        "package_installed": mt5_broker.is_mt5_package_available(),
        "popular_brokers": list(mt5_broker.MT5_POPULAR_BROKERS),
    }


@router.post("/api/broker/save", dependencies=[Depends(require_csrf)])
def save_broker_config(payload: BrokerConfigPayload):
    """Salva credenciais MT5 no `.env` e testa conexão com o terminal."""
    try:
        saved = mt5_broker.save_mt5_config(
            login=payload.login or "",
            password=payload.password or "",
            server=payload.server or "",
            is_demo=payload.is_demo,
            trading_mode=payload.trading_mode,
            default_lot=payload.default_lot,
            terminal_path=payload.terminal_path or "",
            symbol_suffix=payload.symbol_suffix or "",
        )
        test_res = mt5_broker.test_mt5_connection() if saved["has_credentials"] else {
            "success": False,
            "connected": False,
            "message": "Configurações salvas. Preencha Login, Senha e Servidor para conectar ao terminal MT5.",
        }
        running, _ = _check_is_bot_running()
        msg = "Configurações da Corretora MetaTrader 5 salvas com sucesso!"
        if running:
            msg += " Reinicie o robô para aplicar o novo ambiente."
        return {
            "status": "saved",
            "message": msg,
            "restart_required": running,
            "test_result": test_res,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Erro interno ao salvar configurações MT5.")


@router.post("/api/broker/test", dependencies=[Depends(require_csrf)])
def test_broker_connection(payload: Optional[BrokerTestPayload] = None):
    """Testa conexão ao vivo com a corretora MetaTrader 5."""
    return mt5_broker.test_mt5_connection(
        login=payload.login if payload else None,
        password=payload.password if payload else None,
        server=payload.server if payload else None,
        terminal_path=payload.terminal_path if payload else None,
    )


@router.get("/api/broker/health")
def get_broker_health(refresh: bool = Query(default=False)):
    if refresh and allow_forced_refresh("mt5_health", cooldown_sec=3.0):
        return mt5_broker.get_mt5_health(ttl_seconds=0.0)
    return mt5_broker.get_mt5_health()


@router.get("/api/broker/account")
def get_broker_account():
    """Retorna saldo, equity, margem livre e posições abertas na corretora MT5."""
    return mt5_broker.get_mt5_account_summary()


def _ensure_broker_live_allowed() -> None:
    """Bloqueia execução manual em Conta Real se a trava global LIVE_TRADING_ENABLED estiver desligada."""
    cfg = mt5_broker.load_mt5_config()
    if not cfg.get("is_demo", True):
        import trading_bot
        if not getattr(trading_bot, "LIVE_TRADING_ENABLED", False):
            raise HTTPException(
                status_code=403,
                detail="Execução em Conta Real bloqueada pela trava de segurança global (LIVE_TRADING_ENABLED=False).",
            )


@router.post("/api/broker/order", dependencies=[Depends(require_csrf)])
def open_broker_order(payload: BrokerOrderPayload):
    """Envia ordem a mercado (Forex, Cripto, Ouro, Índices) com SL/TP nativos na corretora MT5."""
    _ensure_broker_live_allowed()
    sym = (payload.symbol or "").strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise HTTPException(status_code=400, detail=f"Símbolo inválido: '{sym}'.")
    side = (payload.side or "").strip().upper()
    if side not in ("BUY", "SELL"):
        raise HTTPException(status_code=400, detail="Direção inválida: use BUY ou SELL.")
    res = mt5_broker.execute_mt5_market_order(
        symbol=sym,
        side=side,
        volume_lots=float(payload.lots),
        sl_price=payload.sl_price,
        tp_price=payload.tp_price,
        comment=payload.comment or "FyNex Quant AI",
    )
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("message", "Falha ao enviar ordem MT5."))
    return res


@router.post("/api/broker/close/{ticket}", dependencies=[Depends(require_csrf)])
def close_broker_order(ticket: int):
    """Encerra uma posição aberta na corretora MT5 pelo número do ticket."""
    _ensure_broker_live_allowed()
    res = mt5_broker.close_mt5_position(ticket)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("message", f"Falha ao encerrar posição #{ticket}."))
    return res
