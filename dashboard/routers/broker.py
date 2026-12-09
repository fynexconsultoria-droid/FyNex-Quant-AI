"""
Rotas da Corretora Internacional Multi-Ativos (MetaTrader 5 — FyNex Quant AI)
=============================================================================
Unifica configuração, teste de conexão, leitura de conta/posições e execução
de ordens em Forex, Criptomoedas, Metais Preciosos, Energia e Índices Globais.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query

from core import mt5 as mt5_broker
from core.database import TradingDatabase
from core.logging_setup import BASE_DIR
from core.trading.risk import RiskManager
from dashboard.bot_controller import _check_is_bot_running, allow_forced_refresh
from dashboard.schemas import (
    SYMBOL_PATTERN,
    BrokerConfigPayload,
    BrokerOrderPayload,
    BrokerTestPayload,
)
from dashboard.security import require_csrf
from dashboard.services.runtime import get_db_path as _db_path

logger = logging.getLogger("QuantTradingBot.BrokerAPI")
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
        # Limpa imediatamente cache da conta antiga ao trocar credenciais na Exness
        target_acc = "demo" if saved.get("is_demo", True) else "live"
        try:
            from core.trading.broker_equity import invalidate_exness_account_cache

            invalidate_exness_account_cache(target_acc, db_path=_db_path())
        except Exception:
            pass
        test_res = mt5_broker.test_mt5_connection() if saved["has_credentials"] else {
            "success": False,
            "connected": False,
            "message": "Configurações salvas. Preencha Login, Senha e Servidor para conectar ao terminal MT5.",
        }
        # C-01: Detecta e alerta/rejeita divergência entre is_demo salvo e o tipo REAL retornado pelo terminal MT5
        if test_res.get("connected") and saved.get("is_demo", True) and test_res.get("account_type") == "REAL":
            mt5_broker.save_mt5_config(
                login=payload.login or "",
                password="",
                server=payload.server or "",
                is_demo=False,
                trading_mode="paper",
                default_lot=payload.default_lot,
                terminal_path=payload.terminal_path or "",
                symbol_suffix=payload.symbol_suffix or "",
            )
            raise HTTPException(
                status_code=400,
                detail=(
                    "Divergência de segurança detectada: a conta conectada no terminal MT5 é REAL, "
                    "mas foi marcada como DEMO. Modo revertido para PAPER por segurança — corrija o ambiente."
                ),
            )
        # Sincroniza saldo real e moeda (USD Standard vs USC Cent) da nova conta imediatamente
        if test_res.get("connected"):
            try:
                from core.trading.broker_equity import fetch_exness_account_equity
                from core.trading.micro_bankroll import MicroBankrollManager

                new_snap = fetch_exness_account_equity(target_acc, db_path=_db_path(), force_refresh=True)
                if str(new_snap.get("source") or "fallback_local") != "fallback_local":
                    det_type = "cent" if new_snap.get("is_cent_account") else "standard"
                    MicroBankrollManager(db_path=_db_path(), account=target_acc).update_config(account_type=det_type)
            except Exception:
                pass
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
    except HTTPException:
        raise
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


def _ensure_broker_live_allowed(*, allow_close: bool = False) -> dict:
    """
    Bloqueia execução manual na corretora MT5 quando:
    - modo de operação está em `paper` (apenas para novas aberturas);
    - kill-switch `STOP` existe (para novas aberturas);
    - conta configurada ou conectada é Real e `LIVE_TRADING_ENABLED=False` ou
      `FYNEX_ALLOW_DIRECT_LIVE_BROKER_API` não está explicitamente habilitado.
    """
    cfg = mt5_broker.load_mt5_config()
    mode = str(cfg.get("trading_mode", "paper") or "paper").strip().lower()
    if not allow_close and mode == "paper":
        raise HTTPException(
            status_code=403,
            detail="Execução bloqueada: corretora MT5 está em modo PAPER (simulação).",
        )
    if not allow_close and os.path.exists(os.path.join(BASE_DIR, "STOP")):
        raise HTTPException(
            status_code=403,
            detail="Execução bloqueada: kill-switch STOP ativo na pasta do projeto.",
        )
    is_demo = bool(cfg.get("is_demo", True))
    if not is_demo or mode == "live":
        import trading_bot
        if not getattr(trading_bot, "LIVE_TRADING_ENABLED", False):
            raise HTTPException(
                status_code=403,
                detail="Execução em Conta Real bloqueada pela trava de segurança global (LIVE_TRADING_ENABLED=False).",
            )
        if not allow_close:
            direct_live = os.environ.get("FYNEX_ALLOW_DIRECT_LIVE_BROKER_API", "false").strip().lower() in (
                "1", "true", "yes", "on"
            )
            if not direct_live:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "Envio direto de ordens em Conta Real via /api/broker/order está desabilitado por segurança. "
                        "Use a fila de aprovação da Conta Real ou habilite FYNEX_ALLOW_DIRECT_LIVE_BROKER_API=true."
                    ),
                )
    return cfg


@router.post("/api/broker/order", dependencies=[Depends(require_csrf)])
def open_broker_order(payload: BrokerOrderPayload):
    """Envia ordem a mercado com SL/TP nativos na corretora MT5 sob validação de risco e auditoria."""
    cfg = _ensure_broker_live_allowed(allow_close=False)
    sym = (payload.symbol or "").strip().upper()
    if not _SYMBOL_RE.match(sym):
        raise HTTPException(status_code=400, detail=f"Símbolo inválido: '{sym}'.")
    side = (payload.side or "").strip().upper()
    if side not in ("BUY", "SELL"):
        raise HTTPException(status_code=400, detail="Direção inválida: use BUY ou SELL.")

    lots_f = float(payload.lots)
    if lots_f > 5.0:
        raise HTTPException(status_code=400, detail="Volume máximo permitido por ordem manual via API é 5.0 lotes.")

    # Aplica RiskManager (limite diário, contagem de trades e kill-switch) antes de rotear
    mode = "live" if (not cfg.get("is_demo", True) or cfg.get("trading_mode") == "live") else "demo"
    try:
        db = TradingDatabase(db_path=_db_path())
        risk = RiskManager(
            db,
            mode=mode,
            max_daily_loss_usdt=float(cfg.get("max_daily_loss_usd", 20.0) or 20.0),
            max_trades_per_day=int(cfg.get("max_trades_per_day", 10) or 10),
            max_trade_amount_usdt=float(cfg.get("max_trade_amount_usd", 200.0) or 200.0),
        )
        est_amount = float(cfg.get("trade_amount_usd", 50.0) or 50.0)
        try:
            spec = mt5_broker.get_mt5_symbol_spec(sym) if hasattr(mt5_broker, "get_mt5_symbol_spec") else None
            tick = mt5_broker.fetch_mt5_ticker(sym) if hasattr(mt5_broker, "fetch_mt5_ticker") else None
            ref_px = float((tick or {}).get("ask" if side == "BUY" else "bid") or (tick or {}).get("price") or 0.0)
            margin_est = (
                mt5_broker.calc_mt5_margin(sym, side, lots_f, ref_px)
                if (ref_px > 0 and hasattr(mt5_broker, "calc_mt5_margin"))
                else None
            )
            if margin_est is not None and margin_est > 0:
                usd_fac = 1.0
                try:
                    acct_m = mt5_broker.get_mt5_account_summary() or {}
                    if acct_m.get("connected") and acct_m.get("currency"):
                        fac_m = mt5_broker.currency_to_usd_factor(str(acct_m["currency"]))
                        if fac_m is not None and fac_m > 0:
                            usd_fac = float(fac_m)
                except Exception:
                    usd_fac = 1.0
                est_amount = max(est_amount, float(margin_est) * usd_fac)
            elif ref_px > 0:
                from core.markets.catalog import MARKET_INSTRUMENTS
                from core.markets.xtb_desk import XTBDeskStore

                inst_meta = MARKET_INSTRUMENTS.get(sym, {}) or {}
                cs = float((spec or {}).get("trade_contract_size") or inst_meta.get("contract_size", 1.0) or 1.0)
                notional = XTBDeskStore.calculate_notional_usd(sym, lots_f, ref_px, cs)
                lev = max(1.0, float(inst_meta.get("max_leverage") or inst_meta.get("leverage") or 1.0))
                if notional > 0:
                    est_amount = max(est_amount, float(notional) / lev)
        except Exception as est_err:
            logger.debug(f"[BROKER API] Falha ao estimar exposição real para {sym}: {est_err}")
        allowed, reason = risk.can_open(est_amount)
        if not allowed:
            raise HTTPException(status_code=403, detail=f"Ordem bloqueada pela gestão de risco: {reason}")
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning(f"[BROKER API] Falha ao validar RiskManager: {exc}")
        raise HTTPException(status_code=503, detail="Falha ao validar limites de risco antes da ordem.")

    res = mt5_broker.execute_mt5_market_order(
        symbol=sym,
        side=side,
        volume_lots=lots_f,
        sl_price=payload.sl_price,
        tp_price=payload.tp_price,
        comment=payload.comment or "FyNex Quant AI",
        db_path=_db_path(),
    )
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("message", "Falha ao enviar ordem MT5."))
    logger.info(
        f"[BROKER API AUDIT] Ordem {side} {lots_f} lote(s) em {sym} ({mode.upper()}) "
        f"ticket={res.get('order_id')} @ {res.get('price')}"
    )
    return res


@router.post("/api/broker/close/{ticket}", dependencies=[Depends(require_csrf)])
def close_broker_order(ticket: int = Path(..., ge=1)):
    """Encerra uma posição aberta na corretora MT5 pelo número do ticket."""
    _ensure_broker_live_allowed(allow_close=True)
    res = mt5_broker.close_mt5_position(ticket)
    if not res.get("success"):
        raise HTTPException(status_code=400, detail=res.get("message", f"Falha ao encerrar posição #{ticket}."))
    logger.info(f"[BROKER API AUDIT] Fechamento ticket={ticket} @ {res.get('close_price')}")
    return res
