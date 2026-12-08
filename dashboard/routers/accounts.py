"""
Rotas de Divisão de Contas (Demo / Treinamento IA vs Conta Real / Live)
=======================================================================
Router fino delegando para `dashboard.services.accounts_service`.
"""

from __future__ import annotations

import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

import alerts
from core.database import TradingDatabase
from core.ml import ModelPersistence
from core.notifications.telegram import get_telegram_config
from core.trading.live_approvals import LiveOrderApprovalStore
from dashboard.schemas import (
    OPERATIONAL_TIMEFRAME_PATTERN,
    SYMBOL_PATTERN,
    TIMEFRAME_PATTERN,
    AccountPolicyPayload,
    LiveOrderDecisionPayload,
    MicroBankrollConfigPayload,
    PromoteModelPayload,
)
from dashboard.security import require_csrf
from dashboard.services.accounts_service import (
    build_accounts_overview,
    build_live_readiness,
    format_model_card,
    update_account_policy_service,
)
from dashboard.services.runtime import get_db_path, get_models_dir

router = APIRouter(tags=["accounts"])
_SYMBOL_RE = re.compile(SYMBOL_PATTERN)
_TF_RE = re.compile(OPERATIONAL_TIMEFRAME_PATTERN)


@router.get("/api/accounts/overview")
def get_accounts_overview(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=TIMEFRAME_PATTERN),
):
    """Retorna visão comparativa completa das duas contas (Demo / Treino IA e Conta Real / Live)."""
    return build_accounts_overview(
        db_path=get_db_path(),
        models_dir=get_models_dir(),
        symbol=symbol,
        timeframe=timeframe,
    )


@router.get("/api/accounts/live-readiness")
def get_live_readiness(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=TIMEFRAME_PATTERN),
):
    champ_meta = ModelPersistence(models_dir=get_models_dir()).load_live_champion_metadata(symbol, timeframe)
    return build_live_readiness(symbol, champ_meta)


@router.post("/api/accounts/promote-model", dependencies=[Depends(require_csrf)])
def promote_model_to_live(payload: PromoteModelPayload):
    """Promove o modelo mais treinado (ou versão específica) da Conta Demo para Campeão da Conta Real."""
    sym = (payload.symbol or "BTC/USDT").strip().upper()
    tf = (payload.timeframe or "4h").strip().lower()
    if not _SYMBOL_RE.match(sym):
        raise HTTPException(status_code=400, detail=f"Símbolo inválido: '{sym}'.")
    if not _TF_RE.match(tf):
        raise HTTPException(status_code=400, detail=f"Timeframe inválido: '{tf}'.")

    storage = ModelPersistence(models_dir=get_models_dir())
    try:
        champ_meta = storage.promote_to_live(
            symbol=sym,
            timeframe=tf,
            version=payload.version,
            promoted_by="manual",
            notes=(payload.notes or "").strip()[:240],
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    val = champ_meta.get("validation") if isinstance(champ_meta.get("validation"), dict) else {}
    db = TradingDatabase(db_path=get_db_path())
    promo_id = db.record_model_promotion(
        symbol=sym,
        timeframe=tf,
        model_version=int(champ_meta["version"]),
        model_type=str(champ_meta.get("model_type", "ensemble")),
        accuracy=float(champ_meta.get("accuracy", 0.0)),
        precision_buy=float(val.get("precision_buy", champ_meta.get("accuracy", 0.0))),
        profit_factor=float(val.get("profit_factor", 0.0)),
        promoted_by="manual",
        notes=(payload.notes or "Promovido da Conta Demo para Conta Real pelo operador").strip()[:240],
    )
    return {
        "status": "promoted",
        "promotion_id": promo_id,
        "champion": format_model_card(champ_meta, is_explicit_champion=True),
        "message": (
            f"Modelo v{champ_meta['version']} ({sym} {tf}) promovido a Campeão da Conta Real! "
            f"Se o robô Real estiver online, ele recarregará o modelo automaticamente."
        ),
    }


@router.post("/api/accounts/policy", dependencies=[Depends(require_csrf)])
def update_account_policy(payload: AccountPolicyPayload):
    """Atualiza a política de auto-evolução, treino contínuo na Demo e filtro Sniper de alto potencial na Conta Real."""
    return update_account_policy_service(
        db_path=get_db_path(),
        models_dir=get_models_dir(),
        payload=payload,
    )


@router.get("/api/live/pre-order-intel")
def get_live_pre_order_intel(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    refresh: bool = Query(default=False),
):
    """Pesquisa ao vivo de informações relevantes (Bolsas Globais, Macro e Notícias) antes de uma ordem real."""
    from core import macro_intelligence
    from dashboard.bot_controller import allow_forced_refresh

    do_force = refresh and allow_forced_refresh("live_pre_order_intel", cooldown_sec=10.0)
    return macro_intelligence.build_live_pre_order_intelligence(
        symbol=symbol,
        side="BUY",
        refresh_ttl_seconds=0.0 if do_force else 60.0,
    )


@router.get("/api/live/approvals")
def get_live_order_approvals(
    status: Optional[str] = Query(default=None, pattern="^(PENDING|EXECUTED|REJECTED|EXPIRED|FAILED)$"),
    limit: int = Query(default=30, ge=1, le=100),
):
    """Lista a fila de ordens reais aguardando aprovação do administrador e histórico recente."""
    store = LiveOrderApprovalStore(db_path=get_db_path())
    return {
        "pending_count": store.count_pending(),
        "items": store.list_proposals(status=status, limit=limit),
        "telegram": get_telegram_config(),
        "whatsapp": alerts.get_whatsapp_config(),
    }


@router.post("/api/live/approvals/{order_id}/approve", dependencies=[Depends(require_csrf)])
def approve_live_order(order_id: int, payload: Optional[LiveOrderDecisionPayload] = None):
    """Aprova uma proposta pendente e executa a ordem real na Exness MT5 com SL/TP nativos."""
    store = LiveOrderApprovalStore(db_path=get_db_path())
    note = (payload.note if payload else "").strip()
    try:
        executed = store.approve_and_execute(order_id=order_id, decided_by="admin_dashboard", note=note)
        return {
            "status": "executed",
            "order": executed,
            "message": f"Ordem real #{order_id} ({executed['symbol']}) aprovada e executada na Exness MT5!",
        }
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/api/live/approvals/{order_id}/reject", dependencies=[Depends(require_csrf)])
def reject_live_order(order_id: int, payload: Optional[LiveOrderDecisionPayload] = None):
    """Rejeita uma proposta pendente na Conta Real; a IA segue buscando novas oportunidades."""
    store = LiveOrderApprovalStore(db_path=get_db_path())
    note = (payload.note if payload else "").strip()
    try:
        rejected = store.reject_proposal(order_id=order_id, decided_by="admin_dashboard", note=note)
        return {
            "status": "rejected",
            "order": rejected,
            "message": f"Ordem #{order_id} ({rejected['symbol']}) rejeitada. A IA continua buscando outras oportunidades.",
        }
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.post("/api/live/approvals/poll-telegram", dependencies=[Depends(require_csrf)])
def poll_telegram_approvals():
    """Sincroniza comandos `/aprovar <id>` e `/rejeitar <id>` recebidos do administrador no Telegram."""
    store = LiveOrderApprovalStore(db_path=get_db_path())
    actions = store.poll_telegram_admin_commands()
    return {
        "status": "polled",
        "processed_count": len(actions),
        "actions": actions,
    }


@router.get("/api/accounts/micro-bankroll")
def get_micro_bankroll_plan(
    account: str = Query(default="demo", pattern="^(demo|live)$"),
):
    """
    Retorna plano completo de Micro-Caixa estritamente isolado por conta (`demo` ou `live`)
    e sempre sincronizado com o saldo real disponível na Exness MT5 daquela conta.
    """
    from core.trading.broker_equity import fetch_exness_account_equity
    from core.trading.micro_bankroll import MicroBankrollManager

    db_path = get_db_path()
    mbm = MicroBankrollManager(db_path=db_path, account=account)
    snap = fetch_exness_account_equity(account=account, db_path=db_path)
    eq_usd = snap.get("equity_usd")
    # Na primeira leitura da Conta Demo com saldo real Exness, inicializa a base Demo sem disparar falso rollover
    if account == "demo" and eq_usd is not None and float(eq_usd) > 0 and not mbm.has_persisted_config():
        rate = mbm.get_config()["usd_brl_rate"]
        mbm.update_config(
            enabled=True,
            initial_brl=round(float(eq_usd) * rate, 2),
            target_multiplier=2.0,
            account_type="cent" if snap.get("is_cent_account") else "standard",
            auto_advance_cycle=True,
            reset_cycle=True,
        )
    elif snap.get("is_cent_account"):
        cfg = mbm.get_config()
        if cfg.get("account_type") != "cent":
            mbm.update_config(account_type="cent")

    plan = mbm.get_plan_status(current_equity_usd=eq_usd)
    plan["account"] = account
    plan["broker_sync"] = {
        "account": snap.get("account", account),
        "connected": bool(snap.get("connected")),
        "live_synced": bool(snap.get("live_synced")),
        "source": snap.get("source", "fallback_local"),
        "currency": snap.get("currency", "USD"),
        "is_cent_account": bool(snap.get("is_cent_account")),
        "equity_usd": snap.get("equity_usd"),
        "balance_usd": snap.get("balance_usd"),
        "free_margin_usd": snap.get("free_margin_usd"),
        "synced_at": snap.get("synced_at", ""),
    }
    return plan


@router.post("/api/accounts/micro-bankroll", dependencies=[Depends(require_csrf)])
def save_micro_bankroll_plan(
    payload: MicroBankrollConfigPayload,
    account: str = Query(default="live", pattern="^(demo|live)$"),
):
    """Atualiza parâmetros do Projeto Micro-Caixa isoladamente para a conta especificada (`demo` ou `live`)."""
    from core.trading.micro_bankroll import MicroBankrollManager

    mbm = MicroBankrollManager(db_path=get_db_path(), account=account)
    mbm.update_config(
        enabled=payload.enabled,
        initial_brl=payload.initial_brl,
        target_multiplier=payload.target_multiplier,
        account_type=payload.account_type,
        usd_brl_rate=payload.usd_brl_rate,
        lock_on_target=payload.lock_on_target,
        auto_advance_cycle=payload.auto_advance_cycle,
        reset_cycle=payload.reset_cycle,
    )
    return {
        "status": "updated",
        "account": account,
        "plan": mbm.get_plan_status(),
    }
