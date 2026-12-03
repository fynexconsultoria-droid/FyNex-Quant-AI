"""Rotas de Controle do Processo do Robô (Start / Stop)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query

from dashboard.bot_controller import start_bot_process, stop_bot_process
from dashboard.schemas import ACCOUNT_PATTERN, OPERATIONAL_TIMEFRAME_PATTERN, SYMBOL_PATTERN
from dashboard.security import require_csrf

router = APIRouter(tags=["bot"])


@router.post("/api/bot/start", dependencies=[Depends(require_csrf)])
def start_bot(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=OPERATIONAL_TIMEFRAME_PATTERN),
    retrain: Optional[int] = Query(default=None, ge=1, le=500),
    trading_mode: Optional[str] = Query(default=None, pattern="^(paper|demo|testnet|live)$"),
    trade_amount: Optional[float] = Query(default=None, ge=10.0, le=10000.0),
    account: Optional[str] = Query(default=None, pattern=ACCOUNT_PATTERN),
):
    return start_bot_process(
        symbol=symbol,
        timeframe=timeframe,
        retrain=retrain,
        trading_mode=trading_mode,
        trade_amount=trade_amount,
        account=account,
    )


@router.post("/api/bot/stop", dependencies=[Depends(require_csrf)])
def stop_bot(
    account: Optional[str] = Query(default=None, pattern=ACCOUNT_PATTERN),
):
    return stop_bot_process(account=account)
