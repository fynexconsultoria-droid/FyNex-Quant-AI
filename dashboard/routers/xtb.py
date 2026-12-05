"""Rotas da Mesa XTB, Copiloto XTB (xStation 5) e Telegram do Copiloto."""

from __future__ import annotations

import threading

from fastapi import APIRouter, Depends, HTTPException, Query

import alerts
from core import forex_ai_trader, forex_market, macro_intelligence, stock_ai_trader, xtb_copilot
from dashboard.schemas import CopilotStatusPayload, TelegramConfigPayload, XTBOrderPayload
from dashboard.security import require_csrf
from dashboard.services.runtime import get_db_path as _db_path

router = APIRouter(tags=["xtb"])
_TRADER_CACHE_LOCK = threading.Lock()
_FOREX_TRADER_CACHE: dict[str, forex_ai_trader.ForexAITrader] = {}
_STOCK_TRADER_CACHE: dict[str, stock_ai_trader.StockAITrader] = {}


def _get_forex_trader() -> forex_ai_trader.ForexAITrader:
    path = _db_path()
    with _TRADER_CACHE_LOCK:
        trader = _FOREX_TRADER_CACHE.get(path)
        if trader is None:
            trader = forex_ai_trader.ForexAITrader(db_path=path)
            _FOREX_TRADER_CACHE[path] = trader
        return trader


def _get_stock_trader() -> stock_ai_trader.StockAITrader:
    path = _db_path()
    with _TRADER_CACHE_LOCK:
        trader = _STOCK_TRADER_CACHE.get(path)
        if trader is None:
            trader = stock_ai_trader.StockAITrader(db_path=path)
            _STOCK_TRADER_CACHE[path] = trader
        return trader


def _get_xtb_store() -> forex_market.XTBDeskStore:
    return forex_market.XTBDeskStore(db_path=_db_path())


def _get_xtb_copilot() -> xtb_copilot.XTBCopilotStore:
    return xtb_copilot.XTBCopilotStore(db_path=_db_path())


@router.get("/api/xtb/account")
def get_xtb_account():
    # HTTP GET estritamente somente leitura: sem mutações SQLite nem envio de ordens MT5
    return _get_xtb_store().get_account_snapshot(read_only=True)


@router.post("/api/xtb/order", dependencies=[Depends(require_csrf)])
def open_xtb_order(payload: XTBOrderPayload):
    store = _get_xtb_store()
    try:
        pos = store.open_position(
            symbol=payload.symbol,
            side=payload.side,
            lots=payload.lots,
            leverage=payload.leverage,
            sl_price=payload.sl_price,
            tp_price=payload.tp_price,
        )
        return {
            "status": "opened",
            "position": pos,
            "message": f"Ordem {pos['side']} {pos['lots']} lote(s) em {pos['symbol']} aberta a {pos['entry_price']}.",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=503, detail="Falha interna ao executar ordem na mesa XTB.")


@router.post("/api/xtb/close/{position_id}", dependencies=[Depends(require_csrf)])
def close_xtb_order(position_id: int):
    store = _get_xtb_store()
    try:
        closed = store.close_position(position_id=position_id, reason="MANUAL")
        return {
            "status": "closed",
            "trade": closed,
            "message": f"Posição #{position_id} ({closed['symbol']}) fechada com PnL ${closed['pnl_usd']:+.2f}.",
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception:
        raise HTTPException(status_code=503, detail="Falha interna ao fechar posição na mesa XTB.")


@router.get("/api/xtb/copilot/signals")
def get_xtb_copilot_signals(limit: int = Query(default=25, ge=1, le=100)):
    is_open, msg = forex_ai_trader.is_forex_market_open()
    stocks_open, stocks_msg = stock_ai_trader.is_us_stock_market_open()
    signals = _get_xtb_copilot().list_signals(limit=limit)
    new_count = sum(1 for s in signals if s.get("status") == "NEW")
    return {
        "mode": "HYBRID",
        "binance_mode": "AUTO_CRYPTO",
        "xtb_mode": "COPILOT_XSTATION5",
        "market_open": is_open,
        "status_message": msg,
        "stocks_market_open": stocks_open,
        "stocks_status_message": stocks_msg,
        "monitored_pairs": list(forex_ai_trader.FOREX_AI_PAIRS),
        "monitored_stocks": list(stock_ai_trader.EXNESS_STOCK_SYMBOLS),
        "new_count": new_count,
        "telegram": xtb_copilot.get_telegram_config(),
        "whatsapp": alerts.get_whatsapp_config(),
        "signals": signals,
    }


_FOREX_SCAN_LOCK = threading.Lock()
_STOCK_SCAN_LOCK = threading.Lock()


@router.post("/api/xtb/copilot/scan", dependencies=[Depends(require_csrf)])
def trigger_xtb_copilot_scan():
    if not _FOREX_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Varredura Forex/Commodities já em andamento. Aguarde a conclusão.")
    try:
        try:
            macro_snap = macro_intelligence.fetch_macro_snapshot()
        except Exception:
            macro_snap = None
        trader = _get_forex_trader()
        report = trader.run_cycle(macro_snapshot=macro_snap)
        signals = _get_xtb_copilot().list_signals(limit=25)
        return {
            "status": "scanned",
            "market_open": report.get("market_open", False),
            "status_message": report.get("status_message", ""),
            "min_score": float(trader.min_score),
            "last_action": report.get("last_action"),
            "opportunities": report.get("opportunities", []),
            "signals": signals,
        }
    finally:
        _FOREX_SCAN_LOCK.release()


@router.post("/api/stocks/copilot/scan", dependencies=[Depends(require_csrf)])
def trigger_stocks_copilot_scan():
    if not _STOCK_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Varredura de Ações EUA já em andamento. Aguarde a conclusão.")
    try:
        try:
            macro_snap = macro_intelligence.fetch_macro_snapshot()
        except Exception:
            macro_snap = None
        trader = _get_stock_trader()
        report = trader.run_cycle(macro_snapshot=macro_snap, allow_after_hours_scan=True)
        signals = _get_xtb_copilot().list_signals(limit=25)
        return {
            "status": "scanned",
            "broker": "Exness (CFDs EUA)",
            "market_open": report.get("market_open", False),
            "status_message": report.get("status_message", ""),
            "min_score": float(trader.min_score),
            "last_action": report.get("last_action"),
            "opportunities": report.get("opportunities", []),
            "signals": signals,
        }
    finally:
        _STOCK_SCAN_LOCK.release()


@router.post("/api/intelligence/scan-all", dependencies=[Depends(require_csrf)])
def trigger_global_multi_market_scan():
    """Varre TODOS os mercados (Ações EUA Exness + Forex + Metais + Índices) com inteligência intermercados + política e ranqueia as melhores oportunidades."""
    got_stock = _STOCK_SCAN_LOCK.acquire(blocking=False)
    got_forex = _FOREX_SCAN_LOCK.acquire(blocking=False) if got_stock else False
    if not (got_stock and got_forex):
        if got_forex:
            _FOREX_SCAN_LOCK.release()
        if got_stock:
            _STOCK_SCAN_LOCK.release()
        raise HTTPException(status_code=409, detail="Varredura multi-mercado já em andamento. Aguarde a conclusão.")
    try:
        try:
            macro_snap = macro_intelligence.fetch_macro_snapshot()
        except Exception:
            macro_snap = None
        stock_rep = _get_stock_trader().run_cycle(macro_snapshot=macro_snap, allow_after_hours_scan=True)
        forex_rep = _get_forex_trader().run_cycle(macro_snapshot=macro_snap)

        combined_opps = []
        for o in stock_rep.get("opportunities", []):
            item = dict(o)
            item["market_group"] = "stocks"
            combined_opps.append(item)
        for o in forex_rep.get("opportunities", []):
            item = dict(o)
            item["market_group"] = "global_fx_commodities"
            combined_opps.append(item)
        combined_opps.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)

        return {
            "status": "scanned_all",
            "stocks_market_open": stock_rep.get("market_open", False),
            "forex_market_open": forex_rep.get("market_open", False),
            "macro_regime": (macro_snap or {}).get("regime", "NEUTRO"),
            "political_risk_score": (macro_snap or {}).get("political_risk_score", 0.0),
            "top_opportunities": combined_opps[:15],
            "stock_action": stock_rep.get("last_action"),
            "forex_action": forex_rep.get("last_action"),
        }
    finally:
        _FOREX_SCAN_LOCK.release()
        _STOCK_SCAN_LOCK.release()


@router.post("/api/xtb/copilot/signals/{signal_id}/status", dependencies=[Depends(require_csrf)])
def update_xtb_copilot_signal_status(signal_id: int, payload: CopilotStatusPayload):
    try:
        updated = _get_xtb_copilot().update_status(signal_id=signal_id, status=payload.status)
        return {"status": "updated", "signal": updated}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/api/xtb/copilot/telegram")
def get_xtb_copilot_telegram():
    return xtb_copilot.get_telegram_config()


@router.post("/api/xtb/copilot/telegram", dependencies=[Depends(require_csrf)])
def save_xtb_copilot_telegram(payload: TelegramConfigPayload):
    from core.notifications.telegram import (
        save_telegram_config as save_tg_unified,
        send_telegram_message as send_tg_unified,
        set_telegram_bot_commands,
    )
    from core.notifications.telegram_assistant import (
        MENU_INLINE_KEYBOARD,
        TELEGRAM_BOT_COMMANDS,
        build_menu_message,
        save_telegram_assistant_preferences,
    )

    try:
        cfg = save_tg_unified(
            bot_token=payload.bot_token,
            chat_id=payload.chat_id,
            public_site_url=payload.public_site_url,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=500, detail="Falha ao salvar configuração do Telegram.")
    save_telegram_assistant_preferences(
        assistant_enabled=payload.assistant_enabled,
        connectivity_alerts_enabled=payload.connectivity_alerts_enabled,
        market_pulse_enabled=payload.market_pulse_enabled,
        market_pulse_minutes=payload.market_pulse_minutes,
        db_path=_db_path(),
    )
    if cfg.get("configured"):
        try:
            set_telegram_bot_commands(TELEGRAM_BOT_COMMANDS)
        except Exception:
            pass
    test_result = None
    if payload.send_test:
        test_result = send_tg_unified(
            "✅ FyNex Quant AI — Central Interativa Telegram Conectada (Swing 4h–2d)!\n\n" + build_menu_message(),
            reply_markup=MENU_INLINE_KEYBOARD,
        )
    return {"status": "saved", "telegram": cfg, "test_result": test_result}
