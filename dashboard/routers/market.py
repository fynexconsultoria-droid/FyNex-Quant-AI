"""Rotas de Mercado ao Vivo, Watchlist, Order Book, Notícias e Macro."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from core import forex_ai_trader, forex_market, macro_intelligence, news_feed, stock_ai_trader
from dashboard.bot_controller import allow_forced_refresh
from dashboard.schemas import SYMBOL_PATTERN

router = APIRouter(tags=["market"])


@router.get("/api/market/live")
def get_live_market_ticker(symbol: str = Query(default="AAPL/USD", pattern=SYMBOL_PATTERN)):
    try:
        return forex_market.fetch_forex_quote(symbol=symbol)
    except Exception:
        raise HTTPException(status_code=503, detail=f"Falha ao consultar cotação ao vivo para {symbol}.")


@router.get("/api/market/instruments")
def get_market_instruments(
    category: Optional[str] = Query(default=None, pattern="^(crypto|forex|commodities|indices|stocks)$"),
):
    return {"instruments": forex_market.list_instruments(category=category)}


@router.get("/api/market/watchlist")
def get_market_watchlist(
    category: str = Query(default="all", pattern="^(all|crypto|forex|commodities|indices|stocks)$"),
):
    return {"items": forex_market.fetch_watchlist(category=category)}


@router.get("/api/market/depth")
def get_live_market_depth(
    symbol: str = Query(default="AAPL/USD", pattern=SYMBOL_PATTERN),
    limit: int = Query(default=15, ge=5, le=50),
):
    try:
        q = forex_market.fetch_forex_quote(symbol=symbol)
        return {
            "symbol": q["symbol"],
            "best_bid": q["bid"],
            "best_ask": q["ask"],
            "spread": q["spread"],
            "spread_pct": q["spread_pct"],
            "buy_pressure_pct": 50.0,
            "sell_pressure_pct": 50.0,
            "latency_ms": q["latency_ms"],
            "timestamp": q["timestamp"],
        }
    except Exception:
        raise HTTPException(status_code=503, detail=f"Falha ao consultar book para {symbol}.")


@router.get("/api/news")
def get_live_news(
    category: str = Query(default="all", pattern="^(all|cripto|forex|macro)$"),
    q: str = Query(default="", max_length=80),
    limit: int = Query(default=30, ge=1, le=100),
    refresh: bool = Query(default=False),
):
    if refresh and allow_forced_refresh("news", cooldown_sec=15.0):
        news_feed.clear_news_cache()
    return news_feed.fetch_live_news(category=category, query=q, limit=limit)


@router.get("/api/macro/live")
def get_live_macro_intelligence(refresh: bool = Query(default=False)):
    if refresh and allow_forced_refresh("macro", cooldown_sec=15.0):
        macro_intelligence.clear_macro_cache()
    return macro_intelligence.fetch_macro_snapshot()


@router.get("/api/forex/ai-status")
def get_forex_ai_status():
    is_open, msg = forex_ai_trader.is_forex_market_open()
    return {
        "market_open": is_open,
        "status_message": msg,
        "monitored_pairs": list(forex_ai_trader.FOREX_AI_PAIRS),
    }


@router.get("/api/stocks/ai-status")
def get_stocks_ai_status():
    is_open, msg = stock_ai_trader.is_us_stock_market_open()
    return {
        "market_open": is_open,
        "status_message": msg,
        "broker": "Exness (CFDs EUA)",
        "timeframes": ["1h", "1d"],
        "monitored_stocks": list(stock_ai_trader.EXNESS_STOCK_SYMBOLS),
    }


@router.get("/api/intelligence/intermarket")
def get_intermarket_and_policy_analysis(
    symbol: str = Query(default="AAPL/USD", pattern=SYMBOL_PATTERN),
    refresh: bool = Query(default=False),
):
    """Retorna a matriz de influência intermercados e política (monetária, fiscal, comercial, regulação, geopolítica) para o ativo."""
    from core.intelligence.intermarket import evaluate_intermarket_and_policy

    if refresh and allow_forced_refresh("macro", cooldown_sec=15.0):
        macro_intelligence.clear_macro_cache()
    macro_snap = macro_intelligence.fetch_macro_snapshot()
    analysis = evaluate_intermarket_and_policy(symbol=symbol, macro_snapshot=macro_snap)
    return {
        "symbol": symbol.upper(),
        "analysis": analysis,
        "macro_regime": macro_snap.get("regime"),
        "macro_score": macro_snap.get("macro_score"),
        "political_risk_score": macro_snap.get("political_risk_score", 0.0),
        "updated_at": macro_snap.get("updated_at"),
    }
