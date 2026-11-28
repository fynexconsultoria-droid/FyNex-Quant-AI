"""
Provedores de Dados Macroeconômicos, Bolsas Globais e Notícias (FyNex Quant AI)
===============================================================================
Coleta paralela de índices globais (Yahoo Finance), Fear & Greed e notícias RSS
com cache TTL thread-safe e fallback stale.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from core import forex_market, news_feed
from core.infra.cache import TTLCache
from core.intelligence.macro.scoring import compute_macro_decision

logger = logging.getLogger("QuantTradingBot")

_MACRO_CACHE: TTLCache[str, Dict[str, Any]] = TTLCache(max_size=2, default_ttl=300.0)


def _facade_fn(name: str, default):
    """Permite monkeypatch transparente em `core.macro_intelligence.<name>`."""
    mod = sys.modules.get("core.macro_intelligence")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _compile_kw_regex(keywords: Tuple[str, ...]) -> re.Pattern:
    parts = [rf"\b{re.escape(k)}\b" for k in keywords]
    return re.compile("|".join(parts), re.IGNORECASE)


_INFLATION_FED_RE = _compile_kw_regex((
    "fed", "federal reserve", "fomc", "powell", "juros", "taxa de juros", "interest rate",
    "rate cut", "rate hike", "inflação", "inflacao", "inflation", "cpi", "pce",
    "treasury", "payroll", "selic", "banco central", "central bank",
))
_DOVISH_RE = _compile_kw_regex((
    "corte", "cut", "queda da inflação", "desacelera", "alívio", "dovish", "cooling",
    "slows", "lower rates", "estímulo", "stimulus", "pausa", "pause",
))
_HAWKISH_RE = _compile_kw_regex((
    "alta dos juros", "hike", "inflação sobe", "acima do esperado", "hawkish", "hotter",
    "recessão", "recession", "aperto", "tightening", "higher for longer", "alerta",
))
_GEOPOLITICS_WAR_RE = _compile_kw_regex((
    "guerra", "war", "conflito", "conflict", "míssil", "missile", "ataque", "attack",
    "sanção", "sanctions", "oriente médio", "middle east", "ucrânia", "ukraine",
    "taiwan", "otan", "nato", "opep", "opec", "tensão geopolítica", "geopolitical",
))
_CLIMATE_ENERGY_RE = _compile_kw_regex((
    "clima", "climate", "seca", "drought", "furacão", "hurricane", "enchente", "flood",
    "el niño", "safra", "harvest", "petróleo", "oil", "brent", "wti", "gás natural", "energia",
))
_RARE_EARTH_MINERALS_RE = _compile_kw_regex((
    "terras raras", "rare earth", "lítio", "lithium", "cobre", "copper", "ouro", "gold",
    "prata", "silver", "minério", "mineral", "mining", "urânio", "uranium", "níquel", "cobalto",
))


def clear_macro_cache() -> None:
    _MACRO_CACHE.clear()


def get_cached_macro_snapshot() -> Optional[Dict[str, Any]]:
    """Retorna o último snapshot macro em cache sem fazer chamadas de rede."""
    hit, cached = _MACRO_CACHE.peek("snapshot")
    return dict(cached) if (hit and cached is not None) else None


def _fetch_yahoo_change(ticker: str) -> Tuple[float, float]:
    """Retorna (preço_atual, variação_pct) de um índice/yield via Yahoo Finance."""
    chart = forex_market._fetch_yahoo_chart(ticker, interval="15m", range_str="1d")
    meta = chart.get("meta") or {}
    quote_block = ((chart.get("indicators") or {}).get("quote") or [{}])[0]
    closes = [c for c in (quote_block.get("close") or []) if c is not None]
    price = float(meta.get("regularMarketPrice") or (closes[-1] if closes else 0.0))
    prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or (closes[0] if closes else price))
    chg_pct = ((price - prev) / prev * 100.0) if prev > 0 else 0.0
    return round(price, 4), round(chg_pct, 3)


def _fetch_fear_and_greed(timeout: float = 4.0) -> Tuple[Optional[int], str]:
    """Consulta o Crypto Fear & Greed Index público (0..100)."""
    req = urllib.request.Request(
        "https://api.alternative.me/fng/?limit=1",
        headers={"User-Agent": "FyNexQuantAI/2.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read(65536).decode("utf-8", errors="replace"))
    entry = (data.get("data") or [{}])[0]
    val = int(entry.get("value", 50))
    label = str(entry.get("value_classification", "Neutral"))
    return val, label


def analyze_news_and_inflation(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calcula sentimento geral das notícias, viés de Inflação/Fed e radar de Guerras, Clima e Minérios/Terras Raras."""
    if not items:
        return {
            "news_total": 0,
            "news_positive": 0,
            "news_negative": 0,
            "news_sentiment_score": 0.0,
            "inflation_fed_mentions": 0,
            "inflation_fed_bias": 0.0,
            "war_geopolitics_mentions": 0,
            "climate_energy_mentions": 0,
            "rare_earth_minerals_mentions": 0,
        }

    pos = sum(1 for i in items if i.get("sentiment") == "positivo")
    neg = sum(1 for i in items if i.get("sentiment") == "negativo")
    total = len(items)
    sent_score = (pos - neg) / max(1, total)

    inf_mentions = 0
    dovish = 0
    hawkish = 0
    war_mentions = 0
    climate_mentions = 0
    minerals_mentions = 0

    for i in items:
        blob = f"{i.get('title', '')} {i.get('summary', '')}".lower()
        if _INFLATION_FED_RE.search(blob):
            inf_mentions += 1
            if _DOVISH_RE.search(blob):
                dovish += 1
            if _HAWKISH_RE.search(blob):
                hawkish += 1
        if _GEOPOLITICS_WAR_RE.search(blob):
            war_mentions += 1
        if _CLIMATE_ENERGY_RE.search(blob):
            climate_mentions += 1
        if _RARE_EARTH_MINERALS_RE.search(blob):
            minerals_mentions += 1

    inf_bias = (dovish - hawkish) / max(1, inf_mentions) if inf_mentions > 0 else 0.0
    return {
        "news_total": total,
        "news_positive": pos,
        "news_negative": neg,
        "news_sentiment_score": round(float(sent_score), 3),
        "inflation_fed_mentions": inf_mentions,
        "inflation_fed_bias": round(float(inf_bias), 3),
        "war_geopolitics_mentions": war_mentions,
        "climate_energy_mentions": climate_mentions,
        "rare_earth_minerals_mentions": minerals_mentions,
    }


_YAHOO_MACRO_FIELDS: Dict[str, Tuple[str, str, str]] = {
    "dxy": ("DX-Y.NYB", "dxy_price", "dxy_change_pct"),
    "us10y": ("^TNX", "us10y_yield", "us10y_change_pct"),
    "sp500": ("^GSPC", "sp500_price", "sp500_change_pct"),
    "nasdaq": ("^NDX", "nasdaq_price", "nasdaq_change_pct"),
    "dowjones": ("^DJI", "dowjones_price", "dowjones_change_pct"),
    "vix": ("^VIX", "vix_price", "vix_change_pct"),
    "ibovespa": ("^BVSP", "ibovespa_price", "ibovespa_change_pct"),
    "dax": ("^GDAXI", "dax_price", "dax_change_pct"),
    "ftse": ("^FTSE", "ftse_price", "ftse_change_pct"),
    "nikkei": ("^N225", "nikkei_price", "nikkei_change_pct"),
    "gold": ("GC=F", "gold_price", "gold_change_pct"),
    "silver": ("SI=F", "silver_price", "silver_change_pct"),
    "oil": ("CL=F", "oil_price", "oil_change_pct"),
    "copper": ("HG=F", "copper_price", "copper_change_pct"),
    "rare_earth": ("REMX", "rare_earth_price", "rare_earth_change_pct"),
}


def fetch_macro_snapshot(ttl_seconds: float = 300.0) -> Dict[str, Any]:
    """
    Coleta em paralelo todos os fatores macroeconômicos, bolsas de valores globais
    (S&P 500, Nasdaq 100, Dow Jones, VIX, Ibovespa, DAX, FTSE, Nikkei) e notícias com cache.
    Sempre retorna um dicionário completo e seguro mesmo se alguma fonte externa falhar.
    """
    hit, cached_val = _MACRO_CACHE.get("snapshot", ttl_seconds=ttl_seconds)
    if hit and cached_val is not None:
        return cached_val

    snap: Dict[str, Any] = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "fear_greed_value": None,
        "fear_greed_label": "N/D",
        "news_total": 0,
        "news_positive": 0,
        "news_negative": 0,
        "news_sentiment_score": 0.0,
        "inflation_fed_mentions": 0,
        "inflation_fed_bias": 0.0,
        "war_geopolitics_mentions": 0,
        "climate_energy_mentions": 0,
        "rare_earth_minerals_mentions": 0,
        "top_headlines": [],
    }
    for _, price_key, chg_key in _YAHOO_MACRO_FIELDS.values():
        snap[price_key] = 0.0
        snap[chg_key] = 0.0

    yahoo_fn = _facade_fn("_fetch_yahoo_change", _fetch_yahoo_change)
    fng_fn = _facade_fn("_fetch_fear_and_greed", _fetch_fear_and_greed)

    tasks: Dict[str, Any] = {
        key: (lambda t=ticker: yahoo_fn(t))
        for key, (ticker, _, _) in _YAHOO_MACRO_FIELDS.items()
    }
    tasks["fng"] = lambda: fng_fn()
    tasks["news"] = lambda: news_feed.fetch_live_news(category="all", limit=36)

    succeeded = 0
    failed_sources: List[str] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        future_map = {pool.submit(fn): key for key, fn in tasks.items()}
        for fut in as_completed(future_map):
            key = future_map[fut]
            try:
                res = fut.result()
                if key in _YAHOO_MACRO_FIELDS:
                    _, price_key, chg_key = _YAHOO_MACRO_FIELDS[key]
                    snap[price_key], snap[chg_key] = res
                elif key == "fng":
                    snap["fear_greed_value"], snap["fear_greed_label"] = res
                elif key == "news":
                    items = (res.get("items") or []) if isinstance(res, dict) else []
                    if (isinstance(res, dict) and res.get("stale")) or not items:
                        failed_sources.append(key)
                        continue
                    snap.update(analyze_news_and_inflation(items))
                    snap["top_headlines"] = [
                        {
                            "title": str(it.get("title") or "")[:140],
                            "source": str(it.get("source") or ""),
                            "sentiment": str(it.get("sentiment") or "neutro"),
                            "category": str(it.get("category") or "macro"),
                        }
                        for it in items[:8]
                        if it.get("title")
                    ]
                succeeded += 1
            except Exception as e:
                failed_sources.append(key)
                logger.debug(f"[MACRO] Falha na fonte '{key}': {e}")
                continue

    if succeeded == 0:
        logger.warning("⚠️ [MACRO] Todas as fontes macro falharam; preservando cache anterior se disponível.")
        has_prev, prev_val = _MACRO_CACHE.peek("snapshot")
        if has_prev and prev_val is not None:
            stale_copy = dict(prev_val)
            stale_copy["stale"] = True
            return stale_copy
        snap.update(compute_macro_decision(snap))
        snap["available"] = False
        snap["stale"] = True
        snap["failed_sources"] = failed_sources
        return snap

    snap.update(compute_macro_decision(snap))
    snap["available"] = True
    snap["stale"] = False
    snap["failed_sources"] = failed_sources

    _MACRO_CACHE.set("snapshot", snap)
    return snap
