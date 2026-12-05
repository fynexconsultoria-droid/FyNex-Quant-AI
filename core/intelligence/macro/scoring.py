"""
Scoring Macroeconômico e Dossiê Pré-Ordem Live (FyNex Quant AI)
===============================================================
Calcula o score composto (-100..+100), regime de bolsas globais e o dossiê
obrigatório de inteligência pré-ordem para a Conta Real.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from core import news_feed

_SYMBOL_NEWS_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "BTC": ("bitcoin", "btc", "etf", "crypto", "cripto"),
    "ETH": ("ethereum", "eth", "ether", "etf", "crypto", "cripto"),
    "SOL": ("solana", "sol", "crypto", "cripto"),
    "BNB": ("binance", "bnb", "crypto", "cripto"),
    "XRP": ("xrp", "ripple", "sec", "crypto", "cripto"),
}


def compute_macro_decision(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calcula o score macro composto (-100 a +100), o regime e o ajuste de confiança
    aplicado ao limiar de entrada da IA:
    - Dólar (DXY) em queda + Juros EUA 10Y em queda + S&P500 em alta + Notícias/Fed positivos -> RISK-ON
    - Dólar disparando + Juros EUA 10Y subindo + Inflação/Notícias negativas -> RISK-OFF (proteção)
    """
    score = 0.0
    drivers: List[str] = []

    dxy_chg = float(snapshot.get("dxy_change_pct") or 0.0)
    score += max(-25.0, min(25.0, -dxy_chg * 35.0))
    if abs(dxy_chg) >= 0.15:
        drivers.append(f"Dólar (DXY) {dxy_chg:+.2f}%")

    us10y_chg = float(snapshot.get("us10y_change_pct") or 0.0)
    score += max(-25.0, min(25.0, -us10y_chg * 10.0))
    if abs(us10y_chg) >= 0.5:
        drivers.append(f"Juros EUA 10Y {us10y_chg:+.2f}%")

    sp_chg = float(snapshot.get("sp500_change_pct") or 0.0)
    score += max(-15.0, min(15.0, sp_chg * 12.0))
    if abs(sp_chg) >= 0.3:
        drivers.append(f"S&P 500 {sp_chg:+.2f}%")

    ndx_chg = float(snapshot.get("nasdaq_change_pct") or 0.0)
    dji_chg = float(snapshot.get("dowjones_change_pct") or 0.0)
    dax_chg = float(snapshot.get("dax_change_pct") or 0.0)
    ftse_chg = float(snapshot.get("ftse_change_pct") or 0.0)
    nikkei_chg = float(snapshot.get("nikkei_change_pct") or 0.0)
    ibov_chg = float(snapshot.get("ibovespa_change_pct") or 0.0)
    vix_val = float(snapshot.get("vix_price") or 0.0)
    vix_chg = float(snapshot.get("vix_change_pct") or 0.0)

    if abs(ndx_chg) >= 0.25:
        score += max(-12.0, min(12.0, ndx_chg * 7.5))
        if abs(ndx_chg) >= 0.6:
            drivers.append(f"Nasdaq 100 {ndx_chg:+.2f}%")

    eq_changes: List[float] = []
    for price_k, chg_v in (
        ("sp500_price", sp_chg),
        ("nasdaq_price", ndx_chg),
        ("dowjones_price", dji_chg),
        ("dax_price", dax_chg),
        ("ftse_price", ftse_chg),
        ("nikkei_price", nikkei_chg),
        ("ibovespa_price", ibov_chg),
    ):
        if float(snapshot.get(price_k) or 0.0) > 0 or abs(chg_v) > 1e-6:
            eq_changes.append(chg_v)
    equities_avg_chg = (sum(eq_changes) / len(eq_changes)) if eq_changes else sp_chg
    if len(eq_changes) >= 2:
        score += max(-8.0, min(8.0, equities_avg_chg * 5.0))

    if vix_val >= 30.0:
        score -= 18.0
        drivers.append(f"VIX em pânico ({vix_val:.1f})")
    elif vix_val >= 23.0:
        score -= 9.0
        drivers.append(f"VIX elevado ({vix_val:.1f})")
    elif 0.0 < vix_val <= 15.0:
        score += 4.0
    if vix_chg >= 10.0:
        score -= min(10.0, vix_chg * 0.5)
        drivers.append(f"Disparada VIX ({vix_chg:+.1f}%)")

    if vix_val >= 28.0 or equities_avg_chg <= -1.2 or (sp_chg <= -1.2 and ndx_chg <= -1.5):
        equities_regime = "BOLSAS EM QUEDA / ESTRESSE"
    elif equities_avg_chg >= 0.5 and (vix_val == 0.0 or vix_val < 22.0):
        equities_regime = "BOLSAS EM ALTA (RISK-ON)"
    else:
        equities_regime = "BOLSAS MISTAS / ESTÁVEIS"

    news_score = float(snapshot.get("news_sentiment_score") or 0.0)
    score += max(-20.0, min(20.0, news_score * 30.0))

    inf_bias = float(snapshot.get("inflation_fed_bias") or 0.0)
    score += max(-15.0, min(15.0, inf_bias * 20.0))
    if snapshot.get("inflation_fed_mentions", 0) > 0:
        drivers.append(f"Fed/Inflação ({inf_bias:+.2f})")

    oil_chg = float(snapshot.get("oil_change_pct") or 0.0)
    if oil_chg >= 2.5:
        score -= min(12.0, (oil_chg - 1.5) * 3.0)
        drivers.append(f"Choque Petróleo ({oil_chg:+.1f}%)")
    elif oil_chg <= -2.5:
        score += 4.0

    re_chg = float(snapshot.get("rare_earth_change_pct") or 0.0)
    if abs(re_chg) >= 1.0:
        score += max(-6.0, min(6.0, re_chg * 2.0))

    war_m = int(snapshot.get("war_geopolitics_mentions") or 0)
    if war_m >= 3:
        score -= min(12.0, war_m * 2.5)
        drivers.append(f"Alerta Geopolítico ({war_m} notícias)")

    pol_score = float(snapshot.get("political_risk_score") or 0.0)
    if abs(pol_score) >= 10.0:
        score += max(-15.0, min(15.0, pol_score * 0.20))
        pol_label = "Política pró-mercado" if pol_score > 0 else "Risco Político/Tarifário"
        drivers.append(f"{pol_label} ({pol_score:+.0f})")

    fg = snapshot.get("fear_greed_value")
    if fg is not None:
        try:
            fg_f = float(fg)
            fg_int = int(fg_f) if (fg_f == fg_f and abs(fg_f) < 1e9) else None
        except (TypeError, ValueError):
            fg_int = None
        if fg_int is not None:
            if fg_int <= 22:
                score -= 8.0
                drivers.append(f"Medo Extremo ({fg_int})")
            elif fg_int >= 82:
                score -= 6.0
                drivers.append(f"Ganância Extrema ({fg_int})")
            elif 45 <= fg_int <= 70:
                score += 5.0

    macro_score = round(max(-100.0, min(100.0, score)), 1)

    if macro_score >= 20.0:
        regime = "RISK-ON FAVORÁVEL"
        badge = "🟢"
        adj = -0.02
        desc = "Ambiente macro favorável (Dólar/Juros/Notícias apoiando entradas)."
    elif macro_score > -20.0:
        regime = "MACRO NEUTRO"
        badge = "⚖️"
        adj = 0.0
        desc = "Cenário macro equilibrado; decisão guiada pela calibração da IA."
    elif macro_score > -50.0:
        regime = "CAUTELA MACRO"
        badge = "🟡"
        adj = 0.04
        desc = "Pressão de Dólar, juros EUA ou notícias; exigência de entrada elevada (+4%)."
    else:
        regime = "RISK-OFF SEVERO"
        badge = "🔴"
        adj = 0.08
        desc = "Forte aversão a risco (Dólar/Juros/Inflação adversos); filtro endurecido (+8%)."

    return {
        "macro_score": macro_score,
        "regime": regime,
        "badge": badge,
        "confidence_adjustment": adj,
        "description": desc,
        "drivers": drivers[:6],
        "equities_avg_change_pct": round(equities_avg_chg, 2),
        "equities_regime": equities_regime,
    }


def _resolve_macro_fetcher():
    mod = sys.modules.get("core.macro_intelligence")
    if mod is not None and hasattr(mod, "fetch_macro_snapshot"):
        return mod.fetch_macro_snapshot, getattr(mod, "get_cached_macro_snapshot", None)
    from core.intelligence.macro.providers import fetch_macro_snapshot, get_cached_macro_snapshot

    return fetch_macro_snapshot, get_cached_macro_snapshot


def build_live_pre_order_intelligence(
    symbol: str,
    *,
    side: str = "BUY",
    macro_snapshot: Optional[Dict[str, Any]] = None,
    refresh_ttl_seconds: float = 60.0,
) -> Dict[str, Any]:
    """
    Pesquisa obrigatória de informações relevantes ANTES de iniciar qualquer ordem na Conta Real.
    """
    sym = str(symbol or "BTC/USDT").strip().upper()
    base_asset = sym.split("/")[0] if "/" in sym else sym

    snap: Dict[str, Any]
    if macro_snapshot is not None:
        snap = dict(macro_snapshot)
    else:
        fetch_fn, cached_fn = _resolve_macro_fetcher()
        try:
            snap = fetch_fn(ttl_seconds=refresh_ttl_seconds)
        except Exception:
            snap = (cached_fn() if cached_fn else None) or {}

    if "macro_score" not in snap or "equities_regime" not in snap:
        snap.update(compute_macro_decision(snap))

    headlines = list(snap.get("top_headlines") or [])
    if not headlines:
        try:
            news_res = news_feed.fetch_live_news(category="all", limit=20)
            items = (news_res.get("items") or []) if isinstance(news_res, dict) else []
            headlines = [
                {
                    "title": str(it.get("title") or "")[:140],
                    "source": str(it.get("source") or ""),
                    "sentiment": str(it.get("sentiment") or "neutro"),
                    "category": str(it.get("category") or "macro"),
                }
                for it in items[:12]
                if it.get("title")
            ]
        except Exception:
            headlines = []

    kws = _SYMBOL_NEWS_KEYWORDS.get(base_asset, (base_asset.lower(), "mercado", "fed", "bolsa"))
    asset_headlines = [
        h for h in headlines
        if any(k in f"{h.get('title', '')} {h.get('category', '')}".lower() for k in kws)
    ]
    selected_headlines = (asset_headlines[:3] + [h for h in headlines if h not in asset_headlines][:2])[:4]

    sp_chg = float(snap.get("sp500_change_pct") or 0.0)
    ndx_chg = float(snap.get("nasdaq_change_pct") or 0.0)
    dji_chg = float(snap.get("dowjones_change_pct") or 0.0)
    vix_val = float(snap.get("vix_price") or 0.0)
    vix_chg = float(snap.get("vix_change_pct") or 0.0)
    ibov_chg = float(snap.get("ibovespa_change_pct") or 0.0)
    dax_chg = float(snap.get("dax_change_pct") or 0.0)
    dxy_chg = float(snap.get("dxy_change_pct") or 0.0)
    us10y_val = float(snap.get("us10y_yield") or 0.0)
    macro_score = float(snap.get("macro_score") or 0.0)
    regime = str(snap.get("regime") or "MACRO NEUTRO")
    eq_regime = str(snap.get("equities_regime") or "BOLSAS MISTAS / ESTÁVEIS")
    war_m = int(snap.get("war_geopolitics_mentions") or 0)
    neg_headlines = sum(1 for h in selected_headlines if h.get("sentiment") == "negativo")

    risk_flags: List[str] = []
    block_flags: List[str] = []
    side_u = str(side or "BUY").strip().upper()
    # P1-16: Em pânico/risk-off, JPY e CHF valorizam (derrubando USD/JPY e USD/CHF).
    # Logo BUY USD/JPY e BUY USD/CHF são trades RISK-ON, não defensivos!
    is_defensive_asset = (
        sym in ("XAU/USD", "XAG/USD", "USD/BRL")
        if side_u == "BUY"
        else sym in ("XAU/USD", "XAG/USD", "USD/JPY", "USD/CHF", "USD/BRL")
    )

    # Pânico extremo de volatilidade (VIX >= 32) afeta liquidez/spreads em ambas as direções
    if vix_val >= 32.0:
        block_flags.append(f"VIX em pânico extremo ({vix_val:.1f})")
    elif vix_val >= 24.0:
        risk_flags.append(f"VIX elevado ({vix_val:.1f}, {vix_chg:+.1f}%)")

    if side_u == "SELL":
        # A-15: Em ordens SELL, forte rali RISK-ON das bolsas atua CONTRA a venda
        if macro_score >= 45.0:
            block_flags.append(f"Regime RISK-ON forte contra venda ({regime}, score {macro_score:+.1f})")
        elif macro_score >= 25.0:
            risk_flags.append(f"Ambiente pró-risco contra venda (score {macro_score:+.1f})")
        if sp_chg >= 2.2 or (sp_chg >= 1.5 and ndx_chg >= 2.0):
            block_flags.append(f"Rali forte em Wall Street contra venda (S&P {sp_chg:+.2f}%, Nasdaq {ndx_chg:+.2f}%)")
        elif sp_chg >= 1.0 or ndx_chg >= 1.3:
            risk_flags.append(f"Pressão compradora nas bolsas EUA (S&P {sp_chg:+.2f}%, Nasdaq {ndx_chg:+.2f}%)")
        if dxy_chg <= -0.65 and not is_defensive_asset:
            risk_flags.append(f"Dólar DXY em queda forte ({dxy_chg:+.2f}%) apoiando ativos de risco")
    else:
        if not is_defensive_asset:
            if regime.upper() == "RISK-OFF SEVERO" or macro_score <= -45.0:
                block_flags.append(f"Regime macro adverso ({regime}, score {macro_score:+.1f})")
            if sp_chg <= -2.5 or (sp_chg <= -1.8 and ndx_chg <= -2.2):
                block_flags.append(f"Queda severa em Wall Street (S&P {sp_chg:+.2f}%, Nasdaq {ndx_chg:+.2f}%)")
            elif sp_chg <= -1.0 or ndx_chg <= -1.3:
                risk_flags.append(f"Pressão nas bolsas EUA (S&P {sp_chg:+.2f}%, Nasdaq {ndx_chg:+.2f}%)")
            if dxy_chg >= 0.65:
                risk_flags.append(f"Dólar DXY em alta forte ({dxy_chg:+.2f}%)")
        if war_m >= 3 and not is_defensive_asset:
            risk_flags.append(f"Tensão geopolítica em destaque ({war_m} manchetes)")
        if neg_headlines >= 3 and not is_defensive_asset:
            risk_flags.append(f"Fluxo de notícias predominantemente negativo ({neg_headlines}/{len(selected_headlines)})")

    if block_flags:
        verdict = "BLOQUEADO_RISCO"
        verdict_badge = "🔴 ALERTA / RISCO ELEVADO"
    elif risk_flags or (side_u == "BUY" and not is_defensive_asset and regime.upper() == "CAUTELA MACRO"):
        verdict = "CAUTELA"
        verdict_badge = "🟡 CAUTELA (REVISAR)"
    else:
        verdict = "FAVORAVEL"
        verdict_badge = "🟢 FAVORÁVEL"

    eq_parts = []
    if float(snap.get("sp500_price") or 0.0) > 0 or abs(sp_chg) > 1e-6:
        eq_parts.append(f"S&P 500 {sp_chg:+.2f}%")
    if float(snap.get("nasdaq_price") or 0.0) > 0 or abs(ndx_chg) > 1e-6:
        eq_parts.append(f"Nasdaq {ndx_chg:+.2f}%")
    if vix_val > 0:
        eq_parts.append(f"VIX {vix_val:.1f}")
    if float(snap.get("ibovespa_price") or 0.0) > 0 or abs(ibov_chg) > 1e-6:
        eq_parts.append(f"Ibov {ibov_chg:+.2f}%")
    if float(snap.get("dax_price") or 0.0) > 0 or abs(dax_chg) > 1e-6:
        eq_parts.append(f"DAX {dax_chg:+.2f}%")

    equities_line = " | ".join(eq_parts) if eq_parts else "Bolsas sem variação relevante registrada"
    macro_line = (
        f"Macro: {regime} ({macro_score:+.1f}) | DXY {dxy_chg:+.2f}%"
        + (f" | US10Y {us10y_val:.2f}%" if us10y_val > 0 else "")
    )
    top_headline_text = selected_headlines[0]["title"] if selected_headlines else ""

    return {
        "symbol": sym,
        "side": str(side or "BUY").upper(),
        "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "verdict": verdict,
        "verdict_badge": verdict_badge,
        "allow_live_proposal": verdict != "BLOQUEADO_RISCO",
        "macro_regime": regime,
        "macro_score": macro_score,
        "equities_regime": eq_regime,
        "equities": {
            "sp500_price": float(snap.get("sp500_price") or 0.0),
            "sp500_change_pct": sp_chg,
            "nasdaq_price": float(snap.get("nasdaq_price") or 0.0),
            "nasdaq_change_pct": ndx_chg,
            "dowjones_price": float(snap.get("dowjones_price") or 0.0),
            "dowjones_change_pct": dji_chg,
            "vix_price": vix_val,
            "vix_change_pct": vix_chg,
            "ibovespa_price": float(snap.get("ibovespa_price") or 0.0),
            "ibovespa_change_pct": ibov_chg,
            "dax_price": float(snap.get("dax_price") or 0.0),
            "dax_change_pct": dax_chg,
            "ftse_change_pct": float(snap.get("ftse_change_pct") or 0.0),
            "nikkei_change_pct": float(snap.get("nikkei_change_pct") or 0.0),
        },
        "macro": {
            "dxy_change_pct": dxy_chg,
            "us10y_yield": us10y_val,
            "fear_greed_value": snap.get("fear_greed_value"),
            "news_sentiment_score": float(snap.get("news_sentiment_score") or 0.0),
        },
        "risk_flags": block_flags + risk_flags,
        "headlines": selected_headlines,
        "top_headline": top_headline_text,
        "equities_line": equities_line,
        "macro_line": macro_line,
        "briefing_summary": f"{verdict_badge} • {equities_line} • {macro_line}",
    }
