"""
Motor de Inteligência Intermercados e Política por Ativo (FyNex Quant AI)
=========================================================================
Modela explicitamente como TODOS os mercados se conectam entre si (Dólar DXY,
Juros EUA 10Y, Bolsas Globais, VIX, Ouro, Petróleo, Cobre, Terras Raras, Fear & Greed)
e como fatores **Políticos** (Política Monetária/Fed, Política Fiscal/Eleições,
Tarifas/Guerra Comercial, Regulação/Antitruste e Geopolítica/Guerras) impactam
direcionalmente cada ativo (Ações Exness, Forex, Commodities, Índices e Cripto).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.infra.utils import finite_float as _sf
from core.markets.catalog import MARKET_INSTRUMENTS


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def evaluate_intermarket_and_policy(
    symbol: str,
    macro_snapshot: Optional[Dict[str, Any]],
    *,
    learned_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Calcula a influência combinada de:
    1. Outros mercados conectados (`intermarket_score`: -100..+100)
    2. Política monetária, fiscal, comercial, regulatória e geopolítica (`policy_score`: -100..+100)
    Retorna deltas prontos para os motores de Ações, Forex e Robô Principal, mais drivers explicáveis.
    """
    sym = (symbol or "AAPL/USD").strip().upper()
    inst = MARKET_INSTRUMENTS.get(sym, {})
    category = str(inst.get("category") or ("crypto" if sym.endswith("/USDT") else "forex")).lower()
    sector = str(inst.get("sector") or "").lower()
    base, _, quote = sym.partition("/")

    if not macro_snapshot:
        return {
            "symbol": sym,
            "category": category,
            "sector": sector,
            "intermarket_score": 0.0,
            "policy_score": 0.0,
            "combined_score": 0.0,
            "buy_pts_delta": 0.0,
            "sell_pts_delta": 0.0,
            "confidence_adj": 0.0,
            "regime": "NEUTRO (SEM DADOS MACRO)",
            "drivers": [],
        }

    # --- Variáveis intermercados ---
    dxy = _sf(macro_snapshot.get("dxy_change_pct"), 0.0) or 0.0
    us10y = _sf(macro_snapshot.get("us10y_change_pct"), 0.0) or 0.0
    sp500 = _sf(macro_snapshot.get("sp500_change_pct"), 0.0) or 0.0
    nasdaq = _sf(macro_snapshot.get("nasdaq_change_pct"), 0.0) or 0.0
    dax = _sf(macro_snapshot.get("dax_change_pct"), 0.0) or 0.0
    ftse = _sf(macro_snapshot.get("ftse_change_pct"), 0.0) or 0.0
    nikkei = _sf(macro_snapshot.get("nikkei_change_pct"), 0.0) or 0.0
    ibov = _sf(macro_snapshot.get("ibovespa_change_pct"), 0.0) or 0.0
    vix = _sf(macro_snapshot.get("vix_price"), 0.0) or 0.0
    gold = _sf(macro_snapshot.get("gold_change_pct"), 0.0) or 0.0
    oil = _sf(macro_snapshot.get("oil_change_pct"), 0.0) or 0.0
    copper = _sf(macro_snapshot.get("copper_change_pct"), 0.0) or 0.0
    rare_earth = _sf(macro_snapshot.get("rare_earth_change_pct"), 0.0) or 0.0
    fg = macro_snapshot.get("fear_greed_value")

    # --- Variáveis políticas e geopolíticas ---
    fed_bias = _sf(macro_snapshot.get("inflation_fed_bias"), 0.0) or 0.0
    fed_m = int(macro_snapshot.get("inflation_fed_mentions") or 0)
    trade_bias = _sf(macro_snapshot.get("trade_policy_bias"), 0.0) or 0.0
    trade_m = int(macro_snapshot.get("trade_policy_mentions") or 0)
    fiscal_bias = _sf(macro_snapshot.get("fiscal_politics_bias"), 0.0) or 0.0
    fiscal_m = int(macro_snapshot.get("fiscal_politics_mentions") or 0)
    reg_bias = _sf(macro_snapshot.get("regulatory_policy_bias"), 0.0) or 0.0
    reg_m = int(macro_snapshot.get("regulatory_policy_mentions") or 0)
    war_m = int(macro_snapshot.get("war_geopolitics_mentions") or 0)
    climate_m = int(macro_snapshot.get("climate_energy_mentions") or 0)

    im_score = 0.0
    pol_score = 0.0
    drivers: List[str] = []

    # =========================================================================
    # 1. AÇÕES EUA (CFDs EXNESS)
    # =========================================================================
    if category == "stocks":
        # Bolsas EUA como vento de cauda primário
        if sector in ("tech", "semiconductors", "fintech", "auto_ev"):
            im_score += _clamp(nasdaq * 20.0, -35.0, 35.0)
            im_score += _clamp(sp500 * 12.0, -20.0, 20.0)
            if abs(nasdaq) >= 0.4:
                drivers.append(f"Nasdaq {nasdaq:+.2f}%")
        else:
            im_score += _clamp(sp500 * 24.0, -35.0, 35.0)
            if abs(sp500) >= 0.35:
                drivers.append(f"S&P500 {sp500:+.2f}%")

        # Juros EUA 10Y: inverso para Tech/Growth/EV; moderadamente favorável para bancos tradicionais (JPM)
        if base == "JPM":
            if 0.0 < us10y <= 2.5:
                im_score += 8.0
                drivers.append(f"Juros 10Y {us10y:+.1f}% (spread bancário)")
            elif us10y > 3.5:
                im_score -= 10.0
        else:
            mult_10y = 12.0 if sector in ("tech", "semiconductors", "auto_ev", "fintech") else 7.0
            im_score += _clamp(-us10y * mult_10y, -25.0, 25.0)
            if abs(us10y) >= 0.8:
                drivers.append(f"US10Y {us10y:+.2f}%")

        # VIX (medo em Wall Street)
        if vix >= 30.0:
            im_score -= 30.0 if sector != "consumer" else 12.0
            drivers.append(f"VIX pânico ({vix:.1f})")
        elif vix >= 23.0:
            im_score -= 14.0 if sector != "consumer" else 5.0
            drivers.append(f"VIX alto ({vix:.1f})")
        elif 0.0 < vix <= 15.0:
            im_score += 8.0

        # Conexões setoriais específicas com commodities e dólar
        if sector == "semiconductors":
            im_score += _clamp(rare_earth * 6.0 + copper * 5.0, -15.0, 15.0)
            if abs(rare_earth) >= 1.2:
                drivers.append(f"Terras Raras {rare_earth:+.1f}%")
        elif base == "BA":
            # Petróleo alto pressiona companhias aéreas/Boeing
            if oil >= 2.0:
                im_score -= 12.0
                drivers.append(f"Petróleo {oil:+.1f}% (custo aviação)")
        elif base == "TSLA":
            # Petróleo alto favorece demanda por EVs; cobre/lítio impactam margem
            if oil >= 2.0:
                im_score += 8.0
        elif sector in ("consumer", "tech"):
            # Dólar muito forte reduz lucro internacional de multinacionais EUA
            if abs(dxy) >= 0.4:
                im_score += _clamp(-dxy * 12.0, -10.0, 10.0)

        # --- Política para Ações EUA ---
        if fed_m > 0:
            pol_score += _clamp(fed_bias * 30.0, -30.0, 30.0)
            if abs(fed_bias) >= 0.3:
                drivers.append(f"Política Fed ({'Dovish' if fed_bias > 0 else 'Hawkish'})")
        if trade_m > 0:
            w_trade = 45.0 if sector in ("semiconductors", "tech", "auto_ev", "industrials") else 22.0
            pol_score += _clamp(trade_bias * w_trade, -45.0, 45.0)
            if abs(trade_bias) >= 0.25:
                drivers.append(f"Tarifas/Comércio ({'+' if trade_bias > 0 else '-'})")
        if reg_m > 0 and sector in ("tech", "semiconductors", "fintech", "financials"):
            pol_score += _clamp(reg_bias * 35.0, -35.0, 35.0)
            if abs(reg_bias) >= 0.25:
                drivers.append(f"Regulação/Antitruste ({'+' if reg_bias > 0 else '-'})")
        if fiscal_m > 0:
            pol_score += _clamp(fiscal_bias * 25.0, -25.0, 25.0)
            if abs(fiscal_bias) >= 0.3:
                drivers.append(f"Política Fiscal ({'+' if fiscal_bias > 0 else '-'})")
        if war_m >= 3:
            pol_score -= min(25.0, war_m * 5.0)
            drivers.append(f"Geopolítica ({war_m} alertas)")

    # =========================================================================
    # 2. METAIS PRECIOSOS, ENERGIA & COMMODITIES
    # =========================================================================
    elif category == "commodities":
        # DXY inverso em quase todas as commodities cotadas em USD
        im_score += _clamp(-dxy * 40.0, -35.0, 35.0)
        if abs(dxy) >= 0.2:
            drivers.append(f"DXY {dxy:+.2f}%")

        if base in ("XAU", "XAG"):
            # Ouro/Prata: inverso aos juros reais 10Y + porto seguro em VIX/guerra/crise fiscal
            im_score += _clamp(-us10y * 15.0, -30.0, 30.0)
            if abs(us10y) >= 0.6:
                drivers.append(f"US10Y {us10y:+.2f}%")
            if vix >= 24.0:
                im_score += 18.0
                drivers.append(f"VIX {vix:.1f} (porto seguro)")
            if war_m >= 2:
                pol_score += min(35.0, war_m * 10.0)
                drivers.append(f"Geopolítica +{war_m} (demanda Ouro)")
            if fiscal_m > 0 and fiscal_bias < -0.2:
                pol_score += 20.0
                drivers.append("Risco Fiscal (hedge Ouro)")
            if trade_m > 0 and trade_bias < -0.2:
                pol_score += 18.0
                drivers.append("Tarifas (hedge Ouro)")
            if fed_m > 0:
                pol_score += _clamp(fed_bias * 28.0, -28.0, 28.0)
        elif base in ("OIL", "BRENT", "NATGAS"):
            # Energia: demanda global (S&P/Cobre) + choque geopolítico/OPEP/clima
            im_score += _clamp(sp500 * 14.0 + copper * 10.0, -25.0, 25.0)
            if war_m >= 2:
                pol_score += min(40.0, war_m * 12.0)
                drivers.append(f"Risco Geopolítico/OPEP (+{war_m})")
            if climate_m >= 2:
                pol_score += 15.0
                drivers.append("Alerta Clima/Energia")
            if trade_m > 0:
                pol_score += _clamp(trade_bias * 25.0, -25.0, 25.0)
        else:
            # Cobre, Platina, Terras Raras (metais industriais ligados a ciclo global + comércio China)
            im_score += _clamp(sp500 * 15.0 + nikkei * 8.0 + dax * 8.0, -30.0, 30.0)
            if trade_m > 0:
                pol_score += _clamp(trade_bias * 40.0, -40.0, 40.0)
                if abs(trade_bias) >= 0.25:
                    drivers.append(f"Comércio/Tarifas ({'+' if trade_bias > 0 else '-'})")
            if fiscal_m > 0:
                pol_score += _clamp(fiscal_bias * 20.0, -20.0, 20.0)

    # =========================================================================
    # 3. FOREX (MOEDAS GLOBAIS)
    # =========================================================================
    elif category == "forex":
        if quote == "USD":
            im_score += _clamp(-dxy * 55.0, -45.0, 45.0)
            im_score += _clamp(-us10y * 10.0, -20.0, 20.0)
            if abs(dxy) >= 0.15:
                drivers.append(f"DXY {dxy:+.2f}%")
            if base == "AUD":
                # AUD é moeda-commodity (Ouro + Cobre + Risk-on)
                im_score += _clamp(gold * 12.0 + copper * 12.0 + sp500 * 8.0, -25.0, 25.0)
                if trade_m > 0:
                    pol_score += _clamp(trade_bias * 35.0, -35.0, 35.0)
            elif base == "EUR":
                im_score += _clamp(dax * 12.0, -15.0, 15.0)
            elif base == "GBP":
                im_score += _clamp(ftse * 12.0, -15.0, 15.0)
            if fed_m > 0:
                pol_score += _clamp(fed_bias * 30.0, -30.0, 30.0)
            if war_m >= 3:
                pol_score -= 18.0
        elif base == "USD":
            im_score += _clamp(dxy * 55.0, -45.0, 45.0)
            im_score += _clamp(us10y * 12.0, -25.0, 25.0)
            if abs(dxy) >= 0.15:
                drivers.append(f"DXY {dxy:+.2f}%")
            if quote == "BRL":
                # USD/BRL sobe quando Ibovespa/Commodities caem ou risco fiscal aumenta
                im_score += _clamp(-ibov * 14.0 - copper * 8.0 - oil * 6.0, -25.0, 25.0)
                if abs(ibov) >= 0.5:
                    drivers.append(f"Ibov {ibov:+.2f}%")
                if fiscal_m > 0:
                    pol_score += _clamp(-fiscal_bias * 40.0, -40.0, 40.0)
                    if abs(fiscal_bias) >= 0.25:
                        drivers.append(f"Risco Fiscal BR/EUA ({'↑USD' if fiscal_bias < 0 else '↓USD'})")
            elif quote in ("JPY", "CHF"):
                # JPY e CHF se fortalecem em pânico/guerra (derrubando USD/JPY e USD/CHF)
                if vix >= 25.0:
                    im_score -= 18.0
                    drivers.append(f"VIX {vix:.1f} (porto seguro {quote})")
                if war_m >= 3:
                    pol_score -= 22.0
            if fed_m > 0:
                pol_score += _clamp(-fed_bias * 30.0, -30.0, 30.0)
        elif quote == "BRL":
            im_score += _clamp(-ibov * 14.0 + dax * 10.0, -25.0, 25.0)
            if fiscal_m > 0:
                pol_score += _clamp(-fiscal_bias * 35.0, -35.0, 35.0)

    # =========================================================================
    # 4. ÍNDICES & BOLSAS GLOBAIS
    # =========================================================================
    elif category == "indices":
        global_eq = (sp500 + nasdaq + dax + ftse + nikkei) / 5.0
        if base == "VIX":
            # VIX se move ao contrário das bolsas e sobe com guerra/crise política
            im_score += _clamp(-sp500 * 30.0 - nasdaq * 20.0, -50.0, 50.0)
            pol_score += min(40.0, war_m * 10.0) + _clamp(-fiscal_bias * 25.0 - trade_bias * 25.0, -30.0, 40.0)
        else:
            im_score += _clamp(global_eq * 28.0 - us10y * 10.0 - dxy * 12.0, -50.0, 50.0)
            if vix >= 28.0:
                im_score -= 25.0
                drivers.append(f"VIX elevado ({vix:.1f})")
            if fed_m > 0:
                pol_score += _clamp(fed_bias * 30.0, -30.0, 30.0)
            if trade_m > 0:
                pol_score += _clamp(trade_bias * 30.0, -30.0, 30.0)
            if fiscal_m > 0:
                pol_score += _clamp(fiscal_bias * 25.0, -25.0, 25.0)
            if war_m >= 3:
                pol_score -= min(25.0, war_m * 5.0)

    # =========================================================================
    # 5. CRIPTOMOEDAS (24/7)
    # =========================================================================
    else:
        im_score += _clamp(-dxy * 35.0 - us10y * 12.0 + nasdaq * 18.0, -50.0, 50.0)
        if abs(dxy) >= 0.2:
            drivers.append(f"DXY {dxy:+.2f}%")
        if abs(nasdaq) >= 0.5:
            drivers.append(f"Nasdaq {nasdaq:+.2f}%")
        if vix >= 28.0:
            im_score -= 18.0
        if fg is not None:
            try:
                fg_f = float(fg)
                fg_i = int(fg_f) if (fg_f == fg_f and abs(fg_f) < 1e9) else None
            except (TypeError, ValueError):
                fg_i = None
            if fg_i is not None:
                if fg_i <= 20:
                    im_score -= 10.0
                elif 45 <= fg_i <= 72:
                    im_score += 8.0
        if fed_m > 0:
            pol_score += _clamp(fed_bias * 35.0, -35.0, 35.0)
        if reg_m > 0:
            pol_score += _clamp(reg_bias * 40.0, -40.0, 40.0)
            if abs(reg_bias) >= 0.25:
                drivers.append(f"Regulação Cripto/SEC ({'+' if reg_bias > 0 else '-'})")
        if war_m >= 3:
            pol_score -= 15.0

    # Aplica pesos evoluídos pelo AdaptiveExperienceEngine (quando fornecidos)
    if learned_weights and isinstance(learned_weights, dict):
        im_mult = _clamp(
            (
                float(learned_weights.get("equities_global", 1.0))
                + float(learned_weights.get("rates_us10y", 1.0))
                + float(learned_weights.get("dollar_dxy", 1.0))
                + float(learned_weights.get("volatility_vix", 1.0))
                + float(learned_weights.get("news_commodities", 1.0))
            )
            / 5.0,
            0.50,
            1.60,
        )
        pol_mult = _clamp(float(learned_weights.get("policy_geopolitics", 1.0)), 0.50, 1.60)
        im_score *= im_mult
        pol_score *= pol_mult

    intermarket_score = round(_clamp(im_score, -100.0, 100.0), 1)
    policy_score = round(_clamp(pol_score, -100.0, 100.0), 1)
    combined = round(_clamp(0.65 * intermarket_score + 0.35 * policy_score, -100.0, 100.0), 1)

    # Converte combined (-100..+100) em deltas para os motores de score (-22..+22 pts) e ajuste de confiança
    buy_pts_delta = round(_clamp(combined * 0.22, -22.0, 22.0), 1)
    sell_pts_delta = round(_clamp(-combined * 0.22, -22.0, 22.0), 1)

    if combined >= 30.0:
        regime = "FORTE VENTO A FAVOR"
        conf_adj = -0.02
    elif combined >= 12.0:
        regime = "FAVORÁVEL"
        conf_adj = -0.01
    elif combined > -12.0:
        regime = "NEUTRO"
        conf_adj = 0.0
    elif combined > -35.0:
        regime = "PRESSÃO CONTRÁRIA"
        conf_adj = 0.04
    else:
        regime = "ALERTA SEVERO (INTERMERCADOS/POLÍTICA)"
        conf_adj = 0.08

    return {
        "symbol": sym,
        "category": category,
        "sector": sector,
        "intermarket_score": intermarket_score,
        "policy_score": policy_score,
        "combined_score": combined,
        "buy_pts_delta": buy_pts_delta,
        "sell_pts_delta": sell_pts_delta,
        "confidence_adj": conf_adj,
        "regime": regime,
        "drivers": drivers[:5],
    }
