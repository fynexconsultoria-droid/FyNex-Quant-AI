"""
Dimensionamento Seguro de Lotes MT5 (FyNex Quant AI)
====================================================
Calcula o volume em lotes respeitando `symbol_info()`, risco máximo diário até o
Stop Loss, margem real `order_calc_margin()` e arredondamento estrito para baixo
no `volume_step` (fail-closed em Conta Real).
"""

from __future__ import annotations

import math
from typing import Optional

from core.logging_setup import logger
from core.markets.catalog import MARKET_INSTRUMENTS
from core.markets.xtb_desk import XTBDeskStore


def contract_size_for(symbol: str) -> float:
    inst = MARKET_INSTRUMENTS.get((symbol or "").upper(), {})
    cs = float(inst.get("contract_size", 1.0) or 1.0)
    return cs if (math.isfinite(cs) and cs > 0) else 1.0


def compute_mt5_lots(
    *,
    symbol: str,
    eff_amount_usdt: float,
    current_price: float,
    default_lot: float,
    max_daily_loss_usdt: Optional[float] = None,
    sl_pct: Optional[float] = None,
    side: str = "BUY",
    strict: bool = True,
    approved_lots: Optional[float] = None,
) -> Optional[float]:
    """
    Calcula lotes MT5 usando especificações reais da corretora (`mt5.symbol_info()` e `order_calc_margin()`).
    - Sem alavancagem fixa 10× oculta (dimensiona pelo nocional real / risco até o SL),
      exceto quando `approved_lots` validado pelo `MicroBankrollManager` é informado (ainda sujeito
      a risco máximo diário e margem real `order_calc_margin`).
    - Arredonda para BAIXO no `volume_step` e, em modo `strict=True` (Conta Real),
      **recusa a ordem** (`return None`) se o lote ficar abaixo de `volume_min` (nunca arredonda para cima).
    """
    from core import mt5 as mt5_broker

    inst = MARKET_INSTRUMENTS.get(symbol.upper(), {})
    spec = mt5_broker.get_mt5_symbol_spec(symbol) if hasattr(mt5_broker, "get_mt5_symbol_spec") else None

    if spec and float(spec.get("trade_contract_size") or 0.0) > 0:
        cs = float(spec["trade_contract_size"])
    else:
        cs = contract_size_for(symbol)

    vol_min = float((spec or {}).get("volume_min") or inst.get("min_lot", 0.01) or 0.01)
    vol_max = float((spec or {}).get("volume_max") or 50.0)
    vol_step = float((spec or {}).get("volume_step") or vol_min or 0.01)

    # Converte nocional e margem para USD considerando conta Standard (USD => 1.0) vs Cent (USC => 0.01)
    usd_factor = 1.0
    try:
        if hasattr(mt5_broker, "get_mt5_account_summary") and hasattr(mt5_broker, "currency_to_usd_factor"):
            acct = mt5_broker.get_mt5_account_summary() or {}
            if acct.get("connected") and acct.get("currency"):
                fac = mt5_broker.currency_to_usd_factor(str(acct["currency"]))
                if fac is not None and fac > 0:
                    usd_factor = float(fac)
    except Exception:
        usd_factor = 1.0

    notional_per_lot = XTBDeskStore.calculate_notional_usd(symbol, 1.0, current_price, cs) * usd_factor
    if notional_per_lot <= 0:
        if strict:
            return None
        return round(max(vol_min, float(default_lot)), 4)

    # 1) Limite por exposição nocional (ou lote explicitamente aprovado pelo Micro-Caixa)
    if approved_lots is not None and math.isfinite(float(approved_lots)) and float(approved_lots) > 0:
        raw_lots = float(approved_lots)
    else:
        raw_lots = eff_amount_usdt / max(1e-6, notional_per_lot)

    # 2) Limite adicional por risco máximo em USD até o Stop Loss (protege MAX_DAILY_LOSS_USDT)
    if sl_pct is not None and sl_pct > 0 and max_daily_loss_usdt is not None:
        max_risk_usd = max(1.0, float(max_daily_loss_usdt) * 0.5)
        loss_per_lot = notional_per_lot * float(sl_pct)
        if loss_per_lot > 0:
            raw_lots = min(raw_lots, max_risk_usd / loss_per_lot)

    # 3) Limite pela margem real exigida pela corretora (`order_calc_margin`, convertida para USD)
    if hasattr(mt5_broker, "calc_mt5_margin"):
        margin_1_lot_raw = mt5_broker.calc_mt5_margin(symbol, side, 1.0, current_price)
        if margin_1_lot_raw is not None and margin_1_lot_raw > 0:
            margin_1_lot_usd = float(margin_1_lot_raw) * usd_factor
            if margin_1_lot_usd > 0:
                raw_lots = min(raw_lots, eff_amount_usdt / margin_1_lot_usd)

    # Arredonda SEMPRE para baixo no `volume_step`
    stepped = math.floor((raw_lots + 1e-12) / vol_step) * vol_step
    stepped = round(min(vol_max, 50.0, stepped), 4)
    if stepped < vol_min:
        if strict:
            logger.warning(
                f"   🛡️ [LOTE MT5 RECUSADO] Alocação ${eff_amount_usdt:.2f} em {symbol} gera "
                f"{raw_lots:.5f} lote(s) < mínimo da corretora ({vol_min}). Nunca arredondando para cima em Live."
            )
            return None
        return round(min(vol_max, max(vol_min, float(default_lot))), 4)
    return stepped
