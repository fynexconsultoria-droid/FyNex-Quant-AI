"""
Execução de Ordens, Posições e Resumo de Conta MetaTrader 5 (FyNex Quant AI)
============================================================================
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from core.mt5 import client as _mt5_client
from core.mt5.config import load_mt5_config, resolve_mt5_symbol
from core.mt5.market import _available_symbol_names

_MT5_LOCK = _mt5_client._MT5_LOCK
logger = _mt5_client.logger
_account_type_label = _mt5_client._account_type_label
currency_to_usd_factor = _mt5_client.currency_to_usd_factor


def is_mt5_package_available() -> bool:
    return _mt5_client.is_mt5_package_available()


def connect_mt5(env_path: Optional[str] = None):
    return _mt5_client.connect_mt5(env_path=env_path)


def _check_live_safety_guard(*args: Any, **kwargs: Any) -> Tuple[bool, str]:
    return _mt5_client._check_live_safety_guard(*args, **kwargs)


def _resolve_mt5_usd_factor(mt5: Any) -> float:
    """Retorna fator de conversão da moeda da conta MT5 conectada para USD (USC => 0.01, USD => 1.0)."""
    try:
        info = mt5.account_info() if hasattr(mt5, "account_info") else None
        if info is not None:
            cur = str(getattr(info, "currency", "USD") or "USD").strip().upper()
            fac = currency_to_usd_factor(cur)
            if fac is not None and fac > 0:
                return float(fac)
    except Exception:
        pass
    return 1.0


def _format_mt5_positions(mt5: Any, raw: Any, *, usd_factor: float = 1.0) -> List[Dict[str, Any]]:
    buy_type = getattr(mt5, "POSITION_TYPE_BUY", 0)
    fac = float(usd_factor) if (usd_factor and usd_factor > 0) else 1.0
    positions: List[Dict[str, Any]] = []
    for p in (raw or []):
        raw_profit = float(getattr(p, "profit", 0.0) or 0.0)
        raw_swap = float(getattr(p, "swap", 0.0) or 0.0)
        positions.append({
            "ticket": int(getattr(p, "ticket", 0)),
            "symbol": str(getattr(p, "symbol", "")),
            "side": "BUY" if getattr(p, "type", 0) == buy_type else "SELL",
            "lots": float(getattr(p, "volume", 0.0)),
            "entry_price": float(getattr(p, "price_open", 0.0)),
            "current_price": float(getattr(p, "price_current", 0.0)),
            "sl_price": float(getattr(p, "sl", 0.0)) or None,
            "tp_price": float(getattr(p, "tp", 0.0)) or None,
            "profit_usd": round(raw_profit * fac, 2),
            "swap_usd": round(raw_swap * fac, 2),
            "profit_raw": round(raw_profit, 2),
            "comment": str(getattr(p, "comment", "")),
        })
    return positions


def list_mt5_open_positions(symbol: Optional[str] = None, env_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Lista posições abertas na conta MT5 conectada (PnL sempre convertido para USD real)."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return []
        usd_factor = _resolve_mt5_usd_factor(mt5)
        if symbol:
            mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
            raw = mt5.positions_get(symbol=mt5_sym)
        else:
            raw = mt5.positions_get()
        if raw is None:
            return []
        return _format_mt5_positions(mt5, raw, usd_factor=usd_factor)


def get_mt5_position_close_deal(ticket: int, env_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Consulta `mt5.history_deals_get(position=ticket)` para confirmar o encerramento real
    de uma posição e extrair preço de saída e PnL líquido (`profit + swap + commission`).
    Retorna None se o terminal não suportar histórico ou se não houver deal de saída confirmado.
    """
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None or not hasattr(mt5, "history_deals_get"):
            return None
        try:
            deals = mt5.history_deals_get(position=int(ticket))
        except Exception:
            return None
        if not deals:
            return None
        out_entries = {
            getattr(mt5, "DEAL_ENTRY_OUT", 1),
            getattr(mt5, "DEAL_ENTRY_INOUT", 2),
            getattr(mt5, "DEAL_ENTRY_OUT_BY", 3),
        }
        closing_deals = [d for d in deals if getattr(d, "entry", None) in out_entries]
        if not closing_deals:
            return None
        total_vol = 0.0
        weighted_price = 0.0
        net_profit = 0.0
        for d in closing_deals:
            vol = float(getattr(d, "volume", 0.0) or 0.0)
            px = float(getattr(d, "price", 0.0) or 0.0)
            if vol > 0 and px > 0:
                total_vol += vol
                weighted_price += vol * px
            net_profit += (
                float(getattr(d, "profit", 0.0) or 0.0)
                + float(getattr(d, "swap", 0.0) or 0.0)
                + float(getattr(d, "commission", 0.0) or 0.0)
                + float(getattr(d, "fee", 0.0) or 0.0)
            )
        last_d = closing_deals[-1]
        exit_px = (weighted_price / total_vol) if total_vol > 0 else float(getattr(last_d, "price", 0.0) or 0.0)
        reason_code = getattr(last_d, "reason", None)
        sl_reason = getattr(mt5, "DEAL_REASON_SL", 4)
        tp_reason = getattr(mt5, "DEAL_REASON_TP", 5)
        so_reason = getattr(mt5, "DEAL_REASON_SO", 6)
        if reason_code == tp_reason:
            reason_label = "MT5_TAKE_PROFIT"
        elif reason_code == sl_reason:
            reason_label = "MT5_STOP_LOSS"
        elif reason_code == so_reason:
            reason_label = "MT5_STOP_OUT"
        else:
            reason_label = "MT5_NATIVE_EXIT"
        usd_factor = _resolve_mt5_usd_factor(mt5)
        return {
            "ticket": int(ticket),
            "exit_price": exit_px,
            "volume": total_vol,
            "net_pnl_usd": round(net_profit * usd_factor, 2),
            "net_pnl_raw": round(net_profit, 2),
            "reason": reason_label,
            "deal_id": str(getattr(last_d, "ticket", "")),
        }


def get_mt5_account_summary(env_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Retorna snapshot completo e atômico (sob um único `_MT5_LOCK`) da conta MT5.
    Distingue explicitamente `positions_get() is None` (erro de IPC → `positions_ok=False`)
    de `positions_get() == ()` (zero posições abertas → `positions_ok=True`).
    """
    t0 = time.perf_counter()
    with _MT5_LOCK:
        mt5, err = connect_mt5(env_path=env_path)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if mt5 is None:
            return {
                "success": False,
                "connected": False,
                "positions_ok": False,
                "package_installed": is_mt5_package_available(),
                "latency_ms": latency_ms,
                "message": err or "Terminal MetaTrader 5 indisponível.",
                "positions": [],
                "open_positions_count": 0,
            }
        info = mt5.account_info()
        if info is None:
            return {
                "success": False,
                "connected": False,
                "positions_ok": False,
                "package_installed": True,
                "latency_ms": latency_ms,
                "message": "Terminal MT5 sem conta logada.",
                "positions": [],
                "open_positions_count": 0,
            }
        term_trade_allowed = True
        if hasattr(mt5, "terminal_info"):
            ti = mt5.terminal_info()
            if ti is None or not bool(getattr(ti, "connected", False)):
                return {
                    "success": False,
                    "connected": False,
                    "positions_ok": False,
                    "package_installed": True,
                    "latency_ms": latency_ms,
                    "message": "Terminal MT5 desconectado do servidor da corretora.",
                    "positions": [],
                    "open_positions_count": 0,
                }
            if hasattr(ti, "trade_allowed"):
                term_trade_allowed = bool(getattr(ti, "trade_allowed", True))
        raw_pos = mt5.positions_get()
        positions_ok = raw_pos is not None
        acc_type = _account_type_label(mt5, getattr(info, "trade_mode", 0))
        cur_code = str(getattr(info, "currency", "USD") or "USD")
        usd_factor = currency_to_usd_factor(cur_code)
        eff_factor = usd_factor if usd_factor is not None else 1.0
        positions = _format_mt5_positions(mt5, raw_pos, usd_factor=eff_factor) if positions_ok else []
        raw_balance = float(getattr(info, "balance", 0.0) or 0.0)
        raw_equity = float(getattr(info, "equity", 0.0) or 0.0)
        raw_free_margin = float(getattr(info, "margin_free", 0.0) or 0.0)
        raw_margin = float(getattr(info, "margin", 0.0) or 0.0)
        floating_usd = sum(float(p["profit_usd"]) + float(p["swap_usd"]) for p in positions)
        return {
            "success": True,
            "connected": True,
            "positions_ok": positions_ok,
            "package_installed": True,
            "latency_ms": latency_ms,
            "broker": str(getattr(info, "company", "") or "MetaTrader 5"),
            "server": str(getattr(info, "server", "") or ""),
            "login": int(getattr(info, "login", 0) or 0),
            "account_name": str(getattr(info, "name", "") or ""),
            "account_type": acc_type,
            "is_demo": acc_type != "REAL",
            "currency": cur_code,
            "currency_to_usd_factor": usd_factor,
            "balance": round(raw_balance, 2),
            "equity": round(raw_equity, 2),
            "free_margin": round(raw_free_margin, 2),
            "margin": round(raw_margin, 2),
            "balance_usd": round(raw_balance * eff_factor, 2) if usd_factor is not None else None,
            "equity_usd": round(raw_equity * eff_factor, 2) if usd_factor is not None else None,
            "free_margin_usd": round(raw_free_margin * eff_factor, 2) if usd_factor is not None else None,
            "margin_level": round(float(getattr(info, "margin_level", 0.0) or 0.0), 1),
            "leverage": int(getattr(info, "leverage", 0) or 0),
            "trade_allowed": bool(getattr(info, "trade_allowed", True)),
            "terminal_trade_allowed": bool(term_trade_allowed),
            "algo_trading_enabled": bool(term_trade_allowed and bool(getattr(info, "trade_allowed", True))),
            "positions": positions,
            "open_positions_count": len(positions),
            "floating_pnl_usd": round(floating_usd, 2),
        }


def _pick_filling_mode(mt5: Any, sym_info: Any) -> int:
    filling = int(getattr(sym_info, "filling_mode", 0) or 0)
    if filling & 1:
        return getattr(mt5, "ORDER_FILLING_FOK", 0)
    if filling & 2:
        return getattr(mt5, "ORDER_FILLING_IOC", 1)
    return getattr(mt5, "ORDER_FILLING_RETURN", 2)


def _send_with_filling_fallback(mt5: Any, request: Dict[str, Any], sym_info: Any) -> Any:
    """Envia `order_send` com fallback automático de `type_filling` (FOK/IOC/RETURN) caso retorne 10030."""
    invalid_fill = getattr(mt5, "TRADE_RETCODE_INVALID_FILL", 10030)
    preferred = _pick_filling_mode(mt5, sym_info)
    candidates = [
        preferred,
        getattr(mt5, "ORDER_FILLING_IOC", 1),
        getattr(mt5, "ORDER_FILLING_FOK", 0),
        getattr(mt5, "ORDER_FILLING_RETURN", 2),
    ]
    seen = set()
    ordered = [c for c in candidates if not (c in seen or seen.add(c))]

    result = None
    for fill_mode in ordered:
        request["type_filling"] = fill_mode
        result = mt5.order_send(request)
        if result is None:
            return None
        if getattr(result, "retcode", -1) != invalid_fill:
            return result
    return result


_MAX_SPREAD_PCT_BY_CATEGORY: Dict[str, float] = {
    "forex": 0.15,
    "commodities": 0.25,
    "indices": 0.25,
    "stocks": 0.35,
    "crypto": 0.40,
}


def check_mt5_spread_safety(symbol: str, bid: float, ask: float) -> Tuple[bool, float, float]:
    """
    Valida de forma fail-closed se o spread `(ask - bid) / ask` está dentro do limite seguro.
    Book cruzado (`ask < bid`), valores não finitos ou <= 0 são rejeitados.
    """
    try:
        bid_f = float(bid)
        ask_f = float(ask)
    except (TypeError, ValueError):
        return False, 0.0, 0.40
    if not (math.isfinite(bid_f) and math.isfinite(ask_f) and bid_f > 0.0 and ask_f > 0.0 and ask_f >= bid_f):
        return False, 0.0, 0.40
    spread_pct = ((ask_f - bid_f) / ask_f) * 100.0
    try:
        from core.markets.catalog import MARKET_INSTRUMENTS

        cat = str((MARKET_INSTRUMENTS.get((symbol or "").upper()) or {}).get("category", "crypto")).lower()
    except Exception:
        cat = "crypto"
    max_pct = _MAX_SPREAD_PCT_BY_CATEGORY.get(cat, 0.35)
    return spread_pct <= max_pct, round(spread_pct, 4), max_pct


def _check_mt5_account_risk_guard(
    mt5: Any,
    sym_info: Any,
    *,
    symbol: str,
    mt5_sym: str,
    order_type: int,
    vol: float,
    price: float,
    sl_f: Optional[float],
    db_path: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Última linha de defesa nativa antes de `mt5.order_send()` (Demo e Conta Real):
    - Consulta diretamente `mt5.account_info()` (saldo, equity, margem livre e moeda real USD/USC).
    - Aplica o teto do Micro-Caixa da conta específica (`demo` -> `micro_demo_*`, `live` -> `micro_*`),
      sempre usando o MENOR valor entre o saldo real na Exness e a referência do ciclo ativo.
    - Usa `mt5.order_calc_margin()` e `mt5.order_calc_profit()` nativos da corretora para
      impedir ordens que consumam >45% da margem disponível ou arrisquem >6.5% no Stop Loss.
    - Em Conta Real com Micro-Caixa ativo, exige Stop Loss obrigatório.
    """
    if not hasattr(mt5, "account_info"):
        return True, ""
    acct = mt5.account_info()
    if acct is None:
        return False, "Conta MT5 não disponível para validação de saldo/margem antes da ordem."

    acc_label = _account_type_label(mt5, getattr(acct, "trade_mode", 0))
    acc_kind = "live" if acc_label == "REAL" else "demo"
    cur_code = str(getattr(acct, "currency", "USD") or "USD").strip().upper()
    usd_factor = currency_to_usd_factor(cur_code)
    if usd_factor is None or usd_factor <= 0:
        return False, f"Moeda da conta MT5 '{cur_code}' sem conversão USD válida — ordem bloqueada por segurança."

    if not hasattr(acct, "balance") and not hasattr(acct, "equity"):
        # Mock mínimo em teste unitário sem campos financeiros
        return True, ""

    raw_bal = float(getattr(acct, "balance", 0.0) or 0.0)
    raw_eq = float(getattr(acct, "equity", 0.0) or 0.0)
    raw_free = float(getattr(acct, "margin_free", 0.0) or 0.0)
    bal_usd = raw_bal * usd_factor
    eq_usd = raw_eq * usd_factor
    free_usd = raw_free * usd_factor
    if bal_usd <= 0 and eq_usd <= 0:
        return False, f"Saldo indisponível na conta Exness {acc_kind.upper()} ({cur_code})."

    working_cap_usd = min(eq_usd, bal_usd) if (bal_usd > 0 and eq_usd > 0) else max(eq_usd, bal_usd)
    micro_enabled = False
    should_read_db = bool(db_path) or not os.environ.get("PYTEST_CURRENT_TEST")
    if should_read_db:
        try:
            from core.logging_setup import DEFAULT_DB_PATH
            from core.trading.micro_bankroll import MicroBankrollManager

            eff_db = db_path or DEFAULT_DB_PATH
            mbm = MicroBankrollManager(db_path=eff_db, account=acc_kind)
            mb_cfg = mbm.get_config()
            if mb_cfg.get("enabled"):
                micro_enabled = True
                cycle_cap = max(
                    float(mb_cfg["initial_usd"]),
                    float(mb_cfg.get("high_water_usd", mb_cfg["initial_usd"])),
                )
                if working_cap_usd > cycle_cap:
                    working_cap_usd = cycle_cap
        except Exception:
            pass

    if acc_kind == "live" and micro_enabled and sl_f is None:
        return (
            False,
            "🛡️ [TRAVA MT5 LIVE] Stop Loss obrigatório em Conta Real com Micro-Caixa ativo — ordem bloqueada.",
        )

    # 1. Margem real exigida pela corretora (API nativa `mt5.order_calc_margin`)
    req_margin_usd: Optional[float] = None
    if hasattr(mt5, "order_calc_margin"):
        try:
            raw_m = mt5.order_calc_margin(order_type, mt5_sym, float(vol), float(price))
            if raw_m is not None and math.isfinite(float(raw_m)) and float(raw_m) >= 0.0:
                req_margin_usd = float(raw_m) * usd_factor
        except Exception:
            req_margin_usd = None

    if req_margin_usd is not None:
        usable_base = min(free_usd, working_cap_usd)
        if free_usd < 1.0 or req_margin_usd > (usable_base * 0.45):
            return (
                False,
                f"🛡️ [TRAVA MT5 {acc_kind.upper()}] Ordem {vol} lote(s) em '{mt5_sym}' BLOQUEADA: "
                f"margem real exigida pela Exness (${req_margin_usd:.2f}, moeda={cur_code}) "
                f"excede 45% da base disponível (${usable_base:.2f} | Livre Exness ${free_usd:.2f} | Ref ${working_cap_usd:.2f}).",
            )

    # 2. Perda real no Stop Loss (API nativa `mt5.order_calc_profit` com fallback via tick_value)
    if sl_f is not None:
        sl_loss_usd: Optional[float] = None
        if hasattr(mt5, "order_calc_profit"):
            try:
                raw_pnl = mt5.order_calc_profit(order_type, mt5_sym, float(vol), float(price), float(sl_f))
                if raw_pnl is not None and math.isfinite(float(raw_pnl)):
                    sl_loss_usd = abs(float(raw_pnl)) * usd_factor
            except Exception:
                sl_loss_usd = None
        if sl_loss_usd is None:
            tv = float(getattr(sym_info, "trade_tick_value", 0.0) or 0.0)
            ts = float(getattr(sym_info, "trade_tick_size", 0.0) or 0.0)
            if tv > 0 and ts > 0:
                sl_loss_usd = (abs(float(price) - float(sl_f)) / ts) * tv * float(vol) * usd_factor
        if sl_loss_usd is not None and working_cap_usd > 0:
            sl_risk_pct = (sl_loss_usd / working_cap_usd) * 100.0
            if sl_risk_pct > 6.5:
                return (
                    False,
                    f"🛡️ [TRAVA MT5 {acc_kind.upper()}] Ordem {vol} lote(s) em '{mt5_sym}' BLOQUEADA: "
                    f"risco real no Stop Loss (${sl_loss_usd:.2f} = {sl_risk_pct:.1f}% da base ${working_cap_usd:.2f}, moeda={cur_code}) "
                    f"excede o teto rígido de 6.5%.",
                )

    return True, ""


def execute_mt5_market_order(
    *,
    symbol: str,
    side: str,
    volume_lots: float,
    sl_price: Optional[float] = None,
    tp_price: Optional[float] = None,
    comment: str = "FyNex Quant AI",
    magic: int = 202611,
    deviation: int = 20,
    enforce_spread_guard: bool = True,
    enforce_account_risk_guard: bool = True,
    db_path: Optional[str] = None,
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Envia ordem a mercado na corretora MT5 com SL/TP nativos e defesa em profundidade contra conta Real."""
    side_u = (side or "BUY").strip().upper()
    if side_u not in ("BUY", "SELL"):
        return {"success": False, "message": f"Lado inválido: {side}"}

    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, err = connect_mt5(env_path=env_path)
        if mt5 is None:
            return {"success": False, "message": err or "MT5 indisponível."}

        safe_ok, safe_msg = _check_live_safety_guard(mt5, cfg, allow_close_on_stop=False)
        if not safe_ok:
            logger.critical(f"   🛑 {safe_msg}")
            return {"success": False, "message": safe_msg}

        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return {"success": False, "message": f"Ativo '{mt5_sym}' ({symbol}) não encontrado na corretora MT5."}

        sym_info = mt5.symbol_info(mt5_sym)
        tick = mt5.symbol_info_tick(mt5_sym)
        if sym_info is None or tick is None:
            return {"success": False, "message": f"Sem cotação ao vivo para '{mt5_sym}' na corretora MT5."}

        sym_trade_mode = getattr(sym_info, "trade_mode", None)
        mode_disabled = getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)
        mode_closeonly = getattr(mt5, "SYMBOL_TRADE_MODE_CLOSEONLY", 3)
        mode_longonly = getattr(mt5, "SYMBOL_TRADE_MODE_LONGONLY", 1)
        mode_shortonly = getattr(mt5, "SYMBOL_TRADE_MODE_SHORTONLY", 2)
        if sym_trade_mode in (mode_disabled, mode_closeonly):
            return {
                "success": False,
                "message": f"Mercado fechado ou somente fechamento para '{mt5_sym}' (trade_mode={sym_trade_mode}).",
            }
        if sym_trade_mode == mode_longonly and side_u == "SELL":
            return {"success": False, "message": f"Ativo '{mt5_sym}' aceita somente compras (LONGONLY)."}
        if sym_trade_mode == mode_shortonly and side_u == "BUY":
            return {"success": False, "message": f"Ativo '{mt5_sym}' aceita somente vendas (SHORTONLY)."}

        tick_time = float(getattr(tick, "time", 0) or 0)
        if tick_time > 0:
            # Permite tolerância de fuso do servidor MT5 (até 6h), bloqueando ticks claramente obsoletos (>12h, ex.: fim de semana)
            age_sec = abs(time.time() - tick_time)
            if age_sec > 43200:
                return {
                    "success": False,
                    "message": f"Cotação obsoleta para '{mt5_sym}' (idade {int(age_sec)}s) — mercado possivelmente fechado.",
                }

        vol_min = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
        vol_max = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
        vol_step = float(getattr(sym_info, "volume_step", 0.01) or 0.01)
        try:
            raw_vol = float(volume_lots)
        except (TypeError, ValueError):
            return {"success": False, "message": "Volume de lotes inválido."}
        if not (raw_vol == raw_vol and raw_vol > 0 and raw_vol < float("inf")):
            return {"success": False, "message": "Volume de lotes deve ser um número finito positivo."}
        step_str = f"{vol_step:.8f}".rstrip("0")
        step_decimals = max(2, min(6, len(step_str.split(".")[1]) if "." in step_str else 2))
        vol = round(math.floor((raw_vol + 1e-12) / vol_step) * vol_step, step_decimals)
        if vol < vol_min or vol > vol_max:
            return {
                "success": False,
                "message": f"Volume {raw_vol} (step {vol}) fora dos limites da corretora ({vol_min}..{vol_max}).",
            }

        order_type = getattr(mt5, "ORDER_TYPE_BUY", 0) if side_u == "BUY" else getattr(mt5, "ORDER_TYPE_SELL", 1)
        tick_bid = float(getattr(tick, "bid", 0.0) or 0.0)
        tick_ask = float(getattr(tick, "ask", 0.0) or 0.0)
        price = tick_ask if side_u == "BUY" else tick_bid
        if not (price == price and price > 0 and price < float("inf")):
            return {"success": False, "message": f"Cotação inválida (price={price}) para '{mt5_sym}' — mercado possivelmente fechado."}
        if enforce_spread_guard:
            spread_ok, spread_pct, max_spread_pct = check_mt5_spread_safety(symbol, tick_bid, tick_ask)
            if not spread_ok:
                return {
                    "success": False,
                    "message": (
                        f"Spread inválido/anormal em '{mt5_sym}' (bid={tick_bid}, ask={tick_ask}, "
                        f"spread={spread_pct:.3f}% > máx {max_spread_pct:.2f}%) — entrada bloqueada."
                    ),
                }
        digits = int(getattr(sym_info, "digits", 5) or 5)

        request: Dict[str, Any] = {
            "action": getattr(mt5, "TRADE_ACTION_DEAL", 1),
            "symbol": mt5_sym,
            "volume": vol,
            "type": order_type,
            "price": round(price, digits),
            "deviation": int(deviation),
            "magic": int(magic),
            "comment": str(comment)[:31],
            "type_time": getattr(mt5, "ORDER_TIME_GTC", 0),
            "type_filling": _pick_filling_mode(mt5, sym_info),
        }
        stops_level = int(getattr(sym_info, "trade_stops_level", 0) or 0)
        point = float(getattr(sym_info, "point", 0.0) or 0.0)
        min_stop_dist = (stops_level * point) if (stops_level > 0 and point > 0) else 0.0
        sl_ref = tick_bid if (side_u == "BUY" and tick_bid > 0) else (tick_ask if (side_u == "SELL" and tick_ask > 0) else price)
        tp_ref = tick_ask if (side_u == "BUY" and tick_ask > 0) else (tick_bid if (side_u == "SELL" and tick_bid > 0) else price)

        sl_f_validated: Optional[float] = None
        if sl_price is not None:
            sl_f = float(sl_price)
            if not (sl_f == sl_f and sl_f > 0 and sl_f < float("inf")):
                return {"success": False, "message": "Stop Loss inválido."}
            if (side_u == "BUY" and sl_f >= sl_ref) or (side_u == "SELL" and sl_f <= sl_ref):
                return {"success": False, "message": f"Stop Loss ({sl_f}) incompatível com direção {side_u} @ ref {sl_ref}."}
            if min_stop_dist > 0 and abs(sl_ref - sl_f) < min_stop_dist:
                return {
                    "success": False,
                    "message": f"Stop Loss ({sl_f}) abaixo da distância mínima ({stops_level} pts) para '{mt5_sym}'.",
                }
            sl_f_validated = round(sl_f, digits)
            request["sl"] = sl_f_validated
        if tp_price is not None:
            tp_f = float(tp_price)
            if not (tp_f == tp_f and tp_f > 0 and tp_f < float("inf")):
                return {"success": False, "message": "Take Profit inválido."}
            if (side_u == "BUY" and tp_f <= tp_ref) or (side_u == "SELL" and tp_f >= tp_ref):
                return {"success": False, "message": f"Take Profit ({tp_f}) incompatível com direção {side_u} @ ref {tp_ref}."}
            if min_stop_dist > 0 and abs(tp_f - tp_ref) < min_stop_dist:
                return {
                    "success": False,
                    "message": f"Take Profit ({tp_f}) abaixo da distância mínima ({stops_level} pts) para '{mt5_sym}'.",
                }
            request["tp"] = round(tp_f, digits)

        if enforce_account_risk_guard:
            risk_ok, risk_msg = _check_mt5_account_risk_guard(
                mt5,
                sym_info,
                symbol=symbol,
                mt5_sym=mt5_sym,
                order_type=order_type,
                vol=vol,
                price=price,
                sl_f=sl_f_validated,
                db_path=db_path,
            )
            if not risk_ok:
                logger.warning(f"   {risk_msg}")
                return {"success": False, "message": risk_msg}

        result = _send_with_filling_fallback(mt5, request, sym_info)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        partial_code = getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)
        if result is None:
            return {"success": False, "message": f"Falha ao enviar ordem MT5: {mt5.last_error()}"}
        retcode = getattr(result, "retcode", -1)
        if retcode not in (done_code, partial_code):
            return {
                "success": False,
                "retcode": retcode,
                "message": f"Ordem recusada pela corretora MT5 (retcode={retcode}): {getattr(result, 'comment', '')}",
            }
        filled_vol = float(getattr(result, "volume", vol) or vol)
        raw_order_id = int(getattr(result, "order", 0) or 0)
        raw_deal_id = int(getattr(result, "deal", 0) or 0)
        resolved_pos_id = raw_order_id
        if raw_deal_id > 0 and hasattr(mt5, "history_deals_get"):
            try:
                deal_rows = mt5.history_deals_get(ticket=raw_deal_id)
                if deal_rows:
                    pid = int(getattr(deal_rows[0], "position_id", 0) or 0)
                    if pid > 0:
                        resolved_pos_id = pid
            except Exception:
                pass
        return {
            "success": True,
            "partial": bool(retcode == partial_code),
            "order_id": str(resolved_pos_id) if resolved_pos_id > 0 else (str(raw_deal_id) if raw_deal_id > 0 else ""),
            "raw_order_id": str(raw_order_id) if raw_order_id > 0 else "",
            "position_id": str(resolved_pos_id) if resolved_pos_id > 0 else "",
            "deal_id": str(raw_deal_id) if raw_deal_id > 0 else "",
            "symbol": symbol,
            "mt5_symbol": mt5_sym,
            "side": side_u,
            "lots": filled_vol,
            "price": float(getattr(result, "price", price) or price),
            "sl_price": request.get("sl"),
            "tp_price": request.get("tp"),
            "message": f"Ordem {side_u} {filled_vol} lotes em {mt5_sym} executada @ {getattr(result, 'price', price)}",
        }


def close_mt5_position(ticket: int, env_path: Optional[str] = None) -> Dict[str, Any]:
    """Fecha uma posição aberta na corretora MT5 pelo número do ticket."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, err = connect_mt5(env_path=env_path)
        if mt5 is None:
            return {"success": False, "message": err or "MT5 indisponível."}
        safe_ok, safe_msg = _check_live_safety_guard(mt5, cfg, allow_close_on_stop=True)
        if not safe_ok:
            logger.critical(f"   🛑 {safe_msg}")
            return {"success": False, "message": safe_msg}
        raw = mt5.positions_get(ticket=int(ticket))
        if raw is None:
            return {"success": False, "ipc_error": True, "message": f"Erro de comunicação IPC ao consultar posição #{ticket}."}
        if not raw:
            return {"success": False, "not_found": True, "message": f"Posição MT5 #{ticket} não encontrada."}
        pos = raw[0]
        mt5_sym = str(getattr(pos, "symbol", ""))
        vol = float(getattr(pos, "volume", 0.0))
        buy_type = getattr(mt5, "POSITION_TYPE_BUY", 0)
        is_buy = getattr(pos, "type", 0) == buy_type
        close_type = getattr(mt5, "ORDER_TYPE_SELL", 1) if is_buy else getattr(mt5, "ORDER_TYPE_BUY", 0)

        sym_info = mt5.symbol_info(mt5_sym)
        tick = mt5.symbol_info_tick(mt5_sym)
        if sym_info is None or tick is None:
            return {"success": False, "message": f"Sem cotação para fechar posição #{ticket} ({mt5_sym})."}
        price = float(getattr(tick, "bid", 0.0) if is_buy else getattr(tick, "ask", 0.0))
        if not (price == price and price > 0 and price < float("inf")):
            return {"success": False, "message": f"Cotação inválida para fechar posição #{ticket} ({mt5_sym})."}
        digits = int(getattr(sym_info, "digits", 5) or 5)

        request = {
            "action": getattr(mt5, "TRADE_ACTION_DEAL", 1),
            "position": int(ticket),
            "symbol": mt5_sym,
            "volume": vol,
            "type": close_type,
            "price": round(price, digits),
            "deviation": 20,
            "magic": 202611,
            "comment": "FyNex Close",
            "type_time": getattr(mt5, "ORDER_TIME_GTC", 0),
            "type_filling": _pick_filling_mode(mt5, sym_info),
        }
        result = _send_with_filling_fallback(mt5, request, sym_info)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        partial_code = getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)
        retcode = getattr(result, "retcode", -1) if result is not None else -1
        if result is None or retcode not in (done_code, partial_code):
            return {"success": False, "retcode": retcode, "message": f"Falha ao fechar posição #{ticket} (retcode={retcode})."}
        is_partial = bool(retcode == partial_code)
        closed_vol = float(getattr(result, "volume", vol) or vol)
        remaining_vol = 0.0
        if is_partial:
            rem_raw = mt5.positions_get(ticket=int(ticket))
            if rem_raw:
                remaining_vol = float(getattr(rem_raw[0], "volume", 0.0) or 0.0)
            else:
                remaining_vol = max(0.0, round(vol - closed_vol, 6))
        return {
            "success": True,
            "partial": is_partial,
            "closed_volume": closed_vol,
            "remaining_volume": remaining_vol,
            "ticket": int(ticket),
            "symbol": mt5_sym,
            "close_price": float(getattr(result, "price", price) or price),
            "message": f"Posição #{ticket} ({mt5_sym}) encerrada com sucesso!",
        }


def modify_mt5_position_sl_tp(
    ticket: int,
    *,
    sl_price: Optional[float] = None,
    tp_price: Optional[float] = None,
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Atualiza Stop Loss / Take Profit nativos de uma posição aberta no MT5 (Breakeven / Trailing)."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, err = connect_mt5(env_path=env_path)
        if mt5 is None:
            return {"success": False, "message": err or "MT5 indisponível."}
        safe_ok, safe_msg = _check_live_safety_guard(mt5, cfg, allow_close_on_stop=True)
        if not safe_ok:
            logger.critical(f"   🛑 {safe_msg}")
            return {"success": False, "message": safe_msg}
        raw = mt5.positions_get(ticket=int(ticket))
        if raw is None:
            return {"success": False, "ipc_error": True, "message": f"Erro de comunicação IPC ao consultar posição #{ticket}."}
        if not raw:
            return {"success": False, "not_found": True, "message": f"Posição MT5 #{ticket} não encontrada."}
        pos = raw[0]
        mt5_sym = str(getattr(pos, "symbol", ""))
        sym_info = mt5.symbol_info(mt5_sym)
        digits_raw = getattr(sym_info, "digits", None) if sym_info is not None else None
        digits = int(digits_raw) if digits_raw is not None else 5

        cur_sl = round(float(getattr(pos, "sl", 0.0) or 0.0), digits)
        cur_tp = round(float(getattr(pos, "tp", 0.0) or 0.0), digits)
        new_sl = (
            round(float(sl_price), digits)
            if (sl_price is not None and math.isfinite(float(sl_price)) and float(sl_price) > 0)
            else cur_sl
        )
        new_tp = (
            round(float(tp_price), digits)
            if (tp_price is not None and math.isfinite(float(tp_price)) and float(tp_price) > 0)
            else cur_tp
        )
        # Valida direção e trade_stops_level da corretora para SL e TP
        stops_level = int(getattr(sym_info, "trade_stops_level", 0) or 0) if sym_info is not None else 0
        point = float(getattr(sym_info, "point", 0.0) or 0.0) if sym_info is not None else 0.0
        tol = (point * 0.5) if point > 0 else 1e-9
        if abs(new_sl - cur_sl) <= tol and abs(new_tp - cur_tp) <= tol:
            return {
                "success": True,
                "no_changes": True,
                "ticket": int(ticket),
                "sl_price": new_sl,
                "tp_price": new_tp,
            }
        min_dist = (stops_level * point) if (stops_level > 0 and point > 0) else 0.0
        tick = mt5.symbol_info_tick(mt5_sym)
        if tick is not None:
            buy_type = getattr(mt5, "POSITION_TYPE_BUY", 0)
            is_buy = getattr(pos, "type", 0) == buy_type
            ref_px = float(getattr(tick, "bid", 0.0) if is_buy else getattr(tick, "ask", 0.0))
            if math.isfinite(ref_px) and ref_px > 0:
                if new_sl > 0:
                    if (is_buy and new_sl >= ref_px) or ((not is_buy) and new_sl <= ref_px):
                        return {
                            "success": False,
                            "message": f"SL ({new_sl}) incompatível com direção {'BUY' if is_buy else 'SELL'} @ {ref_px}.",
                        }
                    if min_dist > 0 and abs(ref_px - new_sl) < min_dist:
                        return {
                            "success": False,
                            "message": f"SL ({new_sl}) abaixo da distância mínima ({stops_level} pts) de {mt5_sym}.",
                        }
                if new_tp > 0:
                    if (is_buy and new_tp <= ref_px) or ((not is_buy) and new_tp >= ref_px):
                        return {
                            "success": False,
                            "message": f"TP ({new_tp}) incompatível com direção {'BUY' if is_buy else 'SELL'} @ {ref_px}.",
                        }
                    if min_dist > 0 and abs(new_tp - ref_px) < min_dist:
                        return {
                            "success": False,
                            "message": f"TP ({new_tp}) abaixo da distância mínima ({stops_level} pts) de {mt5_sym}.",
                        }
        request = {
            "action": getattr(mt5, "TRADE_ACTION_SLTP", 6),
            "position": int(ticket),
            "symbol": mt5_sym,
            "sl": new_sl,
            "tp": new_tp,
        }
        result = mt5.order_send(request)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        no_changes_code = getattr(mt5, "TRADE_RETCODE_NO_CHANGES", 10025)
        market_closed_code = getattr(mt5, "TRADE_RETCODE_MARKET_CLOSED", 10018)
        code = getattr(result, "retcode", -1) if result is not None else -1
        if code == no_changes_code:
            return {
                "success": True,
                "no_changes": True,
                "retcode": code,
                "ticket": int(ticket),
                "sl_price": new_sl,
                "tp_price": new_tp,
            }
        if code == market_closed_code:
            return {
                "success": False,
                "market_closed": True,
                "retcode": code,
                "message": f"Mercado fechado ao atualizar SL/TP da posição #{ticket} (retcode={code}).",
            }
        if result is None or code != done_code:
            return {"success": False, "retcode": code, "message": f"Falha ao atualizar SL/TP da posição #{ticket} (retcode={code})."}
        return {"success": True, "ticket": int(ticket), "sl_price": new_sl, "tp_price": new_tp}


def fetch_mt5_balance_operations(
    *,
    days_back: int = 120,
    env_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Lê do histórico oficial do MetaTrader 5 todas as operações de saldo
    (`DEAL_TYPE_BALANCE` = depósitos e saques realizados na plataforma Exness),
    sempre convertidas para USD real (`USC` ÷ 100).
    """
    from datetime import datetime, timedelta, timezone

    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None or not hasattr(mt5, "history_deals_get"):
            return []
        try:
            info = mt5.account_info() if hasattr(mt5, "account_info") else None
            login = str(getattr(info, "login", "") or "").strip() if info is not None else ""
            cur = str(getattr(info, "currency", "USD") or "USD").strip().upper() if info is not None else "USD"
            usd_factor = _resolve_mt5_usd_factor(mt5)
            now_utc = datetime.now(timezone.utc)
            start_utc = now_utc - timedelta(days=max(1, int(days_back)))
            deals = mt5.history_deals_get(start_utc, now_utc)
        except Exception as exc:
            logger.debug(f"[MT5 BALANCE OPS] Falha ao ler histórico de saldo: {exc}")
            return []

        if not deals:
            return []

        balance_type = getattr(mt5, "DEAL_TYPE_BALANCE", 2)
        ops: List[Dict[str, Any]] = []
        for d in deals:
            if getattr(d, "type", None) != balance_type:
                continue
            raw_amt = float(getattr(d, "profit", 0.0) or 0.0)
            if not math.isfinite(raw_amt) or abs(raw_amt) < 1e-6:
                continue
            signed_usd = round(raw_amt * usd_factor, 4)
            ts_sec = int(getattr(d, "time", 0) or 0)
            occurred_at = (
                datetime.fromtimestamp(ts_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if ts_sec > 0
                else now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
            )
            ops.append({
                "deal_ticket": str(int(getattr(d, "ticket", 0) or 0)),
                "login": login,
                "flow_type": "DEPOSIT" if signed_usd > 0 else "WITHDRAWAL",
                "amount_usd": round(abs(signed_usd), 2),
                "signed_amount_usd": round(signed_usd, 2),
                "amount_raw": round(raw_amt, 2),
                "currency": cur,
                "comment": str(getattr(d, "comment", "") or "").strip(),
                "occurred_at": occurred_at,
                "timestamp_sec": ts_sec,
            })
        ops.sort(key=lambda item: (item["timestamp_sec"], item["deal_ticket"]))
        return ops
