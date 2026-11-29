"""
Cliente IPC Thread-Safe para MetaTrader 5 (FyNex Quant AI)
==========================================================
Fornece conexão, teste de credenciais, leitura de saldo/equity/posições,
cotações/candles multi-ativos (Forex, Cripto, Metais, Índices) e execução
de ordens a mercado com Stop Loss e Take Profit nativos na corretora.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from core.infra.cache import TTLCache
from core.mt5.config import load_mt5_config, resolve_mt5_symbol

logger = logging.getLogger("MT5Broker")


def should_route_to_mt5(
    *,
    account_mode: str,
    env_path: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Decide com segurança se uma execução deve ser roteada para a corretora MetaTrader 5:
    - Conta Demo (`paper` / `demo` / `testnet`): exige `broker_provider=mt5`, credenciais salvas,
      `is_demo=True` e `trading_mode=demo` (nunca envia Demo para conta Real).
    - Conta Real (`live`): exige `broker_provider=mt5`, credenciais salvas,
      `is_demo=False` e `trading_mode=live`.
    - Durante `pytest` (sem `env_path` explícito), bloqueia disparo acidental no terminal MT5 local.
    """
    cfg = load_mt5_config(env_path=env_path)
    if env_path is None and os.environ.get("PYTEST_CURRENT_TEST"):
        return False, cfg
    if cfg.get("broker_provider") != "mt5" or not cfg.get("has_credentials"):
        return False, cfg
    acc = (account_mode or "paper").strip().lower()
    if acc == "live":
        ok = (not bool(cfg.get("is_demo"))) and cfg.get("trading_mode") == "live"
        return ok, cfg
    ok = bool(cfg.get("is_demo")) and cfg.get("trading_mode") == "demo"
    return ok, cfg

_MT5_LOCK = threading.Lock()
_MT5_HEALTH_CACHE: TTLCache[str, Dict[str, Any]] = TTLCache(max_size=4, default_ttl=8.0)

_TF_ATTR_MAP: Dict[str, str] = {
    "1m": "TIMEFRAME_M1",
    "3m": "TIMEFRAME_M3",
    "5m": "TIMEFRAME_M5",
    "15m": "TIMEFRAME_M15",
    "30m": "TIMEFRAME_M30",
    "1h": "TIMEFRAME_H1",
    "4h": "TIMEFRAME_H4",
    "1d": "TIMEFRAME_D1",
}


def _import_mt5():
    """Importa `MetaTrader5` sob demanda (Windows-only); retorna None se não instalado."""
    try:
        import MetaTrader5 as mt5  # type: ignore
        return mt5
    except ImportError:
        return None


def is_mt5_package_available() -> bool:
    return _import_mt5() is not None


def _ensure_initialized(
    mt5: Any,
    *,
    login: Optional[int] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
    terminal_path: Optional[str] = None,
) -> tuple[bool, str]:
    kwargs: Dict[str, Any] = {}
    if terminal_path:
        from core.mt5.config import validate_mt5_terminal_path
        try:
            safe_term = validate_mt5_terminal_path(terminal_path)
        except ValueError as e:
            return False, str(e)
        if safe_term:
            kwargs["path"] = safe_term
    if login and password and server:
        kwargs["login"] = int(login)
        kwargs["password"] = str(password)
        kwargs["server"] = str(server)

    ok = mt5.initialize(**kwargs) if kwargs else mt5.initialize()
    if not ok:
        err = mt5.last_error() if hasattr(mt5, "last_error") else ("?", "Falha ao inicializar MT5")
        return False, (
            f"Não foi possível conectar ao terminal MetaTrader 5 ({err}). "
            "Abra o MetaTrader 5 no Windows e verifique Login, Senha e Servidor."
        )
    if login and password and server:
        logged = mt5.login(int(login), password=str(password), server=str(server))
        if not logged:
            err = mt5.last_error() if hasattr(mt5, "last_error") else ("?", "Falha de login")
            return False, f"Login recusado pela corretora MT5 ({err}). Confira número da conta, senha e servidor."
    return True, "OK"


def connect_mt5(
    *,
    login: Optional[int] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
    terminal_path: Optional[str] = None,
    env_path: Optional[str] = None,
) -> tuple[Optional[Any], Optional[str]]:
    """Inicializa e autentica o terminal MT5 usando parâmetros explícitos ou `.env`."""
    mt5 = _import_mt5()
    if mt5 is None:
        return None, "Pacote Python `MetaTrader5` não está instalado. Execute: pip install MetaTrader5"
    cfg = load_mt5_config(env_path=env_path)
    use_login = login if login is not None else (cfg["login"] or None)
    use_pwd = password if password is not None else (cfg["password"] or None)
    use_srv = server if server is not None else (cfg["server"] or None)
    use_path = terminal_path if terminal_path is not None else (cfg["terminal_path"] or None)
    ok, msg = _ensure_initialized(
        mt5,
        login=use_login,
        password=use_pwd,
        server=use_srv,
        terminal_path=use_path,
    )
    if not ok:
        return None, msg
    return mt5, None


def _account_type_label(mt5: Any, trade_mode: Any) -> str:
    demo_const = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
    real_const = getattr(mt5, "ACCOUNT_TRADE_MODE_REAL", 2)
    if trade_mode == real_const:
        return "REAL"
    if trade_mode == demo_const:
        return "DEMO"
    return "CONTEST"


def test_mt5_connection(
    *,
    login: Optional[str] = None,
    password: Optional[str] = None,
    server: Optional[str] = None,
    terminal_path: Optional[str] = None,
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Testa conexão ao vivo com a corretora MetaTrader 5 e retorna dados da conta."""
    t0 = time.perf_counter()
    cfg = load_mt5_config(env_path=env_path)
    login_val = int(login) if (login and str(login).strip().isdigit()) else (cfg["login"] or None)
    pwd_val = (
        password
        if (password and "..." not in password and not password.startswith(("*", "•")))
        else (cfg["password"] or None)
    )
    srv_val = (server or "").strip() or (cfg["server"] or None)
    path_val = (terminal_path or "").strip() or (cfg["terminal_path"] or None)

    with _MT5_LOCK:
        mt5, err = connect_mt5(
            login=login_val,
            password=pwd_val,
            server=srv_val,
            terminal_path=path_val,
            env_path=env_path,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if mt5 is None:
            return {
                "success": False,
                "connected": False,
                "package_installed": is_mt5_package_available(),
                "latency_ms": latency_ms,
                "message": err or "Terminal MetaTrader 5 indisponível.",
            }
        info = mt5.account_info()
        if info is None:
            return {
                "success": False,
                "connected": False,
                "package_installed": True,
                "latency_ms": latency_ms,
                "message": "Terminal MT5 abriu, mas nenhuma conta está logada. Faça login na sua conta Demo ou Real.",
            }
        syms = mt5.symbols_get() or []
        acc_type = _account_type_label(mt5, getattr(info, "trade_mode", 0))
        res = {
            "success": True,
            "connected": True,
            "package_installed": True,
            "latency_ms": latency_ms,
            "broker": str(getattr(info, "company", "") or "MetaTrader 5"),
            "server": str(getattr(info, "server", "") or srv_val or ""),
            "login": int(getattr(info, "login", 0) or 0),
            "account_name": str(getattr(info, "name", "") or ""),
            "account_type": acc_type,
            "is_demo": acc_type != "REAL",
            "currency": str(getattr(info, "currency", "USD") or "USD"),
            "balance": round(float(getattr(info, "balance", 0.0) or 0.0), 2),
            "equity": round(float(getattr(info, "equity", 0.0) or 0.0), 2),
            "free_margin": round(float(getattr(info, "margin_free", 0.0) or 0.0), 2),
            "margin": round(float(getattr(info, "margin", 0.0) or 0.0), 2),
            "margin_level": round(float(getattr(info, "margin_level", 0.0) or 0.0), 1),
            "leverage": int(getattr(info, "leverage", 0) or 0),
            "trade_allowed": bool(getattr(info, "trade_allowed", True)),
            "symbols_count": len(syms),
            "message": (
                f"Conectado à {getattr(info, 'company', 'Corretora MT5')} ({acc_type}) • "
                f"Saldo: {getattr(info, 'currency', 'USD')} {float(getattr(info, 'balance', 0.0)):,.2f} • "
                f"{len(syms)} ativos disponíveis"
            ),
        }
        _MT5_HEALTH_CACHE.set("health", res)
        return res


def get_mt5_health(ttl_seconds: float = 8.0, env_path: Optional[str] = None) -> Dict[str, Any]:
    """Retorna status de saúde MT5 com cache curto para não sobrecarregar o terminal."""
    hit, cached = _MT5_HEALTH_CACHE.get("health", ttl_seconds=ttl_seconds)
    if hit and cached is not None:
        return cached
    cfg = load_mt5_config(env_path=env_path)
    if not cfg["has_credentials"]:
        res = {
            "success": False,
            "connected": False,
            "configured": False,
            "package_installed": is_mt5_package_available(),
            "broker": "MetaTrader 5",
            "message": "Configure sua conta Demo ou Real gratuita do MetaTrader 5 para operar todos os ativos.",
        }
        _MT5_HEALTH_CACHE.set("health", res)
        return res
    res = test_mt5_connection(env_path=env_path)
    res["configured"] = True
    return res


def _available_symbol_names(mt5: Any) -> List[str]:
    syms = mt5.symbols_get() or []
    return [str(getattr(s, "name", "")) for s in syms if getattr(s, "name", "")]


def fetch_mt5_ticker(symbol: str, env_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Busca cotação ao vivo (bid/ask/spread) direto da corretora MT5."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        mt5.symbol_select(mt5_sym, True)
        tick = mt5.symbol_info_tick(mt5_sym)
        if tick is None:
            return None
        bid = float(getattr(tick, "bid", 0.0) or 0.0)
        ask = float(getattr(tick, "ask", 0.0) or 0.0)
        last = float(getattr(tick, "last", 0.0) or 0.0) or ((bid + ask) / 2.0 if bid and ask else bid or ask)
        return {
            "symbol": symbol,
            "mt5_symbol": mt5_sym,
            "bid": bid,
            "ask": ask,
            "price": last,
            "last": last,
            "spread": round(max(0.0, ask - bid), 6),
            "source": "mt5",
        }


def fetch_mt5_candles(
    symbol: str,
    timeframe: str = "1h",
    limit: int = 150,
    env_path: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Busca candles OHLCV direto da corretora MT5 no formato TradingView."""
    cfg = load_mt5_config(env_path=env_path)
    tf_attr = _TF_ATTR_MAP.get((timeframe or "1h").lower(), "TIMEFRAME_H1")
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return None
        tf_const = getattr(mt5, tf_attr, None)
        if tf_const is None:
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        mt5.symbol_select(mt5_sym, True)
        rates = mt5.copy_rates_from_pos(mt5_sym, tf_const, 0, max(10, min(int(limit), 1000)))
        if rates is None or len(rates) == 0:
            return None
        out: List[Dict[str, Any]] = []
        for r in rates:
            out.append({
                "time": int(r["time"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["tick_volume"] if "tick_volume" in r.dtype.names else 0.0)
                if hasattr(r, "dtype") and r.dtype.names
                else float(r.get("tick_volume", 0.0) if isinstance(r, dict) else 0.0),
            })
        return out


def list_mt5_open_positions(symbol: Optional[str] = None, env_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Lista posições abertas na conta MT5 conectada."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return []
        if symbol:
            mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
            raw = mt5.positions_get(symbol=mt5_sym) or []
        else:
            raw = mt5.positions_get() or []
        buy_type = getattr(mt5, "POSITION_TYPE_BUY", 0)
        positions: List[Dict[str, Any]] = []
        for p in raw:
            positions.append({
                "ticket": int(getattr(p, "ticket", 0)),
                "symbol": str(getattr(p, "symbol", "")),
                "side": "BUY" if getattr(p, "type", 0) == buy_type else "SELL",
                "lots": float(getattr(p, "volume", 0.0)),
                "entry_price": float(getattr(p, "price_open", 0.0)),
                "current_price": float(getattr(p, "price_current", 0.0)),
                "sl_price": float(getattr(p, "sl", 0.0)) or None,
                "tp_price": float(getattr(p, "tp", 0.0)) or None,
                "profit_usd": round(float(getattr(p, "profit", 0.0)), 2),
                "swap_usd": round(float(getattr(p, "swap", 0.0)), 2),
                "comment": str(getattr(p, "comment", "")),
            })
        return positions


def get_mt5_account_summary(env_path: Optional[str] = None) -> Dict[str, Any]:
    """Retorna snapshot completo da conta MT5 (saldo, equity, margem e posições abertas)."""
    conn_info = test_mt5_connection(env_path=env_path)
    if not conn_info.get("success"):
        return {**conn_info, "positions": []}
    positions = list_mt5_open_positions(env_path=env_path)
    return {**conn_info, "positions": positions, "open_positions_count": len(positions)}


def _pick_filling_mode(mt5: Any, sym_info: Any) -> int:
    filling = int(getattr(sym_info, "filling_mode", 0) or 0)
    if filling & 1:
        return getattr(mt5, "ORDER_FILLING_FOK", 0)
    if filling & 2:
        return getattr(mt5, "ORDER_FILLING_IOC", 1)
    return getattr(mt5, "ORDER_FILLING_RETURN", 2)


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
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Envia ordem a mercado na corretora MT5 com SL/TP nativos (Forex, Cripto, Metais, Índices)."""
    side_u = (side or "BUY").strip().upper()
    if side_u not in ("BUY", "SELL"):
        return {"success": False, "message": f"Lado inválido: {side}"}

    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, err = connect_mt5(env_path=env_path)
        if mt5 is None:
            return {"success": False, "message": err or "MT5 indisponível."}

        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return {"success": False, "message": f"Ativo '{mt5_sym}' ({symbol}) não encontrado na corretora MT5."}

        sym_info = mt5.symbol_info(mt5_sym)
        tick = mt5.symbol_info_tick(mt5_sym)
        if sym_info is None or tick is None:
            return {"success": False, "message": f"Sem cotação ao vivo para '{mt5_sym}' na corretora MT5."}

        vol_min = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
        vol_max = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
        vol_step = float(getattr(sym_info, "volume_step", 0.01) or 0.01)
        try:
            raw_vol = float(volume_lots)
        except (TypeError, ValueError):
            return {"success": False, "message": "Volume de lotes inválido."}
        if not (raw_vol == raw_vol and raw_vol > 0 and raw_vol < float("inf")):
            return {"success": False, "message": "Volume de lotes deve ser um número finito positivo."}
        if raw_vol < vol_min or raw_vol > vol_max:
            return {
                "success": False,
                "message": f"Volume {raw_vol} fora dos limites da corretora ({vol_min}..{vol_max}).",
            }
        vol = round(round(raw_vol / vol_step) * vol_step, 4)

        order_type = getattr(mt5, "ORDER_TYPE_BUY", 0) if side_u == "BUY" else getattr(mt5, "ORDER_TYPE_SELL", 1)
        price = float(getattr(tick, "ask", 0.0) if side_u == "BUY" else getattr(tick, "bid", 0.0))
        if not (price == price and price > 0 and price < float("inf")):
            return {"success": False, "message": f"Cotação inválida (price={price}) para '{mt5_sym}' — mercado possivelmente fechado."}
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
        if sl_price is not None:
            sl_f = float(sl_price)
            if not (sl_f == sl_f and sl_f > 0 and sl_f < float("inf")):
                return {"success": False, "message": "Stop Loss inválido."}
            if (side_u == "BUY" and sl_f >= price) or (side_u == "SELL" and sl_f <= price):
                return {"success": False, "message": f"Stop Loss ({sl_f}) incompatível com direção {side_u} @ {price}."}
            request["sl"] = round(sl_f, digits)
        if tp_price is not None:
            tp_f = float(tp_price)
            if not (tp_f == tp_f and tp_f > 0 and tp_f < float("inf")):
                return {"success": False, "message": "Take Profit inválido."}
            if (side_u == "BUY" and tp_f <= price) or (side_u == "SELL" and tp_f >= price):
                return {"success": False, "message": f"Take Profit ({tp_f}) incompatível com direção {side_u} @ {price}."}
            request["tp"] = round(tp_f, digits)

        result = mt5.order_send(request)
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
        return {
            "success": True,
            "partial": bool(retcode == partial_code),
            "order_id": str(getattr(result, "order", "")),
            "deal_id": str(getattr(result, "deal", "")),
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
    with _MT5_LOCK:
        mt5, err = connect_mt5(env_path=env_path)
        if mt5 is None:
            return {"success": False, "message": err or "MT5 indisponível."}
        raw = mt5.positions_get(ticket=int(ticket))
        if not raw:
            return {"success": False, "message": f"Posição MT5 #{ticket} não encontrada."}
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
        result = mt5.order_send(request)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        partial_code = getattr(mt5, "TRADE_RETCODE_DONE_PARTIAL", 10010)
        retcode = getattr(result, "retcode", -1) if result is not None else -1
        if result is None or retcode not in (done_code, partial_code):
            return {"success": False, "retcode": retcode, "message": f"Falha ao fechar posição #{ticket} (retcode={retcode})."}
        return {
            "success": True,
            "partial": bool(retcode == partial_code),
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
    with _MT5_LOCK:
        mt5, err = connect_mt5(env_path=env_path)
        if mt5 is None:
            return {"success": False, "message": err or "MT5 indisponível."}
        raw = mt5.positions_get(ticket=int(ticket))
        if not raw:
            return {"success": False, "message": f"Posição MT5 #{ticket} não encontrada."}
        pos = raw[0]
        mt5_sym = str(getattr(pos, "symbol", ""))
        sym_info = mt5.symbol_info(mt5_sym)
        digits = int(getattr(sym_info, "digits", 5) or 5) if sym_info is not None else 5

        new_sl = round(float(sl_price), digits) if (sl_price is not None and float(sl_price) > 0) else float(getattr(pos, "sl", 0.0) or 0.0)
        new_tp = round(float(tp_price), digits) if (tp_price is not None and float(tp_price) > 0) else float(getattr(pos, "tp", 0.0) or 0.0)
        request = {
            "action": getattr(mt5, "TRADE_ACTION_SLTP", 6),
            "position": int(ticket),
            "symbol": mt5_sym,
            "sl": new_sl,
            "tp": new_tp,
        }
        result = mt5.order_send(request)
        done_code = getattr(mt5, "TRADE_RETCODE_DONE", 10009)
        if result is None or getattr(result, "retcode", -1) != done_code:
            code = getattr(result, "retcode", -1) if result is not None else -1
            return {"success": False, "retcode": code, "message": f"Falha ao atualizar SL/TP da posição #{ticket} (retcode={code})."}
        return {"success": True, "ticket": int(ticket), "sl_price": new_sl, "tp_price": new_tp}
