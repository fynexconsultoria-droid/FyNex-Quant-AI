"""
Cliente IPC Thread-Safe para MetaTrader 5 (FyNex Quant AI)
==========================================================
Fornece conexão, teste de credenciais, leitura de saldo/equity/posições,
cotações/candles multi-ativos (Forex, Cripto, Metais, Índices) e execução
de ordens a mercado com Stop Loss e Take Profit nativos na corretora.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from core.infra.cache import TTLCache
from core.mt5.config import load_mt5_config, resolve_mt5_symbol

logger = logging.getLogger("QuantTradingBot.MT5")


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

_MT5_LOCK = threading.RLock()
_MT5_HEALTH_CACHE: TTLCache[str, Dict[str, Any]] = TTLCache(max_size=4, default_ttl=8.0)
_MT5_SYMBOLS_CACHE: TTLCache[str, List[str]] = TTLCache(max_size=4, default_ttl=300.0)


def currency_to_usd_factor(currency: Optional[str]) -> Optional[float]:
    """
    Converte a moeda da conta MT5 para USD (ex.: contas Exness Standard Cent `USC` -> 0.01).
    Retorna `None` para moedas desconhecidas (comportamento fail-closed onde exigido).
    """
    cur = (currency or "USD").strip().upper()
    if cur in ("", "USD", "USDT", "USDC"):
        return 1.0
    if cur in ("USC", "USX", "CENT", "USCENT"):
        return 0.01
    if cur == "BRL":
        try:
            from core.markets.yahoo_feed import FOREX_QUOTE_CACHE

            q = FOREX_QUOTE_CACHE.peek("USD/BRL")
            px = float((q or {}).get("price") or 0.0)
            if math.isfinite(px) and px > 0:
                return 1.0 / px
        except Exception:
            pass
        return 0.175
    if cur == "EUR":
        try:
            from core.markets.yahoo_feed import FOREX_QUOTE_CACHE

            q = FOREX_QUOTE_CACHE.peek("EUR/USD")
            px = float((q or {}).get("price") or 0.0)
            if math.isfinite(px) and px > 0:
                return px
        except Exception:
            pass
        return 1.08
    if cur == "GBP":
        try:
            from core.markets.yahoo_feed import FOREX_QUOTE_CACHE

            q = FOREX_QUOTE_CACHE.peek("GBP/USD")
            px = float((q or {}).get("price") or 0.0)
            if math.isfinite(px) and px > 0:
                return px
        except Exception:
            pass
        return 1.27
    return None


def _is_stop_killswitch_active() -> bool:
    """Retorna True se o arquivo kill-switch `STOP` existir na raiz do projeto."""
    try:
        from core.logging_setup import BASE_DIR
        return os.path.exists(os.path.join(BASE_DIR, "STOP"))
    except Exception:
        return os.path.exists("STOP")


def _check_live_safety_guard(
    mt5: Any,
    cfg: Dict[str, Any],
    *,
    allow_close_on_stop: bool = False,
) -> Tuple[bool, str]:
    """
    Defesa em profundidade sob `_MT5_LOCK`: valida o `trade_mode` REAL retornado pelo terminal MT5.
    Impede execução em conta REAL quando:
    - a configuração local exige conta Demo (`is_demo=True`),
    - a trava global `LIVE_TRADING_ENABLED` está desligada, ou
    - o kill-switch `STOP` está ativo (para novas entradas).
    """
    info = mt5.account_info() if hasattr(mt5, "account_info") else None
    if info is None:
        return False, "Nenhuma conta MT5 logada no terminal."

    if hasattr(mt5, "terminal_info"):
        ti = mt5.terminal_info()
        if ti is None or not bool(getattr(ti, "connected", False)):
            return False, "Terminal MetaTrader 5 desconectado da corretora."

    demo_const = getattr(mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
    real_const = getattr(mt5, "ACCOUNT_TRADE_MODE_REAL", 2)
    trade_mode = getattr(info, "trade_mode", None)
    if trade_mode not in (demo_const, real_const):
        return (
            False,
            f"BLOQUEIO DE SEGURANÇA: trade_mode MT5 desconhecido ou não suportado ({trade_mode}).",
        )

    is_real_terminal = trade_mode == real_const
    cfg_is_demo = bool(cfg.get("is_demo", True))
    cfg_mode = str(cfg.get("trading_mode", "paper") or "paper").strip().lower()

    if is_real_terminal:
        if cfg_is_demo:
            return (
                False,
                "BLOQUEIO DE SEGURANÇA: Terminal MT5 conectado em conta REAL, mas a configuração está em modo DEMO.",
            )
        if not allow_close_on_stop and cfg_mode != "live":
            return (
                False,
                f"BLOQUEIO DE SEGURANÇA: Terminal MT5 em conta REAL bloqueado porque MT5_TRADING_MODE='{cfg_mode}' (!='live').",
            )
        if not allow_close_on_stop:
            live_enabled = False
            try:
                import trading_bot
                live_enabled = bool(getattr(trading_bot, "LIVE_TRADING_ENABLED", False))
            except Exception:
                live_enabled = False
            if not live_enabled:
                return (
                    False,
                    "BLOQUEIO DE SEGURANÇA: Conta REAL MT5 bloqueada porque LIVE_TRADING_ENABLED=False.",
                )
            if _is_stop_killswitch_active():
                return (
                    False,
                    "BLOQUEIO DE SEGURANÇA: Kill-switch STOP ativo — novas entradas em conta REAL bloqueadas.",
                )
    else:
        if not allow_close_on_stop and (not cfg_is_demo) and cfg_mode == "live":
            return (
                False,
                "BLOQUEIO DE SEGURANÇA: Configuração exige Conta REAL (live), mas terminal MT5 está em conta DEMO.",
            )
    return True, "OK"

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
    # Fast-path: evita re-inicializar/re-logar no MT5 a cada requisição quando já está conectado na mesma conta
    try:
        ti = mt5.terminal_info() if hasattr(mt5, "terminal_info") else None
        ai = mt5.account_info() if (ti is not None and hasattr(mt5, "account_info")) else None
        if ti is not None and getattr(ti, "connected", False) and ai is not None:
            same_login = (not login) or (int(getattr(ai, "login", 0) or 0) == int(login))
            same_server = (not server) or (
                str(getattr(ai, "server", "") or "").strip().lower() == str(server).strip().lower()
            )
            if same_login and same_server:
                return True, "OK"
    except Exception:
        pass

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
    if not ok and hasattr(mt5, "shutdown"):
        try:
            mt5.shutdown()
        except Exception:
            pass
        time.sleep(0.35)
        ok = mt5.initialize(**kwargs) if kwargs else mt5.initialize()
    if not ok:
        err = mt5.last_error() if hasattr(mt5, "last_error") else ("?", "Falha ao inicializar MT5")
        return False, (
            f"Não foi possível conectar ao terminal MetaTrader 5 ({err}). "
            "Abra o MetaTrader 5 no Windows e verifique Login, Senha e Servidor."
        )
    if login and password and server:
        ai_after = mt5.account_info() if hasattr(mt5, "account_info") else None
        already_logged = (
            ai_after is not None
            and int(getattr(ai_after, "login", 0) or 0) == int(login)
            and str(getattr(ai_after, "server", "") or "").strip().lower() == str(server).strip().lower()
        )
        if not already_logged:
            logged = mt5.login(int(login), password=str(password), server=str(server))
            if not logged:
                err = mt5.last_error() if hasattr(mt5, "last_error") else ("?", "Falha de login")
                return False, f"Login recusado pela corretora MT5 ({err}). Confira número da conta, senha e servidor."
    if hasattr(mt5, "terminal_info"):
        ti_after = mt5.terminal_info()
        if ti_after is None or not bool(getattr(ti_after, "connected", False)):
            return False, "Terminal MetaTrader 5 inicializado, mas sem conexão ativa com o servidor da corretora."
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
    masked_cur = cfg.get("password_masked") or ""
    pwd_raw = (password or "").strip()
    is_masked_pwd = bool(
        (masked_cur and pwd_raw == masked_cur)
        or (len(pwd_raw) >= 4 and set(pwd_raw) <= {"*", "•"})
    )
    pwd_val = pwd_raw if (pwd_raw and not is_masked_pwd) else (cfg["password"] or None)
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
        if hasattr(mt5, "terminal_info"):
            ti = mt5.terminal_info()
            if ti is None or not bool(getattr(ti, "connected", False)):
                return {
                    "success": False,
                    "connected": False,
                    "package_installed": True,
                    "latency_ms": latency_ms,
                    "message": "Terminal MT5 offline (sem conexão com o servidor da corretora).",
                }
        syms = _available_symbol_names(mt5, force_refresh=True)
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
    if not res.get("connected"):
        _MT5_HEALTH_CACHE.set("health", res)
    return res


def reconnect_mt5_session(
    *,
    max_attempts: int = 2,
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Reconexão resiliente da sessão MetaTrader 5 com backoff exponencial.
    Limpa caches de saúde/símbolos, reinicializa IPC e retorna status atualizado + latência em ms.
    """
    _MT5_HEALTH_CACHE.clear()
    _MT5_SYMBOLS_CACHE.clear()
    cfg = load_mt5_config(env_path=env_path)
    if not cfg.get("has_credentials"):
        return {
            "success": False,
            "connected": False,
            "configured": False,
            "error": "Credenciais MT5 não configuradas.",
            "attempts": 0,
        }
    mt5 = _import_mt5()
    if mt5 is None:
        return {
            "success": False,
            "connected": False,
            "configured": True,
            "error": "Pacote MetaTrader5 não instalado neste ambiente.",
            "attempts": 0,
        }

    attempts = max(1, min(4, int(max_attempts)))
    last_res: Dict[str, Any] = {"success": False, "connected": False, "error": "Falha ao reconectar MT5."}
    for attempt in range(1, attempts + 1):
        t0 = time.perf_counter()
        with _MT5_LOCK:
            if hasattr(mt5, "shutdown"):
                try:
                    mt5.shutdown()
                except Exception:
                    pass
            if attempt > 1:
                time.sleep(min(2.0, 0.5 * attempt))
            res = test_mt5_connection(env_path=env_path)
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        res["attempts"] = attempt
        last_res = res
        if res.get("connected"):
            logger.info(
                "🔄 [MT5 RECONNECT] Sessão reconectada com sucesso na tentativa %d/%d (%sms).",
                attempt,
                attempts,
                res["latency_ms"],
            )
            return res
    logger.warning("⚠️ [MT5 RECONNECT] Falha após %d tentativa(s): %s", attempts, last_res.get("error") or last_res.get("message"))
    return last_res


def _available_symbol_names(mt5: Any, *, force_refresh: bool = False) -> List[str]:
    cache_key = str(id(mt5))
    if not force_refresh:
        hit, cached = _MT5_SYMBOLS_CACHE.get(cache_key)
        if hit and cached is not None:
            return list(cached)
    syms = mt5.symbols_get() or []
    names = [str(getattr(s, "name", "")) for s in syms if getattr(s, "name", "")]
    if names:
        _MT5_SYMBOLS_CACHE.set(cache_key, names)
    return names


def get_mt5_symbol_spec(symbol: str, env_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Retorna especificações reais do instrumento na corretora MT5 (`contract_size`, `volume_min/max/step`, `digits`)."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return None
        info = mt5.symbol_info(mt5_sym)
        if info is None:
            return None
        tick = mt5.symbol_info_tick(mt5_sym)
        return {
            "symbol": symbol,
            "mt5_symbol": mt5_sym,
            "trade_contract_size": float(getattr(info, "trade_contract_size", 0.0) or 0.0),
            "volume_min": float(getattr(info, "volume_min", 0.01) or 0.01),
            "volume_max": float(getattr(info, "volume_max", 100.0) or 100.0),
            "volume_step": float(getattr(info, "volume_step", 0.01) or 0.01),
            "digits": int(getattr(info, "digits", 5) or 5),
            "point": float(getattr(info, "point", 0.0) or 0.0),
            "trade_stops_level": int(getattr(info, "trade_stops_level", 0) or 0),
            "trade_mode": getattr(info, "trade_mode", None),
            "trade_tick_value": float(getattr(info, "trade_tick_value", 0.0) or 0.0),
            "trade_tick_size": float(getattr(info, "trade_tick_size", 0.0) or 0.0),
            "bid": float(getattr(tick, "bid", 0.0) or 0.0) if tick is not None else 0.0,
            "ask": float(getattr(tick, "ask", 0.0) or 0.0) if tick is not None else 0.0,
        }


def calc_mt5_margin(
    symbol: str,
    side: str,
    volume_lots: float,
    price: float,
    env_path: Optional[str] = None,
) -> Optional[float]:
    """Consulta a margem real exigida pela corretora via `mt5.order_calc_margin()`."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None or not hasattr(mt5, "order_calc_margin"):
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        mt5.symbol_select(mt5_sym, True)
        order_type = (
            getattr(mt5, "ORDER_TYPE_BUY", 0)
            if (side or "BUY").strip().upper() == "BUY"
            else getattr(mt5, "ORDER_TYPE_SELL", 1)
        )
        try:
            margin = mt5.order_calc_margin(order_type, mt5_sym, float(volume_lots), float(price))
        except Exception as exc:
            logger.warning(f"⚠️ [MT5 MARGIN] Falha em order_calc_margin({mt5_sym}, {volume_lots}): {exc}")
            return None
        if margin is None:
            return None
        try:
            m_f = float(margin)
            return m_f if (math.isfinite(m_f) and m_f >= 0.0) else None
        except (TypeError, ValueError):
            return None


def fetch_mt5_ticker(symbol: str, env_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Busca cotação ao vivo (bid/ask/spread) direto da corretora MT5."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return None
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return None
        tick = mt5.symbol_info_tick(mt5_sym)
        if tick is None:
            return None
        bid = float(getattr(tick, "bid", 0.0) or 0.0)
        ask = float(getattr(tick, "ask", 0.0) or 0.0)
        if not (math.isfinite(bid) and math.isfinite(ask)) or (bid <= 0 and ask <= 0):
            return None
        last = float(getattr(tick, "last", 0.0) or 0.0) or ((bid + ask) / 2.0 if bid and ask else bid or ask)
        if not (math.isfinite(last) and last > 0):
            return None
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
        rates = mt5.copy_rates_from_pos(mt5_sym, tf_const, 0, max(10, min(int(limit), 5000)))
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


def fetch_mt5_history_df(
    symbol: str,
    timeframe: str = "1h",
    target_candles: int = 5000,
    env_path: Optional[str] = None,
) -> Any:
    """
    Baixa histórico profundo de velas FECHADAS direto da corretora Exness MT5
    incluindo `tick_volume` e `spread` real (fração do preço, ex.: 0.0002 = 0.02%).
    Retorna DataFrame vazio se o MT5 estiver desconectado ou sem histórico suficiente.
    """
    import pandas as pd

    empty = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "spread"])
    cfg = load_mt5_config(env_path=env_path)
    if not cfg.get("has_credentials"):
        return empty
    tf_attr = _TF_ATTR_MAP.get((timeframe or "1h").lower())
    if not tf_attr:
        return empty
    count = max(50, min(int(target_candles), 20000))
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return empty
        tf_const = getattr(mt5, tf_attr, None)
        if tf_const is None:
            return empty
        mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
        if not mt5.symbol_select(mt5_sym, True):
            return empty
        sinfo = mt5.symbol_info(mt5_sym)
        point = float(getattr(sinfo, "point", 0.0) or 0.0) if sinfo is not None else 0.0
        # Começa da posição 1 (última vela FECHADA) para garantir ausência de repainting
        rates = mt5.copy_rates_from_pos(mt5_sym, tf_const, 1, count)
        if rates is None or len(rates) == 0:
            return empty
        rows: List[Dict[str, Any]] = []
        for r in rates:
            has_fields = hasattr(r, "dtype") and bool(r.dtype.names)
            names = set(r.dtype.names) if has_fields else (set(r.keys()) if isinstance(r, dict) else set())
            t_sec = int(r["time"])
            o_f = float(r["open"])
            h_f = float(r["high"])
            l_f = float(r["low"])
            c_f = float(r["close"])
            if not (c_f > 0.0 and h_f >= l_f):
                continue
            vol_f = float(r["tick_volume"]) if "tick_volume" in names else 0.0
            raw_sp = float(r["spread"]) if "spread" in names else 0.0
            sp_pct = (raw_sp * point / c_f) if (raw_sp > 0.0 and point > 0.0 and c_f > 0.0) else 0.0
            rows.append({
                "timestamp": t_sec * 1000,
                "open": o_f,
                "high": h_f,
                "low": l_f,
                "close": c_f,
                "volume": max(0.0, vol_f),
                "spread": max(0.0, sp_pct),
            })
        if not rows:
            return empty
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)


def _format_mt5_positions(mt5: Any, raw: Any) -> List[Dict[str, Any]]:
    buy_type = getattr(mt5, "POSITION_TYPE_BUY", 0)
    positions: List[Dict[str, Any]] = []
    for p in (raw or []):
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


def list_mt5_open_positions(symbol: Optional[str] = None, env_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Lista posições abertas na conta MT5 conectada."""
    cfg = load_mt5_config(env_path=env_path)
    with _MT5_LOCK:
        mt5, _ = connect_mt5(env_path=env_path)
        if mt5 is None:
            return []
        if symbol:
            mt5_sym = resolve_mt5_symbol(symbol, _available_symbol_names(mt5), suffix=cfg["symbol_suffix"])
            raw = mt5.positions_get(symbol=mt5_sym)
        else:
            raw = mt5.positions_get()
        if raw is None:
            return []
        return _format_mt5_positions(mt5, raw)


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
        return {
            "ticket": int(ticket),
            "exit_price": exit_px,
            "volume": total_vol,
            "net_pnl_usd": round(net_profit, 2),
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
        raw_pos = mt5.positions_get()
        positions_ok = raw_pos is not None
        positions = _format_mt5_positions(mt5, raw_pos) if positions_ok else []
        acc_type = _account_type_label(mt5, getattr(info, "trade_mode", 0))
        cur_code = str(getattr(info, "currency", "USD") or "USD")
        usd_factor = currency_to_usd_factor(cur_code)
        eff_factor = usd_factor if usd_factor is not None else 1.0
        raw_balance = float(getattr(info, "balance", 0.0) or 0.0)
        raw_equity = float(getattr(info, "equity", 0.0) or 0.0)
        raw_free_margin = float(getattr(info, "margin_free", 0.0) or 0.0)
        raw_margin = float(getattr(info, "margin", 0.0) or 0.0)
        raw_floating = sum(float(p["profit_usd"]) + float(p["swap_usd"]) for p in positions)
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
            "positions": positions,
            "open_positions_count": len(positions),
            "floating_pnl_usd": round(raw_floating * eff_factor, 2),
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
            request["sl"] = round(sl_f, digits)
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

        new_sl = (
            round(float(sl_price), digits)
            if (sl_price is not None and math.isfinite(float(sl_price)) and float(sl_price) > 0)
            else float(getattr(pos, "sl", 0.0) or 0.0)
        )
        new_tp = (
            round(float(tp_price), digits)
            if (tp_price is not None and math.isfinite(float(tp_price)) and float(tp_price) > 0)
            else float(getattr(pos, "tp", 0.0) or 0.0)
        )
        # Valida direção e trade_stops_level da corretora para SL e TP
        stops_level = int(getattr(sym_info, "trade_stops_level", 0) or 0) if sym_info is not None else 0
        point = float(getattr(sym_info, "point", 0.0) or 0.0) if sym_info is not None else 0.0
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
        if result is None or getattr(result, "retcode", -1) != done_code:
            code = getattr(result, "retcode", -1) if result is not None else -1
            return {"success": False, "retcode": code, "message": f"Falha ao atualizar SL/TP da posição #{ticket} (retcode={code})."}
        return {"success": True, "ticket": int(ticket), "sl_price": new_sl, "tp_price": new_tp}
