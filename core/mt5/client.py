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
from core.mt5.config import load_mt5_config, resolve_mt5_symbol  # noqa: F401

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



# Re-exports de compatibilidade (módulos modularizados)
from core.mt5.market import (  # noqa: E402, F401
    _available_symbol_names,
    calc_mt5_margin,
    fetch_mt5_candles,
    fetch_mt5_history_df,
    fetch_mt5_ticker,
    get_mt5_symbol_spec,
)
from core.mt5.orders import (  # noqa: E402, F401
    _MAX_SPREAD_PCT_BY_CATEGORY,
    _format_mt5_positions,
    _pick_filling_mode,
    _send_with_filling_fallback,
    check_mt5_spread_safety,
    close_mt5_position,
    execute_mt5_market_order,
    fetch_mt5_balance_operations,
    get_mt5_account_summary,
    get_mt5_position_close_deal,
    list_mt5_open_positions,
    modify_mt5_position_sl_tp,
)
