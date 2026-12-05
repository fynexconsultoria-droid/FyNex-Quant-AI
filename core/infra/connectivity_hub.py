"""
Central Unificada de Conexões, Resiliência & Auto-Healing (FyNex Quant AI)
==========================================================================
Monitora em paralelo e consolida o estado de TODOS os 8 elos críticos:
1. Servidor API Local (`/healthz` + latência ms)
2. Site Público / Dashboard Externo (`FYNEX_PUBLIC_SITE_URL` / Railway / Render)
3. Corretora Exness MT5 (IPC, servidor, conta Demo/Live, auto-reconexão)
4. Feed de Mercado Global — Yahoo Finance (`query1`/`query2` + latência)
5. Feed Cripto Multi-Mirror — Binance (`api.binance.com` / `data-api.binance.vision`)
6. Telegram Bot API (`/getMe` + monitor interativo 24/7)
7. Robôs Operacionais (Demo `4h` + Conta Real) & WhatsApp CallMeBot
8. Banco SQLite (`ohlcv_candles`, WAL, tamanho MB)

Fornece Score de Saúde (0–100%), histórico de eventos de queda/recuperação
e motor de Auto-Healing (`run_auto_heal`) acionável pela API, UI ou `/reconectar` no Telegram.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

from core.infra.sqlite import sqlite_connection
from core.logging_setup import DEFAULT_DB_PATH
from core.notifications.telegram import get_telegram_config, load_telegram_credentials

logger = logging.getLogger("QuantTradingBot.Connectivity")

_HUB_LOCK = threading.Lock()
_EVENT_HISTORY: Deque[Dict[str, Any]] = deque(maxlen=40)
_LAST_HUB_SNAPSHOT: Optional[Dict[str, Any]] = None
_LAST_HUB_MONO: float = 0.0
_HUB_STATS: Dict[str, int] = {
    "checks_total": 0,
    "auto_heals_total": 0,
    "mt5_reconnects": 0,
    "bot_restarts": 0,
}

_BINANCE_PING_MIRRORS: tuple[str, ...] = (
    "https://data-api.binance.vision/api/v3/ping",
    "https://api.binance.com/api/v3/ping",
    "https://api1.binance.com/api/v3/ping",
)
_YAHOO_PING_MIRRORS: tuple[str, ...] = (
    "https://query1.finance.yahoo.com/v8/finance/chart/EURUSD=X?interval=1d&range=1d",
    "https://query2.finance.yahoo.com/v8/finance/chart/EURUSD=X?interval=1d&range=1d",
)


def record_connectivity_event(
    component: str,
    status: str,
    detail: str,
    *,
    latency_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Registra evento no histórico circular de conectividade (thread-safe)."""
    ev = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "component": str(component),
        "status": str(status),
        "detail": str(detail)[:220],
        "latency_ms": latency_ms,
    }
    with _HUB_LOCK:
        _EVENT_HISTORY.appendleft(ev)
    return ev


def get_connectivity_events(limit: int = 20) -> List[Dict[str, Any]]:
    with _HUB_LOCK:
        return list(_EVENT_HISTORY)[: max(1, min(40, int(limit)))]


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def validate_probe_url(url: str, *, allow_loopback: bool = False, resolve_dns: bool = True) -> tuple[bool, str]:
    """
    Valida URL contra SSRF (P1-19):
    - Exige esquema `http` ou `https` (bloqueia `file://`, `ftp://`, etc.)
    - Bloqueia credenciais `user:pass@`
    - Bloqueia loopback, link-local (`169.254.0.0/16`), IPs privados RFC1918/ULA e multicast (exceto quando `allow_loopback=True`).
    """
    import ipaddress
    import socket
    from urllib.parse import urlparse

    target = str(url or "").strip()
    if not target:
        return False, "URL vazia."
    parsed = urlparse(target)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"Esquema de URL não permitido: '{parsed.scheme}'."
    if parsed.username is not None or parsed.password is not None:
        return False, "Credenciais embutidas na URL (user:pass@) não são permitidas."
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Hostname ausente na URL."

    def _is_blocked_ip(ip_obj: ipaddress._BaseAddress) -> bool:
        if allow_loopback and ip_obj.is_loopback:
            return False
        return bool(
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        )

    if not allow_loopback and host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False, f"Host interno '{host}' bloqueado (proteção SSRF)."

    try:
        lit_ip = ipaddress.ip_address(host)
        if _is_blocked_ip(lit_ip):
            return False, f"Endereço IP privado/interno '{host}' bloqueado (proteção SSRF)."
        return True, "OK"
    except ValueError:
        pass

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            for _fam, _type, _proto, _canon, sockaddr in infos:
                ip_str = sockaddr[0]
                ip_obj = ipaddress.ip_address(ip_str)
                if _is_blocked_ip(ip_obj):
                    return False, f"Hostname '{host}' resolve para IP interno/privado bloqueado (proteção SSRF)."
        except socket.gaierror:
            pass
    return True, "OK"


def probe_http_url(
    url: str,
    *,
    timeout: float = 4.0,
    accept_auth_codes: bool = True,
    allow_loopback: bool = False,
) -> Dict[str, Any]:
    """Sonda HTTP leve com medição de latência em ms e proteção SSRF; nunca propaga exceções."""
    target = str(url or "").strip()
    if not target:
        return {
            "configured": False,
            "online": False,
            "url": "",
            "http_status": None,
            "latency_ms": None,
            "error": "URL não configurada",
        }
    url_ok, url_reason = validate_probe_url(target, allow_loopback=allow_loopback, resolve_dns=True)
    if not url_ok:
        return {
            "configured": True,
            "online": False,
            "url": target,
            "http_status": None,
            "latency_ms": 0.0,
            "error": url_reason,
        }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        target,
        headers={"User-Agent": "FyNex-ConnectivityHub/2.0", "Accept": "application/json,text/html,*/*"},
        method="GET",
    )
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            code = int(getattr(resp, "status", 200))
            return {
                "configured": True,
                "online": 200 <= code < 500,
                "url": target,
                "http_status": code,
                "latency_ms": dt_ms,
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        is_alive = (300 <= exc.code < 400) or (accept_auth_codes and exc.code in (401, 403))
        return {
            "configured": True,
            "online": is_alive,
            "url": target,
            "http_status": int(exc.code),
            "latency_ms": dt_ms,
            "error": None if is_alive else f"HTTP {exc.code}: {exc.reason}",
        }
    except Exception as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "configured": True,
            "online": False,
            "url": target,
            "http_status": None,
            "latency_ms": dt_ms,
            "error": str(exc)[:140],
        }


def probe_multi_mirror(urls: tuple[str, ...], *, timeout: float = 3.5) -> Dict[str, Any]:
    """Testa lista de mirrors em sequência e retorna o primeiro que responder com sucesso."""
    last_res: Dict[str, Any] = {
        "configured": True,
        "online": False,
        "url": urls[0] if urls else "",
        "active_mirror": None,
        "http_status": None,
        "latency_ms": None,
        "error": "Sem mirrors",
    }
    for u in urls:
        res = probe_http_url(u, timeout=timeout, accept_auth_codes=False)
        if res["online"]:
            return {**res, "active_mirror": u}
        last_res = {**res, "active_mirror": None}
    return last_res


def probe_telegram_api(*, timeout: float = 4.0) -> Dict[str, Any]:
    """Verifica conectividade real com a API do Telegram (`/getMe`) sem expor o token."""
    token, chat_id = load_telegram_credentials(prefer_environ=False)
    if not token or not chat_id:
        return {
            "configured": False,
            "online": False,
            "bot_username": "",
            "chat_id": chat_id,
            "latency_ms": None,
            "error": "Não configurado",
        }
    t0 = time.perf_counter()
    url = f"https://api.telegram.org/bot{token}/getMe"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            body = json.loads(resp.read(16384).decode("utf-8", errors="ignore") or "{}")
            ok = bool(body.get("ok"))
            uname = str((body.get("result") or {}).get("username") or "")
            return {
                "configured": True,
                "online": ok,
                "bot_username": f"@{uname}" if uname else "",
                "chat_id": chat_id,
                "latency_ms": dt_ms,
                "error": None if ok else "Telegram getMe retornou ok=false",
            }
    except Exception as exc:
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        from core.infra.env_store import scrub_secrets

        return {
            "configured": True,
            "online": False,
            "bot_username": "",
            "chat_id": chat_id,
            "latency_ms": dt_ms,
            "error": scrub_secrets(str(exc), (token,))[:120],
        }


def collect_connectivity_hub(
    *,
    db_path: str = DEFAULT_DB_PATH,
    api_url: Optional[str] = None,
    site_url: Optional[str] = None,
    probe_network: bool = True,
    force_refresh: bool = False,
    cache_ttl_sec: float = 12.0,
) -> Dict[str, Any]:
    """
    Executa diagnóstico paralelo (rápido!) de todos os 8 elos de conectividade
    e calcula o Score de Saúde Global (0–100%).
    """
    global _LAST_HUB_SNAPSHOT, _LAST_HUB_MONO

    if not force_refresh and probe_network and api_url is None and site_url is None:
        with _HUB_LOCK:
            if _LAST_HUB_SNAPSHOT is not None and (time.monotonic() - _LAST_HUB_MONO) < cache_ttl_sec:
                return dict(_LAST_HUB_SNAPSHOT)

    try:
        port = int(os.environ.get("PORT", "8000") or "8000")
    except (TypeError, ValueError):
        port = 8000
    local_api = (api_url or f"http://127.0.0.1:{port}/healthz").strip()
    tg_cfg = get_telegram_config()
    public_site = (site_url if site_url is not None else tg_cfg.get("public_site_url") or "").strip()

    # Sondas de rede em paralelo para manter resposta < 3s mesmo com múltiplos endpoints
    if probe_network:
        with ThreadPoolExecutor(max_workers=5) as pool:
            f_api = pool.submit(probe_http_url, local_api, timeout=3.0, allow_loopback=True)
            f_site = (
                pool.submit(probe_http_url, public_site, timeout=4.5, allow_loopback=False)
                if public_site
                else None
            )
            f_yahoo = pool.submit(probe_multi_mirror, _YAHOO_PING_MIRRORS, timeout=3.5)
            f_binance = pool.submit(probe_multi_mirror, _BINANCE_PING_MIRRORS, timeout=3.0)
            f_tg = pool.submit(probe_telegram_api, timeout=3.5)

            api_probe = f_api.result()
            site_probe = f_site.result() if f_site is not None else {
                "configured": False,
                "online": False,
                "url": "",
                "http_status": None,
                "latency_ms": None,
                "error": "Site público não configurado",
            }
            yahoo_probe = f_yahoo.result()
            binance_probe = f_binance.result()
            tg_probe = f_tg.result()
    else:
        api_probe = {"configured": True, "online": True, "url": local_api, "http_status": 200, "latency_ms": 0.0, "error": None}
        site_probe = {
            "configured": bool(public_site),
            "online": bool(public_site),
            "url": public_site,
            "http_status": 200 if public_site else None,
            "latency_ms": 0.0 if public_site else None,
            "error": None if public_site else "Não configurado",
        }
        yahoo_probe = {"configured": True, "online": True, "url": _YAHOO_PING_MIRRORS[0], "active_mirror": _YAHOO_PING_MIRRORS[0], "http_status": 200, "latency_ms": 0.0, "error": None}
        binance_probe = {"configured": True, "online": True, "url": _BINANCE_PING_MIRRORS[0], "active_mirror": _BINANCE_PING_MIRRORS[0], "http_status": 200, "latency_ms": 0.0, "error": None}
        tg_probe = {
            "configured": bool(tg_cfg.get("configured")),
            "online": bool(tg_cfg.get("configured")),
            "bot_username": "",
            "chat_id": tg_cfg.get("chat_id", ""),
            "latency_ms": 0.0 if tg_cfg.get("configured") else None,
            "error": None if tg_cfg.get("configured") else "Não configurado",
        }

    # Robôs Demo & Conta Real
    demo_running, demo_pid = False, None
    live_running, live_pid = False, None
    try:
        from dashboard.bot_controller import is_bot_running

        demo_running, demo_pid = is_bot_running(use_cache=False, account="demo")
        live_running, live_pid = is_bot_running(use_cache=False, account="live")
    except Exception:
        pass

    # Exness MT5
    mt5_info: Dict[str, Any] = {
        "configured": False,
        "connected": False,
        "mode": "demo",
        "server": "",
        "latency_ms": None,
    }
    try:
        from core import mt5 as mt5_broker

        mcfg = mt5_broker.load_mt5_config()
        mt5_info["configured"] = bool(mcfg.get("has_credentials"))
        mt5_info["mode"] = "demo" if mcfg.get("is_demo", True) else "live"
        mt5_info["server"] = str(mcfg.get("server") or "")
        if probe_network and mt5_info["configured"]:
            t_m = time.perf_counter()
            summ = mt5_broker.get_mt5_account_summary()
            mt5_info["latency_ms"] = round((time.perf_counter() - t_m) * 1000.0, 1)
            mt5_info["connected"] = bool(summ and summ.get("connected"))
            if mt5_info["connected"]:
                mt5_info["equity"] = float(summ.get("equity") or 0.0)
                mt5_info["balance"] = float(summ.get("balance") or 0.0)
    except Exception:
        pass

    # WhatsApp config
    wa_configured = False
    try:
        import alerts

        wa_cfg = alerts.get_whatsapp_config()
        wa_configured = bool(wa_cfg.get("configured") and wa_cfg.get("enabled", True))
    except Exception:
        pass

    # Banco SQLite
    db_ok = False
    db_size_mb = 0.0
    candles_count = 0
    try:
        if os.path.exists(db_path):
            db_size_mb = round(os.path.getsize(db_path) / (1024.0 * 1024.0), 1)
            with sqlite_connection(db_path, timeout=5.0, readonly=True, configure_pragmas=False) as conn:
                row = conn.execute("SELECT COUNT(*) AS n FROM ohlcv_candles").fetchone()
                candles_count = int(row["n"] or 0) if row else 0
            db_ok = True
    except Exception:
        pass

    # Score de Saúde Ponderado (0–100) — considera apenas os elos configurados/obrigatórios
    checks: List[tuple[str, bool, int]] = [
        ("api", bool(api_probe["online"]), 25),
        ("database", bool(db_ok), 20),
        ("yahoo_feed", bool(yahoo_probe["online"]), 15),
        ("binance_feed", bool(binance_probe["online"]), 10),
        ("demo_bot", bool(demo_running), 10),
    ]
    if site_probe["configured"]:
        checks.append(("public_site", bool(site_probe["online"]), 15))
    if mt5_info["configured"]:
        checks.append(("exness_mt5", bool(mt5_info["connected"]), 15))
    if tg_probe["configured"]:
        checks.append(("telegram_api", bool(tg_probe["online"]), 10))

    total_w = sum(w for _, _, w in checks) or 1
    earned_w = sum(w for _, ok, w in checks if ok)
    health_score = int(round((earned_w / total_w) * 100.0))
    degraded = [name for name, ok, _ in checks if not ok]
    overall_ok = len(degraded) == 0

    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _HUB_LOCK:
        _HUB_STATS["checks_total"] += 1
        stats_copy = dict(_HUB_STATS)

    snapshot: Dict[str, Any] = {
        "overall_ok": overall_ok,
        "health_score": health_score,
        "degraded_components": degraded,
        "checked_at": checked_at,
        "api": api_probe,
        "site": site_probe,
        "mt5": mt5_info,
        "feeds": {
            "yahoo": yahoo_probe,
            "binance": binance_probe,
        },
        "notifications": {
            "telegram": tg_probe,
            "whatsapp_configured": wa_configured,
        },
        "bots": {
            "demo_running": demo_running,
            "demo_pid": demo_pid,
            "live_running": live_running,
            "live_pid": live_pid,
        },
        "database": {
            "ok": db_ok,
            "size_mb": db_size_mb,
            "candles": candles_count,
        },
        "stats": stats_copy,
        "recent_events": get_connectivity_events(limit=12),
    }

    if probe_network and api_url is None and site_url is None:
        with _HUB_LOCK:
            _LAST_HUB_SNAPSHOT = snapshot
            _LAST_HUB_MONO = time.monotonic()
    return snapshot


def run_auto_heal(
    *,
    db_path: str = DEFAULT_DB_PATH,
    reconnect_mt5: bool = True,
    restart_demo_bot: bool = True,
    clear_feed_caches: bool = True,
    probe_network: bool = True,
) -> Dict[str, Any]:
    """
    Motor de Auto-Healing de Conexões:
    1. Limpa caches stale de feeds de mercado (Yahoo/Watchlist) para forçar reconexão limpa;
    2. Tenta reconectar sessão Exness MT5 com backoff (quando configurada);
    3. Garante que o Robô Demo `4h` esteja ativo (se não pausado manualmente);
    4. Executa novo diagnóstico completo do Connectivity Hub.
    """
    actions: List[Dict[str, Any]] = []
    with _HUB_LOCK:
        _HUB_STATS["auto_heals_total"] += 1

    if clear_feed_caches:
        try:
            from core.markets.yahoo_feed import clear_forex_caches

            clear_forex_caches()
            actions.append({"component": "market_feeds", "action": "cache_cleared", "ok": True})
            record_connectivity_event("market_feeds", "HEALED", "Caches de cotações/candles limpos para reconexão fresca")
        except Exception as exc:
            actions.append({"component": "market_feeds", "action": "cache_cleared", "ok": False, "error": str(exc)[:120]})

    if reconnect_mt5 and probe_network:
        try:
            from core import mt5 as mt5_broker

            mcfg = mt5_broker.load_mt5_config()
            if mcfg.get("has_credentials"):
                if hasattr(mt5_broker, "reconnect_mt5_session"):
                    res = mt5_broker.reconnect_mt5_session()
                else:
                    res = mt5_broker.get_mt5_account_summary()
                ok = bool(res and res.get("connected"))
                actions.append({
                    "component": "exness_mt5",
                    "action": "reconnect",
                    "ok": ok,
                    "detail": res.get("error") or f"Conectado ({mcfg.get('server')})" if isinstance(res, dict) else "",
                })
                if ok:
                    with _HUB_LOCK:
                        _HUB_STATS["mt5_reconnects"] += 1
                    record_connectivity_event("exness_mt5", "ONLINE", f"Sessão MT5 reconectada ({mcfg.get('server')})")
                else:
                    record_connectivity_event("exness_mt5", "DEGRADED", str((res or {}).get("error") or "Falha ao reconectar MT5"))
        except Exception as exc:
            actions.append({"component": "exness_mt5", "action": "reconnect", "ok": False, "error": str(exc)[:120]})

    if restart_demo_bot and probe_network:
        try:
            from dashboard.bot_controller import ensure_demo_training_bot_running, is_bot_running

            running_now, pid_now = is_bot_running(use_cache=False, account="demo")
            if not running_now:
                st = ensure_demo_training_bot_running(force=False)
                started = st.get("status") in ("started", "already_running")
                actions.append({"component": "demo_bot", "action": "ensure_running", "ok": started, "detail": str(st)})
                if st.get("status") == "started":
                    with _HUB_LOCK:
                        _HUB_STATS["bot_restarts"] += 1
                    record_connectivity_event("demo_bot", "HEALED", f"Robô Demo 4h reiniciado automaticamente (PID {st.get('pid')})")
            else:
                actions.append({"component": "demo_bot", "action": "already_running", "ok": True, "pid": pid_now})
        except Exception as exc:
            actions.append({"component": "demo_bot", "action": "ensure_running", "ok": False, "error": str(exc)[:120]})

    hub = collect_connectivity_hub(db_path=db_path, probe_network=probe_network, force_refresh=True)
    return {
        "healed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "actions": actions,
        "hub": hub,
    }
