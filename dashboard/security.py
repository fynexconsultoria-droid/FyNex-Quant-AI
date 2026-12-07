"""
Segurança HTTP do Dashboard (Host/DNS Rebinding, Origin, Basic Auth, CSP e CSRF)
================================================================================
Concentra toda a política de segurança da API FastAPI, com resolução transparente
de `ENV_PATH` e `_PUBLIC_HOSTS_REGISTERED` para compatibilidade total com testes.
"""

from __future__ import annotations

import base64
import os
import secrets
import sys
import threading
import time
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from core.infra.env_store import read_env_file
from core.logging_setup import BASE_DIR

ENV_PATH = os.path.join(BASE_DIR, ".env")
CSRF_TOKEN = secrets.token_urlsafe(32)
_AUTH_ENV_CACHE_LOCK = threading.Lock()
_AUTH_ENV_CACHE: Tuple[str, int, int, Dict[str, Optional[str]]] = ("", -1, -1, {})

_SERVER_PORT = int(os.environ.get("PORT", "8000") or "8000")
ALLOWED_HOSTS = {
    "127.0.0.1",
    f"127.0.0.1:{_SERVER_PORT}",
    "127.0.0.1:8000",
    "localhost",
    f"localhost:{_SERVER_PORT}",
    "localhost:8000",
    "::1",
    f"[::1]:{_SERVER_PORT}",
    "[::1]:8000",
    "testserver",
}
ALLOWED_ORIGIN_TUPLES = {
    ("http", "127.0.0.1", _SERVER_PORT),
    ("http", "127.0.0.1", 8000),
    ("http", "127.0.0.1", None),
    ("http", "localhost", _SERVER_PORT),
    ("http", "localhost", 8000),
    ("http", "localhost", None),
    ("http", "::1", _SERVER_PORT),
    ("http", "::1", 8000),
    ("http", "::1", None),
    ("http", "testserver", None),
}
_PUBLIC_HOSTS_REGISTERED = False

CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' https://unpkg.com; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "form-action 'self'; "
    "object-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)

_AUTH_FAIL_TRACKER: Dict[str, list[float]] = {}
_AUTH_FAIL_LOCK = threading.Lock()
_AUTH_MAX_FAILS = 5
_AUTH_WINDOW_SEC = 60.0

_MUTATION_TRACKER: Dict[str, list[float]] = {}
_MUTATION_LOCK = threading.Lock()
_MUTATION_MAX_PER_MIN = 30
_MUTATION_WINDOW_SEC = 60.0
_SENSITIVE_API_PREFIXES = (
    "/api/broker/",
    "/api/bot/",
    "/api/accounts/",
    "/api/xtb/",
    "/api/ai/train/",
    "/api/alerts/",
)


def _is_mutation_rate_limited(client_ip: str) -> bool:
    if _is_pytest_mode():
        return False
    key = (client_ip or "unknown").strip().lower() or "unknown"
    now = time.monotonic()
    with _MUTATION_LOCK:
        stamps = [t for t in _MUTATION_TRACKER.get(key, []) if (now - t) < _MUTATION_WINDOW_SEC]
        if len(stamps) >= _MUTATION_MAX_PER_MIN:
            _MUTATION_TRACKER[key] = stamps
            return True
        stamps.append(now)
        _MUTATION_TRACKER[key] = stamps
        return False


def _is_pytest_mode() -> bool:
    return bool(os.environ.get("PYTEST_CURRENT_TEST"))


def _register_cloud_hosts() -> None:
    """Registra domínios públicos configurados no Railway/Render ou via FYNEX_PUBLIC_HOSTS (.env e env, apenas HTTPS)."""
    global _PUBLIC_HOSTS_REGISTERED
    env_file_data = read_env_file(ENV_PATH) if os.path.exists(ENV_PATH) else {}
    env_public_hosts = str(env_file_data.get("FYNEX_PUBLIC_HOSTS") or "")
    raw_hosts = [
        os.environ.get("RAILWAY_PUBLIC_DOMAIN", ""),
        os.environ.get("RENDER_EXTERNAL_HOSTNAME", ""),
        *os.environ.get("FYNEX_PUBLIC_HOSTS", "").split(","),
        *env_public_hosts.split(","),
    ]
    for item in raw_hosts:
        h = item.strip().lower().removeprefix("https://").removeprefix("http://").strip("/")
        if not h:
            continue
        _PUBLIC_HOSTS_REGISTERED = True
        ALLOWED_HOSTS.add(h)
        host_only = _parse_host_header(h) or h.split(":")[0]
        ALLOWED_HOSTS.add(host_only)
        ALLOWED_ORIGIN_TUPLES.add(("https", host_only, None))
        ALLOWED_ORIGIN_TUPLES.add(("https", host_only, 443))
        try:
            parsed = urlparse(f"https://{h}")
            if parsed.port is not None:
                ALLOWED_ORIGIN_TUPLES.add(("https", host_only, int(parsed.port)))
        except Exception:
            pass


_register_cloud_hosts()


def _resolve_server_attr(name: str, default):
    srv = sys.modules.get("dashboard.server")
    if srv is not None and hasattr(srv, name):
        return getattr(srv, name)
    return default


def _read_env_cached(env_path: str) -> Dict[str, Optional[str]]:
    """Lê `.env` com cache invalidado automaticamente por `(path, mtime_ns, size)`."""
    global _AUTH_ENV_CACHE
    if not env_path or not os.path.exists(env_path):
        return {}
    try:
        st = os.stat(env_path)
        sig = (env_path, st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    with _AUTH_ENV_CACHE_LOCK:
        if _AUTH_ENV_CACHE[:3] == sig:
            return _AUTH_ENV_CACHE[3]
    data = read_env_file(env_path)
    with _AUTH_ENV_CACHE_LOCK:
        _AUTH_ENV_CACHE = (sig[0], sig[1], sig[2], data)
    return data


def _get_auth_env(key: str, default: str = "") -> str:
    val = os.environ.get(key)
    if val is not None and val.strip():
        return val.strip()
    env_path = str(_resolve_server_attr("ENV_PATH", ENV_PATH))
    env_data = _read_env_cached(env_path)
    env_val = env_data.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


def _parse_host_header(host: str) -> str:
    """Extrai o hostname de um header Host suportando IPv4, domínios e IPv6, rejeitando userinfo/path."""
    if not host or any(ch in host for ch in (" ", "\t", "\r", "\n", "@", "/", "?", "#")):
        return ""
    try:
        parsed = urlparse(f"//{host}")
        if (
            parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            return ""
        return (parsed.hostname or "").lower()
    except Exception:
        return ""


def _is_loopback_host(hostname: str) -> bool:
    if hostname in ("127.0.0.1", "localhost", "::1"):
        return True
    return _is_pytest_mode() and hostname == "testserver"


def _resolve_client_ip(request: Request) -> str:
    raw_ip = ((request.client.host if request.client else "") or "").strip().lower()
    trusted = {
        x.strip().lower()
        for x in os.environ.get("FYNEX_TRUSTED_PROXY_IPS", "").split(",")
        if x.strip()
    }
    if raw_ip and raw_ip in trusted:
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            parts = [p.strip().lower() for p in xff.split(",") if p.strip()]
            if parts:
                return parts[-1]
    return raw_ip or "unknown"


def _is_auth_rate_limited(client_ip: str) -> bool:
    if _is_pytest_mode():
        return False
    key = (client_ip or "unknown").strip().lower() or "unknown"
    now = time.monotonic()
    with _AUTH_FAIL_LOCK:
        stamps = [t for t in _AUTH_FAIL_TRACKER.get(key, []) if (now - t) < _AUTH_WINDOW_SEC]
        if stamps:
            _AUTH_FAIL_TRACKER[key] = stamps
        else:
            _AUTH_FAIL_TRACKER.pop(key, None)
        return len(stamps) >= _AUTH_MAX_FAILS


def _record_auth_failure(client_ip: str) -> None:
    if _is_pytest_mode():
        return
    key = (client_ip or "unknown").strip().lower() or "unknown"
    now = time.monotonic()
    with _AUTH_FAIL_LOCK:
        if len(_AUTH_FAIL_TRACKER) >= 2048 and key not in _AUTH_FAIL_TRACKER:
            expired = [ip for ip, ts_list in _AUTH_FAIL_TRACKER.items() if not any((now - t) < _AUTH_WINDOW_SEC for t in ts_list)]
            for ip in expired:
                _AUTH_FAIL_TRACKER.pop(ip, None)
            if len(_AUTH_FAIL_TRACKER) >= 2048:
                _AUTH_FAIL_TRACKER.pop(next(iter(_AUTH_FAIL_TRACKER)), None)
        stamps = [t for t in _AUTH_FAIL_TRACKER.get(key, []) if (now - t) < _AUTH_WINDOW_SEC]
        stamps.append(now)
        _AUTH_FAIL_TRACKER[key] = stamps


def _check_basic_auth(request: Request) -> bool:
    """
    Exige HTTP Basic Auth quando:
    - FYNEX_DASHBOARD_PASSWORD está configurada (env ou .env), OU
    - o dashboard está exposto em host público/não-loopback ou atrás de proxy encaminhado (fail-closed).
    """
    expected_pw = _get_auth_env("FYNEX_DASHBOARD_PASSWORD", "")
    bind_host = os.environ.get("HOST", "127.0.0.1").strip().lower()
    req_hostname = _parse_host_header((request.headers.get("host") or "").strip().lower())
    raw_client_host = ((request.client.host if request.client else "") or "").strip().lower()
    client_key = _resolve_client_ip(request)
    public_reg = bool(_resolve_server_attr("_PUBLIC_HOSTS_REGISTERED", _PUBLIC_HOSTS_REGISTERED))
    local_clients = ("127.0.0.1", "::1", "localhost", "testclient") if _is_pytest_mode() else ("127.0.0.1", "::1", "localhost")
    is_non_local_client = bool(raw_client_host) and raw_client_host not in local_clients
    has_forwarded_proxy = bool(
        (request.headers.get("x-forwarded-for") or "").strip()
        or (request.headers.get("x-forwarded-host") or "").strip()
    )
    is_public_exposure = (
        public_reg
        or is_non_local_client
        or has_forwarded_proxy
        or (bind_host not in ("127.0.0.1", "localhost", "::1", ""))
        or (req_hostname != "" and not _is_loopback_host(req_hostname))
    )
    if not expected_pw:
        return not is_public_exposure
    if _is_auth_rate_limited(client_key):
        return False
    expected_user = _get_auth_env("FYNEX_DASHBOARD_USER", "admin") or "admin"
    auth = request.headers.get("authorization") or ""
    if not auth.lower().startswith("basic "):
        # Ausência de header Authorization é o desafio padrão do navegador (não penaliza rate limit)
        if auth.strip():
            _record_auth_failure(client_key)
        return False
    try:
        decoded = base64.b64decode(auth.split(" ", 1)[1].strip()).decode("utf-8")
        user, _, pw = decoded.partition(":")
        user_ok = secrets.compare_digest(user, expected_user)
        pw_ok = secrets.compare_digest(pw, expected_pw)
        if not (user_ok and pw_ok):
            _record_auth_failure(client_key)
        return user_ok and pw_ok
    except Exception:
        _record_auth_failure(client_key)
        return False


def is_allowed_origin(origin: str) -> bool:
    """Valida exatamente scheme, host e porta do header Origin."""
    raw = origin.strip()
    if not raw or any(ch in raw for ch in (" ", "\t", "\r", "\n", "@")):
        return False
    try:
        parsed = urlparse(raw)
    except Exception:
        return False
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        return False
    return (parsed.scheme.lower(), (parsed.hostname or "").lower(), parsed.port) in ALLOWED_ORIGIN_TUPLES


def _apply_security_headers(response, *, is_api: bool = False, is_static: bool = False):
    response.headers["Content-Security-Policy"] = CSP_HEADER
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=(), payment=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    if bool(_resolve_server_attr("_PUBLIC_HOSTS_REGISTERED", _PUBLIC_HOSTS_REGISTERED)):
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if is_api and "Cache-Control" not in response.headers:
        response.headers["Cache-Control"] = "no-store, max-age=0"
    elif is_static and "Cache-Control" not in response.headers:
        response.headers["Cache-Control"] = "no-cache"
    return response


async def security_middleware(request: Request, call_next):
    if request.url.path == "/healthz":
        return _apply_security_headers(JSONResponse({"status": "ok"}))

    host = (request.headers.get("host") or "").lower().strip()
    host_no_port = _parse_host_header(host)
    has_explicit_port = bool(host and host_no_port and host != host_no_port and ":" in host.rsplit("]", 1)[-1])
    if has_explicit_port:
        host_allowed = host in ALLOWED_HOSTS
    else:
        host_allowed = bool(host_no_port) and (host in ALLOWED_HOSTS or host_no_port in ALLOWED_HOSTS)
    if not host or not host_allowed:
        return _apply_security_headers(
            JSONResponse(
                status_code=403,
                content={"detail": "Host não autorizado (proteção contra DNS Rebinding)."},
            )
        )

    origin = (request.headers.get("origin") or "").strip()
    if origin and not is_allowed_origin(origin):
        return _apply_security_headers(
            JSONResponse(
                status_code=403,
                content={"detail": "Origem bloqueada (mesma origem exigida)."},
            )
        )

    if not _check_basic_auth(request):
        client_key = _resolve_client_ip(request)
        if _get_auth_env("FYNEX_DASHBOARD_PASSWORD", "") and _is_auth_rate_limited(client_key):
            return _apply_security_headers(
                JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(int(_AUTH_WINDOW_SEC))},
                    content={"detail": "Muitas tentativas de autenticação. Aguarde antes de tentar novamente."},
                )
            )
        return _apply_security_headers(
            JSONResponse(
                status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="FyNex Quant AI"'},
                content={"detail": "Autenticação obrigatória para acessar o dashboard."},
            )
        )

    if request.method.upper() in ("POST", "PUT", "PATCH", "DELETE") and any(
        request.url.path.startswith(p) for p in _SENSITIVE_API_PREFIXES
    ):
        if _is_mutation_rate_limited(_resolve_client_ip(request)):
            return _apply_security_headers(
                JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(int(_MUTATION_WINDOW_SEC))},
                    content={"detail": "Limite de requisições sensíveis excedido. Aguarde antes de tentar novamente."},
                ),
                is_api=True,
            )

    response = await call_next(request)
    return _apply_security_headers(
        response,
        is_api=request.url.path.startswith("/api/"),
        is_static=request.url.path.startswith("/static/"),
    )


def require_csrf(request: Request) -> None:
    expected = str(_resolve_server_attr("CSRF_TOKEN", CSRF_TOKEN))
    token = request.headers.get("X-CSRF-Token") or ""
    if not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=403,
            detail="Token CSRF ausente ou inválido. Recarregue a página do dashboard.",
        )
