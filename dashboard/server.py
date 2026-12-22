"""
Servidor Backend do Dashboard Web Quant Trading (FastAPI — FyNex Quant AI)
==========================================================================
Entrypoint enxuto que integra segurança HTTP, routers por domínio, controle
do robô e serviço de arquivos estáticos com injeção automática do token CSRF.

Módulos internos:
- `dashboard.security`: validação de Host/Origin, HTTP Basic Auth, CSP e CSRF
- `dashboard.schemas`: modelos Pydantic e padrões de validação
- `dashboard.bot_controller`: detecção/start/stop do processo do robô
- `dashboard.training_jobs`: treinamento profundo em background
- `dashboard.routers.*`: status, market, broker, xtb, ai, alerts e bot
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import sys
import time
from contextlib import asynccontextmanager, contextmanager

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.infra.sqlite import connect_sqlite  # noqa: E402
from core.infra.utils import tail_lines as _tail_lines  # noqa: E402
from core.logging_setup import (  # noqa: E402
    DEFAULT_DB_PATH,
    DEFAULT_LOG_PATH,
    DEFAULT_MODELS_DIR,
)
from dashboard.bot_controller import (  # noqa: E402
    _LAST_REFRESH_TS,
    allow_forced_refresh as _allow_forced_refresh,
    is_bot_running,
)
from dashboard.routers import ALL_ROUTERS  # noqa: E402
from dashboard.routers.ai import get_ai_error_lessons  # noqa: E402
from dashboard.routers.alerts import (  # noqa: E402
    get_whatsapp_alert_config,
    save_whatsapp_alert_config,
    send_whatsapp_daily_summary_now,
)
from dashboard.schemas import WhatsAppConfigPayload  # noqa: E402
from dashboard.security import (  # noqa: E402
    ALLOWED_HOSTS,
    CSRF_TOKEN,
    ENV_PATH,
    _PUBLIC_HOSTS_REGISTERED,
    _parse_host_header,
    is_allowed_origin,
    security_middleware,
)
from core.notifications.telegram_assistant import (  # noqa: E402
    start_telegram_monitor,
    stop_telegram_monitor,
)
from dashboard.training_jobs import (  # noqa: E402
    start_auto_train_scheduler,
    stop_auto_train_scheduler,
)

__all__ = [
    "ALLOWED_HOSTS",
    "CSRF_TOKEN",
    "DB_PATH",
    "ENV_PATH",
    "LEGACY_LOG_PATH",
    "LOG_PATH",
    "MODELS_DIR",
    "WhatsAppConfigPayload",
    "_LAST_REFRESH_TS",
    "_PUBLIC_HOSTS_REGISTERED",
    "_allow_forced_refresh",
    "_parse_host_header",
    "_tail_lines",
    "app",
    "assemble_index_html",
    "get_ai_error_lessons",
    "get_whatsapp_alert_config",
    "is_allowed_origin",
    "is_bot_running",
    "save_whatsapp_alert_config",
    "security_middleware",
    "send_whatsapp_daily_summary_now",
    "time",
]

DB_PATH = DEFAULT_DB_PATH
MODELS_DIR = DEFAULT_MODELS_DIR
META_PATH = os.path.join(MODELS_DIR, "metadata.json")
LOG_PATH = DEFAULT_LOG_PATH
LEGACY_LOG_PATH = os.path.join(BASE_DIR, "trading_bot.log")


class _HealthzAccessFilter(logging.Filter):
    """Suprime linhas repetitivas de `GET /healthz` no access log do Uvicorn."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return '"GET /healthz ' not in msg and " /healthz " not in msg


def _install_uvicorn_access_filter() -> None:
    access_logger = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _HealthzAccessFilter) for f in access_logger.filters):
        access_logger.addFilter(_HealthzAccessFilter())


@asynccontextmanager
async def _dashboard_lifespan(_app: FastAPI):
    _install_uvicorn_access_filter()
    start_auto_train_scheduler()
    start_telegram_monitor(db_path=DB_PATH, models_dir=MODELS_DIR)
    try:
        yield
    finally:
        stop_telegram_monitor(db_path=DB_PATH)
        stop_auto_train_scheduler()


app = FastAPI(title="FyNex Quant AI Dashboard", lifespan=_dashboard_lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.middleware("http")(security_middleware)

for _router in ALL_ROUTERS:
    app.include_router(_router)


def get_db_connection() -> sqlite3.Connection | None:
    """Retorna uma conexão SQLite para leitura rápida no dashboard."""
    if not os.path.exists(DB_PATH):
        return None
    return connect_sqlite(DB_PATH, timeout=15.0, readonly=False, configure_pragmas=False)


@contextmanager
def db_connection():
    """Context manager que garante o fechamento seguro da conexão SQLite."""
    conn = get_db_connection()
    try:
        yield conn
    finally:
        if conn is not None:
            conn.close()


STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")
_INCLUDE_RE = re.compile(r"<!--\s*@include\s+(partials/[A-Za-z0-9_.-]+\.html)\s*-->")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def assemble_index_html() -> str | None:
    """Monta `templates/index.html` expandindo parciais server-side (com fallback para `static/index.html`)."""
    tpl_file = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(tpl_file):
        with open(tpl_file, "r", encoding="utf-8") as f:
            raw = f.read()

        def _load_partial(match: re.Match) -> str:
            rel = match.group(1)
            part_path = os.path.join(TEMPLATES_DIR, rel)
            with open(part_path, "r", encoding="utf-8") as pf:
                return pf.read()

        return _INCLUDE_RE.sub(_load_partial, raw)

    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return None


def _render_index_html(initial_account: str = "demo"):
    html = assemble_index_html()
    if html is not None:
        meta_tags = (
            f'<meta name="csrf-token" content="{CSRF_TOKEN}">\n'
            f'  <meta name="initial-account" content="{initial_account}">'
        )
        if 'name="csrf-token"' not in html:
            html = html.replace("<head>", f"<head>\n  {meta_tags}", 1)
        return HTMLResponse(content=html, headers={"Cache-Control": "no-store, max-age=0"})
    return JSONResponse({"message": "Dashboard frontend pronto. Abra static/index.html."})


@app.get("/")
def serve_index():
    return _render_index_html(initial_account="demo")


@app.get("/demo")
def serve_demo_account():
    return _render_index_html(initial_account="demo")


@app.get("/live")
def serve_live_account():
    return _render_index_html(initial_account="live")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("dashboard.server:app", host=host, port=port, reload=False, app_dir=BASE_DIR)
