"""
Resolução Dinâmica de Atributos de Runtime do Dashboard (FyNex Quant AI)
========================================================================
Centraliza o lookup em `dashboard.server` para manter 100% de compatibilidade
com monkeypatches em testes (`server.DB_PATH`, `server.MODELS_DIR`, `server.LOG_PATH`).
"""

from __future__ import annotations

import sys
from typing import TypeVar

from core.logging_setup import DEFAULT_DB_PATH, DEFAULT_MODELS_DIR

T = TypeVar("T")


def resolve_server_attr(name: str, default: T) -> T:
    """Resolve `name` em `dashboard.server` se já carregado, ou retorna `default`."""
    srv = sys.modules.get("dashboard.server")
    if srv is not None and hasattr(srv, name):
        return getattr(srv, name)
    return default


def get_db_path() -> str:
    return str(resolve_server_attr("DB_PATH", DEFAULT_DB_PATH))


def get_models_dir() -> str:
    return str(resolve_server_attr("MODELS_DIR", DEFAULT_MODELS_DIR))
