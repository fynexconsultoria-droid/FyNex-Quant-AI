"""
Ponte de Compatibilidade com a Facade `binance_client` (FyNex Quant AI)
=======================================================================
Permite que módulos internos de `core.exchange` respeitem monkeypatches
aplicados diretamente no módulo raiz `binance_client` durante testes.
"""

from __future__ import annotations

import sys
from typing import TypeVar

T = TypeVar("T")


def bc_fn(name: str, default: T) -> T:
    """Resolve atributo `name` em `binance_client` (se carregado) ou retorna `default`."""
    bc = sys.modules.get("binance_client")
    if bc is not None and hasattr(bc, name):
        return getattr(bc, name)
    return default
