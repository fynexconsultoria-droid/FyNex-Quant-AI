"""
Facade de Inteligência Macroeconômica, Notícias e Evolução (FyNex Quant AI)
===========================================================================
Re-exporta a interface pública modularizada em `core.intelligence.macro`
preservando 100% de compatibilidade com callers e monkeypatches de testes.
"""

from __future__ import annotations

from core.intelligence.macro.evolution import compute_ai_evolution_progress
from core.intelligence.macro.providers import (
    _MACRO_CACHE,
    _fetch_fear_and_greed,
    _fetch_yahoo_change,
    analyze_news_and_inflation,
    clear_macro_cache,
    fetch_macro_snapshot,
    get_cached_macro_snapshot,
)
from core.intelligence.macro.scoring import (
    _SYMBOL_NEWS_KEYWORDS,
    build_live_pre_order_intelligence,
    compute_macro_decision,
)
from core.intelligence.macro.store import MacroLearningStore

__all__ = [
    "MacroLearningStore",
    "_MACRO_CACHE",
    "_SYMBOL_NEWS_KEYWORDS",
    "_fetch_fear_and_greed",
    "_fetch_yahoo_change",
    "analyze_news_and_inflation",
    "build_live_pre_order_intelligence",
    "clear_macro_cache",
    "compute_ai_evolution_progress",
    "compute_macro_decision",
    "fetch_macro_snapshot",
    "get_cached_macro_snapshot",
]
