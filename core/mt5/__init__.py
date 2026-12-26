"""
Integração com Corretora Internacional via MetaTrader 5 (FyNex Quant AI)
========================================================================
Conecta gratuitamente a qualquer corretora internacional compatível com MT5
(Exness, IC Markets, Pepperstone, XM, Deriv, Tickmill, etc.) unificando
Forex, Criptomoedas, Metais Preciosos, Energia e Índices Globais (Demo e Real).
"""

from core.mt5.client import (
    calc_mt5_margin,
    check_mt5_spread_safety,
    close_mt5_position,
    connect_mt5,
    currency_to_usd_factor,
    execute_mt5_market_order,
    fetch_mt5_balance_operations,
    fetch_mt5_candles,
    fetch_mt5_history_df,
    fetch_mt5_ticker,
    get_mt5_account_summary,
    get_mt5_health,
    get_mt5_position_close_deal,
    get_mt5_symbol_spec,
    is_mt5_package_available,
    list_mt5_open_positions,
    modify_mt5_position_sl_tp,
    reconnect_mt5_session,
    should_route_to_mt5,
    test_mt5_connection,
)
from core.mt5.config import (
    ENV_PATH,
    MT5_POPULAR_BROKERS,
    MT5_SYMBOL_ALIASES,
    load_mt5_config,
    resolve_mt5_symbol,
    save_mt5_config,
)

__all__ = [
    "ENV_PATH",
    "MT5_POPULAR_BROKERS",
    "MT5_SYMBOL_ALIASES",
    "calc_mt5_margin",
    "check_mt5_spread_safety",
    "close_mt5_position",
    "connect_mt5",
    "currency_to_usd_factor",
    "execute_mt5_market_order",
    "fetch_mt5_balance_operations",
    "fetch_mt5_candles",
    "fetch_mt5_history_df",
    "fetch_mt5_ticker",
    "get_mt5_account_summary",
    "get_mt5_health",
    "get_mt5_position_close_deal",
    "get_mt5_symbol_spec",
    "is_mt5_package_available",
    "list_mt5_open_positions",
    "load_mt5_config",
    "modify_mt5_position_sl_tp",
    "reconnect_mt5_session",
    "resolve_mt5_symbol",
    "save_mt5_config",
    "should_route_to_mt5",
    "test_mt5_connection",
]
