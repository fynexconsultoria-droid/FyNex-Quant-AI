"""
Catálogo Unificado de Instrumentos Financeiros (FyNex Quant AI)
===============================================================
Define metadados de Cripto, Ações EUA (Exness), Forex, Metais/Commodities e Índices
usados tanto pelo feed de cotações quanto pela mesa XTB e dashboard.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

NON_CRYPTO_CATEGORIES = ("forex", "commodities", "indices", "stocks")

MARKET_INSTRUMENTS: Dict[str, Dict[str, Any]] = {
    # --- Cripto 24/7 (Exness MT5 / Yahoo Finance) ---
    "BTC/USDT": {
        "symbol": "BTC/USDT", "name": "Bitcoin / USD", "category": "crypto", "badge": "CRIPTO",
        "yahoo": "BTC-USD", "decimals": 2, "pip_size": 1.0, "contract_size": 1.0,
        "default_lot": 0.01, "min_lot": 0.001, "max_leverage": 10, "typical_spread_pips": 1.0,
    },
    "ETH/USDT": {
        "symbol": "ETH/USDT", "name": "Ethereum / USD", "category": "crypto", "badge": "CRIPTO",
        "yahoo": "ETH-USD", "decimals": 2, "pip_size": 0.1, "contract_size": 1.0,
        "default_lot": 0.1, "min_lot": 0.01, "max_leverage": 10, "typical_spread_pips": 0.5,
    },
    "SOL/USDT": {
        "symbol": "SOL/USDT", "name": "Solana / USD", "category": "crypto", "badge": "CRIPTO",
        "yahoo": "SOL-USD", "decimals": 2, "pip_size": 0.01, "contract_size": 1.0,
        "default_lot": 1.0, "min_lot": 0.1, "max_leverage": 10, "typical_spread_pips": 2.0,
    },
    "BNB/USDT": {
        "symbol": "BNB/USDT", "name": "BNB / USD", "category": "crypto", "badge": "CRIPTO",
        "yahoo": "BNB-USD", "decimals": 2, "pip_size": 0.01, "contract_size": 1.0,
        "default_lot": 0.5, "min_lot": 0.05, "max_leverage": 10, "typical_spread_pips": 2.0,
    },
    "XRP/USDT": {
        "symbol": "XRP/USDT", "name": "Ripple / USD", "category": "crypto", "badge": "CRIPTO",
        "yahoo": "XRP-USD", "decimals": 4, "pip_size": 0.0001, "contract_size": 1.0,
        "default_lot": 100.0, "min_lot": 10.0, "max_leverage": 10, "typical_spread_pips": 1.5,
    },
    # --- Forex ---
    "EUR/USD": {
        "symbol": "EUR/USD", "name": "Euro / Dólar EUA", "category": "forex", "badge": "FOREX",
        "yahoo": "EURUSD=X", "decimals": 5, "pip_size": 0.0001, "contract_size": 100_000.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 100, "typical_spread_pips": 0.8,
    },
    "GBP/USD": {
        "symbol": "GBP/USD", "name": "Libra / Dólar EUA", "category": "forex", "badge": "FOREX",
        "yahoo": "GBPUSD=X", "decimals": 5, "pip_size": 0.0001, "contract_size": 100_000.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 100, "typical_spread_pips": 1.1,
    },
    "USD/JPY": {
        "symbol": "USD/JPY", "name": "Dólar EUA / Iene", "category": "forex", "badge": "FOREX",
        "yahoo": "USDJPY=X", "decimals": 3, "pip_size": 0.01, "contract_size": 100_000.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 100, "typical_spread_pips": 0.9,
    },
    "USD/BRL": {
        "symbol": "USD/BRL", "name": "Dólar EUA / Real BR", "category": "forex", "badge": "FOREX",
        "yahoo": "USDBRL=X", "decimals": 4, "pip_size": 0.0001, "contract_size": 100_000.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 30, "typical_spread_pips": 12.0,
    },
    "EUR/BRL": {
        "symbol": "EUR/BRL", "name": "Euro / Real BR", "category": "forex", "badge": "FOREX",
        "yahoo": "EURBRL=X", "decimals": 4, "pip_size": 0.0001, "contract_size": 100_000.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 30, "typical_spread_pips": 15.0,
    },
    "AUD/USD": {
        "symbol": "AUD/USD", "name": "Dólar Australiano / USD", "category": "forex", "badge": "FOREX",
        "yahoo": "AUDUSD=X", "decimals": 5, "pip_size": 0.0001, "contract_size": 100_000.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 100, "typical_spread_pips": 1.0,
    },
    "USD/CHF": {
        "symbol": "USD/CHF", "name": "Dólar EUA / Franco Suíço", "category": "forex", "badge": "FOREX",
        "yahoo": "USDCHF=X", "decimals": 5, "pip_size": 0.0001, "contract_size": 100_000.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 100, "typical_spread_pips": 1.1,
    },
    # --- Metais & Commodities ---
    "XAU/USD": {
        "symbol": "XAU/USD", "name": "Ouro Spot / Dólar EUA", "category": "commodities", "badge": "OURO",
        "yahoo": "GC=F", "decimals": 2, "pip_size": 0.1, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 50, "typical_spread_pips": 2.5,
    },
    "XAG/USD": {
        "symbol": "XAG/USD", "name": "Prata Spot / Dólar EUA", "category": "commodities", "badge": "PRATA",
        "yahoo": "SI=F", "decimals": 3, "pip_size": 0.01, "contract_size": 1000.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 30, "typical_spread_pips": 2.0,
    },
    "XPT/USD": {
        "symbol": "XPT/USD", "name": "Platina / Dólar EUA", "category": "commodities", "badge": "METAL",
        "yahoo": "PL=F", "decimals": 2, "pip_size": 0.1, "contract_size": 50.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 3.0,
    },
    "COPPER/USD": {
        "symbol": "COPPER/USD", "name": "Cobre Industrial LME / USD (ton)", "category": "commodities", "badge": "METAL",
        "yahoo": "HG=F", "price_scale": 2204.62262, "decimals": 2, "pip_size": 1.0, "contract_size": 1.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 4.0,
    },
    "OIL/USD": {
        "symbol": "OIL/USD", "name": "Petróleo WTI / USD", "category": "commodities", "badge": "ENERGIA",
        "yahoo": "CL=F", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 3.0,
    },
    "BRENT/USD": {
        "symbol": "BRENT/USD", "name": "Petróleo Brent / USD", "category": "commodities", "badge": "ENERGIA",
        "yahoo": "BZ=F", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 3.0,
    },
    "NATGAS/USD": {
        "symbol": "NATGAS/USD", "name": "Gás Natural / USD", "category": "commodities", "badge": "ENERGIA",
        "yahoo": "NG=F", "decimals": 3, "pip_size": 0.001, "contract_size": 1000.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 10, "typical_spread_pips": 4.0,
    },
    "REMX/USD": {
        "symbol": "REMX/USD", "name": "Terras Raras (ETF REMX)", "category": "commodities", "badge": "R.EARTH",
        "yahoo": "REMX", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 10, "typical_spread_pips": 5.0,
    },
    # --- Índices & Bolsas Globais ---
    "US500/USD": {
        "symbol": "US500/USD", "name": "Índice S&P 500 Futuros (EUA)", "category": "indices", "badge": "ÍNDICE",
        "yahoo": "ES=F", "decimals": 2, "pip_size": 0.1, "contract_size": 1.0,
        "default_lot": 0.50, "min_lot": 0.05, "max_leverage": 20, "typical_spread_pips": 4.0,
    },
    "US100/USD": {
        "symbol": "US100/USD", "name": "Índice Nasdaq 100 Futuros (EUA)", "category": "indices", "badge": "ÍNDICE",
        "yahoo": "NQ=F", "decimals": 2, "pip_size": 0.1, "contract_size": 1.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 6.0,
    },
    "US30/USD": {
        "symbol": "US30/USD", "name": "Índice Dow Jones 30 (Wall Street)", "category": "indices", "badge": "BOLSA",
        "yahoo": "^DJI", "decimals": 2, "pip_size": 1.0, "contract_size": 1.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 8.0,
    },
    "DE40/USD": {
        "symbol": "DE40/USD", "name": "Bolsa da Alemanha (DAX 40)", "category": "indices", "badge": "BOLSA",
        "yahoo": "^GDAXI", "decimals": 2, "pip_size": 1.0, "contract_size": 1.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 6.0,
    },
    "IBOV/BRL": {
        "symbol": "IBOV/BRL", "name": "Bolsa do Brasil (Ibovespa B3)", "category": "indices", "badge": "B3",
        "yahoo": "^BVSP", "decimals": 0, "pip_size": 10.0, "contract_size": 1.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 10, "typical_spread_pips": 25.0,
    },
    "JP225/USD": {
        "symbol": "JP225/USD", "name": "Bolsa de Tóquio (Nikkei 225)", "category": "indices", "badge": "BOLSA",
        "yahoo": "^N225", "decimals": 2, "pip_size": 1.0, "contract_size": 1.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 15, "typical_spread_pips": 10.0,
    },
    "VIX/USD": {
        "symbol": "VIX/USD", "name": "Índice de Volatilidade Wall Street (VIX)", "category": "indices", "badge": "VIX",
        "yahoo": "^VIX", "decimals": 2, "pip_size": 0.01, "contract_size": 1.0,
        "default_lot": 1.0, "min_lot": 0.1, "max_leverage": 5, "typical_spread_pips": 5.0,
    },
    # --- Drivers Macroeconômicos (Benchmarks para features intermercado ML) ---
    "DXY/USD": {
        "symbol": "DXY/USD", "name": "Índice Dólar EUA (DXY)", "category": "macro", "badge": "MACRO",
        "yahoo": "DX-Y.NYB", "decimals": 3, "pip_size": 0.01, "contract_size": 1.0,
        "default_lot": 1.0, "min_lot": 0.1, "max_leverage": 5, "typical_spread_pips": 5.0,
    },
    "US10Y/USD": {
        "symbol": "US10Y/USD", "name": "Treasury EUA 10 Anos (Yield)", "category": "macro", "badge": "MACRO",
        "yahoo": "^TNX", "decimals": 3, "pip_size": 0.01, "contract_size": 1.0,
        "default_lot": 1.0, "min_lot": 0.1, "max_leverage": 5, "typical_spread_pips": 5.0,
    },
    # --- Ações EUA (CFDs oferecidos pela Exness MT5 — 1 lote = 100 ações, alavancagem até 1:20) ---
    "AAPL/USD": {
        "symbol": "AAPL/USD", "name": "Apple Inc. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "tech", "yahoo": "AAPL", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 8.0, "broker_exness": True,
    },
    "NVDA/USD": {
        "symbol": "NVDA/USD", "name": "NVIDIA Corp. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "semiconductors", "yahoo": "NVDA", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 10.0, "broker_exness": True,
    },
    "MSFT/USD": {
        "symbol": "MSFT/USD", "name": "Microsoft Corp. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "tech", "yahoo": "MSFT", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.02, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 12.0, "broker_exness": True,
    },
    "AMZN/USD": {
        "symbol": "AMZN/USD", "name": "Amazon.com Inc. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "tech", "yahoo": "AMZN", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 10.0, "broker_exness": True,
    },
    "GOOGL/USD": {
        "symbol": "GOOGL/USD", "name": "Alphabet Inc. Google (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "tech", "yahoo": "GOOGL", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 10.0, "broker_exness": True,
    },
    "META/USD": {
        "symbol": "META/USD", "name": "Meta Platforms Inc. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "tech", "yahoo": "META", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.02, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 18.0, "broker_exness": True,
    },
    "TSLA/USD": {
        "symbol": "TSLA/USD", "name": "Tesla Inc. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "auto_ev", "yahoo": "TSLA", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.03, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 16.0, "broker_exness": True,
    },
    "NFLX/USD": {
        "symbol": "NFLX/USD", "name": "Netflix Inc. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "media", "yahoo": "NFLX", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.02, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 22.0, "broker_exness": True,
    },
    "AMD/USD": {
        "symbol": "AMD/USD", "name": "Advanced Micro Devices (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "semiconductors", "yahoo": "AMD", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 10.0, "broker_exness": True,
    },
    "JPM/USD": {
        "symbol": "JPM/USD", "name": "JPMorgan Chase & Co. (NYSE)", "category": "stocks", "badge": "AÇÃO",
        "sector": "financials", "yahoo": "JPM", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 10.0, "broker_exness": True,
    },
    "MA/USD": {
        "symbol": "MA/USD", "name": "Mastercard Inc. (NYSE)", "category": "stocks", "badge": "AÇÃO",
        "sector": "financials", "yahoo": "MA", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.02, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 18.0, "broker_exness": True,
    },
    "DIS/USD": {
        "symbol": "DIS/USD", "name": "Walt Disney Co. (NYSE)", "category": "stocks", "badge": "AÇÃO",
        "sector": "media", "yahoo": "DIS", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 8.0, "broker_exness": True,
    },
    "KO/USD": {
        "symbol": "KO/USD", "name": "The Coca-Cola Co. (NYSE)", "category": "stocks", "badge": "AÇÃO",
        "sector": "consumer", "yahoo": "KO", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 5.0, "broker_exness": True,
    },
    "BA/USD": {
        "symbol": "BA/USD", "name": "The Boeing Co. (NYSE)", "category": "stocks", "badge": "AÇÃO",
        "sector": "industrials", "yahoo": "BA", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.05, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 12.0, "broker_exness": True,
    },
    "PYPL/USD": {
        "symbol": "PYPL/USD", "name": "PayPal Holdings Inc. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "fintech", "yahoo": "PYPL", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 8.0, "broker_exness": True,
    },
    "INTC/USD": {
        "symbol": "INTC/USD", "name": "Intel Corp. (NASDAQ)", "category": "stocks", "badge": "AÇÃO",
        "sector": "semiconductors", "yahoo": "INTC", "decimals": 2, "pip_size": 0.01, "contract_size": 100.0,
        "default_lot": 0.10, "min_lot": 0.01, "max_leverage": 20, "typical_spread_pips": 5.0, "broker_exness": True,
    },
}


def is_forex_symbol(symbol: str) -> bool:
    """Retorna True para instrumentos não-cripto (Forex, Metais, Commodities, Índices e Ações)."""
    info = MARKET_INSTRUMENTS.get((symbol or "").upper())
    return bool(info and info.get("category") in NON_CRYPTO_CATEGORIES)


def is_stock_symbol(symbol: str) -> bool:
    """Retorna True apenas para ações (CFDs de ações EUA oferecidos pela Exness)."""
    info = MARKET_INSTRUMENTS.get((symbol or "").upper())
    return bool(info and info.get("category") == "stocks")


def list_instruments(category: Optional[str] = None) -> List[Dict[str, Any]]:
    items = list(MARKET_INSTRUMENTS.values())
    if category and category.lower() in ("crypto", "forex", "commodities", "indices", "stocks"):
        items = [i for i in items if i["category"] == category.lower()]
    return items
