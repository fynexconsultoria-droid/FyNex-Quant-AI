"""Pacote Orquestrador do Loop de Trading (FyNex Quant AI)."""

from core.bot.live_proposal_pipeline import LIVE_OPPORTUNITY_CRYPTO_PAIRS
from core.bot.runner import TradingBotRunner, run_continuous_trading_bot

__all__ = [
    "LIVE_OPPORTUNITY_CRYPTO_PAIRS",
    "TradingBotRunner",
    "run_continuous_trading_bot",
]
