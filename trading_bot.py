"""
Robô de Trading Quantitativo de Criptomoedas com Machine Learning Contínuo (FyNex Quant AI)
===========================================================================================
Entrypoint CLI e facade de compatibilidade. A implementação do orquestrador está
modularizada em `core.bot` (`runner`, `model_lifecycle`, `inference`, `live_proposal_pipeline`).
"""

import argparse
import logging
import os
import sys
import threading

from core.bot import LIVE_OPPORTUNITY_CRYPTO_PAIRS, TradingBotRunner, run_continuous_trading_bot
from core.database import TIMEFRAME_MS, TradingDatabase, timeframe_to_ms, timeframe_to_seconds
from core.logging_setup import (
    BASE_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_LOGS_DIR,
    DEFAULT_LOG_PATH,
    DEFAULT_MODELS_DIR,
    LOG_DATEFMT,
    LOG_FORMAT,
    PID_FILE_PATH,
    STOP_SIGNAL_PATH,
    get_account_log_path,
    install_exception_hooks,
    logger,
    setup_logging,
)
from core.market_data import (
    backfill_candles,
    fetch_live_ohlcv,
    get_latest_contiguous_segment,
)
from core.ml import (
    DynamicCalibrator,
    InsufficientLabelsError,
    ModelPersistence,
    _base_rf,
    _compute_validation_metrics,
    build_features,
    create_target,
    evaluate_model_on_dataset,
    evaluate_walk_forward,
    predict_prob_up,
    predict_signal,
    should_promote_challenger,
    train_model,
)
from core.process import (
    acquire_single_instance_lock,
    consume_stop_signal,
    get_running_bot_pid,
    is_pid_alive_bot,
    release_single_instance_lock,
    request_bot_stop,
)
from position_manager import PAPER_FEE_PCT, PAPER_SLIPPAGE_PCT
from strategy_config import DEFAULT_TIMEFRAME, OPERATIONAL_TIMEFRAMES, get_strategy_profile, resolve_barriers

# Trava de segurança: o modo 'live' (dinheiro real) permanece desativado até validação
# completa em backtest com taxas + paper trading.
LIVE_TRADING_ENABLED = False

# P0-01: Quando executado diretamente (`python trading_bot.py`), registra este módulo em
# `sys.modules["trading_bot"]` para que `runner.py`, `mt5/client.py` e `live_approvals.py`
# enxerguem exatamente a mesma instância de `LIVE_TRADING_ENABLED` (sem split `__main__`).
if __name__ == "__main__":
    sys.modules.setdefault("trading_bot", sys.modules[__name__])

# Garante suporte completo a UTF-8 (emojis e acentos) no terminal Windows
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

__all__ = [
    "LIVE_TRADING_ENABLED",
    "LIVE_OPPORTUNITY_CRYPTO_PAIRS",
    "BASE_DIR",
    "DEFAULT_DB_PATH",
    "DEFAULT_LOGS_DIR",
    "DEFAULT_LOG_PATH",
    "DEFAULT_MODELS_DIR",
    "LOG_DATEFMT",
    "LOG_FORMAT",
    "PID_FILE_PATH",
    "STOP_SIGNAL_PATH",
    "TIMEFRAME_MS",
    "PAPER_FEE_PCT",
    "PAPER_SLIPPAGE_PCT",
    "DEFAULT_TIMEFRAME",
    "logger",
    "logging",
    "threading",
    "setup_logging",
    "install_exception_hooks",
    "timeframe_to_ms",
    "timeframe_to_seconds",
    "TradingDatabase",
    "ModelPersistence",
    "DynamicCalibrator",
    "InsufficientLabelsError",
    "fetch_live_ohlcv",
    "backfill_candles",
    "get_latest_contiguous_segment",
    "build_features",
    "create_target",
    "predict_prob_up",
    "predict_signal",
    "_base_rf",
    "_compute_validation_metrics",
    "evaluate_model_on_dataset",
    "evaluate_walk_forward",
    "should_promote_challenger",
    "train_model",
    "is_pid_alive_bot",
    "get_running_bot_pid",
    "acquire_single_instance_lock",
    "release_single_instance_lock",
    "request_bot_stop",
    "consume_stop_signal",
    "get_strategy_profile",
    "resolve_barriers",
    "TradingBotRunner",
    "run_continuous_trading_bot",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quant Trading Bot com Machine Learning Contínuo em Tempo Real"
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default=DEFAULT_TIMEFRAME,
        choices=list(OPERATIONAL_TIMEFRAMES),
        help=f"Tempo gráfico dos candles (>= 1h: {', '.join(OPERATIONAL_TIMEFRAMES)} | padrão: {DEFAULT_TIMEFRAME})",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default="BTC/USDT",
        help="Par de criptomoeda negociado (padrão: BTC/USDT)",
    )
    parser.add_argument(
        "--retrain",
        type=int,
        default=None,
        help="Retreina a IA a cada N candles fechados (padrão: do perfil do timeframe)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Probabilidade mínima base para compra (padrão: do perfil do timeframe)",
    )
    parser.add_argument(
        "--stop-loss",
        type=float,
        default=None,
        help="Percentual de Stop Loss (sobrescreve o perfil do timeframe)",
    )
    parser.add_argument(
        "--take-profit",
        type=float,
        default=None,
        help="Percentual de Take Profit (sobrescreve o perfil do timeframe)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Horizonte em candles para Triple Barrier / Time Barrier (sobrescreve o perfil)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="Intervalo de checagem em segundos (padrão: 10s)",
    )
    parser.add_argument(
        "--trading-mode",
        type=str,
        default=None,
        choices=["paper", "demo", "testnet", "live"],
        help="Modo de execução (paper: simulado, demo: Exness MT5 Demo, live: ordens reais Exness MT5)",
    )
    parser.add_argument(
        "--trade-amount",
        type=float,
        default=None,
        help="Valor em USD alocado para cada operação (padrão: do .env ou 50.0)",
    )
    parser.add_argument(
        "--account",
        type=str,
        default=None,
        choices=["demo", "live"],
        help="Conta isolada (demo: treinamento/simulação, live: dinheiro real com modelo campeão)",
    )

    args = parser.parse_args()

    target_log = get_account_log_path(args.account) if args.account else DEFAULT_LOG_PATH
    setup_logging(target_log)
    install_exception_hooks(os.path.join(DEFAULT_LOGS_DIR, "stderr.log"))

    run_continuous_trading_bot(
        symbol=args.symbol,
        timeframe=args.timeframe,
        retrain_every_n_candles=args.retrain,
        confidence_threshold=args.confidence,
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
        horizon_candles=args.horizon,
        check_interval_seconds=args.interval,
        trading_mode=args.trading_mode,
        trade_amount_usdt=args.trade_amount,
        account=args.account,
    )


if __name__ == "__main__":
    main()
