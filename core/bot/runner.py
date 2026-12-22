"""
Orquestrador Principal do Loop de Trading (FyNex Quant AI)
==========================================================
`TradingBotRunner` gerencia inicialização segura com lock, sincronização de candles,
loop de monitoramento contínuo, heartbeat e encerramento limpo, delegando o ciclo
de modelos e inferência/propostas Live para `core.bot.{model_lifecycle,inference,live_proposal_pipeline}`.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import pandas as pd

import alerts
from core import error_learning, forex_ai_trader, macro_intelligence, mt5 as mt5_broker, stock_ai_trader
from core.bot.inference import process_closed_candle, run_inference
from core.bot.live_proposal_pipeline import (
    fetch_live_free_usdt,
    scan_additional_live_opportunities,
)
from core.bot.model_lifecycle import (
    background_retrain_worker,
    hot_reload_newer_disk_model,
    load_or_train_initial_model,
    maybe_trigger_retrain,
)
from core.database import TradingDatabase, timeframe_to_ms, timeframe_to_seconds
from core.logging_setup import (
    DEFAULT_DB_PATH,
    DEFAULT_MODELS_DIR,
    get_account_pid_path,
    get_account_stop_path,
    logger,
    normalize_account,
)
from core.market_data import backfill_candles, fetch_live_ohlcv, get_latest_contiguous_segment, prepare_training_history
from core.ml import DynamicCalibrator, ModelPersistence
from core.process import (
    acquire_single_instance_lock,
    consume_stop_signal,
    get_running_bot_pid,
    release_single_instance_lock,
)
from core.trading import PositionManager, RiskManager
from core.trading.live_approvals import LiveOrderApprovalStore
from strategy_config import DEFAULT_TIMEFRAME, get_strategy_profile


def _is_live_trading_enabled() -> bool:
    """Resolve dinamicamente `trading_bot.LIVE_TRADING_ENABLED` (fonte única da trava, sem split `__main__`)."""
    tb = sys.modules.get("trading_bot")
    if tb is not None and hasattr(tb, "LIVE_TRADING_ENABLED"):
        return bool(tb.LIVE_TRADING_ENABLED)
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and hasattr(main_mod, "LIVE_TRADING_ENABLED"):
        main_file = os.path.basename(str(getattr(main_mod, "__file__", "") or "")).lower()
        if main_file == "trading_bot.py":
            return bool(main_mod.LIVE_TRADING_ENABLED)
    return False


class TradingBotRunner:
    """
    Encapsula o ciclo de vida completo do robô quantitativo:
    inicialização segura com lock, sincronização de candles, carregamento/treino
    do modelo, loop de monitoramento com retreino assíncrono e encerramento limpo.
    """

    def __init__(
        self,
        symbol: str = "BTC/USDT",
        timeframe: str = DEFAULT_TIMEFRAME,
        retrain_every_n_candles: Optional[int] = None,
        confidence_threshold: Optional[float] = None,
        stop_loss_pct: Optional[float] = None,
        take_profit_pct: Optional[float] = None,
        horizon_candles: Optional[int] = None,
        check_interval_seconds: int = 10,
        db_path: str = DEFAULT_DB_PATH,
        trading_mode: Optional[str] = None,
        trade_amount_usdt: Optional[float] = None,
        testnet: Optional[bool] = None,
        account: Optional[str] = None,
    ):
        self.symbol = symbol
        self.timeframe = timeframe
        self.check_interval_seconds = check_interval_seconds
        self.db_path = db_path
        self._trading_mode_override = trading_mode
        self._trade_amount_override = trade_amount_usdt
        self._testnet_override = testnet
        self._account_override = normalize_account(account) if account else None
        self.account = self._account_override or ("live" if (trading_mode or "").lower() == "live" else "demo")
        self.pid_path = get_account_pid_path(self.account)
        self.stop_path = get_account_stop_path(self.account)
        self._loaded_champion_promoted_at: Optional[str] = None

        profile = get_strategy_profile(
            timeframe,
            tp_override=take_profit_pct,
            sl_override=stop_loss_pct,
            horizon_override=horizon_candles,
            confidence_override=confidence_threshold,
        )
        if any(v is not None for v in (stop_loss_pct, take_profit_pct, horizon_candles, confidence_threshold)):
            logger.warning(
                f"⚠️ [OVERRIDE DE PERFIL] Parâmetros manuais aplicados sobre o perfil '{timeframe}': "
                f"TP={profile.tp_pct:.2%}, SL={profile.sl_pct:.2%}, Horizonte={profile.horizon_candles}, "
                f"Confiança={profile.confidence:.0%}"
            )

        self.profile = profile
        self.stop_loss_pct = profile.sl_pct
        self.take_profit_pct = profile.tp_pct
        self.horizon_candles = profile.horizon_candles
        self.confidence_threshold = profile.confidence
        self.retrain_every_n_candles = (
            int(retrain_every_n_candles) if retrain_every_n_candles is not None else profile.retrain_every
        )

        self.db = TradingDatabase(db_path=self.db_path)
        self.macro_store = macro_intelligence.MacroLearningStore(db_path=self.db_path)
        self.error_learning = error_learning.ErrorLearningStore(db_path=self.db_path)
        self.forex_trader = forex_ai_trader.ForexAITrader(db_path=self.db_path)
        self.stock_trader = stock_ai_trader.StockAITrader(db_path=self.db_path)
        self.live_approvals = LiveOrderApprovalStore(db_path=self.db_path)
        self.model_storage = ModelPersistence(models_dir=DEFAULT_MODELS_DIR)
        self._last_telegram_poll_ts = 0.0
        self._last_desk_sync_ts = -120.0
        self._live_scan_in_progress = False
        self._stock_cycle_in_progress = False
        self.exchange: Any = None
        self.positions: Optional[PositionManager] = None
        self.final_mode = "paper"

        self.model: Optional[Any] = None
        self.model_version = 1
        self.current_model_acc = 0.0
        self.feature_cols: List[str] = []
        self.champion_metrics: Optional[Dict[str, Any]] = None
        self.short_model: Optional[Any] = None
        self.short_model_version = 0
        self.short_feature_cols: List[str] = []
        self.short_champion_metrics: Optional[Dict[str, Any]] = None
        self.observation_mode = False

        self.model_lock = threading.Lock()
        self.retrain_in_progress = False
        self._forex_cycle_in_progress = False
        self.candles_since_retrain = 0
        self.last_evaluated_candle_ts = 0
        self.last_heartbeat_ts = 0.0
        self.calib: Dict[str, Any] = {}
        self.active_confidence = self.confidence_threshold
        self.last_macro: Dict[str, Any] = {}
        self._shutdown_requested = threading.Event()

    def _install_shutdown_handlers(self) -> None:
        def _handle_sig(signum, _frame):
            logger.info(f"🛑 Sinal de sistema ({signum}) recebido (parada/desligamento). Salvando checkpoint e encerrando...")
            self._shutdown_requested.set()

        for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _handle_sig)
                except (ValueError, OSError):
                    pass

    def _resolve_runtime_config(self) -> Optional[Dict[str, Any]]:
        mt5_cfg = mt5_broker.load_mt5_config()
        if self._account_override == "live":
            final_mode = "live"
        elif self._account_override == "demo":
            cand = (self._trading_mode_override or "paper").lower()
            if cand == "testnet":
                cand = "demo"
            final_mode = cand if cand in ("paper", "demo") else "paper"
        else:
            final_mode = (self._trading_mode_override or mt5_cfg["trading_mode"]).lower()
            if final_mode == "testnet":
                final_mode = "demo"
        self.account = self._account_override or ("live" if final_mode == "live" else "demo")
        self.pid_path = get_account_pid_path(self.account)
        self.stop_path = get_account_stop_path(self.account)
        final_amount = (
            self._trade_amount_override
            if self._trade_amount_override is not None
            else mt5_cfg["trade_amount_usd"]
        )
        final_demo = (
            self._testnet_override if self._testnet_override is not None else mt5_cfg["is_demo"]
        )

        if final_mode == "live" and not _is_live_trading_enabled():
            logger.error(
                "⛔ [BLOQUEADO] O modo 'live' está desativado no código até que a estratégia seja validada "
                "em backtest e paper trading. Use 'paper' ou 'demo'."
            )
            return None

        has_mt5_live, _ = mt5_broker.should_route_to_mt5(account_mode="live")
        if final_mode == "live" and not has_mt5_live:
            if self._account_override == "live":
                logger.error(
                    "⛔ [CONTA REAL BLOQUEADA] Configure sua Conta Real da Exness no MetaTrader 5 no .env."
                )
                return None
            logger.warning(
                "⚠️ [AVISO DE SEGURANÇA] Modo 'live' selecionado sem credenciais reais Exness MT5 no .env! "
                "Alternando automaticamente para 'paper' (simulado)."
            )
            final_mode = "paper"

        return {
            "mt5_cfg": mt5_cfg,
            "mode": final_mode,
            "amount": final_amount,
            "testnet": bool(final_demo),
        }

    def _log_startup_banner(
        self,
        mt5_cfg: Dict[str, Any],
        env_name: str,
        final_amount: float,
        risk_manager: RiskManager,
    ) -> None:
        mode_label = {
            "live": "🔴 LIVE TRADING (ORDENS REAIS NA EXNESS MT5)",
            "demo": "🟠 DEMO TRADING (CONTA DEMO EXNESS MT5)",
            "paper": "🟢 PAPER TRADING (SIMULAÇÃO QUANTITATIVA SEGURA)",
        }.get(self.final_mode, "PAPER TRADING")

        logger.info("====================================================================")
        logger.info("🚀 INICIANDO FYNEX QUANT AI - EXNESS / METATRADER 5")
        logger.info(f"   Ativo: {self.symbol} | Tempo Gráfico: {self.timeframe}")
        logger.info(f"   Ambiente de Conexão: {env_name}")
        logger.info(f"   Modo de Operação: {mode_label}")
        if mt5_cfg.get("has_credentials"):
            logger.info(f"   Corretora MT5: {mt5_cfg['server']} (#{mt5_cfg['login_str']})")
        else:
            logger.info("   Corretora MT5: Credenciais não informadas (Operando em modo simulado Paper)")
        logger.info(f"   Alocação por Entrada: ${final_amount:,.2f} USD")
        logger.info(f"   Retreinamento Automático: A cada {self.retrain_every_n_candles} novos candles")
        logger.info(f"   Confiança Base: {self.confidence_threshold * 100:.0f}% (com Auto-Calibração Ativa)")
        logger.info(
            f"   Gestão de Risco: Stop Loss {self.stop_loss_pct * 100:.1f}% | "
            f"Take Profit {self.take_profit_pct * 100:.1f}%"
        )
        logger.info(
            f"   Limites: Perda diária ${risk_manager.max_daily_loss_usdt:,.2f} | "
            f"{risk_manager.max_trades_per_day} trades/dia | "
            f"Máx. por ordem ${risk_manager.max_trade_amount_usdt:,.2f}"
        )
        logger.info("====================================================================")

    def _load_or_train_initial_model(self, recent_df: pd.DataFrame) -> None:
        load_or_train_initial_model(self, recent_df)

    def _background_retrain_worker(self, df_snapshot: pd.DataFrame, ver: int) -> None:
        background_retrain_worker(self, df_snapshot, ver)

    def _maybe_trigger_retrain(self) -> None:
        maybe_trigger_retrain(self)

    def _hot_reload_newer_disk_model(self) -> None:
        hot_reload_newer_disk_model(self)

    def _run_inference(self, closed_ts: int, closed_close: float, current_price: float) -> None:
        run_inference(self, closed_ts, closed_close, current_price)

    def _process_closed_candle(self, closed_candle: pd.Series, current_price: float) -> None:
        process_closed_candle(self, closed_candle, current_price)

    def _fetch_live_free_usdt(self) -> Optional[float]:
        return fetch_live_free_usdt()

    def _scan_additional_live_opportunities(self) -> None:
        scan_additional_live_opportunities(self)

    def _refresh_calibration(self) -> Dict[str, Any]:
        acc_stats = self.db.get_rolling_accuracy(self.symbol, self.timeframe, last_n=30)
        self.calib = DynamicCalibrator.get_calibration(
            rolling_accuracy=acc_stats["accuracy_pct"],
            evaluated_count=acc_stats["total"],
            base_threshold=self.confidence_threshold,
            buy_precision_pct=acc_stats.get("buy_precision_pct"),
            buy_evaluated_count=acc_stats.get("buy_total"),
        )
        self.active_confidence = self.calib["threshold"]
        return acc_stats

    def _publish_state(self) -> None:
        assert self.positions is not None
        with self.model_lock:
            ver = self.model_version
            acc = self.current_model_acc
        self.db.upsert_bot_state(
            pid=os.getpid(),
            symbol=self.symbol,
            timeframe=self.timeframe,
            trading_mode=self.final_mode,
            model_version=ver,
            model_accuracy=acc,
            base_confidence=self.confidence_threshold,
            active_confidence=self.active_confidence,
            calibration_mode=self.calib["mode"],
            calibration_badge=self.calib["badge"],
            calibration_desc=self.calib["description"],
            in_position=self.positions.in_position,
            entry_price=self.positions.position.entry_price if self.positions.position else 0.0,
            account=self.account,
            model_source="live_champion" if self.account == "live" else "demo_latest",
        )

    def _emit_heartbeat(self, current_price: float) -> None:
        assert self.positions is not None
        now_mono = time.monotonic()
        if (now_mono - self.last_heartbeat_ts) < 60.0:
            return
        self.last_heartbeat_ts = now_mono

        try:
            tf_seconds = timeframe_to_seconds(self.timeframe)
            now_ms = int(time.time() * 1000)
            candle_close_ms = ((now_ms // (tf_seconds * 1000)) + 1) * (tf_seconds * 1000)
            remaining_sec = max(0, int((candle_close_ms - now_ms) / 1000))
        except Exception:
            remaining_sec = self.check_interval_seconds

        candles_left = max(0, self.retrain_every_n_candles - self.candles_since_retrain)
        with self.model_lock:
            ia_label = "OBSERVAÇÃO" if self.observation_mode else f"v{self.model_version}"
        logger.info(
            f"💓 [HEARTBEAT] {self.symbol}: ${current_price:,.2f} | "
            f"Fechamento: ~{remaining_sec:02d}s | "
            f"Retreino: {candles_left} candle(s) | "
            f"IA: {ia_label} [{self.calib['badge']} {self.calib['mode']}] | "
            f"Posição: {self.positions.status_label()}"
        )
        try:
            alerts.maybe_send_scheduled_daily_summary(db_path=self.db.db_path)
        except Exception:
            pass

    def _sleep_with_stop_check(self, seconds: int) -> bool:
        for _ in range(max(1, int(seconds))):
            if self._shutdown_requested.is_set() or consume_stop_signal(self.stop_path):
                return True
            time.sleep(1)
        return False

    def _log_final_report(self) -> None:
        logger.info("\n" + "=" * 60)
        trade_stats = self.db.get_trade_summary(self.symbol)
        logger.info(
            f"Relatório Final de Trades: {trade_stats['total_trades']} operações "
            f"({trade_stats['wins']}V / {trade_stats['losses']}D | Taxa de Acerto: {trade_stats['win_rate']:.1f}%)"
        )
        logger.info(f"PnL Acumulado: {trade_stats['total_pnl_pct']:+.2f}% (${trade_stats['total_pnl_usd']:+.2f})")
        if self.positions and self.positions.in_position and self.positions.position:
            oco_suffix = (
                " e continua protegida pela OCO na exchange."
                if self.positions.position.oco_list_id
                else "."
            )
            logger.warning(
                f"⚠️ Robô encerrado COM POSIÇÃO ABERTA. Ela será restaurada no próximo início{oco_suffix}"
            )
        logger.info("=" * 60)

    def run(self) -> None:
        cfg = self._resolve_runtime_config()
        if cfg is None:
            return

        mt5_cfg = cfg["mt5_cfg"]
        self.final_mode = cfg["mode"]
        final_amount = cfg["amount"]
        final_testnet = cfg["testnet"]

        self._install_shutdown_handlers()
        if not acquire_single_instance_lock(self.symbol, self.timeframe, self.final_mode, pid_path=self.pid_path):
            other_pid = get_running_bot_pid(pid_path=self.pid_path)
            logger.error(
                f"⛔ Já existe uma instância do robô ({self.account.upper()}) em execução (PID {other_pid}). "
                f"Abortando nova instância."
            )
            return
        consume_stop_signal(self.stop_path)

        exit_code = 0
        try:
            self.exchange = None

            risk_manager = RiskManager(
                self.db,
                mode=self.final_mode,
                max_daily_loss_usdt=mt5_cfg["max_daily_loss_usd"],
                max_trades_per_day=mt5_cfg["max_trades_per_day"],
                max_trade_amount_usdt=float(mt5_cfg.get("max_trade_amount_usd", mt5_cfg["trade_amount_usd"] * 2.0)),
            )
            self.positions = PositionManager(
                self.db,
                self.exchange,
                mode=self.final_mode,
                symbol=self.symbol,
                timeframe=self.timeframe,
                stop_loss_pct=self.stop_loss_pct,
                take_profit_pct=self.take_profit_pct,
                trade_amount_usdt=final_amount,
                use_exchange_oco=False,
                risk=risk_manager,
                horizon_candles=self.horizon_candles,
            )

            env_name = "Exness MT5 Demo" if final_testnet else "Exness MT5 Produção"
            self._log_startup_banner(mt5_cfg, env_name, final_amount, risk_manager)

            logger.info(f"Sincronizando candles da {env_name}...")
            novos_inseridos = backfill_candles(
                self.db, self.exchange, symbol=self.symbol, timeframe=self.timeframe, min_candles=1000
            )
            raw_recent_df = self.db.get_recent_candles(self.symbol, self.timeframe, limit=1200)
            recent_df = get_latest_contiguous_segment(raw_recent_df, self.timeframe)
            if len(recent_df) < 40 and len(raw_recent_df) >= 40:
                logger.warning(
                    f"Segmento contíguo estrito curto ({len(recent_df)} candles por lacuna no feed); "
                    f"usando histórico contínuo tolerante a lacunas ({len(raw_recent_df)} candles)."
                )
                recent_df = prepare_training_history(raw_recent_df, self.timeframe, allow_weekend_gaps=True)
            if recent_df.empty:
                logger.error("Falha ao coletar dados da exchange. Verifique a conexão com a internet.")
                return
            logger.info(
                f"Sincronização concluída: {novos_inseridos} candles gravados/atualizados no SQLite "
                f"(segmento contíguo: {len(recent_df)} candles)."
            )

            self._load_or_train_initial_model(recent_df)
            self.last_evaluated_candle_ts = self.db.get_last_predicted_candle_timestamp(self.symbol, self.timeframe)
            self.positions.restore()
            self._refresh_calibration()
            self._publish_state()

            logger.info("\n=== Sistema operacional. Entrando no loop de monitoramento contínuo... ===")

            consecutive_errors = 0
            max_consecutive_errors = 10
            tf_ms = timeframe_to_ms(self.timeframe)

            while True:
                if self._shutdown_requested.is_set() or consume_stop_signal(self.stop_path):
                    logger.info("🛑 Sinal de parada limpa recebido (bot.stop / desligamento). Salvando checkpoint e encerrando...")
                    break

                try:
                    live_df = fetch_live_ohlcv(self.exchange, symbol=self.symbol, timeframe=self.timeframe, limit=30)
                    if live_df.empty or len(live_df) < 2:
                        if self._sleep_with_stop_check(self.check_interval_seconds):
                            logger.info("🛑 Sinal de parada limpa recebido (bot.stop). Encerrando loop...")
                            break
                        continue

                    prev_last_ts = self.db.get_last_candle_timestamp(self.symbol, self.timeframe)
                    oldest_live_ts = int(live_df["timestamp"].iloc[0].timestamp() * 1000)
                    if prev_last_ts is not None and (oldest_live_ts - prev_last_ts) > tf_ms * 1.5:
                        logger.warning(
                            f"🔄 [LACUNA DETECTADA] Salto de {(oldest_live_ts - prev_last_ts) / 60000:.1f} min. "
                            f"Executando backfill automático..."
                        )
                        backfill_candles(self.db, self.exchange, symbol=self.symbol, timeframe=self.timeframe)

                    self.db.save_candles(self.symbol, self.timeframe, live_df, drop_last_open=True)
                    current_price = float(live_df["close"].iloc[-1])

                    open_candle_ts_ms = int(live_df["timestamp"].iloc[-1].timestamp() * 1000)
                    self.positions.check_exits(
                        current_price,
                        tf_seconds=timeframe_to_seconds(self.timeframe),
                        candle_high=float(live_df["high"].iloc[-1]),
                        candle_low=float(live_df["low"].iloc[-1]),
                        candle_open_ts_ms=open_candle_ts_ms,
                    )

                    self._process_closed_candle(live_df.iloc[-2], current_price)
                    now_m_sync = time.monotonic()
                    if (now_m_sync - self._last_desk_sync_ts) >= 120.0:
                        self._last_desk_sync_ts = now_m_sync
                        desk_store = getattr(self.forex_trader, "store", None)
                        if desk_store is not None:
                            try:
                                desk_store.get_account_snapshot(read_only=False)
                            except Exception as desk_sync_err:
                                logger.debug(f"⚠️ [MT5 DESK SYNC] Erro ao sincronizar posições MT5: {desk_sync_err}")
                    if self.account == "live" or self.final_mode == "live":
                        now_m = time.monotonic()
                        if (now_m - self._last_telegram_poll_ts) >= 20.0:
                            self._last_telegram_poll_ts = now_m
                            try:
                                self.live_approvals.poll_telegram_admin_commands()
                                if not self.positions.in_position:
                                    self.positions.restore()
                            except Exception as tg_err:
                                logger.warning(f"⚠️ [TELEGRAM POLL] Erro ao verificar comandos admin: {tg_err}")
                    self._publish_state()
                    self._emit_heartbeat(current_price)
                    consecutive_errors = 0

                except KeyboardInterrupt:
                    raise
                except Exception as exc:
                    consecutive_errors += 1
                    backoff = min(300, self.check_interval_seconds * (2 ** min(consecutive_errors - 1, 5)))
                    logger.exception(
                        f"⚠️ [ERRO NO LOOP ({consecutive_errors}/{max_consecutive_errors})] {exc} "
                        f"| Aguardando {backoff}s antes de tentar novamente."
                    )
                    if consecutive_errors >= max_consecutive_errors:
                        logger.critical(
                            f"🛑 Limite de {max_consecutive_errors} erros consecutivos atingido. "
                            f"Encerrando com erro para permitir reinício pelo supervisor."
                        )
                        exit_code = 1
                        break
                    if self._sleep_with_stop_check(int(backoff)):
                        logger.info("🛑 Sinal de parada limpa recebido (bot.stop). Encerrando loop...")
                        break
                    continue

                if self._sleep_with_stop_check(self.check_interval_seconds):
                    logger.info("🛑 Sinal de parada limpa recebido (bot.stop). Encerrando loop...")
                    break

        except KeyboardInterrupt:
            logger.info("🛑 Execução interrompida pelo usuário (Ctrl+C).")
        finally:
            try:
                if self.positions is not None and self.calib:
                    self._publish_state()
            except Exception:
                pass
            release_single_instance_lock(pid_path=self.pid_path)
            self._log_final_report()

        if exit_code != 0:
            sys.exit(exit_code)


def run_continuous_trading_bot(
    symbol: str = "BTC/USDT",
    timeframe: str = DEFAULT_TIMEFRAME,
    retrain_every_n_candles: Optional[int] = None,
    confidence_threshold: Optional[float] = None,
    stop_loss_pct: Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    horizon_candles: Optional[int] = None,
    check_interval_seconds: int = 10,
    db_path: str = DEFAULT_DB_PATH,
    trading_mode: Optional[str] = None,
    trade_amount_usdt: Optional[float] = None,
    testnet: Optional[bool] = None,
    account: Optional[str] = None,
) -> None:
    """Função de entrada compatível que instancia e executa `TradingBotRunner`."""
    runner = TradingBotRunner(
        symbol=symbol,
        timeframe=timeframe,
        retrain_every_n_candles=retrain_every_n_candles,
        confidence_threshold=confidence_threshold,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        horizon_candles=horizon_candles,
        check_interval_seconds=check_interval_seconds,
        db_path=db_path,
        trading_mode=trading_mode,
        trade_amount_usdt=trade_amount_usdt,
        testnet=testnet,
        account=account,
    )
    runner.run()
