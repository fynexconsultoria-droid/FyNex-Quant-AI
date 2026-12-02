"""
Gerenciador de Posições com Persistência, Proteção de Lucro e Execução Exness/MT5 (FyNex Quant AI)
==================================================================================================
- Modo `paper`: simulação realista com slippage, taxas e barreiras SL/TP + breakeven/trailing.
- Modo `live` / `demo` (MT5): envia ordens reais/demo via MetaTrader 5 (Exness) com SL/TP nativos,
  dimensionamento de lote proporcional ao risco (`contract_size`) e reconciliação real de tickets.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import alerts
from core import error_learning
from core.infra.utils import parse_utc_str, utc_now_str
from core.logging_setup import logger
from core.markets.catalog import MARKET_INSTRUMENTS
from core.markets.xtb_desk import XTBDeskStore
from core.trading.models import Position
from core.trading.profit_protection import compute_profit_protection_stop
from core.trading.risk import RiskManager
from core.trading.store import PositionStore
from strategy_config import PAPER_FEE_PCT, PAPER_SLIPPAGE_PCT

STOP_FALLBACK_EXTRA_PCT = 0.002


def _contract_size_for(symbol: str) -> float:
    inst = MARKET_INSTRUMENTS.get((symbol or "").upper(), {})
    cs = float(inst.get("contract_size", 1.0) or 1.0)
    return cs if (math.isfinite(cs) and cs > 0) else 1.0


class PositionManager:
    """
    Gerencia posição aberta (Paper ou Exness MT5), aplica gestão de risco,
    proteção de lucro (breakeven/trailing) e reconciliação real de tickets MT5.
    """

    def __init__(
        self,
        db,
        exchange: Optional[Any] = None,
        mode: str = "paper",
        symbol: str = "AAPL/USD",
        timeframe: str = "1h",
        stop_loss_pct: float = 0.015,
        take_profit_pct: float = 0.025,
        trade_amount_usdt: float = 50.0,
        use_exchange_oco: bool = False,
        risk: Optional[RiskManager] = None,
        horizon_candles: int = 0,
    ):
        self.db = db
        self.exchange = exchange
        self.mode = mode
        self.is_real = mode in ("live", "mt5_live")
        self.symbol = symbol
        self.timeframe = timeframe
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.trade_amount_usdt = trade_amount_usdt
        self.use_exchange_oco = False  # SL/TP nativos na corretora MT5
        self.risk = risk or RiskManager(
            db,
            mode=mode,
            max_daily_loss_usdt=200.0,
            max_trades_per_day=20,
            max_trade_amount_usdt=max(200.0, float(trade_amount_usdt) * 4.0),
        )
        self.horizon_candles = max(0, int(horizon_candles))
        self.store = PositionStore(db)
        self.position: Optional[Position] = None
        self.consecutive_sell_failures = 0

    @property
    def in_position(self) -> bool:
        return self.position is not None and self.position.status == "OPEN"

    def _clear(self) -> None:
        self.store.delete(self.symbol, self.timeframe, self.mode)
        self.position = None
        self.consecutive_sell_failures = 0

    def _set_order_in_flight(self, active: bool) -> None:
        setter = getattr(self.db, "set_order_in_flight", None)
        if callable(setter):
            try:
                setter(active)
            except Exception:
                pass

    def _is_mt5_position(self, pos: Optional[Position] = None) -> bool:
        p = pos or self.position
        return bool(p is not None and str(p.order_id or "").startswith("MT5_"))

    def unrealized_pnl_usd(self, current_price: float) -> float:
        if not self.position or current_price <= 0:
            return 0.0
        pos = self.position
        side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
        if self._is_mt5_position(pos):
            cs = _contract_size_for(self.symbol)
            return XTBDeskStore.calculate_pnl_usd(
                self.symbol, side_u, pos.quantity, cs, pos.entry_price, current_price
            )
        diff = (pos.entry_price - current_price) if side_u == "SELL" else (current_price - pos.entry_price)
        return diff * pos.quantity

    def _record_exit(
        self,
        exit_price: float,
        reason: str,
        exit_order_id: str = "",
        quantity: Optional[float] = None,
        fee_usd: float = 0.0,
        clear_position: bool = True,
        pnl_usd_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        pos = self.position
        assert pos is not None
        qty = quantity if quantity is not None else pos.quantity
        is_mt5 = self._is_mt5_position(pos)
        cs = _contract_size_for(self.symbol) if is_mt5 else 1.0

        side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
        if is_mt5:
            notional = XTBDeskStore.calculate_notional_usd(self.symbol, qty, pos.entry_price, cs)
            if pnl_usd_override is not None and math.isfinite(float(pnl_usd_override)):
                pnl_usd = float(pnl_usd_override)
            else:
                pnl_usd = XTBDeskStore.calculate_pnl_usd(
                    self.symbol, side_u, qty, cs, pos.entry_price, exit_price
                ) - max(0.0, float(fee_usd or 0.0))
            pnl_pct = (pnl_usd / notional) * 100.0 if notional > 0 else 0.0
            recorded_exit_price = exit_price
        elif not self.is_real:
            if side_u == "SELL":
                effective_entry = pos.entry_price * (1.0 - PAPER_SLIPPAGE_PCT)
                effective_exit = exit_price * (1.0 + PAPER_SLIPPAGE_PCT)
                gross_entry_cost = effective_entry * qty
                gross_exit_proceeds = effective_exit * qty
                total_fees = (gross_entry_cost + gross_exit_proceeds) * PAPER_FEE_PCT
                pnl_usd = (gross_entry_cost - gross_exit_proceeds) - total_fees
            else:
                effective_entry = pos.entry_price * (1.0 + PAPER_SLIPPAGE_PCT)
                effective_exit = exit_price * (1.0 - PAPER_SLIPPAGE_PCT)
                gross_entry_cost = effective_entry * qty
                gross_exit_proceeds = effective_exit * qty
                total_fees = (gross_entry_cost + gross_exit_proceeds) * PAPER_FEE_PCT
                pnl_usd = (gross_exit_proceeds - gross_entry_cost) - total_fees
            pnl_pct = (pnl_usd / gross_entry_cost) * 100.0 if gross_entry_cost > 0 else 0.0
            recorded_exit_price = effective_exit
        else:
            gross_entry_cost = pos.entry_price * qty
            raw_diff = (pos.entry_price - exit_price) if side_u == "SELL" else (exit_price - pos.entry_price)
            pnl_usd = raw_diff * qty - max(0.0, float(fee_usd or 0.0))
            pnl_pct = (pnl_usd / gross_entry_cost) * 100.0 if gross_entry_cost > 0 else 0.0
            recorded_exit_price = exit_price

        exit_time_str = utc_now_str()
        final_order_id = exit_order_id or pos.order_id
        if clear_position and hasattr(self.db, "_get_connection"):
            with self.db._get_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO simulated_trades
                    (symbol, timeframe, model_version, entry_time, entry_price, exit_time, exit_price,
                     reason, pnl_pct, pnl_usd, mode, order_id, quantity)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.symbol,
                        self.timeframe,
                        pos.model_version,
                        pos.entry_time,
                        float(pos.entry_price),
                        exit_time_str,
                        float(recorded_exit_price),
                        reason,
                        float(pnl_pct),
                        float(pnl_usd),
                        self.mode,
                        final_order_id,
                        float(qty),
                    ),
                )
                conn.execute(
                    "DELETE FROM open_positions WHERE symbol = ? AND timeframe = ? AND mode = ?",
                    (self.symbol, self.timeframe, self.mode),
                )
                conn.commit()
            self.position = None
            self.consecutive_sell_failures = 0
        else:
            self.db.record_trade(
                symbol=self.symbol,
                timeframe=self.timeframe,
                model_version=pos.model_version,
                entry_time=pos.entry_time,
                entry_price=pos.entry_price,
                exit_time=exit_time_str,
                exit_price=recorded_exit_price,
                reason=reason,
                pnl_pct=pnl_pct,
                pnl_usd=pnl_usd,
                mode=self.mode,
                order_id=final_order_id,
                quantity=qty,
            )
            if clear_position:
                self._clear()

        if pnl_usd < 0 and getattr(self.db, "db_path", None):
            try:
                el_store = error_learning.ErrorLearningStore(self.db.db_path)
                snap = el_store.get_snapshot(self.symbol, self.timeframe, order_id=final_order_id)
                pm_params = dict((snap or {}).get("parameters") or {})
                pm_params.setdefault("entry_price", float(pos.entry_price))
                pm_params.setdefault("exit_price", float(recorded_exit_price))
                pm_params.setdefault("side", side_u)
                el_store.record_error_postmortem(
                    source="TRADE_LOSS",
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    params=pm_params,
                    outcome_reason=reason,
                    candle_timestamp=(snap or {}).get("candle_timestamp"),
                    model_version=int(pos.model_version or 1),
                    prob_up=float((snap or {}).get("prob_up") or 0.0),
                    pnl_usd=float(pnl_usd),
                    pnl_pct=float(pnl_pct),
                )
            except Exception as err:
                logger.warning(f"[ERROR_LEARNING] Falha ao registrar post-mortem de perda: {err}")

        emoji = "🟢" if pnl_usd >= 0 else "🔴"
        logger.info(
            f"   {emoji} [SAÍDA {self.mode.upper()} | {reason}] {self.symbol} @ ${recorded_exit_price:,.4f} | "
            f"PnL: {pnl_pct:+.2f}% (${pnl_usd:+.2f})"
        )
        alerts.send_alert(
            (
                f"{emoji} SAÍDA [{self.mode.upper()}] {self.symbol} ({reason})\n"
                f"Entrada: ${pos.entry_price:,.4f} → Saída: ${recorded_exit_price:,.4f}\n"
                f"PnL: {pnl_pct:+.2f}% (${pnl_usd:+.2f})"
            ),
            level="TRADE_EXIT",
        )
        return {"exit_price": recorded_exit_price, "pnl_pct": pnl_pct, "pnl_usd": pnl_usd}

    def restore(self) -> None:
        """Restaura posição aberta do SQLite e reconcilia tickets reais contra a corretora Exness MT5."""
        saved = self.store.load(self.symbol, self.timeframe, self.mode)
        if not saved:
            return
        self.position = saved

        if not self.is_real:
            logger.info(
                f"♻️ Posição [{self.mode.upper()}] restaurada: {self.symbol} @ ${saved.entry_price:,.4f} "
                f"(TP=${saved.tp_price:,.4f}, SL=${saved.sl_price:,.4f})"
            )
            return

        # Reconciliação real na corretora Exness MT5
        if self._is_mt5_position(saved):
            ticket_str = str(saved.order_id).split("_", 1)[1]
            if ticket_str.isdigit():
                try:
                    from core import mt5 as mt5_broker

                    acct = mt5_broker.get_mt5_account_summary()
                    if acct.get("connected"):
                        open_tickets = {int(p.get("ticket", 0)) for p in (acct.get("positions") or [])}
                        if int(ticket_str) not in open_tickets:
                            logger.info(
                                f"   ✅ [MT5 RECONCILIAÇÃO] Ticket #{ticket_str} ({self.symbol}) não está mais aberto na corretora "
                                "(encerrado por SL/TP nativo ou manualmente). Registrando saída..."
                            )
                            tick = mt5_broker.fetch_mt5_ticker(self.symbol) or {}
                            exit_p = float(tick.get("bid") or tick.get("price") or saved.entry_price)
                            self._record_exit(exit_p, "MT5_NATIVE_EXIT", saved.order_id, saved.quantity)
                            return
                except Exception as exc:
                    logger.warning(f"⚠️ [MT5] Falha ao reconciliar ticket #{ticket_str} na inicialização: {exc}")
            logger.info(
                f"♻️ Posição MT5 Real restaurada: {self.symbol} Ticket={saved.order_id} @ ${saved.entry_price:,.4f}"
            )
            return

        logger.info(f"♻️ Posição [{self.mode.upper()}] restaurada: {self.symbol} @ ${saved.entry_price:,.4f}")

    def _compute_mt5_lots(self, eff_amount_usdt: float, current_price: float, default_lot: float) -> float:
        """Calcula lotes MT5 proporcionais a `eff_amount_usdt`, respeitando `contract_size` e `min_lot`."""
        inst = MARKET_INSTRUMENTS.get(self.symbol.upper(), {})
        cs = _contract_size_for(self.symbol)
        min_lot = float(inst.get("min_lot", 0.01) or 0.01)
        max_lev = float(inst.get("max_leverage", 20) or 20)
        notional_per_lot = XTBDeskStore.calculate_notional_usd(self.symbol, 1.0, current_price, cs)
        if notional_per_lot <= 0:
            return max(min_lot, float(default_lot))
        # Margem estimada por lote = notional / min(10, max_lev)
        eff_lev = min(10.0, max_lev)
        margin_per_lot = notional_per_lot / max(1.0, eff_lev)
        raw_lots = eff_amount_usdt / max(1e-6, margin_per_lot)
        stepped = round(raw_lots / min_lot) * min_lot
        return round(max(min_lot, min(50.0, stepped)), 4)

    def try_open(
        self,
        current_price: float,
        model_version: int,
        confidence: float,
        side: str = "BUY",
        tp_pct_override: Optional[float] = None,
        sl_pct_override: Optional[float] = None,
        amount_usdt_override: Optional[float] = None,
        entry_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if self.position is not None:
            return False

        side_u = (side or "BUY").strip().upper()
        if side_u not in ("BUY", "SELL"):
            return False

        eff_tp_pct = float(tp_pct_override) if tp_pct_override is not None else self.take_profit_pct
        eff_sl_pct = float(sl_pct_override) if sl_pct_override is not None else self.stop_loss_pct
        eff_amount_usdt = float(amount_usdt_override) if amount_usdt_override is not None else self.trade_amount_usdt

        if not (math.isfinite(current_price) and current_price > 0):
            return False
        if not (math.isfinite(eff_tp_pct) and eff_tp_pct > 0 and math.isfinite(eff_sl_pct) and eff_sl_pct > 0):
            return False
        if not (math.isfinite(eff_amount_usdt) and eff_amount_usdt > 0):
            return False

        allowed, reason = self.risk.can_open(eff_amount_usdt, self.unrealized_pnl_usd(current_price))
        if not allowed:
            logger.warning(f"   🛡️ [RISK] Entrada bloqueada: {reason}")
            return False

        from core import mt5 as mt5_broker

        route_mt5_live, mt5_live_cfg = (
            mt5_broker.should_route_to_mt5(account_mode="live") if self.is_real else (False, {})
        )
        route_mt5_demo, mt5_demo_cfg = (
            mt5_broker.should_route_to_mt5(account_mode="demo") if not self.is_real else (False, {})
        )

        if self.is_real:
            if not route_mt5_live:
                logger.error("   ❌ Conta Real bloqueada: corretora Exness MT5 não configurada em modo Live.")
                return False
            sl_target = current_price * (1.0 + eff_sl_pct) if side_u == "SELL" else current_price * (1.0 - eff_sl_pct)
            tp_target = current_price * (1.0 - eff_tp_pct) if side_u == "SELL" else current_price * (1.0 + eff_tp_pct)
            lots_to_send = self._compute_mt5_lots(
                eff_amount_usdt, current_price, float(mt5_live_cfg.get("default_lot", 0.01))
            )
            self._set_order_in_flight(True)
            try:
                mt5_res = mt5_broker.execute_mt5_market_order(
                    symbol=self.symbol,
                    side=side_u,
                    volume_lots=lots_to_send,
                    sl_price=sl_target,
                    tp_price=tp_target,
                    comment=f"FyNex LIVE v{model_version}",
                )
            finally:
                self._set_order_in_flight(False)
            if not mt5_res.get("success"):
                err_txt = f"❌ OPERAÇÃO FALHOU NA CORRETORA EXNESS MT5 ({self.symbol}): {mt5_res.get('message')}"
                logger.error("   " + err_txt)
                alerts.send_alert(err_txt, level="TRADE_FAIL")
                return False
            entry_price = float(mt5_res.get("price") or current_price)
            qty = float(mt5_res.get("lots") or lots_to_send)
            order_id = f"MT5_{mt5_res['order_id']}"
        elif route_mt5_demo:
            sl_target = current_price * (1.0 + eff_sl_pct) if side_u == "SELL" else current_price * (1.0 - eff_sl_pct)
            tp_target = current_price * (1.0 - eff_tp_pct) if side_u == "SELL" else current_price * (1.0 + eff_tp_pct)
            mt5_res = mt5_broker.execute_mt5_market_order(
                symbol=self.symbol,
                side=side_u,
                volume_lots=float(mt5_demo_cfg.get("default_lot", 0.01)),
                sl_price=sl_target,
                tp_price=tp_target,
                comment=f"FyNex DEMO v{model_version}",
            )
            if mt5_res.get("success"):
                entry_price = float(mt5_res.get("price") or current_price)
                qty = float(mt5_res.get("lots") or mt5_demo_cfg.get("default_lot", 0.01))
                order_id = f"MT5_{mt5_res['order_id']}"
                logger.info(f"   ✅ [EXNESS MT5 DEMO] Ordem {side_u} executada: {order_id} ({self.symbol} @ ${entry_price:,.4f} | {qty} lote)")
            else:
                logger.warning(
                    f"   ⚠️ [EXNESS MT5 DEMO] Falha ao enviar ordem {side_u} em {self.symbol}: {mt5_res.get('message')}. "
                    f"Registrando fallback PAPER local."
                )
                entry_price = current_price
                qty = eff_amount_usdt / current_price
                order_id = f"PAPER_{int(parse_utc_str(utc_now_str()).timestamp()) if parse_utc_str(utc_now_str()) else 0}"
        else:
            entry_price = current_price
            qty = eff_amount_usdt / current_price
            order_id = f"PAPER_{int(parse_utc_str(utc_now_str()).timestamp()) if parse_utc_str(utc_now_str()) else 0}"

        self.position = Position(
            symbol=self.symbol,
            timeframe=self.timeframe,
            mode=self.mode,
            model_version=model_version,
            entry_time=utc_now_str(),
            entry_price=entry_price,
            quantity=qty,
            order_id=order_id,
            sl_price=entry_price * (1.0 + eff_sl_pct) if side_u == "SELL" else entry_price * (1.0 - eff_sl_pct),
            tp_price=entry_price * (1.0 - eff_tp_pct) if side_u == "SELL" else entry_price * (1.0 + eff_tp_pct),
            oco_list_id="",
            base_balance_before=0.0,
            status="OPEN",
            side=side_u,
        )
        self.store.save(self.position)

        if getattr(self.db, "db_path", None) and isinstance(entry_context, dict):
            try:
                feats = entry_context.get("features") if isinstance(entry_context.get("features"), dict) else {}
                macro = entry_context.get("macro") if isinstance(entry_context.get("macro"), dict) else None
                error_learning.ErrorLearningStore(self.db.db_path).save_decision_snapshot(
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    features_row=feats,
                    macro_snapshot=macro,
                    prob_up=float(prob_up),
                    model_version=int(model_version),
                    candle_timestamp=entry_context.get("candle_timestamp"),
                    prediction_id=entry_context.get("prediction_id"),
                    order_id=order_id,
                    extra={"mode": self.mode, "side": side_u, "entry_time": self.position.entry_time},
                )
            except Exception as snap_err:
                logger.warning(f"[ERROR_LEARNING] Falha ao salvar snapshot de decisão: {snap_err}")

        logger.info(
            f"   🟢 [ENTRADA {self.mode.upper()}] {self.symbol} @ ${entry_price:,.4f} | "
            f"Qtd={qty:.4f} | TP=${self.position.tp_price:,.4f} | SL=${self.position.sl_price:,.4f}"
        )
        alerts.send_alert(
            (
                f"🚀 ENTRADA [{self.mode.upper()}] {self.symbol}\n"
                f"Preço: ${entry_price:,.4f} | Alocação: ${eff_amount_usdt:,.2f}\n"
                f"Take Profit: ${self.position.tp_price:,.4f} (+{eff_tp_pct * 100:.2f}%)\n"
                f"Stop Loss: ${self.position.sl_price:,.4f} (-{eff_sl_pct * 100:.2f}%)\n"
                f"Confiança IA: {confidence:.1%} | Ordem: {order_id}"
            ),
            level="TRADE_ENTRY",
        )
        return True

    def close(self, reason: str, current_price: float) -> bool:
        if not self.in_position:
            return False
        pos = self.position
        assert pos is not None

        if self._is_mt5_position(pos) and self.is_real:
            ticket_str = str(pos.order_id).split("_", 1)[1]
            if not ticket_str.isdigit():
                logger.critical(f"   🆘 [MT5] Ticket inválido '{pos.order_id}' — mantendo posição para auditoria manual.")
                return False
            self._set_order_in_flight(True)
            try:
                from core import mt5 as mt5_broker

                close_res = mt5_broker.close_mt5_position(int(ticket_str))
            except Exception as mt5_close_err:
                close_res = {"success": False, "message": str(mt5_close_err)}
            finally:
                self._set_order_in_flight(False)

            if close_res.get("success"):
                final_p = float(close_res.get("close_price") or current_price)
                self._record_exit(final_p, reason, pos.order_id, pos.quantity)
                return True

            # Falhou ao fechar: verifica se o ticket ainda existe aberto na corretora antes de apagar localmente
            still_open = True
            try:
                from core import mt5 as mt5_broker

                acct = mt5_broker.get_mt5_account_summary()
                if acct.get("connected"):
                    open_tickets = {int(p.get("ticket", 0)) for p in (acct.get("positions") or [])}
                    still_open = int(ticket_str) in open_tickets
            except Exception:
                still_open = True

            if not still_open:
                logger.info(f"   ✅ [MT5] Ticket #{ticket_str} já encerrado na corretora — sincronizando saída local.")
                self._record_exit(current_price, f"{reason}_MT5_SYNC", pos.order_id, pos.quantity)
                return True

            self.consecutive_sell_failures += 1
            err_msg = close_res.get("message", "Erro desconhecido")
            logger.critical(
                f"   🆘 [MT5] Falha ao fechar ticket #{ticket_str} ({self.symbol}): {err_msg}. "
                "Posição MANTIDA aberta no SQLite para nova tentativa."
            )
            alerts.send_alert(
                f"🆘 FALHA AO FECHAR POSIÇÃO REAL MT5 #{ticket_str} ({self.symbol}): {err_msg}",
                level="CRITICAL",
            )
            return False

        if self._is_mt5_position(pos) and not self.is_real:
            ticket_str = str(pos.order_id).split("_", 1)[1]
            if ticket_str.isdigit():
                try:
                    from core import mt5 as mt5_broker

                    close_res = mt5_broker.close_mt5_position(int(ticket_str))
                    if close_res.get("success") and close_res.get("close_price"):
                        current_price = float(close_res["close_price"])
                except Exception as exc:
                    logger.warning(f"   ⚠️ [MT5 DEMO] Falha ao fechar ticket #{ticket_str}: {exc}")
            self._record_exit(current_price, reason)
            return True

        self._record_exit(current_price, reason)
        return True

    def _apply_profit_protection(self, current_price: float) -> None:
        pos = self.position
        if pos is None or current_price <= 0:
            return
        side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
        decision = compute_profit_protection_stop(
            entry_price=pos.entry_price,
            tp_price=pos.tp_price,
            current_sl=pos.sl_price,
            high_check=current_price,
            current_price=current_price,
            side=side_u,
        )
        if not decision.should_update:
            return
        new_sl = decision.new_sl
        stage = "TRAILING" if decision.progress >= 0.80 else "BREAKEVEN"
        mt5_sync_tag = ""
        if self._is_mt5_position(pos):
            ticket_str = str(pos.order_id).split("_", 1)[1]
            if ticket_str.isdigit():
                try:
                    from core import mt5 as mt5_broker

                    mod_res = mt5_broker.modify_mt5_position_sl_tp(
                        int(ticket_str), sl_price=new_sl, tp_price=pos.tp_price
                    )
                    if mod_res.get("success"):
                        mt5_sync_tag = f" [SL atualizado nativamente na Exness MT5 #{ticket_str}]"
                    else:
                        logger.warning(
                            f"   ⚠️ [MT5 SLTP] Não foi possível mover SL #{ticket_str}: {mod_res.get('message')} — mantendo SL anterior localmente."
                        )
                        return
                except Exception as exc:
                    logger.warning(f"   ⚠️ [MT5 SLTP] Erro ao atualizar SL #{ticket_str}: {exc} — mantendo SL anterior localmente.")
                    return
        pos.sl_price = new_sl
        self.store.save(pos)
        logger.info(
            f"   🛡️ [PROTEÇÃO {stage} | {side_u}] {self.symbol} SL ajustado para ${new_sl:,.4f} "
            f"(preço atual ${current_price:,.4f}){mt5_sync_tag}"
        )

    def status_label(self) -> str:
        """Retorna rótulo legível do estado atual da posição para logs/heartbeat."""
        pos = self.position
        if pos is None:
            return "FORA (Aguardando)"
        side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
        return (
            f"{side_u} @ ${pos.entry_price:,.4f} "
            f"(SL=${pos.sl_price:,.4f} | TP=${pos.tp_price:,.4f})"
        )

    def check_exits(
        self,
        current_price: float,
        tf_seconds: int = 0,
        *,
        candle_high: Optional[float] = None,
        candle_low: Optional[float] = None,
        candle_open_ts_ms: Optional[int] = None,
    ) -> Optional[str]:
        if not self.in_position:
            return None
        pos = self.position
        assert pos is not None

        if self._is_mt5_position(pos) and self.is_real:
            # Verifica se SL/TP nativo já encerrou a posição na corretora
            ticket_str = str(pos.order_id).split("_", 1)[1]
            if ticket_str.isdigit():
                try:
                    from core import mt5 as mt5_broker

                    acct = mt5_broker.get_mt5_account_summary()
                    if acct.get("connected"):
                        open_tickets = {int(p.get("ticket", 0)) for p in (acct.get("positions") or [])}
                        if int(ticket_str) not in open_tickets:
                            self._record_exit(current_price, "MT5_SL_TP", pos.order_id, pos.quantity)
                            return "MT5_SL_TP"
                except Exception:
                    pass

        self._apply_profit_protection(current_price)

        # Usa pavios intrabar apenas se o candle abriu após a entrada (evita stop fantasma em candle da entrada)
        use_wicks = False
        if candle_high is not None and candle_low is not None and candle_open_ts_ms is not None:
            entry_dt = parse_utc_str(pos.entry_time)
            if entry_dt is not None:
                entry_ms = int(entry_dt.timestamp() * 1000)
                if int(candle_open_ts_ms) >= entry_ms:
                    use_wicks = True

        side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
        if side_u == "SELL":
            sl_check_price = max(current_price, float(candle_high)) if (use_wicks and candle_high is not None) else current_price
            tp_check_price = min(current_price, float(candle_low)) if (use_wicks and candle_low is not None) else current_price
            if sl_check_price >= pos.sl_price:
                reason = "TRAILING_STOP" if pos.sl_price < pos.entry_price * 0.997 else (
                    "BREAKEVEN" if pos.sl_price <= pos.entry_price else "STOP_LOSS"
                )
                exec_exit = pos.sl_price if (use_wicks and not self.is_real and not self._is_mt5_position(pos)) else current_price
                if self.close(reason, exec_exit):
                    return reason
                return None
            if tp_check_price <= pos.tp_price:
                exec_exit = pos.tp_price if (use_wicks and not self.is_real and not self._is_mt5_position(pos)) else current_price
                if self.close("TAKE_PROFIT", exec_exit):
                    return "TAKE_PROFIT"
                return None
        else:
            sl_check_price = min(current_price, float(candle_low)) if (use_wicks and candle_low is not None) else current_price
            tp_check_price = max(current_price, float(candle_high)) if (use_wicks and candle_high is not None) else current_price
            if sl_check_price <= pos.sl_price:
                reason = "TRAILING_STOP" if pos.sl_price > pos.entry_price * 1.003 else (
                    "BREAKEVEN" if pos.sl_price >= pos.entry_price else "STOP_LOSS"
                )
                exec_exit = pos.sl_price if (use_wicks and not self.is_real and not self._is_mt5_position(pos)) else current_price
                if self.close(reason, exec_exit):
                    return reason
                return None

            if tp_check_price >= pos.tp_price:
                exec_exit = pos.tp_price if (use_wicks and not self.is_real and not self._is_mt5_position(pos)) else current_price
                if self.close("TAKE_PROFIT", exec_exit):
                    return "TAKE_PROFIT"
                return None

        if self.horizon_candles > 0 and tf_seconds > 0:
            entry_dt = parse_utc_str(pos.entry_time)
            now_dt = parse_utc_str(utc_now_str())
            if entry_dt is not None and now_dt is not None:
                elapsed_sec = (now_dt - entry_dt).total_seconds()
                if elapsed_sec >= (self.horizon_candles * tf_seconds):
                    if self.close("TIME_BARRIER", current_price):
                        return "TIME_BARRIER"
        return None
