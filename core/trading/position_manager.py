"""
Gerenciador de Posições com Persistência, Proteção de Lucro e Execução Exness/MT5 (FyNex Quant AI)
==================================================================================================
- Modo `paper`: simulação realista com slippage, taxas e barreiras SL/TP + breakeven/trailing.
- Modo `live` / `demo` (MT5): envia ordens reais/demo via MetaTrader 5 (Exness) com SL/TP nativos,
  dimensionamento de lote proporcional ao risco (`contract_size`) e reconciliação real de tickets.
"""

from __future__ import annotations

import math
import threading
import time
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
        self._lock = threading.RLock()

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
            acc = "live" if self.is_real else "demo"
            try:
                setter(active, account=acc)
            except TypeError:
                try:
                    setter(active)
                except Exception as exc:
                    logger.warning(f"⚠️ [ORDER_IN_FLIGHT] Falha ao atualizar flag ({acc}): {exc}")
            except Exception as exc:
                logger.warning(f"⚠️ [ORDER_IN_FLIGHT] Falha ao atualizar flag ({acc}): {exc}")

    def _is_mt5_position(self, pos: Optional[Position] = None) -> bool:
        p = pos or self.position
        return bool(p is not None and str(p.order_id or "").startswith("MT5_"))

    def unrealized_pnl_usd(self, current_price: float) -> float:
        if not self.position or not (math.isfinite(float(current_price)) and float(current_price) > 0):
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
            try:
                conn_ctx = self.db._get_connection(write_immediate=True)
            except TypeError:
                conn_ctx = self.db._get_connection()
            with conn_ctx as conn:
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

        auto_analysis_line = ""
        if pnl_usd < 0 and getattr(self.db, "db_path", None):
            try:
                el_store = error_learning.ErrorLearningStore(self.db.db_path)
                snap = el_store.get_snapshot(self.symbol, self.timeframe, order_id=final_order_id)
                pm_params = dict((snap or {}).get("parameters") or {})
                pm_params.setdefault("entry_price", float(pos.entry_price))
                pm_params.setdefault("exit_price", float(recorded_exit_price))
                pm_params.setdefault("side", side_u)
                pm_res = el_store.record_error_postmortem(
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
                primary_label = str((pm_res or {}).get("primary_label") or (pm_res or {}).get("primary_cause") or "").strip()
                if primary_label:
                    auto_analysis_line = f"\nAuto-análise: {primary_label}"
            except Exception as err:
                logger.warning(f"[ERROR_LEARNING] Falha ao registrar post-mortem de perda: {err}")

        emoji = "🟢" if pnl_usd > 0 else ("🔴" if pnl_usd < 0 else "⚪")
        verdict = "DEU RESULTADO (LUCRO)" if pnl_usd > 0 else ("PREJUÍZO" if pnl_usd < 0 else "EMPATE")
        logger.info(
            f"   {emoji} [SAÍDA {self.mode.upper()} | {reason}] {self.symbol} @ ${recorded_exit_price:,.4f} | "
            f"PnL: {pnl_pct:+.2f}% (${pnl_usd:+.2f}) — {verdict}"
        )
        alerts.send_alert(
            (
                f"{emoji} SAÍDA [{self.mode.upper()}] {self.symbol} ({reason}) — {verdict}\n"
                f"Entrada: ${pos.entry_price:,.4f} → Saída: ${recorded_exit_price:,.4f}\n"
                f"PnL: {pnl_pct:+.2f}% (${pnl_usd:+.2f}){auto_analysis_line}"
            ),
            level="TRADE_EXIT",
        )
        return {"exit_price": recorded_exit_price, "pnl_pct": pnl_pct, "pnl_usd": pnl_usd}

    def _reconcile_mt5_closed_position(
        self,
        pos: Position,
        fallback_price: float,
        default_reason: str,
    ) -> Optional[str]:
        """
        Reconcilia posição MT5 (Live ou Demo) contra a corretora.
        Só encerra localmente quando `connected=True` AND `positions_ok=True` (evita
        falsa reconciliação em erro de IPC) e consulta `history_deals_get` para preço/PnL reais.
        """
        if not self._is_mt5_position(pos):
            return None
        ticket_str = str(pos.order_id).split("_", 1)[1]
        if not ticket_str.isdigit():
            return None
        ticket_int = int(ticket_str)
        try:
            from core import mt5 as mt5_broker

            acct = mt5_broker.get_mt5_account_summary()
            if not (acct.get("connected") and acct.get("positions_ok", True)):
                logger.debug(
                    f"[MT5 RECONCILIAÇÃO] Ignorada para #{ticket_int}: "
                    f"connected={acct.get('connected')} positions_ok={acct.get('positions_ok')}"
                )
                return None
            open_tickets = {int(p.get("ticket", 0)) for p in (acct.get("positions") or [])}
            if ticket_int in open_tickets:
                return None

            deal = (
                mt5_broker.get_mt5_position_close_deal(ticket_int)
                if hasattr(mt5_broker, "get_mt5_position_close_deal")
                else None
            )
            if deal is not None:
                exit_p = float(deal.get("exit_price") or fallback_price or pos.entry_price)
                exit_reason = str(deal.get("reason") or default_reason)
                pnl_override = deal.get("net_pnl_usd")
                logger.info(
                    f"   ✅ [MT5 RECONCILIAÇÃO] Ticket #{ticket_int} ({self.symbol}) encerrado na corretora "
                    f"({exit_reason} @ {exit_p}, PnL líquido=${pnl_override})."
                )
                self._record_exit(
                    exit_p,
                    exit_reason,
                    pos.order_id,
                    pos.quantity,
                    pnl_usd_override=pnl_override,
                )
                return exit_reason

            # Sem deal no histórico: se o terminal está conectado e `positions_ok=True` (ex.: mock ou histórico atrasado),
            # usa cotação coerente com o lado (bid para BUY, ask para SELL).
            side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
            tick = mt5_broker.fetch_mt5_ticker(self.symbol) or {}
            px_key = "ask" if side_u == "SELL" else "bid"
            exit_p = float(tick.get(px_key) or tick.get("price") or fallback_price or pos.entry_price)
            logger.info(
                f"   ✅ [MT5 RECONCILIAÇÃO] Ticket #{ticket_int} ({self.symbol}) ausente nas posições abertas "
                f"(encerrado nativamente na corretora). Registrando saída @ {exit_p}."
            )
            self._record_exit(exit_p, default_reason, pos.order_id, pos.quantity)
            return default_reason
        except Exception as exc:
            logger.warning(f"⚠️ [MT5] Falha ao reconciliar ticket #{ticket_int}: {exc}")
            return None

    def restore(self) -> None:
        """Restaura posição aberta do SQLite e reconcilia tickets MT5 (Live e Demo) contra a corretora."""
        saved = self.store.load(self.symbol, self.timeframe, self.mode)
        if not saved:
            return
        self.position = saved

        if self._is_mt5_position(saved):
            reconciled = self._reconcile_mt5_closed_position(saved, saved.entry_price, "MT5_NATIVE_EXIT")
            if reconciled is not None:
                return
            logger.info(
                f"♻️ Posição MT5 [{self.mode.upper()}] restaurada: {self.symbol} "
                f"Ticket={saved.order_id} @ ${saved.entry_price:,.4f}"
            )
            return

        logger.info(
            f"♻️ Posição [{self.mode.upper()}] restaurada: {self.symbol} @ ${saved.entry_price:,.4f} "
            f"(TP=${saved.tp_price:,.4f}, SL=${saved.sl_price:,.4f})"
        )

    def _compute_mt5_lots(
        self,
        eff_amount_usdt: float,
        current_price: float,
        default_lot: float,
        *,
        sl_pct: Optional[float] = None,
        side: str = "BUY",
        strict: bool = True,
        approved_lots: Optional[float] = None,
    ) -> Optional[float]:
        """
        Calcula lotes MT5 usando especificações reais da corretora (`mt5.symbol_info()` e `order_calc_margin()`).
        - Sem alavancagem fixa 10× oculta (dimensiona pelo nocional real / risco até o SL),
          exceto quando `approved_lots` validado pelo `MicroBankrollManager` é informado (ainda sujeito
          a risco máximo diário e margem real `order_calc_margin`).
        - Arredonda para BAIXO no `volume_step` e, em modo `strict=True` (Conta Real),
          **recusa a ordem** (`return None`) se o lote ficar abaixo de `volume_min` (nunca arredonda para cima).
        """
        from core import mt5 as mt5_broker

        inst = MARKET_INSTRUMENTS.get(self.symbol.upper(), {})
        spec = mt5_broker.get_mt5_symbol_spec(self.symbol) if hasattr(mt5_broker, "get_mt5_symbol_spec") else None

        if spec and float(spec.get("trade_contract_size") or 0.0) > 0:
            cs = float(spec["trade_contract_size"])
        else:
            cs = _contract_size_for(self.symbol)

        vol_min = float((spec or {}).get("volume_min") or inst.get("min_lot", 0.01) or 0.01)
        vol_max = float((spec or {}).get("volume_max") or 50.0)
        vol_step = float((spec or {}).get("volume_step") or vol_min or 0.01)

        notional_per_lot = XTBDeskStore.calculate_notional_usd(self.symbol, 1.0, current_price, cs)
        if notional_per_lot <= 0:
            if strict:
                return None
            return round(max(vol_min, float(default_lot)), 4)

        # 1) Limite por exposição nocional (ou lote explicitamente aprovado pelo Micro-Caixa)
        if approved_lots is not None and math.isfinite(float(approved_lots)) and float(approved_lots) > 0:
            raw_lots = float(approved_lots)
        else:
            raw_lots = eff_amount_usdt / max(1e-6, notional_per_lot)

        # 2) Limite adicional por risco máximo em USD até o Stop Loss (protege MAX_DAILY_LOSS_USDT)
        if sl_pct is not None and sl_pct > 0 and self.risk is not None:
            max_risk_usd = max(1.0, float(self.risk.max_daily_loss_usdt) * 0.5)
            loss_per_lot = notional_per_lot * float(sl_pct)
            if loss_per_lot > 0:
                raw_lots = min(raw_lots, max_risk_usd / loss_per_lot)

        # 3) Limite pela margem real exigida pela corretora (`order_calc_margin`)
        if hasattr(mt5_broker, "calc_mt5_margin"):
            margin_1_lot = mt5_broker.calc_mt5_margin(self.symbol, side, 1.0, current_price)
            if margin_1_lot is not None and margin_1_lot > 0:
                raw_lots = min(raw_lots, eff_amount_usdt / margin_1_lot)

        # Arredonda SEMPRE para baixo no `volume_step`
        stepped = math.floor((raw_lots + 1e-12) / vol_step) * vol_step
        stepped = round(min(vol_max, 50.0, stepped), 4)
        if stepped < vol_min:
            if strict:
                logger.warning(
                    f"   🛡️ [LOTE MT5 RECUSADO] Alocação ${eff_amount_usdt:.2f} em {self.symbol} gera "
                    f"{raw_lots:.5f} lote(s) < mínimo da corretora ({vol_min}). Nunca arredondando para cima em Live."
                )
                return None
            return round(min(vol_max, max(vol_min, float(default_lot))), 4)
        return stepped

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
        with self._lock:
            return self._try_open_locked(
                current_price,
                model_version,
                confidence,
                side=side,
                tp_pct_override=tp_pct_override,
                sl_pct_override=sl_pct_override,
                amount_usdt_override=amount_usdt_override,
                entry_context=entry_context,
            )

    def _try_open_locked(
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

        from core import mt5 as mt5_broker

        # Inclui drawdown flutuante global de outras posições abertas na conta MT5 (fail-closed em Live)
        global_unrealized = self.unrealized_pnl_usd(current_price)
        if self.is_real:
            try:
                acct_snap = mt5_broker.get_mt5_account_summary()
                if not acct_snap.get("connected") or not acct_snap.get("positions_ok", True):
                    logger.warning(
                        "   🛡️ [RISK LIVE FAIL-CLOSED] Snapshot MT5 indisponível ao checar drawdown global — entrada bloqueada."
                    )
                    return False
                mt5_float = float(acct_snap.get("floating_pnl_usd", 0.0) or 0.0)
                if math.isfinite(mt5_float):
                    global_unrealized = min(global_unrealized, mt5_float)
            except Exception as snap_err:
                logger.warning(f"   🛡️ [RISK LIVE FAIL-CLOSED] Erro ao consultar drawdown global MT5: {snap_err}")
                return False

        allowed, reason = self.risk.can_open(eff_amount_usdt, global_unrealized)
        if not allowed:
            logger.warning(f"   🛡️ [RISK] Entrada bloqueada: {reason}")
            return False

        route_mt5_live, mt5_live_cfg = (
            mt5_broker.should_route_to_mt5(account_mode="live") if self.is_real else (False, {})
        )
        route_mt5_demo, mt5_demo_cfg = (
            mt5_broker.should_route_to_mt5(account_mode="demo") if not self.is_real else (False, {})
        )

        mt5_sl_filled: Optional[float] = None
        mt5_tp_filled: Optional[float] = None
        mb_plan = (entry_context or {}).get("micro_bankroll_plan") if isinstance(entry_context, dict) else None
        approved_micro_lots = (
            float(mb_plan["micro_lots"])
            if (isinstance(mb_plan, dict) and mb_plan.get("micro_lots") is not None)
            else None
        )

        if self.is_real:
            if not route_mt5_live:
                logger.error("   ❌ Conta Real bloqueada: corretora Exness MT5 não configurada em modo Live.")
                return False
            live_tick = mt5_broker.fetch_mt5_ticker(self.symbol) or {}
            ref_price = float(
                (live_tick.get("ask") if side_u == "BUY" else live_tick.get("bid"))
                or live_tick.get("price")
                or current_price
            )
            if not (math.isfinite(ref_price) and ref_price > 0):
                ref_price = current_price
            sl_target = ref_price * (1.0 + eff_sl_pct) if side_u == "SELL" else ref_price * (1.0 - eff_sl_pct)
            tp_target = ref_price * (1.0 - eff_tp_pct) if side_u == "SELL" else ref_price * (1.0 + eff_tp_pct)
            lots_to_send = self._compute_mt5_lots(
                eff_amount_usdt,
                ref_price,
                float(mt5_live_cfg.get("default_lot", 0.01)),
                sl_pct=eff_sl_pct,
                side=side_u,
                strict=True,
                approved_lots=approved_micro_lots,
            )
            if lots_to_send is None or lots_to_send <= 0:
                logger.warning(
                    f"   🛡️ [RISK] Ordem Live bloqueada em {self.symbol}: alocação ${eff_amount_usdt:.2f} "
                    "abaixo do lote mínimo da corretora."
                )
                return False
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
                try:
                    alerts.send_alert(err_txt, level="TRADE_FAIL")
                except Exception:
                    pass
                return False
            raw_oid = str(mt5_res.get("order_id") or mt5_res.get("deal_id") or "").strip()
            if not (raw_oid.isdigit() and int(raw_oid) > 0):
                fallback_id = f"MT5_UNRESOLVED_{int(time.time())}"
                logger.critical(
                    f"   🆘 [MT5 LIVE] Ordem preenchida sem ticket numérico válido ('{raw_oid}') em {self.symbol}! "
                    f"Persistindo como '{fallback_id}' para evitar posição órfã."
                )
                try:
                    alerts.send_alert(
                        f"🆘 ORDEM MT5 SEM TICKET NUMÉRICO ({self.symbol}): order_id='{raw_oid}' — reconcilie no terminal!",
                        level="CRITICAL",
                    )
                except Exception:
                    pass
                order_id = fallback_id
            else:
                order_id = f"MT5_{raw_oid}"
            entry_price = float(mt5_res.get("price") or ref_price)
            qty = float(mt5_res.get("lots") or lots_to_send)
            mt5_sl_filled = mt5_res.get("sl_price")
            mt5_tp_filled = mt5_res.get("tp_price")
        elif route_mt5_demo:
            live_tick = mt5_broker.fetch_mt5_ticker(self.symbol) or {}
            ref_price = float(
                (live_tick.get("ask") if side_u == "BUY" else live_tick.get("bid"))
                or live_tick.get("price")
                or current_price
            )
            if not (math.isfinite(ref_price) and ref_price > 0):
                ref_price = current_price
            sl_target = ref_price * (1.0 + eff_sl_pct) if side_u == "SELL" else ref_price * (1.0 - eff_sl_pct)
            tp_target = ref_price * (1.0 - eff_tp_pct) if side_u == "SELL" else ref_price * (1.0 + eff_tp_pct)
            demo_lots = self._compute_mt5_lots(
                eff_amount_usdt,
                ref_price,
                float(mt5_demo_cfg.get("default_lot", 0.01)),
                sl_pct=eff_sl_pct,
                side=side_u,
                strict=False,
            ) or float(mt5_demo_cfg.get("default_lot", 0.01))
            mt5_res = mt5_broker.execute_mt5_market_order(
                symbol=self.symbol,
                side=side_u,
                volume_lots=demo_lots,
                sl_price=sl_target,
                tp_price=tp_target,
                comment=f"FyNex DEMO v{model_version}",
            )
            if mt5_res.get("success") and str(mt5_res.get("order_id") or "").strip().isdigit():
                entry_price = float(mt5_res.get("price") or ref_price)
                qty = float(mt5_res.get("lots") or demo_lots)
                order_id = f"MT5_{str(mt5_res['order_id']).strip()}"
                mt5_sl_filled = mt5_res.get("sl_price")
                mt5_tp_filled = mt5_res.get("tp_price")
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

        final_sl = (
            float(mt5_sl_filled)
            if (mt5_sl_filled is not None and math.isfinite(float(mt5_sl_filled)) and float(mt5_sl_filled) > 0)
            else (entry_price * (1.0 + eff_sl_pct) if side_u == "SELL" else entry_price * (1.0 - eff_sl_pct))
        )
        final_tp = (
            float(mt5_tp_filled)
            if (mt5_tp_filled is not None and math.isfinite(float(mt5_tp_filled)) and float(mt5_tp_filled) > 0)
            else (entry_price * (1.0 - eff_tp_pct) if side_u == "SELL" else entry_price * (1.0 + eff_tp_pct))
        )

        self.position = Position(
            symbol=self.symbol,
            timeframe=self.timeframe,
            mode=self.mode,
            model_version=model_version,
            entry_time=utc_now_str(),
            entry_price=entry_price,
            quantity=qty,
            order_id=order_id,
            sl_price=final_sl,
            tp_price=final_tp,
            oco_list_id="",
            base_balance_before=0.0,
            status="OPEN",
            side=side_u,
        )
        for attempt in range(3):
            try:
                self.store.save(self.position)
                break
            except Exception as save_err:
                if attempt == 2:
                    logger.critical(f"   🆘 [POSITION STORE] Falha ao persistir posição {order_id}: {save_err}")
                    if not self.is_real:
                        raise
                else:
                    time.sleep(0.15 * (attempt + 1))

        if getattr(self.db, "db_path", None) and isinstance(entry_context, dict):
            try:
                feats = entry_context.get("features") if isinstance(entry_context.get("features"), dict) else {}
                macro = entry_context.get("macro") if isinstance(entry_context.get("macro"), dict) else None
                error_learning.ErrorLearningStore(self.db.db_path).save_decision_snapshot(
                    symbol=self.symbol,
                    timeframe=self.timeframe,
                    features_row=feats,
                    macro_snapshot=macro,
                    prob_up=float(confidence),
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
        try:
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
        except Exception as alert_err:
            logger.warning(f"   ⚠️ [ALERTA] Posição {order_id} aberta, mas falha ao enviar notificação: {alert_err}")
        return True

    def close(self, reason: str, current_price: float) -> bool:
        with self._lock:
            return self._close_locked(reason, current_price)

    def _close_locked(self, reason: str, current_price: float) -> bool:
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
                if close_res.get("partial") and float(close_res.get("remaining_volume") or 0.0) > 0.0:
                    closed_vol = float(close_res.get("closed_volume") or 0.0)
                    rem_vol = float(close_res["remaining_volume"])
                    if closed_vol > 0:
                        self._record_exit(
                            final_p,
                            f"{reason}_PARTIAL",
                            pos.order_id,
                            closed_vol,
                            clear_position=False,
                        )
                    pos.quantity = rem_vol
                    self.store.save(pos)
                    logger.warning(
                        f"   ⚠️ [MT5 PARTIAL CLOSE] Ticket #{ticket_str} ({self.symbol}): "
                        f"fechado {closed_vol}, restante {rem_vol} mantido aberto no SQLite."
                    )
                    return False
                real_pnl_override = None
                try:
                    from core import mt5 as mt5_broker

                    deal = mt5_broker.get_mt5_position_close_deal(int(ticket_str))
                    if deal is not None and deal.get("net_pnl_usd") is not None:
                        real_pnl_override = float(deal["net_pnl_usd"])
                        if deal.get("exit_price") and float(deal["exit_price"]) > 0:
                            final_p = float(deal["exit_price"])
                except Exception:
                    pass
                self._record_exit(final_p, reason, pos.order_id, pos.quantity, pnl_usd_override=real_pnl_override)
                return True

            # Falhou ao fechar: só sincroniza saída se connected=True AND positions_ok=True e ticket ausente
            still_open = True
            try:
                from core import mt5 as mt5_broker

                acct = mt5_broker.get_mt5_account_summary()
                if acct.get("connected") and acct.get("positions_ok", True):
                    open_tickets = {int(p.get("ticket", 0)) for p in (acct.get("positions") or [])}
                    still_open = int(ticket_str) in open_tickets
            except Exception:
                still_open = True

            if not still_open:
                reconciled = self._reconcile_mt5_closed_position(pos, current_price, f"{reason}_MT5_SYNC")
                if reconciled is not None:
                    return True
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
                    if close_res.get("success"):
                        final_p = float(close_res.get("close_price") or current_price)
                        if close_res.get("partial") and float(close_res.get("remaining_volume") or 0.0) > 0.0:
                            closed_vol = float(close_res.get("closed_volume") or 0.0)
                            rem_vol = float(close_res["remaining_volume"])
                            if closed_vol > 0:
                                self._record_exit(final_p, f"{reason}_PARTIAL", pos.order_id, closed_vol, clear_position=False)
                            pos.quantity = rem_vol
                            self.store.save(pos)
                            return False
                        self._record_exit(final_p, reason)
                        return True
                    # Se falhou em Demo, só remove localmente se connected=True AND positions_ok=True e ticket ausente
                    acct = mt5_broker.get_mt5_account_summary()
                    if not acct.get("connected") or not acct.get("positions_ok", True):
                        logger.warning(
                            f"   ⚠️ [MT5 DEMO] Sem confirmação IPC para ticket #{ticket_str} — mantendo aberto no SQLite (fail-closed)."
                        )
                        return False
                    open_tickets = {int(p.get("ticket", 0)) for p in (acct.get("positions") or [])}
                    if int(ticket_str) in open_tickets:
                        logger.warning(
                            f"   ⚠️ [MT5 DEMO] Ticket #{ticket_str} permanece aberto na corretora "
                            f"({close_res.get('message')}) — mantendo no SQLite."
                        )
                        return False
                except Exception as exc:
                    logger.warning(f"   ⚠️ [MT5 DEMO] Falha ao fechar ticket #{ticket_str}: {exc} — mantendo no SQLite.")
                    return False
            self._record_exit(current_price, reason)
            return True

        self._record_exit(current_price, reason)
        return True

    def _apply_profit_protection(
        self,
        current_price: float,
        *,
        high_check: Optional[float] = None,
    ) -> None:
        pos = self.position
        if pos is None or not (math.isfinite(float(current_price)) and float(current_price) > 0):
            return
        side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
        eff_high_check = (
            float(high_check)
            if (high_check is not None and math.isfinite(float(high_check)) and float(high_check) > 0)
            else current_price
        )
        decision = compute_profit_protection_stop(
            entry_price=pos.entry_price,
            tp_price=pos.tp_price,
            current_sl=pos.sl_price,
            high_check=eff_high_check,
            current_price=current_price,
            is_real_with_oco=self._is_mt5_position(pos),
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

    def _is_market_open_for_time_barrier(self) -> bool:
        """Evita disparar TIME_BARRIER durante fins de semana ou pregão fechado (Ações EUA / Forex)."""
        try:
            inst = MARKET_INSTRUMENTS.get(self.symbol.upper(), {})
            cat = str(inst.get("category", "crypto")).lower()
            if cat == "crypto":
                return True
            if cat == "stocks":
                from core.stock_ai_trader import is_us_stock_market_open
                return bool(is_us_stock_market_open()[0])
            from core.forex_ai_trader import is_forex_market_open
            return bool(is_forex_market_open()[0])
        except Exception as exc:
            logger.warning(f"⚠️ [TIME_BARRIER] Falha ao verificar pregão de {self.symbol}: {exc} — mantendo aberto (fail-closed).")
            return False

    def check_exits(
        self,
        current_price: float,
        tf_seconds: int = 0,
        *,
        candle_high: Optional[float] = None,
        candle_low: Optional[float] = None,
        candle_open_ts_ms: Optional[int] = None,
        now_utc: Optional[Any] = None,
    ) -> Optional[str]:
        with self._lock:
            return self._check_exits_locked(
                current_price,
                tf_seconds=tf_seconds,
                candle_high=candle_high,
                candle_low=candle_low,
                candle_open_ts_ms=candle_open_ts_ms,
                now_utc=now_utc,
            )

    def _check_exits_locked(
        self,
        current_price: float,
        tf_seconds: int = 0,
        *,
        candle_high: Optional[float] = None,
        candle_low: Optional[float] = None,
        candle_open_ts_ms: Optional[int] = None,
        now_utc: Optional[Any] = None,
    ) -> Optional[str]:
        if not self.in_position:
            return None
        try:
            current_price = float(current_price)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(current_price) and current_price > 0):
            return None
        pos = self.position
        assert pos is not None

        eff_tf_seconds = int(tf_seconds or 0)
        if eff_tf_seconds <= 0 and self.horizon_candles > 0:
            try:
                from core.database import timeframe_to_seconds
                eff_tf_seconds = int(timeframe_to_seconds(self.timeframe))
            except Exception:
                eff_tf_seconds = 0

        is_mt5 = self._is_mt5_position(pos)
        if is_mt5:
            # Reconcilia fechamento nativo (SL/TP ou manual) na corretora MT5 (Live e Demo)
            reconciled = self._reconcile_mt5_closed_position(pos, current_price, "MT5_SL_TP")
            if reconciled is not None:
                return reconciled

            # Em posições MT5 com SL/TP nativos na corretora, usa apenas cotação MT5 para trailing
            # e NÃO liquida a mercado por pavio/close de OHLCV (que pode vir do Yahoo Futuros).
            mt5_mark: Optional[float] = None
            try:
                from core import mt5 as mt5_broker

                tick = mt5_broker.fetch_mt5_ticker(self.symbol)
                if tick:
                    side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
                    px = float((tick.get("ask") if side_u == "SELL" else tick.get("bid")) or tick.get("price") or 0.0)
                    if math.isfinite(px) and px > 0:
                        mt5_mark = px
            except Exception as tick_err:
                logger.debug(f"[MT5 TRAILING] Tick indisponível para {self.symbol}: {tick_err}")
            if mt5_mark is not None:
                self._apply_profit_protection(mt5_mark)

            if self.horizon_candles > 0 and eff_tf_seconds > 0 and self._is_market_open_for_time_barrier():
                entry_dt = parse_utc_str(pos.entry_time)
                now_dt = now_utc if now_utc is not None else parse_utc_str(utc_now_str())
                if entry_dt is not None and now_dt is not None:
                    elapsed_sec = (now_dt - entry_dt).total_seconds()
                    if elapsed_sec >= (self.horizon_candles * eff_tf_seconds):
                        if self.close("TIME_BARRIER", mt5_mark or current_price):
                            return "TIME_BARRIER"
            return None

        # Usa pavios intrabar quando candle_high/low fornecidos e finitos positivos (candle_high >= candle_low)
        use_wicks = False
        valid_wicks = False
        if candle_high is not None and candle_low is not None:
            try:
                ch_f = float(candle_high)
                cl_f = float(candle_low)
                valid_wicks = math.isfinite(ch_f) and math.isfinite(cl_f) and ch_f > 0 and cl_f > 0 and ch_f >= cl_f
            except (TypeError, ValueError):
                valid_wicks = False
        if valid_wicks:
            if candle_open_ts_ms is None:
                use_wicks = True
            else:
                entry_dt = parse_utc_str(pos.entry_time)
                if entry_dt is not None:
                    entry_ms = int(entry_dt.timestamp() * 1000)
                    if int(candle_open_ts_ms) >= entry_ms:
                        use_wicks = True

        # 1) Checa SL/TP contra o stop ATUAL ANTES de atualizar breakeven/trailing (evita look-ahead intracandle)
        side_u = (getattr(pos, "side", "BUY") or "BUY").strip().upper()
        if side_u == "SELL":
            sl_check_price = max(current_price, float(candle_high)) if (use_wicks and candle_high is not None) else current_price
            tp_check_price = min(current_price, float(candle_low)) if (use_wicks and candle_low is not None) else current_price
            if sl_check_price >= pos.sl_price:
                reason = "TRAILING_PROFIT" if pos.sl_price < pos.entry_price * 0.997 else (
                    "BREAKEVEN" if pos.sl_price <= pos.entry_price else "STOP_LOSS"
                )
                exec_exit = pos.sl_price if (use_wicks and current_price < pos.sl_price) else current_price
                if self.close(reason, exec_exit):
                    return reason
                return None
            if tp_check_price <= pos.tp_price:
                exec_exit = pos.tp_price if (use_wicks and not self.is_real and not is_mt5) else current_price
                if self.close("TAKE_PROFIT", exec_exit):
                    return "TAKE_PROFIT"
                return None
        else:
            sl_check_price = min(current_price, float(candle_low)) if (use_wicks and candle_low is not None) else current_price
            tp_check_price = max(current_price, float(candle_high)) if (use_wicks and candle_high is not None) else current_price
            if sl_check_price <= pos.sl_price:
                reason = "TRAILING_PROFIT" if pos.sl_price > pos.entry_price * 1.003 else (
                    "BREAKEVEN" if pos.sl_price >= pos.entry_price else "STOP_LOSS"
                )
                exec_exit = pos.sl_price if (use_wicks and current_price > pos.sl_price) else current_price
                if self.close(reason, exec_exit):
                    return reason
                return None

            if tp_check_price >= pos.tp_price:
                exec_exit = pos.tp_price if (use_wicks and not self.is_real and not is_mt5) else current_price
                if self.close("TAKE_PROFIT", exec_exit):
                    return "TAKE_PROFIT"
                return None

        # 2) Atualiza Breakeven / Trailing para velas futuras após validar a vela atual
        prot_check = (
            min(current_price, float(candle_low))
            if (side_u == "SELL" and use_wicks and candle_low is not None)
            else (max(current_price, float(candle_high)) if (side_u == "BUY" and use_wicks and candle_high is not None) else current_price)
        )
        self._apply_profit_protection(current_price, high_check=prot_check)

        if self.horizon_candles > 0 and eff_tf_seconds > 0 and self._is_market_open_for_time_barrier():
            entry_dt = parse_utc_str(pos.entry_time)
            now_dt = now_utc if now_utc is not None else parse_utc_str(utc_now_str())
            if entry_dt is not None and now_dt is not None:
                elapsed_sec = (now_dt - entry_dt).total_seconds()
                if elapsed_sec >= (self.horizon_candles * eff_tf_seconds):
                    if self.close("TIME_BARRIER", current_price):
                        return "TIME_BARRIER"
        return None
