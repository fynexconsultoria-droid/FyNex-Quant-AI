"""
Inferência em Candle Fechado e Despacho Demo/Live (FyNex Quant AI)
==================================================================
Avalia previsões pendentes, executa autópsia `PREDICTION_MISS`, coleta contexto
macro e lições aprendidas, gera previsão e despacha para Demo ou Live.
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

import pandas as pd

from core import entry_guard, macro_intelligence
from core.bot.live_proposal_pipeline import submit_live_proposal
from core.bot.model_lifecycle import build_bot_features
from core.database import timeframe_to_seconds
from core.logging_setup import logger
from core.market_data import get_latest_contiguous_segment, prepare_training_history
from core.ml import build_features, predict_signal
from strategy_config import resolve_barriers


def _tb_attr(name: str, default: Any) -> Any:
    tb = sys.modules.get("trading_bot")
    if tb is not None and hasattr(tb, name):
        return getattr(tb, name)
    return default


def run_inference(runner: Any, closed_ts: int, closed_close: float, current_price: float) -> None:
    """Executa inferência no candle recém-fechado e despacha entrada Demo ou proposta Live."""
    assert runner.positions is not None
    runner._hot_reload_newer_disk_model()

    build_fn = _tb_attr("build_features", build_features)
    predict_fn = _tb_attr("predict_signal", predict_signal)

    with runner.model_lock:
        active_model = runner.model
        active_cols = list(runner.feature_cols or [])
        active_ver = runner.model_version
        active_short_model = getattr(runner, "short_model", None)
        active_short_cols = list(getattr(runner, "short_feature_cols", None) or [])
        active_short_ver = int(getattr(runner, "short_model_version", 0) or 0)
        active_short_metrics = getattr(runner, "short_champion_metrics", None)
        is_obs = runner.observation_mode

    if active_model is None or is_obs or not active_cols:
        logger.info("   👀 [MODO OBSERVAÇÃO] Sem modelo válido para inferência; aguardando dados para treino.")
        return

    raw_history_df = runner.db.get_recent_candles(runner.symbol, runner.timeframe, limit=600)
    full_history_df = get_latest_contiguous_segment(raw_history_df, runner.timeframe)
    # A-11: Exige >= 250 candles para aquecer EMA200/EMA104 (em Ações/Forex com fechamento noturno/fds, usa allow_weekend_gaps=True)
    if len(full_history_df) < 250 and len(raw_history_df) > len(full_history_df):
        full_history_df = prepare_training_history(raw_history_df, runner.timeframe, allow_weekend_gaps=True)
    if len(full_history_df) >= 35:
        feat_full_df, _ = build_bot_features(runner, build_fn, full_history_df)
        missing_cols = [c for c in active_cols if c not in feat_full_df.columns]
        if missing_cols:
            for mc in missing_cols:
                feat_full_df[mc] = 0.0
            logger.warning(f"⚠️ [INFERÊNCIA] Colunas ausentes preenchidas com 0.0: {missing_cols}")
        closed_features = feat_full_df.iloc[-1:][active_cols]
    else:
        closed_features = pd.DataFrame()

    if closed_features.empty or closed_features.isna().values.any():
        return

    feat_dict = closed_features.iloc[0].to_dict()
    cur_atr = feat_dict.get("atr_pct")
    dyn_tp, dyn_sl = resolve_barriers(runner.profile, atr_pct=float(cur_atr) if cur_atr is not None else None)

    macro_adj = 0.0
    try:
        macro = macro_intelligence.fetch_macro_snapshot()
        runner.last_macro = macro
        if macro.get("available", True):
            runner.macro_store.save_macro_snapshot(runner.symbol, runner.timeframe, closed_ts, macro)
        macro_adj = float(macro.get("confidence_adjustment", 0.0))
        logger.info(
            f"   🌎 [MACRO & NOTÍCIAS] {macro.get('badge', '')} {macro.get('regime')} "
            f"(Score {macro.get('macro_score', 0):+.1f} | DXY {macro.get('dxy_change_pct', 0):+.2f}% | "
            f"US10Y {macro.get('us10y_yield', 0):.2f}% | Notícias {macro.get('news_sentiment_score', 0):+.2f} | "
            f"Ajuste filtro: {macro_adj:+.0%})"
        )
    except Exception as e:
        logger.warning(f"   ⚠️ Contexto macro indisponível neste ciclo (usando apenas IA técnica): {e}")

    learned = runner.error_learning.evaluate_setup_against_lessons(
        symbol=runner.symbol,
        timeframe=runner.timeframe,
        features_row=feat_dict,
        macro_snapshot=runner.last_macro,
        sl_pct=dyn_sl,
    )
    if learned["sl_atr_boost"] > 1.0:
        dyn_sl = min(runner.profile.max_sl_pct, dyn_sl * learned["sl_atr_boost"])

    pred, prob_down, prob_up = predict_fn(active_model, closed_features)
    pred_id = runner.db.record_prediction(
        symbol=runner.symbol,
        timeframe=runner.timeframe,
        model_version=active_ver,
        candle_timestamp=closed_ts,
        prediction=pred,
        prob_up=prob_up,
        prob_down=prob_down,
        entry_price=closed_close,
        tp_pct=dyn_tp,
        sl_pct=dyn_sl,
        horizon_candles=runner.horizon_candles,
    )
    logger.info(
        f"   🤖 Previsão #{pred_id} (Modelo v{active_ver}): "
        f"{'ALTA (1)' if pred == 1 else 'BAIXA/NEUTRO (0)'} "
        f"[Prob. Alta: {prob_up:.1%} | Prob. Baixa: {prob_down:.1%}]"
    )

    try:
        runner.error_learning.save_decision_snapshot(
            symbol=runner.symbol,
            timeframe=runner.timeframe,
            features_row=feat_dict,
            macro_snapshot=runner.last_macro,
            candle_timestamp=closed_ts,
            prediction_id=pred_id,
            model_version=active_ver,
            prob_up=prob_up,
            extra={"tp_pct": dyn_tp, "sl_pct": dyn_sl, "prediction": pred, "entry_price": closed_close},
        )
    except Exception:
        pass

    # Observação paralela em Modo Shadow (LightGBM Global v3 + Rede Neural FyNex-SeqNet ONNX)
    shadow_res: dict[str, Any] | None = None
    try:
        from core.bot.shadow_v5 import evaluate_and_log_shadow_v5

        if hasattr(runner.db, "resolve_pending_shadow_predictions"):
            runner.db.resolve_pending_shadow_predictions(
                runner.symbol,
                runner.timeframe,
                default_tp_pct=dyn_tp,
                default_sl_pct=dyn_sl,
                default_horizon=runner.horizon_candles,
            )
        shadow_res = evaluate_and_log_shadow_v5(
            db=runner.db,
            symbol=runner.symbol,
            timeframe=runner.timeframe,
            candle_timestamp=closed_ts,
            entry_price=closed_close,
            champion_prob_up=prob_up,
            tp_pct=dyn_tp,
            sl_pct=dyn_sl,
            horizon_candles=runner.horizon_candles,
        )
    except Exception:
        shadow_res = None

    # Persiste spread real do candle fechado em spread_ticks_agg (P1-4)
    try:
        sp_val = float(feat_dict.get("spread", 0.0) or 0.0)
        if sp_val > 0.0 and hasattr(runner.db, "save_spread_agg"):
            runner.db.save_spread_agg(runner.symbol, runner.timeframe, closed_ts, sp_val, sp_val, sp_val, samples=1)
    except Exception:
        pass

    # Detector anti-colapso (P0-1): detecta 5 previsões idênticas, pausa entradas (Modo Observação),
    # dispara retreino imediato e notifica no Telegram com cooldown de 24h.
    model_collapsed = False
    try:
        with runner.db._get_connection() as conn:
            last5 = [
                float(r["prob_up"])
                for r in conn.execute(
                    "SELECT prob_up FROM predictions WHERE symbol = ? AND timeframe = ? ORDER BY id DESC LIMIT 5",
                    (runner.symbol, runner.timeframe),
                ).fetchall()
            ]
        if len(last5) == 5 and (max(last5) - min(last5)) < 1e-6:
            model_collapsed = True
            logger.warning(
                f"   🚨 [ANTI-COLAPSO IA] {runner.symbol} ({runner.timeframe}) emitiu 5 previsões idênticas "
                f"({last5[0]:.6f}). Entrando em Modo Observação e disparando retreino imediato!"
            )
            with runner.model_lock:
                runner.observation_mode = True
            runner.candles_since_retrain = max(
                int(getattr(runner, "candles_since_retrain", 0) or 0),
                int(getattr(runner, "retrain_every_n_candles", 1) or 1),
            )
            if callable(getattr(runner, "_maybe_trigger_retrain", None)):
                try:
                    runner._maybe_trigger_retrain()
                except Exception as rt_err:
                    logger.debug(f"Falha ao disparar retreino anti-colapso: {rt_err}")
            try:
                import time as _time

                now_ts = _time.time()
                last_alert_ts = float(getattr(runner, "_last_collapse_alert_ts", 0.0) or 0.0)
                if (now_ts - last_alert_ts) >= 86400.0:
                    runner._last_collapse_alert_ts = now_ts
                    from core.notifications.telegram import send_telegram_message

                    send_telegram_message(
                        f"🚨 <b>ANTI-COLAPSO IA ({runner.symbol} {runner.timeframe})</b>\n"
                        f"O modelo v{active_ver} emitiu 5 previsões idênticas ({last5[0]:.4f}).\n"
                        f"Ativo colocado em Modo Observação e retreino imediato disparado.",
                        timeout=6.0,
                        max_retries=1,
                    )
            except Exception:
                pass
    except Exception:
        pass
    if model_collapsed:
        return

    from core.intelligence.intermarket import evaluate_intermarket_and_policy

    im_eval = evaluate_intermarket_and_policy(runner.symbol, runner.last_macro)
    im_conf_adj = float(im_eval.get("confidence_adj", 0.0) or 0.0)
    effective_macro_adj = max(macro_adj, im_conf_adj) if (macro_adj >= 0 and im_conf_adj >= 0) else (macro_adj + im_conf_adj) * 0.5
    # Respeita o limiar ótimo calibrado fora da amostra (OOF) do modelo campeão quando disponível
    champ_metrics = getattr(runner, "champion_metrics", None)
    if isinstance(champ_metrics, dict) and champ_metrics:
        model_val = champ_metrics.get("validation") if isinstance(champ_metrics.get("validation"), dict) else champ_metrics
    else:
        model_val = (getattr(runner, "model_metadata", None) or {}).get("validation") or {}
    model_opt_th = model_val.get("optimal_threshold") if isinstance(model_val, dict) else None
    base_conf = float(runner.active_confidence)
    if model_opt_th is not None:
        try:
            opt_f = float(model_opt_th)
            if 0.35 <= opt_f <= 0.80:
                base_conf = min(base_conf, opt_f) if runner.final_mode != "live" else max(0.45, min(base_conf, opt_f))
        except (TypeError, ValueError):
            pass
    # Consulta memória adaptativa de ganhos/perdas + regime global atual
    exp_edge = {
        "world_regime": "NEUTRAL_ROTATION",
        "confidence_adj": 0.0,
        "size_multiplier": 1.0,
        "learned_reasons": [],
    }
    try:
        from core.intelligence.adaptive_memory import AdaptiveExperienceEngine

        exp_edge = AdaptiveExperienceEngine(runner.db.db_path).evaluate_contextual_edge(
            symbol=runner.symbol,
            side="BUY",
            macro_snapshot=runner.last_macro,
        )
        if exp_edge.get("learned_reasons"):
            logger.info(
                f"   🧠 [MEMÓRIA ADAPTATIVA | {exp_edge['world_regime']}] "
                f"{'; '.join(exp_edge['learned_reasons'])} "
                f"(conf {exp_edge['confidence_adj']:+.1%}, mão {exp_edge['size_multiplier']:.2f}×)"
            )
    except Exception:
        pass

    # Microestrutura (Funding Rate extremo, crowding Long/Short e spread anômalo)
    try:
        from core.intelligence.microstructure import MicrostructureStore

        ms_eval = MicrostructureStore(runner.db.db_path).evaluate_microstructure_risk(
            symbol=runner.symbol,
            side="BUY",
        )
        if ms_eval.get("warnings"):
            exp_edge["confidence_adj"] = float(exp_edge.get("confidence_adj") or 0.0) + float(ms_eval["confidence_adj"])
            exp_edge["size_multiplier"] = round(
                float(exp_edge.get("size_multiplier") or 1.0) * float(ms_eval["size_multiplier"]), 3
            )
            exp_edge["learned_reasons"] = list(exp_edge.get("learned_reasons") or []) + list(ms_eval["warnings"])
            logger.info(f"   📊 [MICROESTRUTURA | {runner.symbol}] {'; '.join(ms_eval['warnings'])}")
    except Exception:
        pass

    # Valorização/Desvalorização (preço + %) e Reação de Abertura/Fechamento (viés de abertura em alta/baixa)
    try:
        from core.intelligence.market_context import MarketContextStore

        mc_store = MarketContextStore(runner.db.db_path)
        mc_store.refresh_symbol_from_candles(runner.symbol, full_history_df, timeframe=runner.timeframe)
        mc_eval = mc_store.evaluate_entry_context(
            symbol=runner.symbol,
            side="BUY",
            timeframe=runner.timeframe,
            macro_snapshot=runner.last_macro,
        )
        if mc_eval.get("confidence_adj") or mc_eval.get("notes"):
            exp_edge["confidence_adj"] = float(exp_edge.get("confidence_adj") or 0.0) + float(mc_eval["confidence_adj"])
            exp_edge["size_multiplier"] = round(
                float(exp_edge.get("size_multiplier") or 1.0) * float(mc_eval["size_multiplier"]), 3
            )
            if mc_eval.get("notes"):
                exp_edge["learned_reasons"] = list(exp_edge.get("learned_reasons") or []) + list(mc_eval["notes"][:2])
            logger.info(
                f"   📈 [VALORIZAÇÃO & ABERTURA | {runner.symbol}] {mc_eval['expected_open']} "
                f"(Score {mc_eval['open_bias_score']:+.1f} | P(Alta) {mc_eval['open_up_prob']:.0%} | "
                f"Estado: {mc_eval['valuation_state']}) • {'; '.join(mc_eval.get('notes') or [])}"
            )
    except Exception:
        pass

    # Teto no empilhamento de ajustes ([-8%, +8%]) para evitar paralisia por soma de 4 filtros
    stacked_adj = max(
        -0.08,
        min(
            0.08,
            effective_macro_adj + learned["confidence_penalty"] + float(exp_edge.get("confidence_adj") or 0.0),
        ),
    )
    # Em tendência de alta limpa no Demo, aplica régua profissional baseada em Valor Esperado (EV > 0):
    # com TP/SL ~ 1.75:1 (breakeven ~36%), entrar a partir de ~44% já tem expectativa matemática positiva.
    if (
        runner.final_mode != "live"
        and float(feat_dict.get("ema_trend_ratio", 0.0) or 0.0) > 0.0
        and float(feat_dict.get("htf_ema_trend_ratio", 0.0) or 0.0) > 0.0
    ):
        ev_be = float(dyn_sl) / max(1e-6, float(dyn_tp) + float(dyn_sl))
        pro_trend_cap = max(0.42, min(0.54, round(ev_be + 0.08, 2)))
        base_conf = min(base_conf, pro_trend_cap)

    min_floor = 0.36 if runner.final_mode != "live" else 0.45
    effective_confidence = min(0.85, max(min_floor, base_conf + stacked_adj))
    if im_eval.get("drivers"):
        logger.info(
            f"   🌐 [INTERMERCADOS & POLÍTICA | {runner.symbol}] {im_eval['regime']} "
            f"(Mercados: {im_eval['intermarket_score']:+.0f} | Política: {im_eval['policy_score']:+.0f}) • "
            f"{', '.join(im_eval['drivers'][:3])}"
        )

    # Blend com LightGBM Global v3 (`GLOBAL/MULTI`) somente quando aprovado nos gates quantitativos
    # (PF >= 1.15, PnL > 0, AUC >= 0.55). Ativo por padrão em Demo; em Conta Real exige opt-in explícito.
    decision_prob_up = float(prob_up)
    is_live_acc = runner.account == "live" or runner.final_mode == "live"
    allow_global_blend = (
        (not is_live_acc)
        or os.environ.get("FYNEX_ENABLE_GLOBAL_LGBM_BLEND", "false").strip().lower() in ("1", "true", "yes", "on")
    )
    if (
        allow_global_blend
        and isinstance(shadow_res, dict)
        and shadow_res.get("lgbm_qualified")
        and shadow_res.get("prob_lgbm") is not None
    ):
        p_lgbm = float(shadow_res["prob_lgbm"])
        decision_prob_up = round(0.60 * float(prob_up) + 0.40 * p_lgbm, 5)
        logger.info(
            f"   🌐 [BLEND GLOBAL LGBM v3] Especialista {prob_up:.1%} (60%) + Global LGBM {p_lgbm:.1%} (40%) "
            f"-> Prob. Combinada: {decision_prob_up:.1%} (Filtro: {effective_confidence:.1%})"
        )

    def _dispatch_entry(side: str, prob_side: float) -> None:
        is_sell = side == "SELL"
        last_trade = None
        try:
            with runner.db._get_connection() as conn:
                row = conn.execute(
                    "SELECT reason, pnl_usd, exit_time FROM simulated_trades "
                    "WHERE symbol = ? AND timeframe = ? AND mode = ? ORDER BY id DESC LIMIT 1",
                    (runner.symbol, runner.timeframe, runner.final_mode),
                ).fetchone()
                last_trade = dict(row) if row else None
        except Exception:
            last_trade = None

        cooldown_sec = timeframe_to_seconds(runner.timeframe) * 2
        consec_losses = runner.positions.risk.consecutive_losses() if runner.positions.risk else 0
        daily_pnl = runner.positions.risk.daily_pnl_usd() if runner.positions.risk else 0.0
        max_daily_loss = runner.positions.risk.max_daily_loss_usdt if runner.positions.risk else 20.0

        guard_fn = entry_guard.evaluate_short_entry_safety if is_sell else entry_guard.evaluate_entry_safety
        safe_to_enter, guard_reasons = guard_fn(
            features_row=feat_dict,
            macro_snapshot=runner.last_macro,
            last_trade=last_trade,
            cooldown_seconds=cooldown_sec,
            consecutive_losses=consec_losses,
            learned_guard_result=learned,
        )
        if not safe_to_enter:
            blocked_label = "VENDA BLOQUEADA POR SEGURANÇA" if is_sell else "ENTRADA BLOQUEADA POR SEGURANÇA"
            logger.info(f"   🛡️ [{blocked_label}] {' | '.join(guard_reasons)}")
            if not is_sell:
                try:
                    from core.intelligence.counterfactual import CounterfactualLearningStore

                    CounterfactualLearningStore(runner.db.db_path).record_blocked_signal(
                        symbol=runner.symbol,
                        timeframe=runner.timeframe,
                        side="BUY",
                        candle_ts_ms=int(closed_ts),
                        entry_price=current_price,
                        sl_price=current_price * (1.0 - dyn_sl),
                        tp_price=current_price * (1.0 + dyn_tp),
                        block_source="ENTRY_GUARD",
                        block_reason=" | ".join(guard_reasons),
                        score_or_prob=prob_side,
                        macro_snapshot=runner.last_macro,
                    )
                except Exception:
                    pass
            return

        combined_learned_size = round(
            max(0.45, min(1.25, float(learned["size_multiplier"]) * float(exp_edge.get("size_multiplier") or 1.0))),
            3,
        )
        combined_learned_notes = list(learned["matched_lessons"]) + list(exp_edge.get("learned_reasons") or [])
        safe_amount, size_mult, size_notes = entry_guard.compute_safe_position_size(
            base_amount_usdt=runner.positions.trade_amount_usdt,
            features_row=feat_dict,
            macro_snapshot=runner.last_macro,
            consecutive_losses=consec_losses,
            daily_pnl_usd=daily_pnl,
            max_daily_loss_usdt=max_daily_loss,
            learned_size_multiplier=combined_learned_size,
            learned_notes=combined_learned_notes,
        )
        size_detail = f" ({'; '.join(size_notes)})" if size_notes else ""
        if runner.account == "live" or runner.final_mode == "live":
            live_kwargs: dict[str, Any] = {
                "symbol": runner.symbol,
                "model_version": active_ver,
                "prob_up": prob_side,
                "effective_confidence": effective_confidence,
                "current_price": current_price,
                "dyn_tp": dyn_tp,
                "dyn_sl": dyn_sl,
                "feat_dict": feat_dict,
                "fallback_base_amount": safe_amount,
                "champion_metrics": runner.champion_metrics,
                "reason_builder": lambda pot_p, mic_s: (
                    f"{pot_p}IA Campeã{' SELL' if is_sell else ''} v{active_ver} "
                    f"({prob_side:.1%} >= {effective_confidence:.1%}){size_detail}{mic_s}"
                ),
                "extra_context": (
                    {"candle_timestamp": closed_ts, "prediction_id": pred_id, "side": "SELL"}
                    if is_sell
                    else {"candle_timestamp": closed_ts, "prediction_id": pred_id}
                ),
                "log_events": True,
            }
            if is_sell:
                live_kwargs["side"] = "SELL"
            submit_live_proposal(runner, **live_kwargs)
            return

        # Sempre consulta o saldo disponível real na Exness Demo e dimensiona em cima dele
        demo_amount = safe_amount
        exness_note = ""
        demo_micro_meta = None
        try:
            from core import mt5 as mt5_broker
            from core.trading.broker_equity import compute_exness_dynamic_order_amount

            demo_mt5_spec = (
                mt5_broker.get_mt5_symbol_spec(runner.symbol)
                if hasattr(mt5_broker, "get_mt5_symbol_spec")
                else None
            )
            from core.trading.micro_bankroll import MicroBankrollManager

            demo_use_full = bool(
                MicroBankrollManager(db_path=runner.db.db_path, account="demo").get_config().get("use_full_broker_balance", False)
            )
            eq_res = compute_exness_dynamic_order_amount(
                account="demo",
                symbol=runner.symbol,
                entry_price=current_price,
                sl_pct=dyn_sl,
                tp_pct=dyn_tp,
                fallback_amount_usdt=safe_amount,
                db_path=runner.db.db_path,
                today_pnl_usd=daily_pnl,
                consecutive_losses=consec_losses,
                max_trade_amount_usdt=(
                    None
                    if demo_use_full
                    else (
                        runner.positions.risk.max_trade_amount_usdt
                        if (runner.positions and runner.positions.risk)
                        else None
                    )
                ),
                mt5_spec=demo_mt5_spec,
            )
            if not eq_res.get("allowed", True):
                action_lbl = "VENDA" if is_sell else "COMPRA"
                logger.warning(f"   🛡️ [EXNESS DEMO BLOQUEOU {action_lbl}] {runner.symbol}: {eq_res.get('reason')}")
                return
            if eq_res.get("equity_usd") is not None:
                demo_amount = float(eq_res["amount_usdt"])
                exness_note = f" | {eq_res.get('note', '')}"
                demo_micro_meta = eq_res.get("micro_plan_meta")
        except Exception as eq_err:
            tag = "EXNESS DEMO SIZING SELL" if is_sell else "EXNESS DEMO SIZING"
            logger.warning(f"[{tag}] Falha ao dimensionar em {runner.symbol}: {eq_err}")

        approved_lbl = "VENDA APROVADA DEMO" if is_sell else "ENTRADA APROVADA DEMO"
        logger.info(
            f"   🛡️ [{approved_lbl}] IA ({prob_side:.1%} >= {effective_confidence:.1%}) | "
            f"Alvo Dinâmico: TP {dyn_tp*100:.2f}% / SL {dyn_sl*100:.2f}% | "
            f"Caixa: ${demo_amount:.2f} ({size_mult*100:.0f}%){size_detail}{exness_note}"
        )
        entry_ctx: dict[str, Any] = {
            "features": feat_dict,
            "macro": dict(runner.last_macro) if runner.last_macro else None,
            "candle_timestamp": closed_ts,
            "prediction_id": pred_id,
            "micro_bankroll_plan": demo_micro_meta,
        }
        open_kwargs: dict[str, Any] = {
            "tp_pct_override": dyn_tp,
            "sl_pct_override": dyn_sl,
            "amount_usdt_override": demo_amount,
            "entry_context": entry_ctx,
        }
        if is_sell:
            entry_ctx["side"] = "SELL"
            open_kwargs["side"] = "SELL"
        runner.positions.try_open(current_price, active_ver, prob_side, **open_kwargs)

    buy_signal_triggered = decision_prob_up >= effective_confidence
    if not runner.positions.in_position and buy_signal_triggered:
        _dispatch_entry("BUY", decision_prob_up)
    elif not runner.positions.in_position and active_short_model is not None and active_short_cols:
        # Classificador SHORT dedicado (Triple Barrier invertido, validado OOF separadamente)
        try:
            short_df = feat_full_df.iloc[-1:].copy()
            for sc in active_short_cols:
                if sc not in short_df.columns:
                    short_df[sc] = 0.0
            short_features = short_df[active_short_cols]
            if not short_features.empty and not short_features.isna().values.any():
                s_pred, _, s_prob_short = predict_fn(active_short_model, short_features)
                s_opt_th = (
                    active_short_metrics.get("optimal_threshold")
                    if isinstance(active_short_metrics, dict)
                    else None
                )
                s_base_conf = float(runner.active_confidence)
                if s_opt_th is not None:
                    try:
                        s_opt_f = float(s_opt_th)
                        if 0.38 <= s_opt_f <= 0.80:
                            s_base_conf = (
                                min(s_base_conf, s_opt_f)
                                if runner.final_mode != "live"
                                else max(0.50, min(s_base_conf, s_opt_f))
                            )
                    except (TypeError, ValueError):
                        pass
                # Para SHORT, ajuste macro negativo (bearish) ajuda a entrada (inverte sinal do macro)
                short_adj = max(-0.08, min(0.08, -effective_macro_adj + learned["confidence_penalty"]))
                effective_short_conf = min(
                    0.88,
                    max(min_floor, s_base_conf + short_adj),
                )
                logger.info(
                    f"   📉 [MODELO SHORT v{active_short_ver}] "
                    f"{'VENDA (1)' if s_pred == 1 else 'NEUTRO (0)'} "
                    f"[Prob. Queda: {s_prob_short:.1%} | Filtro: {effective_short_conf:.1%}]"
                )
                if s_prob_short >= effective_short_conf:
                    _dispatch_entry("SELL", s_prob_short)
                    return
        except Exception as short_err:
            logger.debug(f"Inferência SHORT dedicada ignorada: {short_err}")
        if pred == 1 and prob_up < effective_confidence:
            logger.info(
                f"   ✋ [SINAL FILTRADO] Probabilidade de alta ({prob_up:.1%}) "
                f"abaixo do filtro combinado IA+Macro ({effective_confidence:.1%})."
            )
    elif not runner.positions.in_position and pred == 1 and prob_up < effective_confidence:
        logger.info(
            f"   ✋ [SINAL FILTRADO] Probabilidade de alta ({prob_up:.1%}) "
            f"abaixo do filtro combinado IA+Macro ({effective_confidence:.1%})."
        )
    elif (
        not runner.positions.in_position
        and pred == 0
        and prob_down >= effective_confidence
        and float(feat_dict.get("ema_trend_ratio", 0.0) or 0.0) < -0.001
        and float(feat_dict.get("htf_ema_trend_ratio", 0.0) or 0.0) <= 0.0
    ):
        # C-08: O classificador atual é treinado exclusivamente para Triple Barrier LONG
        # (Target=0 engloba SL long OU timeout lateral). Usar 1 - prob_up para abrir SELL
        # gera probabilidades artificialmente infladas (~70%) sem validação em backtest.
        # Bloqueia entradas SELL por padrão até existir classificador/backtest SHORT dedicado.
        allow_inverted_short = (
            os.environ.get("FYNEX_ALLOW_INVERTED_SHORT", "false").strip().lower() in ("1", "true", "yes", "on")
            and not (runner.account == "live" or runner.final_mode == "live")
        )
        if not allow_inverted_short:
            logger.info(
                f"   🛡️ [VENDA BLOQUEADA] Modelo atual é LONG-only (Target=0 inclui lateralidade; "
                f"1-P(BUY)={prob_down:.1%}). Operações SELL desativadas até haver modelo SHORT dedicado."
            )
            return
        _dispatch_entry("SELL", prob_down)


def process_closed_candle(runner: Any, closed_candle: pd.Series, current_price: float) -> None:
    """Processa fechamento de candle: avalia previsões, calibra, retreina, infere e dispara scanners."""
    closed_ts = int(closed_candle["timestamp"].timestamp() * 1000)
    if closed_ts <= runner.last_evaluated_candle_ts:
        return

    closed_close = float(closed_candle["close"])
    runner.last_evaluated_candle_ts = closed_ts
    runner.candles_since_retrain += 1
    closed_time_str = closed_candle["timestamp"].strftime("%Y-%m-%d %H:%M:%S")

    logger.info(f"\n🔔 [NOVO CANDLE FECHADO] {closed_time_str} | Fechamento: ${closed_close:,.2f}")

    evaluations = runner.db.evaluate_pending_predictions(runner.symbol, runner.timeframe, closed_ts, closed_close)
    for ev in evaluations:
        status = "✅ ACERTO" if ev["is_correct"] else "❌ ERRO"
        logger.info(
            f"   [FEEDBACK IA] Previsão #{ev['id']}: Sinal={ev['prediction']} "
            f"| Realizado={ev['actual_direction']} -> {status} "
            f"(Entrada: ${ev['entry_price']:,.2f} -> Fechou: ${ev['actual_close']:,.2f})"
        )
        if ev.get("prediction") == 1 and not ev.get("is_correct"):
            try:
                snap = runner.error_learning.get_snapshot(
                    runner.symbol, runner.timeframe, prediction_id=ev["id"]
                )
                params = dict(snap["parameters"]) if snap else {}
                params.setdefault("prob_up", float(ev.get("prob_up") or 0.0))
                pm_res = runner.error_learning.record_error_postmortem(
                    source="PREDICTION_MISS",
                    symbol=runner.symbol,
                    timeframe=runner.timeframe,
                    params=params,
                    outcome_reason=str(ev.get("outcome") or "MISS"),
                    candle_timestamp=snap.get("candle_timestamp") if snap else None,
                    model_version=int(snap.get("model_version") or runner.model_version) if snap else runner.model_version,
                    prob_up=float(ev.get("prob_up") or 0.0),
                )
                logger.info(
                    f"   🔬 [AUTO-ANÁLISE PREVISÃO #{ev['id']}] {pm_res['primary_label']} | "
                    f"{pm_res['lesson_text']}"
                )
            except Exception as el_err:
                logger.debug(f"Falha na auto-análise da previsão #{ev['id']}: {el_err}")

    acc_stats = runner._refresh_calibration()
    if acc_stats["total"] > 0:
        logger.info(
            f"   📊 [ACURÁCIA VIVA] Últimas {acc_stats['total']} previsões: "
            f"{acc_stats['correct']} acertos ({acc_stats['accuracy_pct']:.1f}% de assertividade real)"
        )
    logger.info(
        f"   {runner.calib['badge']} [AUTO-CALIBRAÇÃO] {runner.calib['mode']} -> "
        f"Filtro Ativo: {runner.active_confidence:.1%} ({runner.calib['description']})"
    )

    # Resolve sinais contrafactuais pendentes (sinais bloqueados anteriormente) com velas reais fechadas
    try:
        from core.intelligence.counterfactual import CounterfactualLearningStore

        cf_res = CounterfactualLearningStore(runner.db.db_path).evaluate_pending_counterfactuals(
            symbol=runner.symbol,
            timeframe=runner.timeframe,
            feed_adaptive_memory=True,
        )
        if cf_res.get("resolved", 0) > 0:
            logger.info(
                f"   🧪 [CONTRAFACTUAL] {cf_res['resolved']} sinal(is) bloqueado(s) avaliado(s): "
                f"{cf_res['saved_losses']} livramento(s) | {cf_res['missed_wins']} oportunidade(s) perdida(s)"
            )
    except Exception:
        pass

    runner._maybe_trigger_retrain()
    runner._run_inference(closed_ts, closed_close, current_price)

    threading_mod = _tb_attr("threading", threading)

    if (runner.account == "live" or runner.final_mode == "live") and not runner._live_scan_in_progress:
        def _scan_other_crypto_bg() -> None:
            try:
                runner._scan_additional_live_opportunities()
            except Exception as scan_err:
                logger.debug(f"[SCANNER CONTA REAL] Erro ao buscar oportunidades extras: {scan_err}")
            finally:
                runner._live_scan_in_progress = False

        runner._live_scan_in_progress = True
        threading_mod.Thread(target=_scan_other_crypto_bg, daemon=True).start()

    if runner.account != "live" and not runner._forex_cycle_in_progress:
        macro_copy = dict(runner.last_macro) if runner.last_macro else None

        def _run_forex_bg() -> None:
            try:
                runner.forex_trader.run_cycle(macro_snapshot=macro_copy)
            except Exception as e:
                logger.warning(f"   ⚠️ [FOREX IA] Erro no ciclo de pares de moedas: {e}")
            finally:
                runner._forex_cycle_in_progress = False

        runner._forex_cycle_in_progress = True
        threading_mod.Thread(target=_run_forex_bg, daemon=True).start()

    if runner.account != "live" and not getattr(runner, "_stock_cycle_in_progress", False):
        stock_trader = getattr(runner, "stock_trader", None)
        if stock_trader is not None:
            macro_copy_stocks = dict(runner.last_macro) if runner.last_macro else None

            def _run_stocks_bg() -> None:
                try:
                    stock_trader.run_cycle(macro_snapshot=macro_copy_stocks)
                except Exception as e:
                    logger.warning(f"   ⚠️ [AÇÕES IA] Erro no ciclo de ações Exness: {e}")
                finally:
                    runner._stock_cycle_in_progress = False

            runner._stock_cycle_in_progress = True
            threading_mod.Thread(target=_run_stocks_bg, daemon=True).start()
