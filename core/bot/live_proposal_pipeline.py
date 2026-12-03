"""
Pipeline Unificado de Propostas da Conta Real (FyNex Quant AI)
==============================================================
Centraliza a sequência obrigatória antes de propor uma ordem Live:
1. Pesquisa pré-ordem (Bolsas globais, Macro e Notícias)
2. Filtro Sniper de Alto Potencial
3. Dimensionamento Micro-Banca / Juros Compostos
4. Enfileiramento de aprovação (`LiveOrderApprovalStore.create_proposal`)
Reutilizado tanto pelo fluxo principal (`inference.py`) quanto pelo scanner multi-par.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Optional, Tuple

from core import entry_guard, macro_intelligence, mt5 as mt5_broker
from core.infra.env_store import get_env_value, read_env_file
from core.logging_setup import BASE_DIR, logger
from core.market_data import fetch_live_ohlcv
from core.ml import build_features, predict_signal
from strategy_config import is_operational_timeframe, resolve_barriers

LIVE_OPPORTUNITY_CRYPTO_PAIRS = (
    "MA/USD",
    "GOOGL/USD",
    "TSLA/USD",
    "XAU/USD",
    "US500/USD",
    "US100/USD",
    "OIL/USD",
    "AAPL/USD",
    "NVDA/USD",
    "MSFT/USD",
    "AMZN/USD",
    "META/USD",
    "BTC/USDT",
)


def is_live_auto_execute_enabled(env_path: Optional[str] = None) -> bool:
    """
    Indica se a Conta Real deve executar ordens automaticamente (sem aguardar aprovação manual),
    enviando apenas notificação imediata de abertura via Telegram/WhatsApp.
    Controlado por `LIVE_AUTO_EXECUTE` no `.env` (padrão `false` — fail-closed por segurança).
    """
    if env_path is None and os.environ.get("PYTEST_CURRENT_TEST"):
        env_override = os.environ.get("LIVE_AUTO_EXECUTE", "")
        if env_override:
            return env_override.strip().lower() in ("true", "1", "yes", "sim")
        return False
    path = env_path or os.path.join(BASE_DIR, ".env")
    env_data = read_env_file(path)
    raw = get_env_value(env_data, "LIVE_AUTO_EXECUTE", "false")
    return str(raw).strip().lower() in ("true", "1", "yes", "sim")


def fetch_live_free_usdt() -> Optional[float]:
    """Consulta margem livre em USD na conta Exness MT5 para cálculo de micro-banca/juros compostos."""
    try:
        acct = mt5_broker.get_mt5_account_summary()
        if acct and acct.get("connected"):
            fm = acct.get("free_margin")
            if fm is not None:
                return float(fm)
            bal = acct.get("balance")
            if bal is not None:
                return float(bal)
            return 0.0
    except Exception:
        pass
    return None


def submit_live_proposal(
    runner: Any,
    *,
    symbol: str,
    model_version: int,
    prob_up: float,
    effective_confidence: float,
    current_price: float,
    dyn_tp: float,
    dyn_sl: float,
    feat_dict: Dict[str, Any],
    fallback_base_amount: float,
    champion_metrics: Optional[Dict[str, Any]],
    reason_builder: Callable[[str, str], str],
    side: str = "BUY",
    extra_context: Optional[Dict[str, Any]] = None,
    log_events: bool = True,
) -> Optional[Tuple[Dict[str, Any], bool]]:
    """
    Executa todas as barreiras de governança Live e cria/executa a ordem (BUY ou SELL).
    Retorna `(proposal, created)` ou `None` se bloqueado por algum filtro.
    """
    side_u = (side or "BUY").strip().upper()
    pre_intel = macro_intelligence.build_live_pre_order_intelligence(
        symbol, side=side_u, refresh_ttl_seconds=60.0
    )
    if not pre_intel.get("allow_live_proposal", True):
        if log_events:
            logger.warning(
                f"   🛑 [PESQUISA PRÉ-ORDEM BLOQUEOU CONTA REAL] {symbol}: "
                f"{'; '.join(pre_intel.get('risk_flags') or [])}"
            )
        return None

    live_pol = runner.db.get_live_potential_policy()
    pot_score = None
    pot_badge = ""
    if live_pol.get("live_high_potential_only", True):
        hp_ok, pot_score, hp_reasons, pot_badge = entry_guard.evaluate_live_high_potential(
            prob_up=prob_up,
            effective_confidence=effective_confidence,
            tp_pct=dyn_tp,
            sl_pct=dyn_sl,
            features_row=feat_dict,
            macro_snapshot=runner.last_macro,
            pre_order_intel=pre_intel,
            champion_metrics=champion_metrics if isinstance(champion_metrics, dict) else None,
            min_confidence=float(live_pol["live_min_confidence_pct"]) / 100.0,
            min_potential_score=float(live_pol["live_min_potential_score"]),
            min_risk_reward=float(live_pol["live_min_risk_reward"]),
            side=side,
        )
        if not hp_ok:
            if log_events:
                logger.info(
                    f"   🎯 [FILTRO ALTO POTENCIAL — CONTA REAL] {symbol} ignorada "
                    f"({pot_badge}) | {' | '.join(hp_reasons)}"
                )
            return None

    live_amount = fallback_base_amount
    micro_note = ""
    micro_plan_meta: Optional[Dict[str, Any]] = None
    if live_pol.get("live_micro_compound_enabled", True):
        free_usdt_live = runner._fetch_live_free_usdt()
        max_amt_cfg = runner.positions.risk.max_trade_amount_usdt if (runner.positions and runner.positions.risk) else 100.0
        # Gestão especializada de Micro-Caixa (R$ 200 -> R$ 400 • 2×) com proteção de piso, R:R e lote mínimo
        try:
            from core.trading.micro_bankroll import MicroBankrollManager

            mbm = MicroBankrollManager(db_path=runner.db.db_path)
            mb_cfg = mbm.get_config()
            if mb_cfg.get("enabled") and free_usdt_live is not None and 0.0 < free_usdt_live <= max(120.0, mb_cfg["target_usd"] * 1.5):
                today_pnl_live = runner.positions.risk.daily_pnl_usd() if (runner.positions and runner.positions.risk) else 0.0
                consec_live = runner.positions.risk.consecutive_losses() if (runner.positions and runner.positions.risk) else 0
                mt5_spec = mt5_broker.get_mt5_symbol_spec(symbol) if hasattr(mt5_broker, "get_mt5_symbol_spec") else None
                mb_res = mbm.compute_micro_order_sizing(
                    symbol=symbol,
                    entry_price=current_price,
                    sl_pct=dyn_sl,
                    tp_pct=dyn_tp,
                    current_equity_usd=free_usdt_live,
                    today_pnl_usd=today_pnl_live,
                    consecutive_losses=consec_live,
                    mt5_spec=mt5_spec,
                )
                if not mb_res.get("allowed", False):
                    if log_events:
                        logger.warning(f"   🛡️ [MICRO-CAIXA 2× BLOQUEOU] {symbol}: {mb_res.get('reason')}")
                    return None
                if not mb_res.get("bypass"):
                    live_amount = min(max_amt_cfg, float(mb_res["alloc_usd"]))
                    micro_note = str(mb_res.get("note") or "")
                    micro_plan_meta = {
                        "micro_lots": mb_res.get("lots"),
                        "micro_risk_usd": mb_res.get("risk_usd"),
                        "micro_risk_pct": mb_res.get("risk_pct"),
                        "micro_stage": (mb_res.get("plan") or {}).get("stage", {}).get("name"),
                        "micro_progress_pct": (mb_res.get("plan") or {}).get("progress_pct"),
                    }
        except Exception as mb_err:
            logger.debug(f"[MICRO-CAIXA] Fallback para sizing padrão: {mb_err}")

        if micro_plan_meta is None:
            live_amount, micro_note = entry_guard.compute_micro_bankroll_amount(
                free_usdt_balance=free_usdt_live,
                fallback_base_amount=fallback_base_amount,
                alloc_pct=float(live_pol.get("live_compound_alloc_pct", 40)) / 100.0,
                min_order_usdt=float(live_pol.get("live_min_order_usdt", 10.0)),
                max_trade_amount_usdt=max_amt_cfg,
            )
            if live_amount <= 0:
                if log_events:
                    logger.warning(f"   ⚠️ [MICRO-BANCA CONTA REAL] {symbol}: {micro_note}")
                return None

    pot_prefix = f"{pot_badge} • " if pot_badge else ""
    micro_suffix = f" • {micro_note}" if micro_note else ""
    conf_th = max(
        effective_confidence,
        float(live_pol["live_min_confidence_pct"]) / 100.0
        if live_pol.get("live_high_potential_only", True)
        else effective_confidence,
    )
    entry_context: Dict[str, Any] = {
        "features": feat_dict,
        "macro": dict(runner.last_macro) if runner.last_macro else None,
        "pre_order_intel": pre_intel,
        "live_potential_score": pot_score,
        "live_potential_badge": pot_badge,
        "micro_bankroll_note": micro_note,
        "micro_bankroll_plan": micro_plan_meta,
    }
    if extra_context:
        entry_context.update(extra_context)

    auto_exec = is_live_auto_execute_enabled()

    proposal, created = runner.live_approvals.create_proposal(
        symbol=symbol,
        timeframe=runner.timeframe,
        model_version=model_version,
        prob_up=prob_up,
        confidence_threshold=conf_th,
        entry_price=current_price,
        sl_pct=dyn_sl,
        tp_pct=dyn_tp,
        amount_usdt=live_amount,
        side=side_u,
        reason=reason_builder(pot_prefix, micro_suffix),
        pre_order_intel=pre_intel,
        entry_context=entry_context,
        notify=not auto_exec,
    )

    if auto_exec:
        try:
            executed = runner.live_approvals.approve_and_execute(
                int(proposal["id"]),
                decided_by="auto_live_engine",
                note="Execução automática Conta Real (notificação de abertura enviada)",
            )
            if runner.positions is not None and not runner.positions.in_position:
                try:
                    runner.positions.restore()
                except Exception:
                    pass
            if log_events:
                logger.info(
                    f"   🚀 [CONTA REAL AUTOMÁTICA] Ordem #{executed['id']} em {symbol} ({runner.timeframe}) "
                    f"aberta na Exness MT5 @ ${float(executed.get('execution_price') or current_price):,.4f} "
                    f"(notificação enviada)."
                )
            return executed, True
        except PermissionError as perm_err:
            if log_events:
                logger.warning(f"   🔒 [CONTA REAL AUTOMÁTICA BLOQUEADA] Ordem #{proposal['id']} ({symbol}): {perm_err}")
            return proposal, created
        except Exception as exec_err:
            if log_events:
                logger.error(f"   ❌ [FALHA EXECUÇÃO AUTOMÁTICA CONTA REAL] Ordem #{proposal['id']} ({symbol}): {exec_err}")
            return proposal, created

    if log_events:
        if created:
            logger.info(
                f"   🔐 [AGUARDANDO APROVAÇÃO ADMIN] Ordem #{proposal['id']} em {symbol} ({runner.timeframe}) "
                f"@ ${current_price:,.2f} enviada p/ Telegram/WhatsApp. A IA segue buscando oportunidades."
            )
        else:
            logger.info(
                f"   ⏳ [PROPOSTA JÁ PENDENTE] Ordem #{proposal['id']} em {symbol} ({runner.timeframe}) "
                f"aguardando administrador; continuando monitoramento."
            )
    return proposal, created


def scan_additional_live_opportunities(runner: Any) -> None:
    """
    Busca continuamente as melhores oportunidades de maior potencial multi-ativo (4h–1d)
    na Conta Real, ranqueando candidatos com modelo Campeão validado por expectativa de retorno.
    """
    if not is_operational_timeframe(runner.timeframe) or runner.positions is None:
        return
    from core.bot.model_lifecycle import build_bot_features

    ranked_candidates = []
    for cand_sym in LIVE_OPPORTUNITY_CRYPTO_PAIRS:
        if cand_sym == runner.symbol:
            continue
        loaded = runner.model_storage.load_live_champion_model(
            cand_sym, runner.timeframe, allow_fallback_to_latest=False
        )
        if loaded is None:
            continue
        cand_model, cand_ver, _, cand_cols = loaded
        try:
            cand_df = fetch_live_ohlcv(runner.exchange, symbol=cand_sym, timeframe=runner.timeframe, limit=120)
            if cand_df.empty or len(cand_df) < 40:
                continue
            closed_df = cand_df.iloc[:-1]
            feat_df, _ = build_bot_features(runner, build_features, closed_df)
            if feat_df.empty or not all(c in feat_df.columns for c in cand_cols):
                continue
            row_df = feat_df.iloc[-1:][cand_cols]
            if row_df.isna().values.any():
                continue
            pred, _, prob_up = predict_signal(cand_model, row_df)
            if pred != 1 or prob_up < runner.active_confidence:
                continue
            feat_dict = row_df.iloc[0].to_dict()
            safe_ok, _ = entry_guard.evaluate_entry_safety(
                features_row=feat_dict,
                macro_snapshot=runner.last_macro,
            )
            if not safe_ok:
                continue
            cur_p = float(cand_df["close"].iloc[-1])
            cur_atr = feat_dict.get("atr_pct")
            dyn_tp, dyn_sl = resolve_barriers(runner.profile, atr_pct=float(cur_atr) if cur_atr is not None else None)
            cand_metrics = getattr(cand_model, "validation_metrics_", None)
            rr_ratio = dyn_tp / max(dyn_sl, 1e-6)
            pf_bonus = min(2.0, float((cand_metrics or {}).get("profit_factor", 1.0) or 1.0))
            expected_score = prob_up * rr_ratio * (0.7 + 0.3 * pf_bonus)
            ranked_candidates.append(
                (expected_score, cand_sym, cand_ver, prob_up, cur_p, dyn_tp, dyn_sl, feat_dict, cand_metrics)
            )
        except Exception as err:
            logger.debug(f"[SCANNER CONTA REAL] {cand_sym} ignorado: {err}")

    ranked_candidates.sort(key=lambda item: item[0], reverse=True)
    for _score, cand_sym, cand_ver, prob_up, cur_p, dyn_tp, dyn_sl, feat_dict, cand_metrics in ranked_candidates:
        try:
            submit_live_proposal(
                runner,
                symbol=cand_sym,
                model_version=cand_ver,
                prob_up=prob_up,
                effective_confidence=runner.active_confidence,
                current_price=cur_p,
                dyn_tp=dyn_tp,
                dyn_sl=dyn_sl,
                feat_dict=feat_dict,
                fallback_base_amount=runner.positions.trade_amount_usdt,
                champion_metrics=cand_metrics if isinstance(cand_metrics, dict) else None,
                reason_builder=lambda pot_p, mic_s, v=cand_ver, p=prob_up: (
                    f"{pot_p}Scanner Multi-Ativos Alto Potencial • Campeão v{v} ({p:.1%}){mic_s}"
                ),
                log_events=False,
            )
        except Exception as err:
            logger.debug(f"[SCANNER CONTA REAL] Falha ao submeter {cand_sym}: {err}")
