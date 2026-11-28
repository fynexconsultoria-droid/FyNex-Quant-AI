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

from typing import Any, Callable, Dict, Optional, Tuple

import binance_client
from core import entry_guard, macro_intelligence
from core.logging_setup import logger
from core.market_data import fetch_live_ohlcv
from core.ml import build_features, predict_signal
from strategy_config import is_operational_timeframe, resolve_barriers

LIVE_OPPORTUNITY_CRYPTO_PAIRS = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT")


def fetch_live_free_usdt() -> Optional[float]:
    """Consulta saldo USDT livre real na Binance Spot para cálculo de micro-banca/juros compostos."""
    try:
        bin_cfg = binance_client.load_binance_config()
        if not bin_cfg.get("has_keys") or bin_cfg.get("testnet"):
            return None
        bal = binance_client.test_binance_connection(
            api_key=bin_cfg["api_key"],
            api_secret=bin_cfg["api_secret"],
            testnet=False,
        )
        if bal and bal.get("success"):
            return float(bal.get("usdt_free") or 0.0)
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
    extra_context: Optional[Dict[str, Any]] = None,
    log_events: bool = True,
) -> Optional[Tuple[Dict[str, Any], bool]]:
    """
    Executa todas as barreiras de governança Live e cria a proposta de aprovação.
    Retorna `(proposal, created)` ou `None` se bloqueado por algum filtro.
    """
    pre_intel = macro_intelligence.build_live_pre_order_intelligence(
        symbol, side="BUY", refresh_ttl_seconds=60.0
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
    if live_pol.get("live_micro_compound_enabled", True):
        free_usdt_live = runner._fetch_live_free_usdt()
        max_amt_cfg = runner.positions.risk.max_trade_amount_usdt if (runner.positions and runner.positions.risk) else 100.0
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
    }
    if extra_context:
        entry_context.update(extra_context)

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
        side="BUY",
        reason=reason_builder(pot_prefix, micro_suffix),
        pre_order_intel=pre_intel,
        entry_context=entry_context,
    )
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
    """Busca continuamente oportunidades em outros pares cripto (>= 1h) na Conta Real."""
    if not is_operational_timeframe(runner.timeframe) or runner.exchange is None or runner.positions is None:
        return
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
            feat_df, _ = build_features(closed_df)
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
                    f"{pot_p}Scanner contínuo Conta Real • Campeão v{v} ({p:.1%}){mic_s}"
                ),
                log_events=False,
            )
        except Exception as err:
            logger.debug(f"[SCANNER CONTA REAL] {cand_sym} ignorado: {err}")
