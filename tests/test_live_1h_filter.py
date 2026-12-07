"""
Testes Unitários — Filtro de Análise Ao Vivo 1h em Memória (`core/bot/live_1h_filter.py`)
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd

from core.bot.live_1h_filter import clear_live_1h_cache, evaluate_live_1h_timing
from core.bot.live_proposal_pipeline import submit_live_proposal


def _make_1h_df(closes, *, last_bar=None, spread_range=0.002):
    rows = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i > 0 else c
        hi = max(o, c) * (1.0 + spread_range / 2.0)
        lo = min(o, c) * (1.0 - spread_range / 2.0)
        rows.append({"open": o, "high": hi, "low": lo, "close": c, "volume": 100.0})
    if last_bar is not None:
        rows[-1] = last_bar
    # Adiciona vela em formação no final (será descartada por drop_last_open=True)
    last_c = rows[-1]["close"]
    rows.append({"open": last_c, "high": last_c * 1.001, "low": last_c * 0.999, "close": last_c, "volume": 10.0})
    return pd.DataFrame(rows)


def test_live_1h_allows_healthy_aligned_buy():
    # Tendência saudável sem sobrecompra extrema (oscilações controladas)
    closes = [100.0 + (0.15 if i % 2 == 0 else -0.05) * (i // 2 + 1) * 0.1 for i in range(30)]
    df = _make_1h_df(closes, spread_range=0.004)
    res = evaluate_live_1h_timing("XAU/USD", side="BUY", candles_df=df)
    assert res["available"] is True
    assert res["allowed"] is True
    assert res["size_multiplier"] == 1.0
    assert res["block_reasons"] == []


def test_live_1h_blocks_overbought_rsi_on_buy():
    # 28 velas seguidas subindo forte -> RSI 1h >> 76
    closes = [100.0 * (1.005 ** i) for i in range(28)]
    df = _make_1h_df(closes, spread_range=0.002)
    res = evaluate_live_1h_timing("NVDA/USD", side="BUY", candles_df=df)
    assert res["available"] is True
    assert res["allowed"] is False
    assert any("rsi_1h_sobrecomprado" in r for r in res["block_reasons"])


def test_live_1h_blocks_oversold_rsi_on_sell():
    closes = [100.0 * (0.995 ** i) for i in range(28)]
    df = _make_1h_df(closes, spread_range=0.002)
    res = evaluate_live_1h_timing("NVDA/USD", side="SELL", candles_df=df)
    assert res["available"] is True
    assert res["allowed"] is False
    assert any("rsi_1h_sobrevendido" in r for r in res["block_reasons"])


def test_live_1h_blocks_volatility_spike():
    closes = [100.0 + (0.1 if i % 2 == 0 else -0.1) for i in range(26)]
    spike_bar = {"open": 100.0, "high": 102.5, "low": 97.5, "close": 100.1, "volume": 500.0}
    df = _make_1h_df(closes, last_bar=spike_bar, spread_range=0.002)
    res = evaluate_live_1h_timing("BTC/USDT", side="BUY", candles_df=df)
    assert res["allowed"] is False
    assert any("spike_volatilidade_1h" in r for r in res["block_reasons"])


def test_live_1h_blocks_rejection_wick():
    closes = [100.0 + (0.08 if i % 2 == 0 else -0.04) for i in range(26)]
    # Pavio superior enorme + fechamento vermelho (rejeição forte contra BUY)
    rej_bar = {"open": 100.10, "high": 100.60, "low": 100.00, "close": 100.02, "volume": 200.0}
    df = _make_1h_df(closes, last_bar=rej_bar, spread_range=0.004)
    res = evaluate_live_1h_timing("US500/USD", side="BUY", candles_df=df)
    assert res["allowed"] is False
    assert any("rejeicao_topo_1h" in r for r in res["block_reasons"])


def test_live_1h_reduces_size_on_counter_momentum():
    closes = [100.0] * 22 + [99.6, 99.1, 98.5, 98.3]
    df = _make_1h_df(closes, spread_range=0.008)
    res = evaluate_live_1h_timing("OIL/USD", side="BUY", candles_df=df)
    assert res["available"] is True
    assert res["allowed"] is True
    assert res["size_multiplier"] < 1.0
    assert any("momentum_1h_contra" in f for f in res["flags"])


def test_live_1h_uses_memory_fetcher_only_and_integrates_with_pipeline():
    clear_live_1h_cache()
    runner = MagicMock()
    runner.timeframe = "4h"
    runner.last_macro = {"macro_score": 0.2}
    runner.db.get_live_potential_policy.return_value = {
        "live_high_potential_only": False,
        "live_micro_compound_enabled": False,
        "live_min_confidence_pct": 55,
        "live_min_order_usdt": 10.0,
    }
    runner.live_approvals.create_proposal.return_value = ({"id": 99}, True)

    with patch("core.bot.live_proposal_pipeline.macro_intelligence.build_live_pre_order_intelligence") as m_pre, \
         patch("core.bot.live_proposal_pipeline.evaluate_live_1h_timing") as m_1h:
        m_pre.return_value = {"allow_live_proposal": True, "risk_flags": []}

        # Caso 1: filtro 1h bloqueia -> não cria proposta
        m_1h.return_value = {
            "allowed": False,
            "available": True,
            "size_multiplier": 1.0,
            "flags": ["spike_volatilidade_1h=3.80x"],
            "block_reasons": ["spike_volatilidade_1h=3.80x"],
            "metrics": {},
        }
        blocked = submit_live_proposal(
            runner,
            symbol="XAU/USD",
            model_version=1,
            prob_up=0.72,
            effective_confidence=0.60,
            current_price=2650.0,
            dyn_tp=0.015,
            dyn_sl=0.008,
            feat_dict={},
            fallback_base_amount=40.0,
            champion_metrics=None,
            reason_builder=lambda p, m: f"{p}ok{m}",
            side="BUY",
        )
        assert blocked is None
        runner.live_approvals.create_proposal.assert_not_called()

        # Caso 2: filtro 1h aprova com cautela (size_multiplier=0.75) -> ajusta valor e grava contexto
        m_1h.return_value = {
            "allowed": True,
            "available": True,
            "size_multiplier": 0.75,
            "flags": ["rsi_1h_esticado=71.2"],
            "block_reasons": [],
            "metrics": {"rsi_1h": 71.2},
        }
        ok = submit_live_proposal(
            runner,
            symbol="XAU/USD",
            model_version=1,
            prob_up=0.72,
            effective_confidence=0.60,
            current_price=2650.0,
            dyn_tp=0.015,
            dyn_sl=0.008,
            feat_dict={},
            fallback_base_amount=40.0,
            champion_metrics=None,
            reason_builder=lambda p, m: f"{p}ok{m}",
            side="BUY",
        )
        assert ok is not None
        _, kwargs = runner.live_approvals.create_proposal.call_args
        assert kwargs["amount_usdt"] == 30.0
        assert kwargs["entry_context"]["live_1h_timing"]["metrics"]["rsi_1h"] == 71.2
