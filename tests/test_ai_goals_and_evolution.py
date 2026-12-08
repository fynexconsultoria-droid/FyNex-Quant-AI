"""
Testes do Motor de Metas Progressivas, Adaptação de Regime/Lateralização,
Concept Drift e Currículo de Evolução Contínua em 4 Fases.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from core import ai_chat
from core.database import TradingDatabase
from core.intelligence.ai_goals import (
    AIGoalsStore,
    detect_concept_drift,
    detect_gain_stagnation,
    detect_market_regime,
    evaluate_goal_posture,
)
from core.markets.xtb_desk import XTBDeskStore
from dashboard.training_jobs import get_evolution_curriculum_status


def _make_flat_chop_df(n: int = 80, base: float = 5500.0) -> pd.DataFrame:
    ts = pd.date_range("2026-11-25 00:00:00", periods=n, freq="1h")
    # Série lateralizada estreita (oscilação mínima +/- 0.05%)
    closes = [base * (1.0 + (0.0005 if i % 2 == 0 else -0.0005)) for i in range(n)]
    return pd.DataFrame({
        "timestamp": ts,
        "open": closes,
        "high": [c * 1.0008 for c in closes],
        "low": [c * 0.9992 for c in closes],
        "close": closes,
        "volume": [1000.0] * n,
    })


def _make_strong_trend_df(n: int = 80, base: float = 5500.0) -> pd.DataFrame:
    ts = pd.date_range("2026-11-25 00:00:00", periods=n, freq="1h")
    closes = [base * (1.0035 ** i) for i in range(n)]
    opens = [closes[0]] + closes[:-1]
    return pd.DataFrame({
        "timestamp": ts,
        "open": opens,
        "high": [max(o, c) * 1.002 for o, c in zip(opens, closes)],
        "low": [min(o, c) * 0.999 for o, c in zip(opens, closes)],
        "close": closes,
        "volume": [2000.0] * n,
    })


def test_goals_auto_escalate_and_award_infinite_xp(tmp_path):
    from core.trading.micro_bankroll import MicroBankrollManager

    db_path = str(tmp_path / "goals.db")
    TradingDatabase(db_path=db_path)
    MicroBankrollManager(db_path=db_path).update_config(account_type="standard", initial_brl=15000.0)
    desk = XTBDeskStore(db_path=db_path)

    # Fecha 1 trade lucrativo hoje (+$40 > meta inicial diária $25)
    pos = desk.open_position(
        symbol="XAU/USD",
        side="BUY",
        lots=0.05,
        leverage=20,
        quote_override={"price": 2600.0, "bid": 2599.8, "ask": 2600.0},
    )
    desk.close_position(
        pos["id"],
        reason="TAKE_PROFIT",
        quote_override={"price": 2608.0, "bid": 2608.0, "ask": 2608.2},
    )

    store = AIGoalsStore(db_path=db_path, models_dir=str(tmp_path / "models"))
    st = store.evaluate_all_goals(auto_escalate=True)
    assert st["total_xp"] >= 200
    assert any(c["code"] == "daily_profit_usd" for c in st["newly_completed"])

    daily = next(g for g in st["goals"] if g["code"] == "daily_profit_usd")
    assert daily["tier"] >= 2
    assert daily["target_value"] > 40.0  # Escalou automaticamente acima do ganho atual para nunca estagnar!

    # Atualização manual da meta funciona e rejeita valor negativo
    st2 = store.update_goal_target("daily_profit_usd", 120.0)
    daily2 = next(g for g in st2["goals"] if g["code"] == "daily_profit_usd")
    assert daily2["target_value"] == pytest.approx(120.0)
    with pytest.raises(ValueError):
        store.update_goal_target("daily_profit_usd", -10.0)


def test_regime_sideways_triggers_anti_chop_and_trend_triggers_hunter(tmp_path):
    db_chop = str(tmp_path / "chop.db")
    TradingDatabase(db_path=db_chop).save_candles("US500/USD", "4h", _make_flat_chop_df())
    reg_chop = detect_market_regime(db_path=db_chop, symbol="US500/USD", timeframe="4h")
    assert reg_chop["regime"] == "SIDEWAYS_CHOP"
    assert reg_chop["is_sideways"] is True

    post_chop = evaluate_goal_posture(db_path=db_chop, models_dir=str(tmp_path / "m1"))
    assert post_chop["mode"] == "ANTI_CHOP"
    assert post_chop["score_delta"] >= 6.0

    db_trend = str(tmp_path / "trend.db")
    TradingDatabase(db_path=db_trend).save_candles("US500/USD", "4h", _make_strong_trend_df())
    reg_trend = detect_market_regime(db_path=db_trend, symbol="US500/USD", timeframe="4h")
    assert reg_trend["regime"] == "TRENDING_BULL"

    post_trend = evaluate_goal_posture(db_path=db_trend, models_dir=str(tmp_path / "m2"))
    assert post_trend["mode"] == "HUNTER"
    assert post_trend["score_delta"] < 0.0


def test_concept_drift_triggers_recovery_posture(tmp_path):
    db_path = str(tmp_path / "drift.db")
    TradingDatabase(db_path=db_path)
    desk = XTBDeskStore(db_path=db_path)

    for _ in range(3):
        p = desk.open_position(
            symbol="EUR/USD",
            side="BUY",
            lots=0.10,
            leverage=20,
            quote_override={"price": 1.1000, "bid": 1.0999, "ask": 1.1000},
        )
        desk.close_position(
            p["id"],
            reason="STOP_LOSS",
            quote_override={"price": 1.0950, "bid": 1.0950, "ask": 1.0951},
        )

    drift = detect_concept_drift(db_path=db_path)
    assert drift["drift_detected"] is True
    assert drift["consecutive_losses"] == 3

    posture = evaluate_goal_posture(db_path=db_path, models_dir=str(tmp_path / "m3"))
    assert posture["mode"] == "RECOVERY"
    assert posture["trigger_drift_retrain"] is True
    assert posture["score_delta"] >= 8.0


def test_curriculum_status_and_ai_chat_goals_intent(tmp_path):
    db_path = str(tmp_path / "chat_goals.db")
    TradingDatabase(db_path=db_path).save_candles("US500/USD", "4h", _make_strong_trend_df())

    curr = get_evolution_curriculum_status(db_path=db_path)
    assert curr["total_phases"] == 5
    assert curr["next_phase"]["code"] == "MACRO_SYNC"
    assert any(p["code"] == "OPPORTUNITY_DISCOVERY" for p in curr["phases"])

    resp = ai_chat.answer_ai_chat("quais sao suas metas e o regime atual?", db_path=db_path, now_utc=datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc))
    assert resp["intent"] == "goals_and_regime"
    assert "XP" in resp["reply"]
    assert "Metas" in resp["reply"]
    assert "Anti-Estagnação" in resp["reply"]


def test_anti_stagnation_multi_step_escalation_custom_goal_and_expansion_push(tmp_path):
    db_path = str(tmp_path / "anti_stag.db")
    TradingDatabase(db_path=db_path).save_candles("US500/USD", "4h", _make_strong_trend_df())
    desk = XTBDeskStore(db_path=db_path)

    # 1. Cria 6 trades andando de lado (platô ~+$3 total) -> detecta estagnação e aciona EXPANSION_PUSH!
    for i in range(6):
        p = desk.open_position(
            symbol="EUR/USD",
            side="BUY",
            lots=0.02,
            leverage=20,
            quote_override={"price": 1.1000, "bid": 1.0999, "ask": 1.1000},
        )
        exit_px = 1.1003 if i % 2 == 0 else 1.0998
        desk.close_position(
            p["id"],
            reason="TAKE_PROFIT" if i % 2 == 0 else "STOP_LOSS",
            quote_override={"price": exit_px, "bid": exit_px, "ask": exit_px + 0.0001},
        )

    stag = detect_gain_stagnation(db_path=db_path)
    assert stag["stagnation_detected"] is True
    assert stag["trigger_discovery_phase"] is True

    post = evaluate_goal_posture(db_path=db_path, models_dir=str(tmp_path / "m_stag"))
    assert post["mode"] == "EXPANSION_PUSH"
    assert post["trigger_discovery_phase"] is True

    # 2. Cria meta personalizada e verifica catálogo expandido (>= 8 metas base + 1 custom = 9)
    store = AIGoalsStore(db_path=db_path, models_dir=str(tmp_path / "m_stag"))
    gs = store.add_custom_goal(code="quarterly_expansion", title="Expansão Trimestral", target_value=500.0, unit="USD")
    codes = {g["code"] for g in gs["goals"]}
    assert {"monthly_profit_usd", "equity_ath_growth_usd", "compounding_cycles_done", "quarterly_expansion"}.issubset(codes)

    # 3. Grande ganho no mesmo dia (+$70) escala múltiplos degraus imediatos ($25 -> $37.5 -> $56.25 -> $84.38)
    # e em tendência limpa ativa COMPOUND_MOMENTUM (não trava!)
    from core.trading.micro_bankroll import MicroBankrollManager

    MicroBankrollManager(db_path=db_path).update_config(account_type="standard", initial_brl=15000.0)
    big = desk.open_position(
        symbol="XAU/USD",
        side="BUY",
        lots=0.10,
        leverage=20,
        quote_override={"price": 2600.0, "bid": 2599.8, "ask": 2600.0},
    )
    desk.close_position(
        big["id"],
        reason="TAKE_PROFIT",
        quote_override={"price": 2607.5, "bid": 2607.5, "ask": 2607.7},
    )
    gs2 = store.evaluate_all_goals(auto_escalate=True)
    daily = next(g for g in gs2["goals"] if g["code"] == "daily_profit_usd")
    assert daily["tier"] >= 3
    assert daily["target_value"] > 70.0

    post2 = evaluate_goal_posture(db_path=db_path, models_dir=str(tmp_path / "m_stag"))
    assert post2["mode"] == "COMPOUND_MOMENTUM"
