"""
Testes do Motor de Gestão de Micro-Caixa — Projeto Dobra (R$ 200 → R$ 400 • 2×).
"""

from __future__ import annotations

import pytest

from core import ai_chat
from core.trading.micro_bankroll import MicroBankrollManager


def test_micro_bankroll_defaults_and_4_stage_progression(tmp_path):
    db_path = str(tmp_path / "micro.db")
    mbm = MicroBankrollManager(db_path=db_path)

    # Padrão: R$ 200 → R$ 400 (2×)
    p1 = mbm.get_plan_status()
    assert p1["config"]["initial_brl"] == pytest.approx(200.0)
    assert p1["target_equity_brl"] == pytest.approx(400.0)
    assert p1["stage"]["stage"] == 1
    assert p1["risk_per_trade_pct"] == pytest.approx(2.5)
    assert p1["stage"]["max_positions"] == 1

    # Fase 2 (30% do caminho -> ~R$ 260): piso protegido sobe acima de R$ 200!
    eq_stage2 = p1["config"]["initial_usd"] * 1.30
    p2 = mbm.get_plan_status(current_equity_usd=eq_stage2)
    assert p2["stage"]["stage"] == 2
    assert p2["protected_floor_brl"] > 200.0
    assert p2["risk_per_trade_pct"] == pytest.approx(3.0)

    # Fase 4 (95% do caminho -> ~R$ 390): risco cai para 1.5% (blindagem de reta final!)
    eq_stage4 = p1["config"]["initial_usd"] * 1.95
    p4 = mbm.get_plan_status(current_equity_usd=eq_stage4)
    assert p4["stage"]["stage"] == 4
    assert p4["risk_per_trade_pct"] == pytest.approx(1.5)

    # Meta 2× atingida (R$ 400+): com Auto-Rollover Infinito (padrão), NÃO estagna — avança para Ciclo #2 (R$ 408 → R$ 816) e blinda 90% do lucro!
    eq_doubled = p1["config"]["target_usd"] * 1.02
    p5 = mbm.get_plan_status(current_equity_usd=eq_doubled)
    assert p5["cycle_advanced_now"] is True
    assert p5["cycle_number"] == 2
    assert p5["cycles_completed"] == 1
    assert p5["target_equity_brl"] >= 800.0
    assert p5["ratchet_floor_brl"] >= 360.0
    assert p5["locked_for_new_entries"] is False

    # Modo opcional manual (auto_advance_cycle=False + lock_on_target=True) continua travando se o usuário escolher sacar
    mbm.update_config(initial_brl=200.0, target_multiplier=2.0, lock_on_target=True, auto_advance_cycle=False, reset_cycle=True)
    p_lock = mbm.get_plan_status(current_equity_usd=eq_doubled)
    assert p_lock["target_reached"] is True
    assert p_lock["locked_for_new_entries"] is True


def test_micro_bankroll_blocks_oversized_min_lot_on_standard_and_allows_on_cent(tmp_path):
    db_path = str(tmp_path / "micro_lot.db")
    mbm = MicroBankrollManager(db_path=db_path)

    # Em conta Standard USD com R$ 200 (~$35 USD), 0.01 lote de XAU/USD (stop 1%) arriscaria ~$26.50 (75% da banca!) -> BLOQUEADO!
    mbm.update_config(initial_brl=200.0, target_multiplier=2.0, account_type="standard", usd_brl_rate=5.70)
    res_std = mbm.compute_micro_order_sizing(
        symbol="XAU/USD",
        entry_price=2650.0,
        sl_pct=0.010,
        tp_pct=0.020,
        current_equity_usd=35.09,
    )
    assert res_std["allowed"] is False
    assert "bloqueado" in res_std["reason"].lower()

    # Em conta Exness Standard Cent (USC), 0.01 cent-lote arrisca ~$0.26 -> LIBERADO e dimensionado no risco exato (~2.5%)!
    mbm.update_config(account_type="cent")
    res_cent = mbm.compute_micro_order_sizing(
        symbol="XAU/USD",
        entry_price=2650.0,
        sl_pct=0.010,
        tp_pct=0.020,
        current_equity_usd=35.09,
    )
    assert res_cent["allowed"] is True
    assert res_cent["lots"] >= 0.01
    assert res_cent["risk_pct"] <= 3.0


def test_micro_bankroll_enforces_rr_daily_stop_and_drawdown_shield(tmp_path):
    db_path = str(tmp_path / "micro_guards.db")
    mbm = MicroBankrollManager(db_path=db_path)
    mbm.update_config(initial_brl=200.0, target_multiplier=2.0, account_type="cent", usd_brl_rate=5.70)

    # 1. R:R fraco (1.2:1 < 1.8:1 exigido na Fase 1) -> bloqueado
    res_rr = mbm.compute_micro_order_sizing(
        symbol="GOOGL/USD",
        entry_price=185.0,
        sl_pct=0.010,
        tp_pct=0.012,
        current_equity_usd=35.09,
    )
    assert res_rr["allowed"] is False
    assert "R:R" in res_rr["reason"]

    # 2. Limite diário de perda (-5% = -$1.75) atingido -> bloqueado
    res_daily = mbm.compute_micro_order_sizing(
        symbol="GOOGL/USD",
        entry_price=185.0,
        sl_pct=0.010,
        tp_pct=0.020,
        current_equity_usd=35.09,
        today_pnl_usd=-2.00,
    )
    assert res_daily["allowed"] is False
    assert "Limite diário" in res_daily["reason"]

    # 3. Drawdown shield após 2 perdas seguidas reduz risco pela metade (2.5% -> 1.25%)
    plan_dd = mbm.get_plan_status(current_equity_usd=35.09, consecutive_losses=2)
    assert plan_dd["drawdown_shield_active"] is True
    assert plan_dd["risk_per_trade_pct"] == pytest.approx(1.25)

    # 4. Chat IA responde sobre o micro-caixa de R$ 200
    chat_resp = ai_chat.answer_ai_chat("como esta meu microcaixa para dobrar os 200 reais?", db_path=db_path)
    assert chat_resp["intent"] == "micro_bankroll"
    assert "200.00" in chat_resp["reply"]
    assert "400.00" in chat_resp["reply"]
