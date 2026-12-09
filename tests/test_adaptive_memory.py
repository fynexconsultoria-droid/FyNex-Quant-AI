"""Testes do Motor de Aprendizado Experiencial Contínuo (ganhos, perdas, política, juros e bolsas)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from core.database import TradingDatabase
from core.intelligence.adaptive_memory import (
    AdaptiveExperienceEngine,
    classify_world_regime,
    extract_driver_signals,
)
from core.intelligence.intermarket import evaluate_intermarket_and_policy
from core.markets.xtb_desk import XTBDeskStore


def test_classify_world_regimes_covers_rates_politics_geopolitics_and_equities():
    assert classify_world_regime({"vix_price": 32.0}) == "HIGH_VOL_PANIC"
    assert classify_world_regime({"vix_price": 18.0, "war_geopolitics_mentions": 4}) == "GEOPOLITICAL_STRESS"
    assert classify_world_regime({"trade_policy_mentions": 3, "trade_policy_bias": -0.6}) == "TRADE_POLICY_SHOCK"
    assert classify_world_regime({"us10y_change_pct": 2.1}) == "RATES_SHOCK_HAWKISH"
    assert classify_world_regime({"dxy_change_pct": 0.9}) == "DOLLAR_SQUEEZE"
    assert classify_world_regime({"sp500_change_pct": 0.8, "vix_price": 15.0}) == "RISK_ON_EXPANSION"
    assert classify_world_regime({"sp500_change_pct": -1.2}) == "RISK_OFF_SELLOFF"
    assert classify_world_regime({}) == "NEUTRAL_ROTATION"


def test_adaptive_engine_learns_from_wins_and_losses_and_evolves_weights(tmp_path):
    db_path = str(tmp_path / "adaptive.db")
    TradingDatabase(db_path)
    eng = AdaptiveExperienceEngine(db_path=db_path)

    # Cenário 1: Expansão Risk-On (bolsas subindo, juros caindo, política Fed dovish) -> 4 vitórias em BUY Stocks
    risk_on_macro = {
        "sp500_change_pct": 1.1,
        "nasdaq_change_pct": 1.5,
        "us10y_change_pct": -1.4,
        "dxy_change_pct": -0.5,
        "vix_price": 14.5,
        "inflation_fed_bias": 0.6,
        "inflation_fed_mentions": 2,
        "news_sentiment_score": 0.5,
    }
    for _ in range(4):
        res = eng.record_trade_outcome(
            symbol="NVDA/USD",
            side="BUY",
            pnl_usd=3.20,
            pnl_pct=2.8,
            macro_snapshot=risk_on_macro,
            reason="TAKE_PROFIT",
        )
        assert res["outcome"] == "WIN"
        assert res["world_regime"] == "RISK_ON_EXPANSION"

    weights_after_wins = eng.get_learned_weights("stocks")
    assert weights_after_wins["equities_global"] > 1.05
    assert weights_after_wins["rates_us10y"] > 1.05

    edge_win = eng.evaluate_contextual_edge(symbol="NVDA/USD", side="BUY", macro_snapshot=risk_on_macro)
    assert edge_win["regime_wins"] == 4
    assert edge_win["score_delta"] > 0.0
    assert edge_win["size_multiplier"] > 1.0
    assert edge_win["confidence_adj"] < 0.0

    # Cenário 2: Choque de Juros Hawkish -> 4 perdas comprando contra juros/Fed -> IA aperta filtro e reduz mão!
    rates_shock_macro = {
        "sp500_change_pct": -0.6,
        "nasdaq_change_pct": -1.0,
        "us10y_change_pct": 2.4,
        "dxy_change_pct": 0.7,
        "vix_price": 24.0,
        "inflation_fed_bias": -0.7,
        "inflation_fed_mentions": 3,
    }
    for _ in range(4):
        eng.record_trade_outcome(
            symbol="NVDA/USD",
            side="BUY",
            pnl_usd=-1.50,
            pnl_pct=-1.8,
            macro_snapshot=rates_shock_macro,
            reason="STOP_LOSS",
        )

    edge_loss = eng.evaluate_contextual_edge(symbol="NVDA/USD", side="BUY", macro_snapshot=rates_shock_macro)
    assert edge_loss["world_regime"] == "RATES_SHOCK_HAWKISH"
    assert edge_loss["regime_losses"] == 4
    assert edge_loss["score_delta"] < 0.0
    assert edge_loss["size_multiplier"] < 1.0
    assert edge_loss["confidence_adj"] > 0.0

    # Pesos aprendidos escalam dinamicamente o motor intermercados/política
    base_im = evaluate_intermarket_and_policy("NVDA/USD", risk_on_macro)
    boosted_im = evaluate_intermarket_and_policy("NVDA/USD", risk_on_macro, learned_weights=weights_after_wins)
    assert abs(boosted_im["intermarket_score"]) >= abs(base_im["intermarket_score"])

    # Verifica extração coerente de drivers para par USD como base (USD/JPY)
    usd_sig = extract_driver_signals("USD/JPY", {"dxy_change_pct": 0.7, "us10y_change_pct": 1.8})
    assert usd_sig["dollar_dxy"] > 0.0
    assert usd_sig["rates_us10y"] > 0.0


def test_xtb_desk_close_records_both_win_and_loss_in_adaptive_memory_and_api(tmp_path, monkeypatch):
    from dashboard import server as dash_server

    db_path = str(tmp_path / "adaptive_api.db")
    TradingDatabase(db_path)
    desk = XTBDeskStore(db_path=db_path)

    # 1. Fecha operação com GANHO -> deve registrar episódio WIN na memória adaptativa!
    p1 = desk.open_position(
        "EUR/USD", "BUY", lots=0.05, leverage=30,
        quote_override={"price": 1.08, "bid": 1.08, "ask": 1.08},
        route_mt5=False, account="demo", account_type="cent",
    )
    desk.close_position(
        p1["id"], reason="TAKE_PROFIT",
        quote_override={"price": 1.09, "bid": 1.09, "ask": 1.09},
        sync_mt5=False,
    )

    # 2. Fecha operação com PERDA -> deve registrar episódio LOSS na memória adaptativa!
    p2 = desk.open_position(
        "EUR/USD", "BUY", lots=0.05, leverage=30,
        quote_override={"price": 1.08, "bid": 1.08, "ask": 1.08},
        route_mt5=False, account="demo", account_type="cent",
    )
    desk.close_position(
        p2["id"], reason="STOP_LOSS",
        quote_override={"price": 1.07, "bid": 1.07, "ask": 1.07},
        sync_mt5=False,
    )

    eng = AdaptiveExperienceEngine(db_path=db_path)
    summary = eng.get_evolution_summary()
    assert summary["total_episodes"] == 2
    assert summary["wins"] == 1
    assert summary["losses"] == 1

    # Valida endpoint GET /api/ai/adaptive-memory
    monkeypatch.setattr("dashboard.routers.ai._db_path", lambda: db_path)
    client = TestClient(dash_server.app)
    resp = client.get("/api/ai/adaptive-memory")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_episodes"] == 2
    assert body["wins"] == 1
    assert body["losses"] == 1
    assert "current_world_regime" in body
