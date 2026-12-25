"""Testes unitários de Valorização/Desvalorização e Reação de Abertura/Fechamento."""

from __future__ import annotations

import pandas as pd

from core.intelligence.market_context import MarketContextStore


def _make_session_candles(start_price: float, daily_step: float, close_kick: float, days: int = 12) -> pd.DataFrame:
    rows = []
    px = start_price
    start = pd.Timestamp("2026-11-01 00:00:00", tz="UTC")
    for d in range(days):
        for h in (0, 4, 8, 12, 16, 20):
            ts = start + pd.Timedelta(days=d, hours=h)
            o = px
            if h == 20:
                c = max(1.0, o * (1.0 + close_kick))
            else:
                c = max(1.0, o * (1.0 + daily_step / 5.0))
            hi = max(o, c) * 1.003
            lo = min(o, c) * 0.997
            rows.append({"timestamp": ts, "open": o, "high": hi, "low": lo, "close": c, "volume": 1000.0})
            px = c
    return pd.DataFrame(rows)


def test_valuation_and_bullish_bearish_open_prediction(tmp_path):
    db_path = str(tmp_path / "mc.db")
    store = MarketContextStore(db_path=db_path)

    df_bull = _make_session_candles(100.0, daily_step=0.015, close_kick=0.008, days=12)
    df_bear = _make_session_candles(200.0, daily_step=-0.015, close_kick=-0.008, days=12)

    res_bull = store.refresh_symbol_from_candles("NVDA/USD", df_bull, timeframe="4h")
    res_bear = store.refresh_symbol_from_candles("AAPL/USD", df_bear, timeframe="4h")

    assert res_bull is not None and res_bull["delta_24h"] > 0 and res_bull["ret_24h_pct"] > 0
    assert res_bear is not None and res_bear["delta_24h"] < 0 and res_bear["ret_24h_pct"] < 0
    assert res_bull["sessions_recorded"] == 12

    val_bull = store.get_valuation("NVDA/USD", "4h")
    val_bear = store.get_valuation("AAPL/USD", "4h")
    assert val_bull is not None and val_bear is not None
    # NVDA deve liderar o ranking de força relativa contra AAPL na mesma categoria (stocks)
    assert val_bull["relative_strength_rank"] > val_bear["relative_strength_rank"]

    bull_open = store.predict_next_open_bias(
        "NVDA/USD",
        timeframe="4h",
        macro_snapshot={"sp500_change_pct": 0.9, "nasdaq_change_pct": 1.2, "dxy_change_pct": -0.3, "news_sentiment_score": 0.4},
    )
    bear_open = store.predict_next_open_bias(
        "AAPL/USD",
        timeframe="4h",
        macro_snapshot={"sp500_change_pct": -1.0, "nasdaq_change_pct": -1.4, "dxy_change_pct": 0.5, "news_sentiment_score": -0.4},
    )
    assert bull_open["expected_open"] == "BULLISH_OPEN"
    assert bull_open["open_up_prob"] > 0.60
    assert bear_open["expected_open"] == "BEARISH_OPEN"
    assert bear_open["open_up_prob"] < 0.40

    # Contexto alinhado favorece entrada; contra-viés penaliza
    ctx_aligned = store.evaluate_entry_context(symbol="NVDA/USD", side="BUY", timeframe="4h")
    ctx_against = store.evaluate_entry_context(symbol="NVDA/USD", side="SELL", timeframe="4h")
    assert ctx_aligned["confidence_adj"] < 0
    assert ctx_aligned["size_multiplier"] > 1.0
    assert ctx_against["confidence_adj"] > 0
    assert ctx_against["size_multiplier"] < 1.0

    # Key price levels (PDH/PDL, PWH/PWL, Suporte/Resistência 30d) gravados corretamente
    lvl = store.get_key_levels("NVDA/USD", "4h")
    assert lvl is not None
    assert lvl["pdh"] > lvl["pdl"] > 0
    assert lvl["pwh"] > lvl["pwl"] > 0
    assert lvl["resistance_30d"] >= lvl["support_30d"] > 0
    assert lvl["level_zone"] in (
        "NEAR_RESISTANCE",
        "NEAR_SUPPORT",
        "BREAKOUT_ABOVE_PDH",
        "BREAKDOWN_BELOW_PDL",
        "MID_RANGE",
    )


def test_key_price_levels_penalizes_buy_near_resistance(tmp_path):
    """Comprar colado na resistência/PDH deve receber penalidade de score e confiança."""
    db_path = str(tmp_path / "mc_levels.db")
    store = MarketContextStore(db_path=db_path)

    # Série lateral entre 95 e 100, terminando estável em 99.90 (colado na resistência 100.0)
    rows = []
    start = pd.Timestamp("2026-11-01 00:00:00", tz="UTC")
    for d in range(10):
        for h in (0, 4, 8, 12, 16, 20):
            ts = start + pd.Timedelta(days=d, hours=h)
            c = 99.90 if d >= 8 else (98.0 if h % 8 == 0 else 96.5)
            rows.append({"timestamp": ts, "open": c, "high": 100.0, "low": 95.0, "close": c, "volume": 500.0})
    store.refresh_symbol_from_candles("XAU/USD", pd.DataFrame(rows), timeframe="4h")

    lvl = store.get_key_levels("XAU/USD", "4h")
    assert lvl is not None and lvl["level_zone"] == "NEAR_RESISTANCE"

    ctx_buy = store.evaluate_entry_context(symbol="XAU/USD", side="BUY", timeframe="4h")
    assert ctx_buy["level_zone"] == "NEAR_RESISTANCE"
    assert ctx_buy["score_delta"] < 0
    assert any("resistência" in n.lower() for n in ctx_buy["notes"])


def test_dashboard_market_context_api_returns_readiness_and_assets(tmp_path, monkeypatch):
    """Rota GET /api/ai/market-context deve retornar live_readiness e lista de ativos com PDH/PDL."""
    from fastapi.testclient import TestClient
    from dashboard import server as dash_server

    db_path = str(tmp_path / "dash_mc.db")
    store = MarketContextStore(db_path=db_path)
    df = _make_session_candles(100.0, daily_step=0.01, close_kick=0.005, days=8)
    store.refresh_symbol_from_candles("BTC/USDT", df, timeframe="4h")

    monkeypatch.setattr(dash_server, "DB_PATH", db_path)
    client = TestClient(dash_server.app)
    resp = client.get("/api/ai/market-context?limit=10")
    assert resp.status_code == 200
    body = resp.json()
    assert "live_readiness" in body
    assert body["live_readiness"]["goal_trades"] == 30
    assert len(body["assets"]) >= 1
    assert body["assets"][0]["symbol"] == "BTC/USDT"
    assert body["assets"][0]["pdh"] is not None
