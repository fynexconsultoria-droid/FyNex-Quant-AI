"""
Testes automatizados para o módulo de Ações EUA (CFDs Exness) — Swing Trade (1d) + Intraday (1h).
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from core import forex_market, mt5 as mt5_broker, stock_ai_trader, xtb_copilot
from dashboard.routers import market as market_router, xtb as xtb_router
import train_ai


def _make_trend_df(
    n: int = 80,
    start_price: float = 180.0,
    drift: float = 0.0022,
    noise: float = 0.0020,
    freq: str = "1h",
    seed: int = 42,
    volume_boost_last: float = 1.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2026-01-05 14:30:00", periods=n, freq=freq)
    # Tendência de alta realista com ondas suaves (evita RSI > 70 artificial)
    idx = np.arange(n, dtype=float)
    wave = 1.0 + 0.012 * np.sin(idx * 0.55)
    trend = start_price * ((1.0 + drift) ** idx) * wave
    closes = trend * (1.0 + rng.normal(0.0, noise * 0.3, n))
    # Ajuste suave nos últimos 5 candles: leve pullback seguido de retomada compradora
    closes[-5] = closes[-6] * 0.996
    closes[-4] = closes[-5] * 0.996
    closes[-3] = closes[-4] * 0.998
    closes[-2] = closes[-3] * 1.003
    closes[-1] = closes[-2] * 1.004
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs = np.maximum(opens, closes) * 1.004
    lows = np.minimum(opens, closes) * 0.996
    vols = rng.uniform(800_000, 1_200_000, n)
    vols[-1] *= volume_boost_last
    return pd.DataFrame({
        "timestamp": ts,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": vols,
    })


def test_exness_stocks_catalog_and_mt5_aliases():
    stocks = forex_market.list_instruments("stocks")
    assert len(stocks) == len(stock_ai_trader.EXNESS_STOCK_SYMBOLS)
    assert len(stocks) >= 16

    for sym in stock_ai_trader.EXNESS_STOCK_SYMBOLS:
        assert forex_market.is_stock_symbol(sym) is True
        assert forex_market.is_forex_symbol(sym) is True
        inst = forex_market.MARKET_INSTRUMENTS[sym]
        assert inst["category"] == "stocks"
        assert inst["contract_size"] == 100.0
        assert inst["broker_exness"] is True
        assert inst["sector"]
        # Mapeamento MT5 Exness com e sem sufixo 'm'
        assert mt5_broker.resolve_mt5_symbol(sym, available_symbols=[inst["yahoo"]]) == inst["yahoo"]
        assert mt5_broker.resolve_mt5_symbol(sym, available_symbols=[f"{inst['yahoo']}m"]) == f"{inst['yahoo']}m"
        # Mapeamento limpo no Copiloto
        assert xtb_copilot.to_xtb_symbol(sym) == inst["yahoo"]

    assert forex_market.is_stock_symbol("BTC/USDT") is False
    assert forex_market.is_stock_symbol("EUR/USD") is False


def test_us_stock_market_hours_nyse_dst():
    # Quarta-feira 15:00 UTC em janeiro (EST UTC-5 => 10:00 NY) -> ABERTO
    open_winter = datetime(2026, 1, 14, 15, 0, tzinfo=timezone.utc)
    is_open, msg = stock_ai_trader.is_us_stock_market_open(now_utc=open_winter)
    assert is_open is True
    assert "ABERTA" in msg

    # Quarta-feira 14:35 UTC em janeiro (09:35 NY — janela de abertura 09:30–09:40 bloqueada)
    opening_auction = datetime(2026, 1, 14, 14, 35, tzinfo=timezone.utc)
    is_open_auc, _ = stock_ai_trader.is_us_stock_market_open(now_utc=opening_auction)
    assert is_open_auc is False

    # Quarta-feira 20:50 UTC em janeiro (15:50 NY — fechamento bloqueado após 15:45 NY)
    closing_buf = datetime(2026, 1, 14, 20, 50, tzinfo=timezone.utc)
    is_open_close, _ = stock_ai_trader.is_us_stock_market_open(now_utc=closing_buf)
    assert is_open_close is False

    # Sábado -> FECHADO
    saturday = datetime(2026, 1, 17, 15, 0, tzinfo=timezone.utc)
    is_open_sat, _ = stock_ai_trader.is_us_stock_market_open(now_utc=saturday)
    assert is_open_sat is False


def test_train_ai_stock_profiles_and_costs():
    fee, slip = train_ai._resolve_transaction_costs("AAPL/USD")
    assert fee == 0.0
    assert slip == pytest.approx(0.0005)

    p_1h = train_ai._resolve_training_profile("NVDA/USD", "1h")
    p_1d = train_ai._resolve_training_profile("NVDA/USD", "1d")
    assert p_1h.use_atr_barriers is True
    assert p_1d.use_atr_barriers is True
    assert p_1d.tp_pct > p_1h.tp_pct
    assert p_1d.sl_pct > p_1h.sl_pct


def test_evaluate_stock_opportunity_hybrid_confluence_and_gap_filter():
    df_1h = _make_trend_df(n=80, start_price=190.0, drift=0.0022, noise=0.0012, freq="1h", seed=7, volume_boost_last=2.2)
    df_1d = _make_trend_df(n=80, start_price=150.0, drift=0.0030, noise=0.0020, freq="1D", seed=11)

    res = stock_ai_trader.evaluate_stock_opportunity(
        symbol="AAPL/USD",
        df_1h=df_1h,
        df_1d=df_1d,
        macro_snapshot={"vix_price": 16.5, "sp500_change_pct": 0.65},
    )
    assert res is not None
    assert res["horizon_mode"] == "SWING+INTRADAY"
    assert res["side"] == "BUY"
    assert res["score"] >= 70.0
    assert res["daily_trend"] == "BULL"

    # Gap extremo de abertura (> 3.5%) deve bloquear entrada no 1h
    df_gap = df_1h.copy()
    df_gap.loc[df_gap.index[-1], "open"] = float(df_gap["close"].iloc[-2]) * 1.06
    df_gap.loc[df_gap.index[-1], "high"] = max(float(df_gap["high"].iloc[-1]), float(df_gap["open"].iloc[-1]) * 1.005)
    res_gap = stock_ai_trader.evaluate_stock_opportunity(symbol="AAPL/USD", df_1h=df_gap, df_1d=df_1d)
    assert res_gap is not None
    assert res_gap["side"] == "NEUTRAL"
    assert "Gap" in res_gap["reason"]


def test_stock_ai_trader_sector_limit_and_execution(tmp_path):
    db_path = str(tmp_path / "stocks_test.db")
    trader = stock_ai_trader.StockAITrader(
        db_path=db_path,
        symbols=("NVDA/USD", "AMD/USD"),  # Ambos do setor semiconductors
        min_score=65.0,
        max_open_stock_positions=3,
        max_per_sector=1,
        leverage=10,
        kill_switch_path=str(tmp_path / "STOP"),
    )

    df_1h = _make_trend_df(n=80, start_price=120.0, drift=0.0020, noise=0.0010, freq="1h", seed=21, volume_boost_last=2.0)
    df_1d = _make_trend_df(n=80, start_price=95.0, drift=0.0028, noise=0.0018, freq="1D", seed=22)

    candles_1h = [
        {
            "time": int(r.timestamp.timestamp()),
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "close": float(r.close),
            "volume": float(r.volume),
        }
        for r in df_1h.itertuples()
    ]
    candles_1d = [
        {
            "time": int(r.timestamp.timestamp()),
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "close": float(r.close),
            "volume": float(r.volume),
        }
        for r in df_1d.itertuples()
    ]

    def _fake_candles(symbol: str, timeframe: str = "4h", limit: int = 120):
        return candles_1h if timeframe in ("1h", "4h") else candles_1d

    def _fake_quote(symbol: str):
        return {"symbol": symbol, "price": 140.0, "bid": 139.95, "ask": 140.05}

    open_dt = datetime(2026, 1, 14, 15, 30, tzinfo=timezone.utc)  # 10:30 NY
    with patch.object(forex_market, "fetch_forex_candles", side_effect=_fake_candles), \
         patch.object(forex_market, "fetch_any_quote", side_effect=_fake_quote), \
         patch("alerts.send_alert", return_value=True):
        rep1 = trader.run_cycle(macro_snapshot={"vix_price": 15.0, "sp500_change_pct": 0.5}, now_utc=open_dt)
        assert rep1["market_open"] is True
        assert rep1["last_action"] is not None
        assert rep1["last_action"]["sector"] == "semiconductors"

        # 2º ciclo não deve abrir a 2ª ação do mesmo setor (max_per_sector=1)
        rep2 = trader.run_cycle(macro_snapshot={"vix_price": 15.0, "sp500_change_pct": 0.5}, now_utc=open_dt)
        assert rep2["last_action"] is None
        snap = trader.store.get_account_snapshot()
        assert len([p for p in snap["open_positions"] if p["category"] == "stocks"]) == 1


def test_stocks_dashboard_api_endpoints():
    r_inst = market_router.get_market_instruments(category="stocks")
    items = r_inst["instruments"]
    assert len(items) >= 16
    assert all(i["category"] == "stocks" for i in items)

    body = market_router.get_stocks_ai_status()
    assert "market_open" in body
    assert body["broker"] == "Exness (CFDs EUA)"
    assert "AAPL/USD" in body["monitored_stocks"]
    assert body["timeframes"] == ["4h", "1d"]

    sig = xtb_router.get_xtb_copilot_signals(limit=5)
    assert "stocks_market_open" in sig
    assert "NVDA/USD" in sig["monitored_stocks"]


def test_audit_critical_fixes_regression(tmp_path):
    from core.markets.xtb_desk import XTBDeskStore
    from core.markets.yahoo_feed import FOREX_QUOTE_CACHE
    from core.ml.training import should_promote_challenger
    from core.mt5.config import validate_mt5_terminal_path
    from dashboard.routers.finance import build_finance_overview

    # 1. Bloqueio de RCE via terminal_path MT5
    with pytest.raises(ValueError):
        validate_mt5_terminal_path(r"\\attacker\share\terminal64.exe")
    with pytest.raises(ValueError):
        validate_mt5_terminal_path(r"C:\Windows\System32\calc.exe")
    assert validate_mt5_terminal_path(r"C:\Program Files\MetaTrader 5\terminal64.exe").endswith("terminal64.exe")

    # 2. Match estrito de sufixo MT5 (MA nunca pode casar com MARA/MANAUSD; BA nunca com BABA)
    assert mt5_broker.resolve_mt5_symbol("MA/USD", available_symbols=["MARA", "MANAUSD", "MA.US"]) == "MA.US"
    assert mt5_broker.resolve_mt5_symbol("BA/USD", available_symbols=["BABA", "BAC", "BAm"]) == "BAm"
    assert mt5_broker.resolve_mt5_symbol("KO/USD", available_symbols=["KODK", "KO"]) == "KO"

    # 3. Margem e PnL corretos para IBOV/BRL
    notional_ibov = XTBDeskStore.calculate_notional_usd("IBOV/BRL", lots=0.05, price=130_000.0, contract_size=1.0)
    assert notional_ibov > 500.0  # ~0.05 * 130000 * 0.175 = ~$1,137.50 (nunca $0.05!)
    pnl_ibov = XTBDeskStore.calculate_pnl_usd("IBOV/BRL", "BUY", 0.05, 1.0, 130_000.0, 131_000.0)
    assert pnl_ibov > 5.0  # +1000 pts * 0.05 * ~0.175 = ~$8.75

    # 4. PnL flutuante real em finance_service (desempacotando TTLCache.peek)
    db_path = str(tmp_path / "fin_float.db")
    store = XTBDeskStore(db_path)
    store.open_position(
        symbol="AAPL/USD",
        side="BUY",
        lots=0.05,
        leverage=10,
        quote_override={"price": 200.0, "bid": 199.95, "ask": 200.05},
    )
    FOREX_QUOTE_CACHE.set("AAPL/USD", {"price": 210.0, "bid": 209.95, "ask": 210.05})
    try:
        fin = build_finance_overview(db_path, period="30d", source="all")
        assert fin["summary"]["floating_pnl_usd"] > 0.40  # +$9.90 * 0.05 ações Cent = ~$0.49 (antes era sempre 0.0!)
    finally:
        FOREX_QUOTE_CACHE.clear()

    # 5. Gate mínimo e comparação normalizada por trade em should_promote_challenger
    assert should_promote_challenger({"sim_pnl_pct": -1.5, "precision_buy": 0.60, "buy_signals": 30}, None) is False
    assert should_promote_challenger(
        {"sim_pnl_pct": 12.0, "precision_buy": 0.62, "buy_signals": 25},   # 0.48%/trade
        {"sim_pnl_pct": 30.0, "precision_buy": 0.58, "buy_signals": 100},  # 0.30%/trade (campeão antigo de janela longa)
    ) is True


def test_intermarket_and_political_intelligence_engine():
    from core.intelligence.intermarket import evaluate_intermarket_and_policy
    from core.intelligence.macro.providers import analyze_news_and_inflation

    # 1. Radar político classifica tarifas, crise fiscal, antitruste e guerra
    news_items = [
        {"title": "EUA anunciam nova tarifa comercial contra chips da China em guerra comercial", "summary": "Retaliação e embargo de exportação", "sentiment": "negativo"},
        {"title": "Congresso alerta para crise fiscal e risco de shutdown no orçamento", "summary": "Déficit preocupa mercados", "sentiment": "negativo"},
        {"title": "DOJ abre processo antitruste com multa pesada contra big tech", "summary": "Investigação regulatória", "sentiment": "negativo"},
        {"title": "Conflito no Oriente Médio eleva tensão geopolítica", "summary": "Ataque com míssil", "sentiment": "negativo"},
    ]
    radar = analyze_news_and_inflation(news_items)
    assert radar["trade_policy_mentions"] >= 1
    assert radar["trade_policy_bias"] < 0
    assert radar["fiscal_politics_mentions"] >= 1
    assert radar["fiscal_politics_bias"] < 0
    assert radar["regulatory_policy_mentions"] >= 1
    assert radar["political_risk_score"] < -20.0

    # 2. Cenário de tarifas + juros 10Y subindo + VIX alto penaliza NVDA/USD (semicondutores)
    adverse_macro = {
        **radar,
        "dxy_change_pct": -0.40,
        "us10y_change_pct": 2.5,
        "nasdaq_change_pct": -1.4,
        "sp500_change_pct": -1.0,
        "vix_price": 29.0,
        "ibovespa_change_pct": -1.5,
        "copper_change_pct": -1.2,
    }
    nvda = evaluate_intermarket_and_policy("NVDA/USD", adverse_macro)
    assert nvda["combined_score"] < -25.0
    assert nvda["buy_pts_delta"] < -5.0
    assert nvda["confidence_adj"] >= 0.04

    # 3. Mesmo cenário (guerra + crise fiscal + tarifas + DXY caindo + VIX alto) IMPULSIONA Ouro (porto seguro)
    gold = evaluate_intermarket_and_policy("XAU/USD", adverse_macro)
    assert gold["policy_score"] > 20.0
    assert gold["combined_score"] > 10.0
    assert gold["buy_pts_delta"] > 0

    # 4. Crise fiscal + Ibovespa caindo + juros EUA subindo impulsionam USD/BRL para cima
    usdbrl = evaluate_intermarket_and_policy("USD/BRL", {**adverse_macro, "dxy_change_pct": 0.45})
    assert usdbrl["combined_score"] > 25.0
    assert usdbrl["buy_pts_delta"] > 5.0
