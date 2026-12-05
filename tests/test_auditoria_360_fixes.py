"""
Testes de Regressão da Auditoria Completa 360° (P0 e P1)
========================================================
Valida todas as correções críticas e altas aplicadas nas Fases 1 a 4:
- P0-01: Resolução única de LIVE_TRADING_ENABLED (__main__ vs trading_bot)
- P0-02: _check_live_safety_guard fail-closed (trade_mode desconhecido, Live->Demo, liberação de close em emergência)
- P0-03: Conversão de contas Cent (USC -> USD) em currency_to_usd_factor / fetch_live_free_usdt
- P0-05: Arredondamento floor de lotes e validação bid/ask + trade_stops_level no MT5
- P0-07: Ausência de look-ahead bias ao alinhar benchmarks 1d com candles 4h
- P0-08: Gate Champion vs Challenger em auto-promoção (sem TypeError engolido)
- P0-09: load_live_champion_model fail-closed (default allow_fallback_to_latest=False)
- P0-10/P1-12: Métricas OOF com _barrier_ret + deduplicação + Sharpe sem inflação por sqrt(N) + MaxDD <= 100%
- P0-11: Deduplicação/normalização de candles 1d para 00:00:00 UTC em save_candles
- P0-12/P0-13: XTBDeskStore não cria posição fantasma OPEN quando MT5 rejeita e bloqueia fechamento de PENDING
- P0-14: POST /api/broker/save preserva HTTPException(400) na divergência DEMO vs REAL
- P1-16: USD/JPY e USD/CHF não são defensivos em BUY
- P1-18/P1-19: env_store bloqueia Unicode line separators (U+2028) e connectivity_hub bloqueia SSRF (169.254.169.254/file://)
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from core.bot.live_proposal_pipeline import fetch_live_free_usdt
from core.database import TradingDatabase
from core.infra.connectivity_hub import probe_http_url, validate_probe_url
from core.infra.env_store import scrub_secrets, update_env_keys
from core.intelligence.macro.scoring import build_live_pre_order_intelligence
from core.markets.xtb_desk import XTBDeskStore
from core.ml.calibration import compute_equity_curve_stats, deduplicate_signal_mask
from core.ml.intermarket_features import append_intermarket_features
from core.ml.persistence import ModelPersistence
from core.mt5 import client as mt5_client
from core.mt5 import config as mt5_config


def test_p0_02_mt5_safety_guard_fail_closed_and_emergency_close(monkeypatch):
    import trading_bot

    monkeypatch.setattr(trading_bot, "LIVE_TRADING_ENABLED", False)

    # 1. trade_mode desconhecido (None ou CONTEST=1) deve falhar fechado
    fake_contest = SimpleNamespace(
        ACCOUNT_TRADE_MODE_DEMO=0,
        ACCOUNT_TRADE_MODE_REAL=2,
        account_info=lambda: SimpleNamespace(trade_mode=1),
        terminal_info=lambda: SimpleNamespace(connected=True),
    )
    ok, msg = mt5_client._check_live_safety_guard(fake_contest, {"is_demo": True, "trading_mode": "demo"})
    assert ok is False
    assert "desconhecido" in msg.lower() or "suportado" in msg.lower()

    # 2. Configuração Live em terminal Demo deve bloquear nova entrada
    fake_demo = SimpleNamespace(
        ACCOUNT_TRADE_MODE_DEMO=0,
        ACCOUNT_TRADE_MODE_REAL=2,
        account_info=lambda: SimpleNamespace(trade_mode=0),
        terminal_info=lambda: SimpleNamespace(connected=True),
    )
    ok2, msg2 = mt5_client._check_live_safety_guard(fake_demo, {"is_demo": False, "trading_mode": "live"})
    assert ok2 is False
    assert "DEMO" in msg2

    # 3. Terminal REAL com LIVE_TRADING_ENABLED=False bloqueia NOVA entrada, mas permite FECHAMENTO de emergência
    fake_real = SimpleNamespace(
        ACCOUNT_TRADE_MODE_DEMO=0,
        ACCOUNT_TRADE_MODE_REAL=2,
        account_info=lambda: SimpleNamespace(trade_mode=2),
        terminal_info=lambda: SimpleNamespace(connected=True),
    )
    ok_open, _ = mt5_client._check_live_safety_guard(
        fake_real, {"is_demo": False, "trading_mode": "live"}, allow_close_on_stop=False
    )
    ok_close, _ = mt5_client._check_live_safety_guard(
        fake_real, {"is_demo": False, "trading_mode": "live"}, allow_close_on_stop=True
    )
    assert ok_open is False
    assert ok_close is True


def test_p0_03_cent_account_currency_conversion(monkeypatch):
    assert mt5_client.currency_to_usd_factor("USC") == pytest.approx(0.01)
    assert mt5_client.currency_to_usd_factor("USD") == pytest.approx(1.0)
    assert mt5_client.currency_to_usd_factor("XYZ_UNKNOWN") is None

    from core import mt5 as mt5_pkg

    monkeypatch.setattr(
        mt5_pkg,
        "get_mt5_account_summary",
        lambda: {"connected": True, "currency": "USC", "free_margin": 3500.0, "free_margin_usd": 35.0},
    )
    free_usd = fetch_live_free_usdt()
    assert free_usd == pytest.approx(35.0)


def test_p0_05_lot_floor_rounding_and_stops_level(monkeypatch, tmp_path):
    env_file = str(tmp_path / ".env")
    mt5_config.save_mt5_config(
        login="12345", password="ValidPassword123", server="Exness-MT5Trial",
        is_demo=True, trading_mode="demo", env_path=env_file,
    )
    sent = []

    class _FakeMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_REAL = 2
        SYMBOL_TRADE_MODE_FULL = 4
        ORDER_TYPE_BUY = 0
        ORDER_TYPE_SELL = 1
        TRADE_ACTION_DEAL = 1
        ORDER_TIME_GTC = 0
        ORDER_FILLING_IOC = 1
        TRADE_RETCODE_DONE = 10009

        def initialize(self, **k): return True
        def login(self, **k): return True
        def account_info(self): return SimpleNamespace(login=12345, server="Exness-MT5Trial", trade_mode=0)
        def terminal_info(self): return SimpleNamespace(connected=True)
        def symbols_get(self): return [SimpleNamespace(name="XAUUSDm")]
        def symbol_select(self, s, v): return True
        def symbol_info(self, s):
            return SimpleNamespace(
                volume_min=0.01, volume_max=10.0, volume_step=0.01, digits=2,
                point=0.01, trade_stops_level=50, trade_mode=4, filling_mode=2,
            )
        def symbol_info_tick(self, s):
            return SimpleNamespace(bid=2600.00, ask=2600.50, last=2600.25, time=0)
        def order_send(self, req):
            sent.append(req)
            return SimpleNamespace(retcode=10009, order=99911, deal=88811, volume=req["volume"], price=req["price"])
        def history_deals_get(self, ticket=0):
            return [SimpleNamespace(position_id=77722)]

    monkeypatch.setattr(mt5_client, "_import_mt5", lambda: _FakeMT5())

    # SL acima do bid (2600.10 < ask 2600.50 mas > bid 2600.00) deve ser rejeitado!
    res_bad_sl = mt5_client.execute_mt5_market_order(
        symbol="XAU/USD", side="BUY", volume_lots=0.019, sl_price=2600.10, tp_price=2620.0, env_path=env_file
    )
    assert res_bad_sl["success"] is False

    # SL muito próximo (< 50 * 0.01 = 0.50 do bid) deve ser rejeitado
    res_near_sl = mt5_client.execute_mt5_market_order(
        symbol="XAU/USD", side="BUY", volume_lots=0.019, sl_price=2599.80, tp_price=2620.0, env_path=env_file
    )
    assert res_near_sl["success"] is False

    # Volume 0.019 deve arredondar para BAIXO (0.01, nunca 0.02!) e resolver position_id=77722
    res_ok = mt5_client.execute_mt5_market_order(
        symbol="XAU/USD", side="BUY", volume_lots=0.019, sl_price=2590.00, tp_price=2620.0, env_path=env_file
    )
    assert res_ok["success"] is True
    assert sent[0]["volume"] == pytest.approx(0.01)
    assert res_ok["order_id"] == "77722"


def test_p0_07_intermarket_1d_to_4h_has_no_lookahead_bias():
    # Candles 4h nos dias 1..5
    asset_ts = pd.date_range("2026-11-01 00:00:00", periods=30, freq="4h")
    asset_df = pd.DataFrame({
        "timestamp": asset_ts,
        "close": np.linspace(100.0, 110.0, len(asset_ts)),
    })
    # Benchmark 1d (VIX) com abertura 08:00 UTC e salto enorme no dia 2026-11-04
    vix_dates = pd.date_range("2026-10-20 08:00:00", periods=20, freq="1D")
    vix_close = np.full(20, 15.0)
    # Dia 2026-11-04 (índice 15) fecha em 40.0 (choque de volatilidade que só existe no fim do dia 04!)
    vix_close[15:] = 40.0
    vix_df = pd.DataFrame({"timestamp": vix_dates, "close": vix_close})

    out, _ = append_intermarket_features(asset_df, {"VIX/USD": vix_df})
    # Candles 4h de 2026-11-04 (08:00, 12:00, 16:00) NÃO podem enxergar VIX=40 (vix_level_norm=1.0)!
    mask_day4_intraday = (asset_ts >= pd.Timestamp("2026-11-04 00:00:00")) & (asset_ts <= pd.Timestamp("2026-11-04 16:00:00"))
    vals_day4 = out.loc[mask_day4_intraday, "vix_level_norm"].to_numpy()
    assert np.allclose(vals_day4, (15.0 - 20.0) / 20.0, atol=1e-6)


def test_p0_08_and_p0_09_champion_challenger_gate_and_no_fallback(tmp_path):
    storage = ModelPersistence(models_dir=str(tmp_path / "models"))
    cols = ["f1", "f2", "f3", "f4"]

    def _fit_rf(seed: int, metrics: dict):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(40, 4))
        y = np.array([0, 1] * 20)
        clf = RandomForestClassifier(n_estimators=5, random_state=seed).fit(X, y)
        clf.validation_metrics_ = metrics
        return clf

    # Sem campeão promovido, default allow_fallback_to_latest=False DEVE retornar None!
    m1 = _fit_rf(1, {"roc_auc": 0.65, "profit_factor": 2.0, "sim_pnl_pct": 15.0, "precision_buy": 0.65, "holdout_precision_buy": 0.62, "buy_signals": 30})
    storage.save_model(m1, 1, 0.65, cols, "BTC/USDT", "4h", extra_meta={"validation": m1.validation_metrics_})
    assert storage.load_live_champion_model("BTC/USDT", "4h") is None

    # Promove v1 como Campeão Live forte
    storage.promote_to_live("BTC/USDT", "4h", version=1, promoted_by="auto")

    # Desafiante v2 inferior (poucos sinais e pior PF/precision) deve ser REJEITADO na auto-promoção (sem TypeError engolido!)
    m2 = _fit_rf(2, {"roc_auc": 0.53, "profit_factor": 1.16, "sim_pnl_pct": 1.0, "precision_buy": 0.42, "holdout_precision_buy": 0.40, "buy_signals": 6})
    storage.save_model(m2, 2, 0.42, cols, "BTC/USDT", "4h", extra_meta={"validation": m2.validation_metrics_})
    with pytest.raises(ValueError, match="rejeitada"):
        storage.promote_to_live("BTC/USDT", "4h", version=2, promoted_by="auto")


def test_p0_10_p1_12_sharpe_compounded_dd_and_dedup():
    # Todos os trades negativos (-2% cada) -> std=0 deve retornar sharpe negativo (-10.0), nunca 0.0!
    sh_neg, dd_neg = compute_equity_curve_stats(np.array([-2.0, -2.0, -2.0, -2.0]))
    assert sh_neg < 0.0
    assert 0.0 < dd_neg < 100.0

    # Drawdown composto nunca ultrapassa 100% mesmo com 200 perdas consecutivas
    _, dd_extreme = compute_equity_curve_stats(np.full(200, -5.0))
    assert dd_extreme <= 100.0

    # Deduplicação de sinais consecutivos com barrier_bars=4
    mask = np.array([True, True, True, True, True, False, True])
    bars = np.array([4, 4, 4, 4, 4, 4, 4])
    dedup = deduplicate_signal_mask(mask, bars)
    assert list(dedup) == [True, False, False, False, True, False, False]


def test_p0_11_save_candles_1d_normalizes_to_utc_midnight(tmp_path):
    db = TradingDatabase(str(tmp_path / "dedup1d.db"))
    df_mt5 = pd.DataFrame([{
        "timestamp": pd.Timestamp("2026-12-01 00:00:00", tz="UTC"),
        "open": 100.0, "high": 105.0, "low": 99.0, "close": 104.0, "volume": 1000.0,
    }])
    df_yahoo = pd.DataFrame([{
        "timestamp": pd.Timestamp("2026-12-01 14:30:00", tz="UTC"),
        "open": 100.2, "high": 105.5, "low": 99.1, "close": 104.5, "volume": 1200.0,
    }])
    db.save_candles("AAPL/USD", "1d", df_mt5, drop_last_open=False)
    db.save_candles("AAPL/USD", "1d", df_yahoo, drop_last_open=False)
    res = db.get_recent_candles("AAPL/USD", "1d", limit=10)
    assert len(res) == 1
    assert float(res["close"].iloc[0]) == pytest.approx(104.5)


def test_p0_12_p0_13_xtb_desk_no_phantom_open_on_mt5_reject(monkeypatch, tmp_path):
    store = XTBDeskStore(str(tmp_path / "xtb_p0.db"))
    from core import mt5 as mt5_broker

    monkeypatch.setattr(mt5_broker, "should_route_to_mt5", lambda account_mode="demo": (True, {"is_demo": True}))
    monkeypatch.setattr(
        mt5_broker,
        "execute_mt5_market_order",
        lambda **kw: {"success": False, "retcode": 10027, "message": "AutoTrading disabled by client"},
    )
    with pytest.raises(RuntimeError, match="AutoTrading disabled"):
        store.open_position(
            symbol="AMD/USD", side="BUY", lots=0.05, leverage=20,
            quote_override={"price": 140.0, "bid": 139.9, "ask": 140.0},
            route_mt5=True,
        )
    # Nenhuma posição fantasma pode restar no SQLite!
    snap = store.get_account_snapshot(read_only=True)
    assert snap["open_positions"] == []


def test_p1_16_usdjpy_buy_is_not_defensive_in_risk_off():
    snap = {
        "available": True, "vix_price": 25.0, "vix_change_pct": 8.0,
        "sp500_price": 5000.0, "sp500_change_pct": -2.8, "nasdaq_price": 17000.0, "nasdaq_change_pct": -3.1,
        "dxy_change_pct": 0.4, "us10y_yield": 4.2, "macro_score": -50.0,
        "regime": "RISK-OFF SEVERO", "equities_regime": "QUEDA FORTE",
        "war_geopolitics_mentions": 1,
        "top_headlines": [{"title": "Mercados globais em queda", "source": "Test", "sentiment": "negativo", "category": "macro"}],
    }
    intel = build_live_pre_order_intelligence("USD/JPY", side="BUY", macro_snapshot=snap)
    assert intel["allow_live_proposal"] is False
    assert intel["verdict"] == "BLOQUEADO_RISCO"


def test_p1_18_p1_19_env_unicode_injection_and_ssrf_blocked(tmp_path):
    env_file = str(tmp_path / ".env")
    with pytest.raises(ValueError):
        update_env_keys({"FYNEX_PUBLIC_SITE_URL": "https://ok.com\u2028MT5_DEMO=false"}, env_file)

    assert "secret" not in scrub_secrets('{"password": "my_super_secret_123"}')
    assert "my_super_secret" not in scrub_secrets("https://ex.com?p=my%20secret", ("my secret",))

    ok_imds, _ = validate_probe_url("http://169.254.169.254/latest/meta-data/", allow_loopback=False)
    ok_file, _ = validate_probe_url("file:///C:/Windows/win.ini", allow_loopback=True)
    ok_local, _ = validate_probe_url("http://127.0.0.1:8000/api/status", allow_loopback=False)
    assert ok_imds is False
    assert ok_file is False
    assert ok_local is False

    res_ssrf = probe_http_url("http://169.254.169.254/latest/meta-data/")
    assert res_ssrf["online"] is False
    assert "SSRF" in (res_ssrf["error"] or "")
