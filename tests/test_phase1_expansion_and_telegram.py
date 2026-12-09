"""Testes da Melhoria Telegram Pro + Expansão Fase 1 (Contrafactual + Série Macro & Calendário)."""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import date

import pandas as pd

from core.database import TradingDatabase
from core.intelligence.adaptive_memory import AdaptiveExperienceEngine
from core.intelligence.counterfactual import CounterfactualLearningStore
from core.intelligence.macro_calendar import MacroCalendarStore
from core.notifications import telegram as tg_mod
from core.notifications import telegram_assistant as tg_asst


def test_telegram_retry_outbox_and_aprendizado_command(tmp_path, monkeypatch):
    db_path = str(tmp_path / "tg_pro.db")
    TradingDatabase(db_path)
    tg_mod.clear_telegram_outbox()

    # 1. Retry automático em HTTP 503 seguido de sucesso 200
    calls = {"n": 0}

    class _Resp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n=-1): return json.dumps({"ok": True}).encode("utf-8")

    def _flaky_urlopen(req, timeout=5.0):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b""))
        return _Resp()

    monkeypatch.setattr(tg_mod, "_urlopen", lambda: _flaky_urlopen)
    ok = tg_mod.send_telegram_raw("Teste retry", "12345678:AABBCCDDEEFFGGHHIIJJKKLL", "999999")
    assert ok is True
    assert calls["n"] == 2

    # 2. Fila de reenvio (outbox) quando a rede cai e depois volta
    tg_mod.enqueue_telegram_outbox("Alerta crítico retido", level="TRADE_ENTRY")
    assert tg_mod.get_telegram_delivery_health()["outbox_pending"] == 1
    monkeypatch.setattr(tg_mod, "load_telegram_credentials", lambda **k: ("12345678:AABBCCDDEEFFGGHHIIJJKKLL", "999999"))
    replayed = tg_mod.flush_telegram_outbox(max_batch=5)
    assert replayed == 1
    assert tg_mod.get_telegram_delivery_health()["outbox_pending"] == 0

    # 3. Novo comando /aprendizado no Telegram Assistant
    msg, markup = tg_asst.dispatch_telegram_report("aprendizado", db_path=db_path, probe_network=False)
    assert "APRENDIZADO CONTÍNUO" in msg
    assert "Cenário Global Atual" in msg
    assert markup is not None


def test_counterfactual_learning_resolves_saved_loss_and_missed_win(tmp_path):
    db_path = str(tmp_path / "cf_test.db")
    db = TradingDatabase(db_path)

    # Insere velas reais futuras em ohlcv_candles para BTC/USDT 4h
    base_ts = 1_760_000_000_000
    step_ms = 4 * 3600 * 1000
    # Cenário A (base_ts): sinal BUY bloqueado @ 100 (SL=97, TP=106) -> próximas barras caem até 96 (SAVED_LOSS!)
    # Cenário B (base_ts + 10*step): sinal BUY bloqueado @ 100 (SL=97, TP=106) -> próximas barras sobem até 108 (MISSED_WIN!)
    candles = pd.DataFrame([
        {"timestamp": base_ts + 1 * step_ms, "open": 100.0, "high": 101.0, "low": 98.5, "close": 99.0, "volume": 10.0},
        {"timestamp": base_ts + 2 * step_ms, "open": 99.0, "high": 99.5, "low": 96.0, "close": 96.5, "volume": 12.0},
        {"timestamp": base_ts + 11 * step_ms, "open": 100.0, "high": 103.0, "low": 99.5, "close": 102.5, "volume": 10.0},
        {"timestamp": base_ts + 12 * step_ms, "open": 102.5, "high": 108.0, "low": 102.0, "close": 107.0, "volume": 15.0},
    ])
    db.save_candles("BTC/USDT", "4h", candles, drop_last_open=False)

    cf = CounterfactualLearningStore(db_path=db_path)
    cf.record_blocked_signal(
        symbol="BTC/USDT", timeframe="4h", side="BUY", candle_ts_ms=base_ts,
        entry_price=100.0, sl_price=97.0, tp_price=106.0,
        block_source="ENTRY_GUARD", block_reason="VIX alto",
        macro_snapshot={"vix_price": 30.0}, horizon_candles=4,
    )
    cf.record_blocked_signal(
        symbol="BTC/USDT", timeframe="4h", side="BUY", candle_ts_ms=base_ts + 10 * step_ms,
        entry_price=100.0, sl_price=97.0, tp_price=106.0,
        block_source="ENTRY_GUARD", block_reason="Filtro rígido",
        macro_snapshot={"sp500_change_pct": 1.2, "vix_price": 14.0}, horizon_candles=4,
    )

    res = cf.evaluate_pending_counterfactuals(symbol="BTC/USDT", timeframe="4h", feed_adaptive_memory=True)
    assert res["resolved"] == 2
    assert res["saved_losses"] == 1
    assert res["missed_wins"] == 1

    summary = cf.get_summary()
    assert summary["filter_precision_pct"] == 50.0
    assert summary["pending"] == 0

    # Deve ter alimentado automaticamente o AdaptiveExperienceEngine!
    ev = AdaptiveExperienceEngine(db_path=db_path).get_evolution_summary()
    assert ev["total_episodes"] == 2


def test_macro_calendar_series_and_high_impact_events_seed(tmp_path):
    db_path = str(tmp_path / "macro_cal.db")
    db = TradingDatabase(db_path)

    # Semeia velas 1d para US10Y/USD e VIX/USD
    df_10y = pd.DataFrame([
        {"timestamp": 1_760_000_000_000 + i * 86_400_000, "open": 4.2, "high": 4.3, "low": 4.1, "close": 4.25 + i * 0.01, "volume": 1.0}
        for i in range(5)
    ])
    db.save_candles("US10Y/USD", "1d", df_10y, drop_last_open=False)

    mc = MacroCalendarStore(db_path=db_path)
    synced = mc.sync_from_ohlcv_candles()
    assert synced["US10Y_MARKET"] == 5

    # Inserção de curva de juros invertida -> deve detectar `yield_curve_inverted=True`
    mc.upsert_series_rows("YIELD_CURVE_10Y_2Y", [("2026-12-08", 1_796_688_000_000, -0.35)], source="test")

    added1 = mc.seed_upcoming_macro_calendar(start_date=date(2026, 12, 1), months_ahead=3)
    added2 = mc.seed_upcoming_macro_calendar(start_date=date(2026, 12, 1), months_ahead=3)
    assert added1 >= 10
    assert added2 == 0  # 100% idempotente

    st = mc.get_status()
    assert st["total_series"] >= 2
    assert st["yield_curve_inverted"] is True
    assert st["market_events_total"] == added1
