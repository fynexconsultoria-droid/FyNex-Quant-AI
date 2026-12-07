"""
Testes Automatizados — Correções da Auditoria v5 (Lotes 1, 2 e 3)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from core.database import TradingDatabase
from dashboard.routers.ai import get_ai_v5_status


def test_shadow_prediction_resolution_and_scoreboard(tmp_path):
    db = TradingDatabase(db_path=str(tmp_path / "shadow_res.db"))
    base = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    ts0 = int(base.timestamp() * 1000)

    # Previsão shadow indicando ENTRAR em 100.0 (TP +2% = 102.0, SL -1% = 99.0)
    db.record_shadow_prediction(
        symbol="BTC/USDT",
        timeframe="4h",
        candle_timestamp=ts0,
        entry_price=100.0,
        champion_prob_up=0.21,
        prob_lgbm=0.62,
        prob_seqnet=0.66,
        prob_ensemble=0.64,
        regime="calm_trend",
        risk_multiplier=1.0,
        would_enter=True,
        threshold_used=0.55,
        tp_pct=0.02,
        sl_pct=0.01,
        horizon_candles=6,
    )

    # Candles futuros onde o 2º candle bate TP (high=102.5) sem tocar SL
    candles = pd.DataFrame([
        {"timestamp": base + timedelta(hours=4), "open": 100.0, "high": 101.0, "low": 99.5, "close": 100.8, "volume": 100.0, "spread": 0.0002},
        {"timestamp": base + timedelta(hours=8), "open": 100.8, "high": 102.5, "low": 100.5, "close": 102.1, "volume": 150.0, "spread": 0.0002},
    ])
    db.save_candles("BTC/USDT", "4h", candles)

    resolved = db.resolve_pending_shadow_predictions("BTC/USDT", "4h")
    assert resolved == 1

    sb = db.get_shadow_scoreboard(symbol="BTC/USDT", timeframe="4h")
    assert sb["total_resolved"] == 1
    assert sb["shadow_entries"] == 1
    assert sb["shadow_tp"] == 1
    assert sb["shadow_sl"] == 0
    assert sb["shadow_win_rate"] == 1.0
    assert sb["shadow_accuracy"] == 1.0


def test_dashboard_ai_v5_status_endpoint(tmp_path, monkeypatch):
    db_file = str(tmp_path / "dash_v5.db")
    TradingDatabase(db_path=db_file)
    monkeypatch.setattr("dashboard.routers.ai._db_path", lambda: db_file)

    data = get_ai_v5_status(symbol="BTC/USDT", timeframe="4h", limit=10)
    assert data["symbol"] == "BTC/USDT"
    assert data["timeframe"] == "4h"
    assert "scoreboard_symbol" in data
    assert "scoreboard_global" in data
    assert "recent_shadow" in data
    assert "model_registry" in data
