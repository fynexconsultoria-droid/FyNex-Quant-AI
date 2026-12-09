"""Testes da Fase 2 da Expansão do Banco: Microestrutura (Funding, OI, L/S, Spreads) e Backfill Global."""

from __future__ import annotations

from fastapi.testclient import TestClient

from core.database import TradingDatabase
from core.intelligence.microstructure import (
    GLOBAL_EXPANSION_SYMBOLS,
    MicrostructureStore,
    sync_global_ohlcv_backfill,
)


def test_microstructure_funding_crowding_and_spread_anomaly_guards(tmp_path):
    db_path = str(tmp_path / "ms_test.db")
    TradingDatabase(db_path)
    ms = MicrostructureStore(db_path=db_path)

    # 1. Funding Rate extremo positivo (+0.08%) + Long/Short 2.5 -> deve penalizar BUY
    ms.upsert_orderflow_rows([
        {
            "symbol": "BTC/USDT",
            "timestamp_ms": 1_796_000_000_000,
            "funding_rate": 0.0008,
            "open_interest": 85000.0,
            "long_short_ratio": 2.5,
            "mark_price": 47500.0,
            "source": "test",
        }
    ])

    # 2. Grava histórico de spread típico (0.04%) em spread_ticks_agg
    for i in range(6):
        ms.record_spread_sample(
            symbol="BTC/USDT",
            spread_pct=0.04,
            timeframe="4h",
            timestamp_ms=1_795_000_000_000 + i * 4 * 3600 * 1000,
        )

    # Compra em euforia + spread anômalo (0.15% > 2.2 * 0.04%)
    eval_buy = ms.evaluate_microstructure_risk(symbol="BTC/USDT", side="BUY", live_spread_pct=0.15)
    assert eval_buy["confidence_adj"] >= 0.05
    assert eval_buy["size_multiplier"] < 0.80
    assert len(eval_buy["warnings"]) >= 2

    # Venda com spread normal (0.04%) não sofre penalidade de euforia long
    eval_sell = ms.evaluate_microstructure_risk(symbol="BTC/USDT", side="SELL", live_spread_pct=0.04)
    assert eval_sell["confidence_adj"] == 0.0
    assert eval_sell["size_multiplier"] == 1.0

    st = ms.get_status()
    assert st["orderflow_symbols"] == 1
    assert st["spread_agg_symbols"] == 1
    assert st["spread_agg_rows"] == 6


def test_global_backfill_resampling_and_api_microstructure_exposure(tmp_path, monkeypatch):
    from dashboard import server as dash_server

    db_path = str(tmp_path / "bf_global.db")
    TradingDatabase(db_path)

    # Mock resposta Yahoo Chart 1d e 1h (para resample 4h)
    base_sec = 1_760_000_000
    fake_chart = {
        "chart": {
            "result": [
                {
                    "timestamp": [base_sec + i * 3600 for i in range(48)],
                    "indicators": {
                        "quote": [
                            {
                                "open": [19000.0 + i for i in range(48)],
                                "high": [19020.0 + i for i in range(48)],
                                "low": [18990.0 + i for i in range(48)],
                                "close": [19010.0 + i for i in range(48)],
                                "volume": [100.0 for _ in range(48)],
                            }
                        ]
                    },
                }
            ]
        }
    }
    monkeypatch.setattr("core.intelligence.microstructure._fetch_json", lambda url, timeout=10.0: fake_chart)
    res = sync_global_ohlcv_backfill(db_path=db_path, symbols=("DE40/USD",))
    assert res["DE40/USD"]["1d"] > 0
    assert res["DE40/USD"]["4h"] > 0
    assert "DE40/USD" in GLOBAL_EXPANSION_SYMBOLS
    assert "IBOV/BRL" in GLOBAL_EXPANSION_SYMBOLS

    # Verifica exposição no endpoint GET /api/ai/adaptive-memory
    monkeypatch.setattr("dashboard.routers.ai._db_path", lambda: db_path)
    client = TestClient(dash_server.app)
    resp = client.get("/api/ai/adaptive-memory")
    assert resp.status_code == 200
    body = resp.json()
    assert "microstructure" in body
    assert "macro_database" in body
    assert "counterfactual" in body
