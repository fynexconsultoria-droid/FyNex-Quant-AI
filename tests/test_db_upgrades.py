"""Testes dos upgrades de banco: backup .db.gz, Cold-Lake, correlações e MAE/MFE."""

from __future__ import annotations

import gzip
import os

import pandas as pd

from core.data.cold_lake import export_ohlcv_to_cold_lake, get_cold_lake_stats, load_ohlcv_from_cold_lake
from core.database import TradingDatabase
from core.infra.sqlite import maintain_sqlite_database
from core.intelligence.db_analytics import DatabaseAnalyticsStore


def _seed_two_correlated_symbols(db: TradingDatabase) -> None:
    base_ts = 1_795_000_000_000
    rows_a = []
    rows_b = []
    px_a = 100.0
    px_b = 50.0
    for i in range(60):
        delta = 0.012 if (i % 3 != 0) else -0.008
        px_a *= 1.0 + delta
        px_b *= 1.0 + delta * 0.9
        ts = pd.Timestamp(base_ts + i * 14_400_000, unit="ms")
        rows_a.append({"timestamp": ts, "open": px_a * 0.998, "high": px_a * 1.005, "low": px_a * 0.995, "close": px_a, "volume": 1000.0})
        rows_b.append({"timestamp": ts, "open": px_b * 0.998, "high": px_b * 1.005, "low": px_b * 0.995, "close": px_b, "volume": 500.0})
    db.save_candles("BTC/USDT", "4h", pd.DataFrame(rows_a))
    db.save_candles("ETH/USDT", "4h", pd.DataFrame(rows_b))


def test_compressed_sqlite_backup_and_cold_lake(tmp_path):
    db_path = str(tmp_path / "lake_test.db")
    db = TradingDatabase(db_path)
    _seed_two_correlated_symbols(db)

    # 1. Backup online comprimido (.db.gz)
    gz_path = str(tmp_path / "backups" / "trading_data_20261226.db.gz")
    maint = maintain_sqlite_database(db_path, backup_path=gz_path, compress_gzip=True)
    assert maint["integrity"] == "ok"
    assert os.path.exists(gz_path)
    with gzip.open(gz_path, "rb") as f:
        header = f.read(16)
    assert header == b"SQLite format 3\x00"

    # 2. Exportação incremental para Cold-Lake + leitura de volta
    lake_dir = str(tmp_path / "data_lake" / "ohlcv")
    res1 = export_ohlcv_to_cold_lake(db_path=db_path, lake_dir=lake_dir)
    assert res1["exported"] == 2
    assert res1["total_rows"] == 120

    # 2ª execução sem novos candles deve pular (idempotente)
    res2 = export_ohlcv_to_cold_lake(db_path=db_path, lake_dir=lake_dir)
    assert res2["exported"] == 0
    assert res2["skipped"] == 2

    df_btc = load_ohlcv_from_cold_lake("BTC/USDT", "4h", lake_dir=lake_dir)
    assert len(df_btc) == 60
    stats = get_cold_lake_stats(lake_dir=lake_dir)
    assert stats["ready"] is True
    assert stats["total_series"] == 2


def test_cross_asset_correlations_and_mae_mfe_analytics(tmp_path):
    db_path = str(tmp_path / "analytics_test.db")
    db = TradingDatabase(db_path)
    _seed_two_correlated_symbols(db)

    store = DatabaseAnalyticsStore(db_path=db_path)
    corr_res = store.refresh_correlations(timeframe="4h", windows_days=(30,), symbols=("BTC/USDT", "ETH/USDT"))
    assert corr_res["pairs_updated"] == 1

    conflicts = store.check_portfolio_correlation_conflicts("BTC/USDT", ["ETH/USDT"], timeframe="4h", window_days=30, threshold=0.75)
    assert len(conflicts) == 1
    assert conflicts[0]["symbol"] == "ETH/USDT"
    assert conflicts[0]["corr_pearson"] > 0.90

    # Insere um trade encerrado em simulated_trades e valida cálculo de MAE/MFE
    with db._get_connection() as conn:
        conn.execute(
            """
            INSERT INTO simulated_trades (
                symbol, timeframe, mode, model_version, entry_price, exit_price,
                pnl_usd, pnl_pct, reason, entry_time, exit_time
            ) VALUES (
                'BTC/USDT', '4h', 'paper', 9, 100.0, 105.0,
                2.5, 5.0, 'TAKE_PROFIT', '2026-11-18 10:00:00', '2026-11-20 10:00:00'
            )
            """
        )
        conn.commit()

    an_res = store.refresh_execution_analytics()
    assert an_res["analyzed_new_trades"] == 1
    summary = store.get_summary(timeframe="4h", window_days=30)
    assert summary["execution_analytics"]["total_analyzed"] == 1
    assert summary["execution_analytics"]["avg_mfe_pct"] >= 5.0


def test_dashboard_db_analytics_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from dashboard import server

    db_path = str(tmp_path / "dash_an.db")
    TradingDatabase(db_path)
    monkeypatch.setattr("dashboard.routers.ai._db_path", lambda: db_path)

    client = TestClient(server.app)
    resp = client.get("/api/ai/db-analytics?timeframe=4h&window_days=30")
    assert resp.status_code == 200
    data = resp.json()
    assert "correlations" in data
    assert "execution_analytics" in data
    assert "cold_lake" in data
