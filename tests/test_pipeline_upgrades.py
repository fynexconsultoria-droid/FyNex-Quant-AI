"""Testes unitários do pipeline avançado de banco de dados e coleta (5 melhorias)."""

from __future__ import annotations

import gzip
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from core.data.pipeline_upgrades import (
    audit_and_heal_data_quality,
    get_hourly_spread_profile,
    sync_cloud_backup_and_retention,
    sync_feature_store_and_labels,
)
from core.database import TradingDatabase
from core.infra.sqlite import sqlite_connection


def _seed_candles(db: TradingDatabase, symbol: str = "BTC/USDT", timeframe: str = "4h", n: int = 180) -> None:
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = now - timedelta(hours=4 * n)
    rng = np.random.default_rng(42)
    closes = 50000.0 + np.cumsum(rng.normal(0.0, 200.0, size=n))
    rows = []
    for i in range(n):
        c = max(1000.0, float(closes[i]))
        o = max(1000.0, c * (1.0 + float(rng.normal(0.0, 0.002))))
        h = max(o, c) * 1.004
        lo = min(o, c) * 0.996
        rows.append({
            "timestamp": pd.Timestamp(start + timedelta(hours=4 * i)),
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": 100.0 + i,
        })
    db.save_candles(symbol, timeframe, pd.DataFrame(rows), drop_last_open=False)


def test_feature_store_and_labels_population_and_idempotency(tmp_path):
    db_path = str(tmp_path / "fs_test.db")
    db = TradingDatabase(db_path=db_path)
    _seed_candles(db, "BTC/USDT", "4h", n=180)

    res1 = sync_feature_store_and_labels(db_path=db_path, symbols=("BTC/USDT",), timeframes=("4h",))
    assert res1["series_processed"] == 1
    assert res1["features_upserted"] > 50
    assert res1["labels_upserted"] > 30

    # Segunda execução sem novos candles deve ser 100% idempotente (0 novos registros)
    res2 = sync_feature_store_and_labels(db_path=db_path, symbols=("BTC/USDT",), timeframes=("4h",))
    assert res2["features_upserted"] == 0
    assert res2["labels_upserted"] == 0


def test_hourly_spread_profile_detects_expensive_hour(tmp_path):
    db_path = str(tmp_path / "sp_test.db")
    TradingDatabase(db_path=db_path)
    now_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    with sqlite_connection(db_path, write_immediate=True) as conn:
        for h in range(24):
            dt_h = now_dt.replace(hour=h)
            for sample_i in range(4):
                ts_ms = int((dt_h - timedelta(days=sample_i)).timestamp() * 1000)
                sp = 0.0040 if h == 22 else 0.0010
                conn.execute(
                    """
                    INSERT INTO spread_ticks_agg (symbol, timeframe, timestamp, avg_spread, max_spread, min_spread, samples, recorded_at)
                    VALUES (?, '15m', ?, ?, ?, ?, 1, '2026-12-20 00:00:00')
                    """,
                    ("EUR/USD", ts_ms, sp, sp, sp),
                )

    p_exp = get_hourly_spread_profile("EUR/USD", hour_utc=22, db_path=db_path)
    p_norm = get_hourly_spread_profile("EUR/USD", hour_utc=14, db_path=db_path)
    assert p_exp["is_expensive_hour"] is True
    assert p_norm["is_expensive_hour"] is False
    assert p_exp["hour_vs_global_ratio"] >= 1.6


def test_data_quality_audit_and_cloud_backup_retention(tmp_path):
    db_path = str(tmp_path / "dq_test.db")
    db = TradingDatabase(db_path=db_path)
    _seed_candles(db, "BTC/USDT", "4h", n=140)

    dq = audit_and_heal_data_quality(db_path=db_path, symbols=("BTC/USDT",), timeframe="4h", auto_heal=False)
    assert dq["healthy"] is True
    assert dq["stale_series"] == []
    assert dq["anomalies"] == []

    # Testa cópia offsite para pasta de nuvem + retenção de notícias antigas (>180 dias)
    bdir = tmp_path / "backups"
    cdir = tmp_path / "cloud"
    bdir.mkdir()
    gz_file = bdir / "trading_data_20261220.db.gz"
    with gzip.open(gz_file, "wb") as f:
        f.write(b"sqlite-backup-payload")

    old_ms = int((datetime.now(timezone.utc) - timedelta(days=220)).timestamp() * 1000)
    with sqlite_connection(db_path, write_immediate=True) as conn:
        conn.execute(
            """
            INSERT INTO news_sentiment (published_at, published_ts_ms, source, title, category, symbol, sentiment_score, sentiment_label, url, created_at)
            VALUES ('2026-01-01 00:00:00', ?, 'test', 'old news', 'macro', 'GLOBAL', 0.0, 'NEUTRAL', 'http://x', '2026-01-01 00:00:00')
            """,
            (old_ms,),
        )

    res = sync_cloud_backup_and_retention(
        db_path=db_path,
        backups_dir=str(bdir),
        cloud_dir=str(cdir),
        retention_days=180,
    )
    assert res["cloud_copied"] == "trading_data_20261220.db.gz"
    assert (cdir / "trading_data_20261220.db.gz").exists()
    assert res["pruned_rows"].get("news_sentiment", 0) == 1
