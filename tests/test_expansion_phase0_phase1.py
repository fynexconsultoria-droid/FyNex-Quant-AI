"""
Testes Automatizados — Fase 0 (Benchmark CPCV + Gate Rígido) e Fase 1 (Expansão DB + Backfill)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from backfill_history import backfill_symbol_timeframe
from core.data.expansion_repo import validate_candle_series
from core.database import TradingDatabase
from core.ml.benchmark import (
    bootstrap_profit_factor_ci,
    combinatorial_purged_splits,
    compute_deflated_sharpe_ratio,
    evaluate_model_cpcv,
)
from core.ml.models import _TREE_JOBS, configure_training_resources
from core.ml.persistence import ModelPersistence


def test_resource_budget_caps_threads():
    assert 1 <= _TREE_JOBS <= 3
    used = configure_training_resources(max_threads=2)
    assert 1 <= used <= 2


def test_cpcv_respects_purge_and_embargo():
    purge = 10
    embargo = 8
    splits = list(
        combinatorial_purged_splits(
            300,
            n_groups=6,
            k_test_groups=2,
            purge_bars=purge,
            embargo_bars=embargo,
        )
    )
    assert len(splits) == 15
    for tr_idx, te_idx in splits:
        tr_set = set(tr_idx.tolist())
        te_set = set(te_idx.tolist())
        assert tr_set.isdisjoint(te_set)
        # Nenhum índice de treino dentro da janela [t - purge, t + embargo] de qualquer bloco de teste
        te_sorted = np.sort(te_idx)
        breaks = np.where(np.diff(te_sorted) > 1)[0]
        starts = np.insert(te_sorted[breaks + 1], 0, te_sorted[0])
        ends = np.append(te_sorted[breaks], te_sorted[-1])
        for s, e in zip(starts, ends):
            forbidden = set(range(max(0, int(s) - purge), min(300, int(e) + embargo + 1)))
            assert tr_set.isdisjoint(forbidden)


def test_bootstrap_pf_and_deflated_sharpe():
    wins = [1.2, 0.9, 1.5, -0.4, 1.1, 0.8, 1.3, -0.3, 1.0, 1.4] * 5
    pf, lo, hi = bootstrap_profit_factor_ci(wins, n_bootstrap=300, seed=7)
    assert pf > 2.0
    assert lo > 1.0
    assert hi >= pf

    dsr_good = compute_deflated_sharpe_ratio(wins, n_trials=5)
    assert dsr_good > 0.5

    losses = [-1.2, -0.8, 0.2, -0.9, -1.1] * 10
    dsr_bad = compute_deflated_sharpe_ratio(losses, n_trials=5)
    assert dsr_bad < 0.0


def test_evaluate_model_cpcv_end_to_end():
    rng = np.random.default_rng(42)
    n = 360
    x1 = rng.normal(0, 1, size=n)
    x2 = rng.normal(0, 1, size=n)
    y = (x1 + 0.5 * x2 + rng.normal(0, 0.6, size=n) > 0).astype(int)
    df = pd.DataFrame({
        "f1": x1,
        "f2": x2,
        "Target": y,
        "_barrier_ret": np.where(y == 1, 0.012, -0.006),
        "_barrier_bars": np.ones(n, dtype=int),
    })
    res = evaluate_model_cpcv(
        df,
        ["f1", "f2"],
        lambda: LogisticRegression(max_iter=200),
        n_groups=5,
        k_test_groups=2,
        purge_bars=4,
        embargo_bars=4,
        max_splits=4,
        confidence_threshold=0.55,
    )
    assert res["splits"] == 4
    assert res["roc_auc"] > 0.70
    assert res["buy_signals"] >= 30
    assert res["pf_ci_low"] > 1.0
    assert res["deflated_sharpe"] > 0.0
    assert res["passed_benchmark_gate"] is True


def test_live_gate_blocks_low_holdout_trades_and_negative_dsr():
    base_good = {
        "roc_auc": 0.60,
        "profit_factor": 1.6,
        "sim_pnl_pct": 12.0,
        "precision_buy": 0.58,
        "holdout_precision_buy": 0.55,
        "buy_signals": 45,
        "holdout_buy_signals": 35,
        "deflated_sharpe": 0.40,
        "pf_ci_low": 1.10,
    }
    ModelPersistence._validate_live_promotion_gate(base_good, None, promoted_by="manual", target_ver=1)

    low_trades = dict(base_good, holdout_buy_signals=8)
    with pytest.raises(ValueError, match="holdout_buy_signals=8 < 30"):
        ModelPersistence._validate_live_promotion_gate(low_trades, None, promoted_by="manual", target_ver=2)

    bad_dsr = dict(base_good, deflated_sharpe=-0.15)
    with pytest.raises(ValueError, match="deflated_sharpe=-0.150 <= 0"):
        ModelPersistence._validate_live_promotion_gate(bad_dsr, None, promoted_by="manual", target_ver=3)

    bad_ci = dict(base_good, pf_ci_low=0.85)
    with pytest.raises(ValueError, match="pf_ci_low=0.85 < 1.0"):
        ModelPersistence._validate_live_promotion_gate(bad_ci, None, promoted_by="manual", target_ver=4)


def test_phase1_schema_and_expansion_repo(tmp_path):
    db_path = str(tmp_path / "phase1.db")
    db = TradingDatabase(db_path=db_path)

    db.save_spread_agg("XAU/USD", "4h", 1_700_000_000_000, 0.00025, 0.00040, 0.00015, samples=12)
    inserted_news = db.save_news_sentiment_batch([
        {
            "published_at": "2026-12-01T12:00:00Z",
            "published_ts_ms": 1_796_126_400_000,
            "source": "reuters",
            "title": "Fed signals steady rates",
            "category": "macro",
            "symbol": "US500/USD",
            "sentiment_score": 0.45,
            "sentiment_label": "bullish",
        }
    ])
    assert inserted_news >= 1

    db.register_dataset(
        dataset_id="ds_4h_v1",
        version="1.0",
        content_hash="abc123",
        timeframe="4h",
        symbols=["XAU/USD", "US500/USD"],
        start_ts_ms=1_600_000_000_000,
        end_ts_ms=1_796_000_000_000,
        row_count=24000,
    )
    db.register_model_entry(
        model_key="hgb_XAU_4h",
        symbol="XAU/USD",
        timeframe="4h",
        version=1,
        architecture="hgb",
        dataset_id="ds_4h_v1",
        metrics={"roc_auc": 0.59, "log_loss": 0.64, "brier_score": 0.22, "profit_factor": 1.45, "pf_ci_low": 1.05, "deflated_sharpe": 0.3, "buy_signals": 42},
        status="challenger",
    )
    listed = db.list_registered_models(symbol="XAU/USD", timeframe="4h")
    assert len(listed) == 1
    assert listed[0]["architecture"] == "hgb"
    assert listed[0]["buy_signals"] == 42

    maint = db.run_db_maintenance(vacuum=False)
    assert maint["analyzed"] is True


def test_validate_candle_series_and_backfill_checkpoints(tmp_path):
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    dirty = pd.DataFrame([
        {"timestamp": base, "open": 100, "high": 105, "low": 98, "close": 102, "volume": 10, "spread": 0.0002},
        {"timestamp": base + timedelta(hours=4), "open": 102, "high": 99, "low": 105, "close": 103, "volume": 10, "spread": 0.0002},  # invalid high < low
        {"timestamp": base + timedelta(hours=24), "open": 103, "high": 108, "low": 101, "close": 107, "volume": 15, "spread": 0.0002},  # gap > 3*4h
    ])
    clean, stats = validate_candle_series(dirty, expected_step_ms=4 * 3_600_000)
    assert len(clean) == 2
    assert stats["dropped_invalid"] == 1
    assert stats["gaps_detected"] == 1

    db = TradingDatabase(db_path=str(tmp_path / "backfill.db"))
    calls = []

    def fake_fetcher(sym, tf, dt_from, dt_to):
        calls.append((sym, tf, dt_from, dt_to))
        return pd.DataFrame([
            {
                "timestamp": pd.Timestamp(dt_from),
                "open": 2000.0,
                "high": 2010.0,
                "low": 1995.0,
                "close": 2005.0,
                "volume": 100.0,
                "spread": 0.0002,
            }
        ])

    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    r1 = backfill_symbol_timeframe(db, "XAU/USD", "4h", years=1, chunk_days=180, fetcher=fake_fetcher, now_utc=now)
    assert r1["status"] == "ok"
    assert r1["chunks"] >= 2
    assert r1["rows_saved"] >= 2

    # Segunda execução no mesmo `now` deve reconhecer checkpoint e não refazer download
    calls.clear()
    r2 = backfill_symbol_timeframe(db, "XAU/USD", "4h", years=1, chunk_days=180, fetcher=fake_fetcher, now_utc=now)
    assert r2["status"] == "up_to_date"
    assert len(calls) == 0
