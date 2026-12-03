"""Testes unitários da Fase 2 (ML, Persistência Segura, Cache Stale, Dados e Multi-Ativos)."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from core.database import TradingDatabase
from core.error_learning.detectors import detect_risk_factors
from core.infra.cache import TTLCache
from core.infra.env_store import scrub_secrets
from core.intelligence.macro.scoring import build_live_pre_order_intelligence, compute_macro_decision
from core.ml.features import build_features
from core.ml.persistence import ModelPersistence
from core.ml.training import should_promote_challenger


def test_a15_ttl_cache_preserves_expired_entry_for_stale_peek():
    cache: TTLCache[str, dict] = TTLCache(max_size=8, default_ttl=0.05)
    cache.set("macro", {"macro_score": -40.0})
    time.sleep(0.08)

    hit, val = cache.get("macro")
    assert hit is False and val is None

    # peek() DEVE continuar recuperando o snapshot anterior para fallback offline!
    has_stale, stale_val = cache.peek("macro")
    assert has_stale is True
    assert stale_val["macro_score"] == -40.0


def test_a13_predictions_repo_evaluates_triple_barrier_by_candle_count_across_weekend(tmp_path):
    db = TradingDatabase(str(tmp_path / "tb_weekend.db"))
    # Sexta-feira 20h UTC -> previsão de horizonte 2 candles 1h; próximos 2 candles só ocorrem na segunda-feira (+60h)
    fri_ts = 1_700_000_000_000
    mon_ts_1 = fri_ts + 60 * 3600 * 1000
    mon_ts_2 = mon_ts_1 + 3600 * 1000

    df = pd.DataFrame([
        {"timestamp": fri_ts, "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 10.0},
        {"timestamp": mon_ts_1, "open": 100.0, "high": 100.4, "low": 99.6, "close": 100.2, "volume": 10.0},
    ])
    db.save_candles("AAPL/USD", "1h", df)
    db.record_prediction(
        symbol="AAPL/USD", timeframe="1h", model_version=1, candle_timestamp=fri_ts,
        prediction=1, prob_up=0.75, prob_down=0.25, entry_price=100.0,
        tp_pct=0.02, sl_pct=0.01, horizon_candles=2,
    )

    # Após apenas 1 candle na segunda (mesmo tendo passado 60h wall-clock!), NÃO pode encerrar como TIME prematuro!
    ev1 = db.evaluate_pending_predictions("AAPL/USD", "1h", mon_ts_1, 100.2)
    assert ev1 == []

    # No 2º candle (atinge TP em 102.5) -> resolve corretamente como TP!
    db.save_candles("AAPL/USD", "1h", pd.DataFrame([
        {"timestamp": mon_ts_2, "open": 100.2, "high": 102.5, "low": 100.1, "close": 102.0, "volume": 10.0},
    ]))
    ev2 = db.evaluate_pending_predictions("AAPL/USD", "1h", mon_ts_2, 102.0)
    assert len(ev2) == 1
    assert ev2[0]["outcome"] == "TP"


def test_m12_candles_repo_filters_nan_and_inf_without_aborting_batch(tmp_path):
    db = TradingDatabase(str(tmp_path / "nan_candles.db"))
    df = pd.DataFrame([
        {"timestamp": 1_700_000_000_000, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 5.0},
        {"timestamp": 1_700_003_600_000, "open": float("nan"), "high": 101.0, "low": 99.0, "close": 100.5, "volume": 5.0},
        {"timestamp": 1_700_007_200_000, "open": 100.5, "high": float("inf"), "low": 99.5, "close": 100.8, "volume": 5.0},
        {"timestamp": 1_700_010_800_000, "open": 100.5, "high": 101.5, "low": 100.0, "close": 101.0, "volume": 8.0},
    ])
    saved = db.save_candles("EUR/USD", "1h", df)
    assert saved == 2
    got = db.get_recent_candles("EUR/USD", "1h", limit=10)
    assert len(got) == 2


def test_m07_features_bb_pos_flat_candles_no_intermediate_nan():
    n = 60
    ts = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    # Candles completamente planos nos últimos 25 períodos (bb_span == 0)
    closes = [100.0 + (i * 0.1 if i < 30 else 3.0) for i in range(n)]
    df = pd.DataFrame({
        "timestamp": ts,
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
        "volume": np.full(n, 10.0),
    })
    feat_df, _ = build_features(df)
    assert not feat_df["bb_pos"].iloc[-10:].isna().any()
    assert float(feat_df["bb_pos"].iloc[-1]) == pytest.approx(0.5)


def test_b03_next_version_counts_archived_models(tmp_path):
    storage = ModelPersistence(models_dir=str(tmp_path))
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    storage.save_model(clf, 7, 0.70, ["f1"], "EUR/USD", "1h")
    storage.archive_incompatible_models("EUR/USD", "1h")

    # Nunca volta para v1 após arquivamento!
    assert storage.next_version("EUR/USD", "1h") == 8


def test_a15_macro_pre_order_respects_sell_side_and_defensive_assets():
    risk_off_snap = {
        "macro_score": -60.0,
        "regime": "RISK-OFF SEVERO",
        "vix_price": 22.0,
        "sp500_change_pct": -2.8,
        "nasdaq_change_pct": -3.1,
        "dxy_change_pct": 0.9,
        "top_headlines": [],
    }
    buy_res = build_live_pre_order_intelligence("BTC/USDT", side="BUY", macro_snapshot=risk_off_snap)
    assert buy_res["verdict"] == "BLOQUEADO_RISCO"

    # SELL em RISK-OFF (com VIX abaixo de pânico 32) NÃO deve ser bloqueado por queda das bolsas
    sell_res = build_live_pre_order_intelligence("BTC/USDT", side="SELL", macro_snapshot=risk_off_snap)
    assert sell_res["verdict"] == "FAVORAVEL"

    # Ouro (ativo defensivo) em RISK-OFF não é bloqueado por queda de ações
    gold_res = build_live_pre_order_intelligence("XAU/USD", side="BUY", macro_snapshot=risk_off_snap)
    assert gold_res["verdict"] == "FAVORAVEL"

    # fear_greed_value malformado não crasha compute_macro_decision
    dec = compute_macro_decision({"fear_greed_value": "not-a-number"})
    assert "macro_score" in dec


def test_a12_error_detectors_mirror_for_sell_side():
    # Tendência de baixa (ema_trend_ratio=-0.005) NÃO é AGAINST_TREND para SELL!
    sell_ok = detect_risk_factors({"side": "SELL", "ema_trend_ratio": -0.005, "rsi_14": 50.0, "bb_pos": 0.45})
    assert all(f["code"] != "AGAINST_TREND" for f in sell_ok)

    # Tendência de alta (ema_trend_ratio=+0.005) É AGAINST_TREND para SELL!
    sell_bad = detect_risk_factors({"side": "SELL", "ema_trend_ratio": 0.005, "rsi_14": 30.0, "bb_pos": 0.10})
    codes = {f["code"] for f in sell_bad}
    assert "AGAINST_TREND" in codes
    assert "OVERBOUGHT_ENTRY" in codes


def test_m06_challenger_gate_requires_roc_auc_and_holdout_precision():
    bad_auc = {"sim_pnl_pct": 5.0, "buy_signals": 30, "precision_buy": 0.60, "profit_factor": 1.5, "roc_auc": 0.49, "holdout_precision_buy": 0.55}
    assert should_promote_challenger(bad_auc, None) is False

    bad_holdout = {"sim_pnl_pct": 5.0, "buy_signals": 30, "precision_buy": 0.60, "profit_factor": 1.5, "roc_auc": 0.58, "holdout_precision_buy": 0.0}
    assert should_promote_challenger(bad_holdout, None) is False

    good = {"sim_pnl_pct": 5.0, "buy_signals": 30, "precision_buy": 0.60, "profit_factor": 1.5, "roc_auc": 0.58, "holdout_precision_buy": 0.55}
    assert should_promote_challenger(good, None) is True


def test_m10_scrub_secrets_redacts_passwords():
    raw = "login=123 password=MySuperSecret99&mt5_password=TopSecret123"
    cleaned = scrub_secrets(raw)
    assert "MySuperSecret99" not in cleaned
    assert "TopSecret123" not in cleaned


def test_high_potential_forex_sniper_filter_and_priority(tmp_path):
    from core import forex_ai_trader

    # No perfil padrão (>= 75), Forex exige score sniper >= 90 e ADX >= 22,
    # enquanto Commodities/Índices mantêm min_score (78) e ganham prioridade no ranking.
    trader_default = forex_ai_trader.ForexAITrader(db_path=str(tmp_path / "hp.db"))
    assert trader_default.min_score == 78.0
    assert trader_default.forex_min_score >= 90.0
    assert trader_default.forex_min_adx >= 22.0
    assert "XAU/USD" in forex_ai_trader.FOREX_AI_PAIRS[:6]
    assert "US100/USD" in forex_ai_trader.FOREX_AI_PAIRS[:6]

    # Com min_score explícito baixo (< 75), respeita o parâmetro do chamador.
    trader_custom = forex_ai_trader.ForexAITrader(db_path=str(tmp_path / "hp2.db"), min_score=65.0)
    assert trader_custom.forex_min_score == 65.0


def test_live_opportunity_scanner_runs_without_ccxt_exchange(monkeypatch):
    from core.bot import live_proposal_pipeline

    assert "XAU/USD" in live_proposal_pipeline.LIVE_OPPORTUNITY_CRYPTO_PAIRS
    assert "US500/USD" in live_proposal_pipeline.LIVE_OPPORTUNITY_CRYPTO_PAIRS

    checked = []

    class _DummyStorage:
        def load_live_champion_model(self, sym, tf, allow_fallback_to_latest=False):
            checked.append((sym, tf))
            return None

    class _DummyRunner1h:
        symbol = "BTC/USDT"
        timeframe = "1h"
        exchange = None
        positions = object()
        model_storage = _DummyStorage()

    # Política >= 4h: 1h é bloqueado pelo scanner operacional
    live_proposal_pipeline.scan_additional_live_opportunities(_DummyRunner1h())
    assert len(checked) == 0

    class _DummyRunner:
        symbol = "BTC/USDT"
        timeframe = "4h"
        exchange = None
        positions = object()
        model_storage = _DummyStorage()

    live_proposal_pipeline.scan_additional_live_opportunities(_DummyRunner())
    # Mesmo com exchange=None (modo Exness MT5 / Yahoo Finance), deve varrer o universo multi-ativos em 4h
    assert len(checked) >= 5
    assert ("XAU/USD", "4h") in checked
