"""Testes unitários para o pacote `core.bot`, `core.process` e `promote_and_record_champion`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import trading_bot
from core.bot.live_proposal_pipeline import submit_live_proposal
from core.bot.runner import _is_live_trading_enabled
from core.database import TradingDatabase
from core.ml import ModelPersistence, promote_and_record_champion
from core.process import apply_low_cpu_env, extract_account_arg


def test_live_trading_enabled_resolved_dynamically(monkeypatch):
    monkeypatch.setattr(trading_bot, "LIVE_TRADING_ENABLED", False)
    assert _is_live_trading_enabled() is False
    monkeypatch.setattr(trading_bot, "LIVE_TRADING_ENABLED", True)
    assert _is_live_trading_enabled() is True


def test_submit_live_proposal_blocks_when_pre_order_intel_denies(monkeypatch, tmp_path):
    from core import macro_intelligence

    monkeypatch.setattr(
        macro_intelligence,
        "build_live_pre_order_intelligence",
        lambda *a, **kw: {"allow_live_proposal": False, "risk_flags": ["VIX em pânico (35.0)"]},
    )
    called = []
    runner = SimpleNamespace(
        timeframe="1h",
        db=TradingDatabase(str(tmp_path / "bot.db")),
        last_macro={},
        positions=None,
        live_approvals=SimpleNamespace(create_proposal=lambda **kw: called.append(kw)),
        _fetch_live_free_usdt=lambda: 100.0,
    )
    res = submit_live_proposal(
        runner,
        symbol="BTC/USDT",
        model_version=2,
        prob_up=0.80,
        effective_confidence=0.65,
        current_price=60000.0,
        dyn_tp=0.02,
        dyn_sl=0.01,
        feat_dict={"atr_pct": 0.01},
        fallback_base_amount=50.0,
        champion_metrics={"precision_buy": 0.72, "profit_factor": 1.8},
        reason_builder=lambda p, m: f"{p}Teste{m}",
    )
    assert res is None
    assert called == []


def test_submit_live_proposal_enqueues_when_filters_pass(monkeypatch, tmp_path):
    from core import entry_guard, macro_intelligence

    monkeypatch.setattr(
        macro_intelligence,
        "build_live_pre_order_intelligence",
        lambda *a, **kw: {"allow_live_proposal": True, "verdict": "FAVORAVEL", "risk_flags": []},
    )
    monkeypatch.setattr(
        entry_guard,
        "evaluate_live_high_potential",
        lambda **kw: (True, 86.0, [], "🎯 SNIPER A+"),
    )
    monkeypatch.setattr(
        entry_guard,
        "compute_micro_bankroll_amount",
        lambda **kw: (40.0, "40% de $100"),
    )
    captured = {}

    def _fake_create(**kw):
        captured.update(kw)
        return {"id": 99, "symbol": kw["symbol"]}, True

    db = TradingDatabase(str(tmp_path / "bot_ok.db"))
    runner = SimpleNamespace(
        timeframe="1h",
        db=db,
        last_macro={"macro_score": 25.0},
        positions=SimpleNamespace(risk=SimpleNamespace(max_trade_amount_usdt=200.0)),
        live_approvals=SimpleNamespace(create_proposal=_fake_create),
        _fetch_live_free_usdt=lambda: 100.0,
    )
    res = submit_live_proposal(
        runner,
        symbol="ETH/USDT",
        model_version=4,
        prob_up=0.82,
        effective_confidence=0.68,
        current_price=3000.0,
        dyn_tp=0.025,
        dyn_sl=0.012,
        feat_dict={"atr_pct": 0.012},
        fallback_base_amount=50.0,
        champion_metrics={"precision_buy": 0.75, "profit_factor": 2.0},
        reason_builder=lambda p, m: f"{p}ETH v4{m}",
        extra_context={"prediction_id": 7},
    )
    assert res == ({"id": 99, "symbol": "ETH/USDT"}, True)
    assert captured["symbol"] == "ETH/USDT"
    assert captured["amount_usdt"] == 40.0
    assert captured["entry_context"]["prediction_id"] == 7
    assert captured["entry_context"]["live_potential_score"] == 86.0


def test_promote_and_record_champion_helper(tmp_path):
    db = TradingDatabase(str(tmp_path / "promo.db"))
    storage = ModelPersistence(models_dir=str(tmp_path / "models"))
    X = pd.DataFrame({"f1": np.linspace(0, 1, 20), "f2": np.linspace(1, 0, 20)})
    y = np.array([0, 1] * 10)
    clf = RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y)
    clf.validation_metrics_ = {"model_type": "rf", "precision_buy": 0.71, "profit_factor": 1.65}
    storage.save_model(clf, 3, 0.71, ["f1", "f2"], "BTC/USDT", "1h", extra_meta={"validation": clf.validation_metrics_})

    champ = promote_and_record_champion(
        storage,
        db,
        symbol="BTC/USDT",
        timeframe="1h",
        version=3,
        promoted_by="auto",
        notes="Teste promoção",
        metrics=clf.validation_metrics_,
    )
    assert champ["version"] == 3
    promos = db.get_model_promotions(symbol="BTC/USDT", timeframe="1h")
    assert len(promos) == 1
    assert promos[0]["model_version"] == 3
    assert promos[0]["promoted_by"] == "auto"


def test_process_helpers_extract_account_and_low_cpu_env():
    assert extract_account_arg(["--symbol", "BTC/USDT", "--account", "live"]) == "live"
    assert extract_account_arg(["--account=DEMO"]) == "demo"
    assert extract_account_arg(["--account=invalid"]) is None
    assert extract_account_arg([]) is None

    env = apply_low_cpu_env({"EXISTING": "1", "OMP_NUM_THREADS": "4"}, threads="2")
    assert env["EXISTING"] == "1"
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "2"
    assert env["LOKY_MAX_CPU_COUNT"] == "2"
