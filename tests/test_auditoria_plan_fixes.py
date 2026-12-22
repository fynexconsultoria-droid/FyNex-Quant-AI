import os
import sys
import threading
import time
import pytest
from sklearn.dummy import DummyClassifier
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core import entry_guard
from core.database import TradingDatabase
from core.infra.cache import TTLCache
from core.ml.persistence import ModelPersistence
from core.mt5 import config as mt5_config
from core.trading.models import Position
from core.trading.position_manager import PositionManager
from core.trading.profit_protection import compute_profit_protection_stop
from core.trading.risk import RiskManager
from dashboard import security as dash_security
from dashboard.schemas import AiTrainSchedulePayload


def test_live_high_potential_supports_sell_side_and_learned_guard():
    feats_sell = {
        "ema_trend_ratio": -0.004,
        "htf_ema_trend_ratio": -0.005,
        "adx_14": 0.25,
        "rsi_14": 48.0,
        "bb_pos": 0.45,
        "atr_pct": 0.01,
        "bb_width": 0.02,
    }
    ok, score, reasons, _ = entry_guard.evaluate_live_high_potential(
        prob_up=0.82,
        effective_confidence=0.65,
        tp_pct=0.02,
        sl_pct=0.01,
        features_row=feats_sell,
        macro_snapshot={"macro_score": -10.0, "regime": "RISK-OFF", "vix_price": 22.0},
        champion_metrics={"precision_buy": 0.72},
        side="SELL",
    )
    assert ok is True, f"SELL de alto potencial não deveria ser bloqueado: {reasons}"
    assert score >= 78.0

    # evaluate_short_entry_safety deve respeitar learned_guard_result
    safe, s_reasons = entry_guard.evaluate_short_entry_safety(
        features_row=feats_sell,
        learned_guard_result={"block_reasons": ["Bloqueio adaptativo de erro recorrente"]},
    )
    assert safe is False
    assert any("Bloqueio adaptativo" in r for r in s_reasons)


def test_profit_protection_sell_respects_oco_clearance():
    dec = compute_profit_protection_stop(
        entry_price=100.0,
        tp_price=90.0,
        current_sl=105.0,
        high_check=93.0,
        current_price=99.7,
        is_real_with_oco=True,
        oco_clearance_pct=0.005,
        side="SELL",
    )
    # be_sl = 99.75 <= 99.7 * 1.005 (100.1985) -> deve ser bloqueado pelo oco_clearance_pct
    assert dec.should_update is False


def test_time_barrier_and_error_learning_postmortem_in_position_manager(tmp_path):
    db_path = str(tmp_path / "pm_phase2.db")
    db = TradingDatabase(db_path=db_path)
    risk = RiskManager(db, mode="paper", max_daily_loss_usdt=100.0, max_trades_per_day=10, max_trade_amount_usdt=500.0)
    pm = PositionManager(
        db,
        None,
        mode="paper",
        symbol="BTC/USDT",
        timeframe="1h",
        stop_loss_pct=0.01,
        take_profit_pct=0.02,
        trade_amount_usdt=50.0,
        risk=risk,
        horizon_candles=1,
    )
    pm.position = Position(
        symbol="BTC/USDT",
        timeframe="1h",
        mode="paper",
        entry_price=60000.0,
        quantity=0.001,
        entry_time="2020-01-01 00:00:00",  # muito antigo -> deve disparar TIME_BARRIER
        tp_price=61200.0,
        sl_price=59400.0,
        model_version=1,
        order_id="PAPER_1",
        side="BUY",
    )
    reason = pm.check_exits(59800.0, tf_seconds=3600)
    assert reason == "TIME_BARRIER"
    assert pm.position is None

    # Verifica que o post-mortem de perda foi realmente gravado em error_postmortems
    with db._get_connection() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM error_postmortems WHERE source = 'TRADE_LOSS'").fetchone()[0]
    assert cnt == 1


def test_model_storage_sha256_blocks_tampered_joblib(tmp_path):
    storage = ModelPersistence(models_dir=str(tmp_path))
    clf = DummyClassifier(strategy="most_frequent")
    clf.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
    storage.save_model(clf, 1, 0.70, ["f1"], "BTC/USDT", "1h")

    loaded = storage.load_latest_model("BTC/USDT", "1h")
    assert loaded is not None

    # Adultera o binário .joblib -> carregamento deve ser bloqueado pela checagem SHA-256
    target = tmp_path / "model_v1_BTC_USDT_1h.joblib"
    target.write_bytes(target.read_bytes() + b"TAMPERED")
    assert storage.load_latest_model("BTC/USDT", "1h") is None


def test_ttl_cache_single_flight_prevents_stampede():
    cache: TTLCache[str, int] = TTLCache(default_ttl=60.0)
    calls = {"n": 0}

    def slow_factory() -> int:
        calls["n"] += 1
        time.sleep(0.05)
        return 42

    results = []
    threads = [
        threading.Thread(target=lambda: results.append(cache.get_or_compute("k", slow_factory)))
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [42] * 8
    assert calls["n"] == 1


def test_mt5_config_loads_max_trade_amount_without_200_floor(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("TRADE_AMOUNT_USDT=25\nMAX_TRADE_AMOUNT_USDT=40\n", encoding="utf-8")
    cfg = mt5_config.load_mt5_config(env_path=str(env_file))
    assert cfg["trade_amount_usd"] == pytest.approx(25.0)
    assert cfg["max_trade_amount_usd"] == pytest.approx(40.0)


def test_schema_ai_train_schedule_min_interval_is_60():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AiTrainSchedulePayload(enabled=True, interval_minutes=15)
    ok = AiTrainSchedulePayload(enabled=True, interval_minutes=60)
    assert ok.interval_minutes == 60


def test_auth_rate_limiter_cleans_empty_entries():
    dash_security._AUTH_FAIL_TRACKER["192.0.2.99"] = [0.0]
    assert dash_security._is_auth_rate_limited("192.0.2.99") is False
