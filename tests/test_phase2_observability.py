"""Testes unitários das melhorias da Fase 2 (filtro /healthz, pré-filtro MT5, piso ROC-AUC)."""

from __future__ import annotations

import logging
import threading
import time

from core._scanner_common import ScannerTraderMixin
from dashboard.server import _HealthzAccessFilter


def test_healthz_access_filter_suppresses_healthcheck_only():
    flt = _HealthzAccessFilter()
    rec_health = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:1234", "GET", "/healthz", "1.1", 200),
        exc_info=None,
    )
    rec_api = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='%s - "%s %s HTTP/%s" %d',
        args=("127.0.0.1:1234", "GET", "/api/status", "1.1", 200),
        exc_info=None,
    )
    assert flt.filter(rec_health) is False
    assert flt.filter(rec_api) is True


def test_scanner_rejects_low_roc_auc_cached_model():
    class _FakeStorage:
        def load_metadata(self, sym, tf):
            return {"version": 1, "validation": {"roc_auc": 0.4755, "buy_signals": 12, "sim_pnl_pct": 9.0, "profit_factor": 1.6}}

        def load_latest_model(self, sym, tf):
            raise AssertionError("Não deveria carregar modelo com ROC-AUC < 0.51")

    class _DummyScanner(ScannerTraderMixin):
        def __init__(self):
            self.model_storage = _FakeStorage()
            self.sl_cooldown_hours = 4.0
            self._ml_cache = {}
            self._ml_cache_lock = threading.Lock()

    sc = _DummyScanner()
    mdl, cols = sc._load_cached_ml_model("CROSS/CRYPTO", "4h")
    assert mdl is None and cols is None


def test_scanner_blocks_stale_mt5_tick(monkeypatch):
    from core import mt5 as mt5_broker

    stale_ts = time.time() - 7200.0
    monkeypatch.setattr(mt5_broker, "fetch_mt5_ticker", lambda sym: {"price": 4.25, "time": stale_ts})
    ok, reason = ScannerTraderMixin._is_mt5_symbol_tradable_now("COPPER/USD", max_tick_age_sec=900.0)
    assert ok is False
    assert "obsoleta" in reason.lower()

    fresh_ts = time.time() - 10.0
    monkeypatch.setattr(mt5_broker, "fetch_mt5_ticker", lambda sym: {"price": 4.25, "time": fresh_ts})
    ok2, _ = ScannerTraderMixin._is_mt5_symbol_tradable_now("COPPER/USD", max_tick_age_sec=900.0)
    assert ok2 is True
