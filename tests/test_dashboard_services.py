"""Testes unitários para a camada `dashboard.services` e contrato de rotas FastAPI."""

from __future__ import annotations

import re

from core.database import TradingDatabase
from core.infra.sqlite import sqlite_readonly_optional
from dashboard import server
from dashboard.services.db_queries import (
    account_mode_clause,
    fetch_bot_state,
    has_newer_demo_model,
    query_account_trade_summary,
)
from dashboard.services.finance_service import (
    build_finance_csv,
    csv_safe,
    infer_category,
    normalize_reason,
)


def test_fastapi_route_inventory_preserved():
    """Garante que todas as rotas SPA e API continuam registradas com o mesmo path e método."""
    routes = set()
    for r in server.app.routes:
        path = getattr(r, "path", None)
        methods = getattr(r, "methods", None) or set()
        for m in methods:
            if m in ("GET", "POST", "PUT", "DELETE", "PATCH"):
                routes.add((m, path))

    expected = {
        ("GET", "/"),
        ("GET", "/demo"),
        ("GET", "/live"),
        ("GET", "/api/accounts/overview"),
        ("GET", "/api/accounts/live-readiness"),
        ("POST", "/api/accounts/promote-model"),
        ("POST", "/api/accounts/policy"),
        ("GET", "/api/live/pre-order-intel"),
        ("GET", "/api/live/approvals"),
        ("POST", "/api/live/approvals/{order_id}/approve"),
        ("POST", "/api/live/approvals/{order_id}/reject"),
        ("POST", "/api/live/approvals/poll-telegram"),
        ("GET", "/api/ai/performance"),
        ("POST", "/api/ai/chat"),
        ("GET", "/api/ai/learning-history"),
        ("GET", "/api/ai/evolution"),
        ("GET", "/api/ai/error-lessons"),
        ("GET", "/api/ai/train/status"),
        ("GET", "/api/ai/train/schedule"),
        ("POST", "/api/ai/train/schedule"),
        ("POST", "/api/ai/train"),
        ("GET", "/api/alerts/whatsapp"),
        ("POST", "/api/alerts/whatsapp"),
        ("POST", "/api/alerts/whatsapp/daily-summary"),
        ("GET", "/api/broker/health"),
        ("GET", "/api/broker/account"),
        ("GET", "/api/broker/config"),
        ("POST", "/api/broker/save"),
        ("POST", "/api/broker/test"),
        ("POST", "/api/broker/order"),
        ("POST", "/api/broker/close/{ticket}"),
        ("POST", "/api/bot/start"),
        ("POST", "/api/bot/stop"),
        ("GET", "/api/finance/overview"),
        ("GET", "/api/finance/export.csv"),
        ("GET", "/api/market/live"),
        ("GET", "/api/market/instruments"),
        ("GET", "/api/market/watchlist"),
        ("GET", "/api/market/depth"),
        ("GET", "/api/news"),
        ("GET", "/api/macro/live"),
        ("GET", "/api/forex/ai-status"),
        ("GET", "/api/status"),
        ("GET", "/api/candles"),
        ("GET", "/api/predictions"),
        ("GET", "/api/trades"),
        ("GET", "/api/logs"),
        ("GET", "/api/xtb/account"),
        ("POST", "/api/xtb/order"),
        ("POST", "/api/xtb/close/{position_id}"),
        ("GET", "/api/xtb/copilot/signals"),
        ("POST", "/api/xtb/copilot/scan"),
        ("POST", "/api/xtb/copilot/signals/{signal_id}/status"),
        ("GET", "/api/xtb/copilot/telegram"),
        ("POST", "/api/xtb/copilot/telegram"),
    }
    missing = expected - routes
    assert not missing, f"Rotas ausentes após refatoração: {sorted(missing)}"


def test_assemble_index_html_expands_all_partials():
    html = server.assemble_index_html()
    assert html is not None
    assert "<!-- @include" not in html
    for view_id in ("view-terminal", "view-news", "view-ai", "view-finance", "view-portfolio", "view-system"):
        assert f'id="{view_id}"' in html
    assert not re.search(r"<!--\s*@include", html)


def test_dashboard_db_queries_shared_helpers(tmp_path):
    assert "!= 'live'" in account_mode_clause("demo")
    assert "= 'live'" in account_mode_clause("live")
    assert account_mode_clause(None) == ""

    assert has_newer_demo_model({"version": 5}, {"version": 3}) == (5, 3, True)
    assert has_newer_demo_model({"version": 3}, {"version": 3}) == (3, 3, False)
    assert has_newer_demo_model(None, {"version": 3}) == (0, 3, False)

    db_path = str(tmp_path / "dash_q.db")
    db = TradingDatabase(db_path)
    db.upsert_bot_state(
        pid=1234,
        symbol="BTC/USDT",
        timeframe="1h",
        trading_mode="paper",
        model_version=2,
        model_accuracy=0.65,
        base_confidence=0.60,
        active_confidence=0.62,
        calibration_mode="PADRAO",
        calibration_badge="⚖️",
        calibration_desc="Normal",
        in_position=False,
        account="demo",
    )
    db.record_trade("BTC/USDT", "1h", 2, "2026-11-27 10:00:00", 100.0, "2026-11-27 11:00:00", 102.0, "TAKE_PROFIT", 2.0, 10.0, mode="paper")
    db.record_trade("BTC/USDT", "1h", 2, "2026-11-27 12:00:00", 100.0, "2026-11-27 13:00:00", 99.0, "STOP_LOSS", -1.0, -5.0, mode="live")

    with sqlite_readonly_optional(db_path) as conn:
        st_demo = fetch_bot_state(conn, "demo")
        assert st_demo is not None and st_demo["pid"] == 1234
        demo_sum = query_account_trade_summary(conn, is_live=False)
        live_sum = query_account_trade_summary(conn, is_live=True)
        assert demo_sum["total_trades"] == 1 and demo_sum["total_pnl_usd"] == 10.0
        assert live_sum["total_trades"] == 1 and live_sum["total_pnl_usd"] == -5.0


def test_finance_service_pure_helpers():
    assert csv_safe("=SUM(A1)") == "'=SUM(A1)"
    assert csv_safe("BTC/USDT") == "BTC/USDT"
    assert infer_category("BTC/USDT") == "crypto"
    assert infer_category("XAU/USD") == "commodities"
    assert infer_category("US500/USD") == "indices"
    assert infer_category("EUR/USD") == "forex"
    assert normalize_reason("TP", 5.0) == "TAKE_PROFIT"
    assert normalize_reason("TRAILING_STOP", 2.0) == "TRAILING_STOP"
    assert normalize_reason("", -1.0) == "STOP_LOSS"

    raw = build_finance_csv({
        "ledger": [{
            "closed_at": "2026-11-27 10:00:00",
            "source_label": "Robô (PAPER)",
            "symbol": "=CMD()",
            "category": "crypto",
            "side": "BUY",
            "size_label": "0.01 un.",
            "entry_price": 50000.0,
            "exit_price": 51000.0,
            "reason": "TAKE_PROFIT",
            "pnl_usd": 10.0,
            "pnl_pct": 2.0,
        }]
    }).decode("utf-8-sig")
    assert "'=CMD()" in raw
