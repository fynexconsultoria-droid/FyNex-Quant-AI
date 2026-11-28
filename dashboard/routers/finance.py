"""
Rotas Financeiras & Analytics Consolidado (FyNex Quant AI)
==========================================================
Router fino delegando para `dashboard.services.finance_service`.
"""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi.responses import Response

from dashboard.services.finance_service import (
    CATEGORY_LABELS,
    PERIOD_DAYS,
    REASON_LABELS,
    build_finance_csv,
    build_finance_overview,
)
from dashboard.services.runtime import get_db_path

router = APIRouter(tags=["finance"])


def _db_path() -> str:
    """Mantido como hook para monkeypatch em `tests/test_finance_api.py`."""
    return get_db_path()


@router.get("/api/finance/overview")
def get_finance_overview(
    period: str = Query(default="30d", pattern="^(24h|7d|30d|90d|all)$"),
    source: str = Query(default="all", pattern="^(all|xtb|bot)$"),
    account: str = Query(default="all", pattern="^(all|demo|live)$"),
):
    return build_finance_overview(db_path=_db_path(), period=period, source=source, account=account)


@router.get("/api/finance/export.csv")
def export_finance_csv(
    period: str = Query(default="all", pattern="^(24h|7d|30d|90d|all)$"),
    source: str = Query(default="all", pattern="^(all|xtb|bot)$"),
    account: str = Query(default="all", pattern="^(all|demo|live)$"),
):
    data = build_finance_overview(db_path=_db_path(), period=period, source=source, account=account)
    filename = f"fynex_extrato_{source}_{period}.csv"
    return Response(
        content=build_finance_csv(data),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


__all__ = [
    "CATEGORY_LABELS",
    "PERIOD_DAYS",
    "REASON_LABELS",
    "_db_path",
    "build_finance_overview",
    "export_finance_csv",
    "get_finance_overview",
    "router",
]
