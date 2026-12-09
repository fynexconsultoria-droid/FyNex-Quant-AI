"""
Série Histórica Macroeconômica & Calendário Econômico Real (FyNex Quant AI — Fase 1B)
======================================================================================
1. `macro_indicators_series`: persiste séries macro causais (Juros EUA 10Y/2Y, Curva
   de Juros `T10Y2Y`, Fed Funds, CPI, Desemprego, DXY, VIX) com alinhamento por data.
2. `seed_upcoming_macro_calendar`: popula `market_events` (até então vazia) com os
   eventos de ALTO IMPACTO recorrentes (FOMC, CPI EUA, Payroll NFP, PCE, COPOM/Selic)
   ativando imediatamente a proteção pré-notícia em `forex_ai_trader` e `stock_ai_trader`.
"""

from __future__ import annotations

import calendar
import csv
import io
import math
import urllib.request
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from core.infra.sqlite import SQLiteStoreBase, ensure_wal_mode
from core.infra.utils import utc_now_str
from core.logging_setup import DEFAULT_DB_PATH, logger

FRED_PUBLIC_SERIES: Tuple[Tuple[str, str, str], ...] = (
    ("DGS10", "US10Y_FRED", "Juros EUA 10 Anos (Treasury)"),
    ("DGS2", "US02Y_FRED", "Juros EUA 2 Anos (Treasury)"),
    ("T10Y2Y", "YIELD_CURVE_10Y_2Y", "Curva de Juros EUA (10Y - 2Y)"),
    ("FEDFUNDS", "FED_FUNDS_RATE", "Taxa Básica de Juros Fed (EUA)"),
    ("UNRATE", "US_UNEMPLOYMENT", "Taxa de Desemprego EUA"),
)

_OHLCV_TO_MACRO: Tuple[Tuple[str, str], ...] = (
    ("US10Y/USD", "US10Y_MARKET"),
    ("DXY/USD", "DXY_MARKET"),
    ("VIX/USD", "VIX_MARKET"),
    ("US500/USD", "SP500_MARKET"),
    ("XAU/USD", "GOLD_MARKET"),
    ("OIL/USD", "OIL_MARKET"),
    ("COPPER/USD", "COPPER_MARKET"),
)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Retorna a n-ésima ocorrência de `weekday` (0=seg..6=dom) no mês (`n=-1` = última)."""
    cal = calendar.monthcalendar(year, month)
    days = [week[weekday] for week in cal if week[weekday] != 0]
    day_num = days[-1] if n < 0 else days[min(len(days) - 1, max(0, n - 1))]
    return date(year, month, day_num)


def _utc_ms(d: date, hour: int, minute: int = 0) -> Tuple[str, int]:
    dt = datetime(d.year, d.month, d.day, hour, minute, 0, tzinfo=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M:%S"), int(dt.timestamp() * 1000)


class MacroCalendarStore(SQLiteStoreBase):
    """Gerencia a tabela `macro_indicators_series` e o calendário `market_events`."""

    _schema_name = "macro_calendar_series"
    _configure_pragmas = True

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        super().__init__(db_path=db_path)

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS macro_indicators_series (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    series_code TEXT NOT NULL,
                    obs_date TEXT NOT NULL,
                    obs_ts_ms INTEGER NOT NULL,
                    value REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'ohlcv',
                    updated_at TEXT NOT NULL,
                    UNIQUE(series_code, obs_date)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_macro_series_code_ts
                ON macro_indicators_series(series_code, obs_ts_ms DESC)
                """
            )

    def upsert_series_rows(
        self,
        series_code: str,
        rows: List[Tuple[str, int, float]],
        *,
        source: str = "ohlcv",
    ) -> int:
        """Insere ou atualiza observações `(obs_date, obs_ts_ms, value)` em lote."""
        if not rows:
            return 0
        now_str = utc_now_str()
        code_u = str(series_code).strip().upper()
        clean = [
            (code_u, str(d), int(ts), float(val), str(source), now_str)
            for d, ts, val in rows
            if math.isfinite(float(val))
        ]
        if not clean:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO macro_indicators_series
                    (series_code, obs_date, obs_ts_ms, value, source, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(series_code, obs_date) DO UPDATE SET
                    value = excluded.value,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                clean,
            )
        return len(clean)

    def sync_from_ohlcv_candles(self, limit_per_series: int = 1500) -> Dict[str, int]:
        """Extrai séries macro diárias causais diretamente de `ohlcv_candles` (funciona 100% offline)."""
        synced: Dict[str, int] = {}
        with self._connect() as conn:
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ohlcv_candles'"
            ).fetchone()
            if not tbl:
                return synced
            for sym, code in _OHLCV_TO_MACRO:
                rows = conn.execute(
                    """
                    SELECT substr(datetime_utc, 1, 10) AS d, timestamp, close
                    FROM ohlcv_candles
                    WHERE symbol = ? AND timeframe = '1d'
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (sym, int(limit_per_series)),
                ).fetchall()
                if rows:
                    batch = [(str(r["d"]), int(r["timestamp"]), float(r["close"])) for r in rows]
                    synced[code] = self.upsert_series_rows(code, batch, source="ohlcv_1d")
        return synced

    def sync_fred_public_series(self, timeout: float = 6.0, max_rows: int = 1200) -> Dict[str, int]:
        """Busca séries macro oficiais públicas do FRED (curva 10Y-2Y, Fed Funds, Desemprego) sem API key."""
        synced: Dict[str, int] = {}
        for fred_id, local_code, _desc in FRED_PUBLIC_SERIES:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "FyNexQuantAI/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if not (200 <= resp.status < 300):
                        continue
                    text = resp.read(2_000_000).decode("utf-8", errors="ignore")
                reader = csv.reader(io.StringIO(text))
                header = next(reader, None)
                if not header or len(header) < 2:
                    continue
                parsed: List[Tuple[str, int, float]] = []
                for line in reader:
                    if len(line) < 2 or not line[0] or line[1] in ("", "."):
                        continue
                    try:
                        val = float(line[1])
                        dt = datetime.strptime(line[0].strip()[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
                        parsed.append((line[0].strip()[:10], int(dt.timestamp() * 1000), val))
                    except Exception:
                        continue
                if parsed:
                    synced[local_code] = self.upsert_series_rows(
                        local_code, parsed[-max_rows:], source=f"fred:{fred_id}"
                    )
            except Exception as exc:
                logger.debug(f"[MACRO FRED] Série {fred_id} indisponível offline/rede: {exc}")
        return synced

    def seed_upcoming_macro_calendar(
        self,
        *,
        start_date: Optional[date] = None,
        months_ahead: int = 6,
    ) -> int:
        """
        Popula `market_events` com eventos macroeconômicos recorrentes de ALTO IMPACTO
        (FOMC, CPI EUA, Payroll NFP, PCE Core, COPOM Selic) para proteger entradas e
        permitir aprendizado pré/pós-evento.
        """
        from core.database import TradingDatabase

        TradingDatabase(db_path=self.db_path)
        ref = start_date or datetime.now(timezone.utc).date()
        fomc_months = {1, 3, 5, 6, 7, 9, 11, 12}
        copom_months = {1, 3, 5, 6, 8, 9, 11, 12}

        events_to_insert: List[Tuple[str, int, str, str, str, str, str, str]] = []
        now_str = utc_now_str()

        for offset in range(max(1, min(18, int(months_ahead)))):
            y = ref.year + ((ref.month - 1 + offset) // 12)
            m = ((ref.month - 1 + offset) % 12) + 1

            # 1. US Non-Farm Payrolls (1ª sexta-feira do mês, 12:30 UTC)
            nfp_day = _nth_weekday(y, m, 4, 1)
            t_str, t_ms = _utc_ms(nfp_day, 12, 30)
            events_to_insert.append((t_str, t_ms, "GLOBAL", "macro", f"US Payroll (NFP) {y}-{m:02d}", "HIGH", "calendar_seed", now_str))

            # 2. US CPI Inflation (2ª quarta-feira do mês, 12:30 UTC)
            cpi_day = _nth_weekday(y, m, 2, 2)
            t_str, t_ms = _utc_ms(cpi_day, 12, 30)
            events_to_insert.append((t_str, t_ms, "GLOBAL", "macro", f"US CPI Inflação {y}-{m:02d}", "HIGH", "calendar_seed", now_str))

            # 3. US Core PCE (última sexta-feira do mês, 12:30 UTC)
            pce_day = _nth_weekday(y, m, 4, -1)
            t_str, t_ms = _utc_ms(pce_day, 12, 30)
            events_to_insert.append((t_str, t_ms, "GLOBAL", "macro", f"US PCE Core Inflação {y}-{m:02d}", "HIGH", "calendar_seed", now_str))

            # 4. FOMC Decisão de Juros EUA (meses de reunião, 3ª quarta, 18:00 UTC)
            if m in fomc_months:
                fomc_day = _nth_weekday(y, m, 2, 3)
                t_str, t_ms = _utc_ms(fomc_day, 18, 0)
                events_to_insert.append((t_str, t_ms, "GLOBAL", "monetary_policy", f"FOMC Decisão de Juros Fed {y}-{m:02d}", "HIGH", "calendar_seed", now_str))

            # 5. COPOM Taxa Selic (para USD/BRL, 3ª quarta, 21:30 UTC)
            if m in copom_months:
                copom_day = _nth_weekday(y, m, 2, 3)
                t_str, t_ms = _utc_ms(copom_day, 21, 30)
                events_to_insert.append((t_str, t_ms, "USD/BRL", "monetary_policy", f"COPOM Decisão Selic {y}-{m:02d}", "HIGH", "calendar_seed", now_str))

        inserted = 0
        with self._connect() as conn:
            for ev in events_to_insert:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO market_events
                        (event_time_utc, event_ts_ms, symbol, category, title, impact, source, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ev,
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def get_status(self) -> Dict[str, Any]:
        """Retorna resumo das séries macro persistidas e próximos eventos de alto impacto."""
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        with self._connect() as conn:
            series_rows = conn.execute(
                """
                SELECT m.series_code, COUNT(*) AS cnt, MAX(m.obs_date) AS latest_date,
                       (SELECT value FROM macro_indicators_series m2
                        WHERE m2.series_code = m.series_code
                        ORDER BY m2.obs_ts_ms DESC LIMIT 1) AS latest_value
                FROM macro_indicators_series m
                GROUP BY m.series_code
                ORDER BY m.series_code
                """
            ).fetchall()
            ev_total = 0
            upcoming: List[Dict[str, Any]] = []
            tbl_ev = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_events'"
            ).fetchone()
            if tbl_ev:
                ev_total = int(conn.execute("SELECT COUNT(*) FROM market_events").fetchone()[0])
                up_rows = conn.execute(
                    """
                    SELECT event_time_utc, symbol, category, title, impact
                    FROM market_events
                    WHERE event_ts_ms >= ?
                    ORDER BY event_ts_ms ASC
                    LIMIT 8
                    """,
                    (now_ms,),
                ).fetchall()
                upcoming = [dict(r) for r in up_rows]

        series_map = {
            str(r["series_code"]): {
                "rows": int(r["cnt"]),
                "latest_date": str(r["latest_date"]),
                "latest_value": round(float(r["latest_value"]), 4) if r["latest_value"] is not None else None,
            }
            for r in series_rows
        }
        yc = (series_map.get("YIELD_CURVE_10Y_2Y") or {}).get("latest_value")
        return {
            "total_series": len(series_map),
            "total_observations": sum(v["rows"] for v in series_map.values()),
            "yield_curve_10y_2y": yc,
            "yield_curve_inverted": bool(yc is not None and float(yc) < 0.0),
            "series": series_map,
            "market_events_total": ev_total,
            "upcoming_high_impact_events": upcoming,
        }
