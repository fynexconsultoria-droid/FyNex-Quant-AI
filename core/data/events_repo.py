"""
Repositório de Calendário Econômico e Balanços (FyNex Quant AI)
===============================================================
Armazena eventos macro de alto impacto (FOMC, CPI, NFP) e balanços trimestrais
de ações (Earnings) para proteger entradas da IA contra gaps/spikes programados.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from core.infra.utils import utc_now_str

_IMPACT_RANK = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}


class EventsRepoMixin:
    """Mixin de persistência e consulta da tabela `market_events`."""

    def upsert_market_events(self, events: Iterable[Dict[str, Any]]) -> int:
        """Insere ou atualiza eventos de mercado (idempotente por timestamp/símbolo/categoria/título)."""
        rows = []
        now_s = utc_now_str()
        for ev in events:
            ts_raw = ev.get("event_ts_ms")
            if ts_raw is None:
                continue
            ts_ms = int(ts_raw)
            if 0 < ts_ms < 100_000_000_000:
                ts_ms *= 1000
            dt_str = str(ev.get("event_time_utc") or "").strip()
            if not dt_str:
                dt_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            sym = str(ev.get("symbol") or "ALL").strip().upper()
            cat = str(ev.get("category") or "macro").strip().lower()
            title = str(ev.get("title") or cat).strip()[:160]
            impact = str(ev.get("impact") or "HIGH").strip().upper()
            if impact not in _IMPACT_RANK:
                impact = "MEDIUM"
            source = str(ev.get("source") or "system").strip()[:40]
            rows.append((dt_str, ts_ms, sym, cat, title, impact, source, now_s))

        if not rows:
            return 0

        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            before = conn.total_changes
            conn.executemany(
                """
                INSERT INTO market_events
                (event_time_utc, event_ts_ms, symbol, category, title, impact, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_ts_ms, symbol, category, title) DO UPDATE SET
                    impact = excluded.impact,
                    source = excluded.source
                """,
                rows,
            )
            conn.commit()
            return conn.total_changes - before

    def get_upcoming_events(
        self,
        symbol: str,
        *,
        now_utc: Optional[datetime] = None,
        hours_before: float = 2.0,
        hours_after: float = 0.5,
        min_impact: str = "HIGH",
    ) -> List[Dict[str, Any]]:
        """
        Retorna eventos de mercado relevantes próximos ao instante atual que afetam `symbol`
        (eventos específicos do ativo, da moeda base/cotação ou globais `ALL`/`USD`).
        """
        dt_now = now_utc or datetime.now(timezone.utc)
        if dt_now.tzinfo is None:
            dt_now = dt_now.replace(tzinfo=timezone.utc)
        now_ms = int(dt_now.timestamp() * 1000)
        lo_ms = now_ms - int(max(0.0, float(hours_after)) * 3_600_000)
        hi_ms = now_ms + int(max(0.0, float(hours_before)) * 3_600_000)

        sym_u = (symbol or "").strip().upper()
        base, _, quote = sym_u.partition("/")
        match_syms = {sym_u, "ALL"}
        if base:
            match_syms.add(base)
        if quote:
            match_syms.add(quote)
        if quote == "USDT":
            match_syms.add("USD")

        min_rank = _IMPACT_RANK.get(str(min_impact or "HIGH").upper(), 3)
        placeholders = ",".join("?" for _ in match_syms)

        with self._get_connection() as conn:  # type: ignore[attr-defined]
            rows = conn.execute(
                f"""
                SELECT id, event_time_utc, event_ts_ms, symbol, category, title, impact, source
                FROM market_events
                WHERE event_ts_ms BETWEEN ? AND ?
                  AND symbol IN ({placeholders})
                ORDER BY event_ts_ms ASC
                """,
                (lo_ms, hi_ms, *sorted(match_syms)),
            ).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if _IMPACT_RANK.get(str(item.get("impact", "LOW")).upper(), 1) >= min_rank:
                item["minutes_until"] = round((int(item["event_ts_ms"]) - now_ms) / 60_000.0, 1)
                out.append(item)
        return out

    def list_market_events(self, symbol: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """Lista eventos gravados no banco (mais recentes primeiro)."""
        lim = max(1, min(500, int(limit)))
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            if symbol:
                rows = conn.execute(
                    "SELECT * FROM market_events WHERE symbol = ? ORDER BY event_ts_ms DESC LIMIT ?",
                    (symbol.strip().upper(), lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM market_events ORDER BY event_ts_ms DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [dict(r) for r in rows]

    def optimize_database(self) -> None:
        """Executa `PRAGMA optimize` para manter estatísticas de índices SQLite atualizadas."""
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            conn.execute("PRAGMA optimize;")
