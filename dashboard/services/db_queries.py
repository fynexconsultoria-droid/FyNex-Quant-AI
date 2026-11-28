"""
Queries SQLite Compartilhadas do Dashboard (FyNex Quant AI)
===========================================================
Unifica consultas de estado do robô, posição aberta e resumo de trades
compartilhadas entre os serviços `status`, `accounts` e `finance`.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, Optional

from core.infra.sqlite import table_exists


def account_mode_clause(account: Optional[str]) -> str:
    """Retorna filtro SQL para coluna `mode` segundo a conta (`demo`, `live` ou `None`)."""
    if account == "live":
        return "LOWER(COALESCE(mode, 'paper')) = 'live'"
    if account == "demo":
        return "LOWER(COALESCE(mode, 'paper')) != 'live'"
    return ""


def fetch_bot_state(
    conn: Optional[sqlite3.Connection],
    account: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Lê estado vivo em `bot_account_state` com fallback compatível para `bot_state` (id=1)."""
    if conn is None:
        return None
    try:
        if account in ("demo", "live") and table_exists(conn, "bot_account_state"):
            row = conn.execute(
                "SELECT * FROM bot_account_state WHERE account = ?",
                (account,),
            ).fetchone()
            if row:
                return dict(row)
        if table_exists(conn, "bot_state"):
            row = conn.execute("SELECT * FROM bot_state WHERE id = 1").fetchone()
            if row:
                d = dict(row)
                if account in ("demo", "live"):
                    mode = str(d.get("trading_mode", "paper")).lower()
                    inferred = "live" if mode == "live" else "demo"
                    if inferred != account:
                        return None
                return d
    except Exception:
        pass
    return None


def fetch_open_position(
    conn: Optional[sqlite3.Connection],
    symbol: str,
    timeframe: str,
    account: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Retorna a posição aberta mais recente para `(symbol, timeframe, account)`."""
    if conn is None or not table_exists(conn, "open_positions"):
        return None
    mode_sql = account_mode_clause(account)
    mode_filter = f" AND {mode_sql}" if mode_sql else ""
    try:
        row = conn.execute(
            f"""
            SELECT symbol, timeframe, mode, model_version, entry_time, entry_price,
                   quantity, order_id, sl_price, tp_price, oco_list_id, status
            FROM open_positions
            WHERE symbol = ? AND timeframe = ?{mode_filter}
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (symbol, timeframe),
        ).fetchone()
        return dict(row) if row else None
    except Exception:
        return None


def query_account_trade_summary(
    conn: Optional[sqlite3.Connection],
    *,
    is_live: bool,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    round_values: bool = True,
) -> Dict[str, Any]:
    """Agrega estatísticas de `simulated_trades` filtradas por conta (demo/live), par e timeframe."""
    empty: Dict[str, Any] = {
        "total_trades": 0,
        "wins": 0,
        "losses": 0,
        "win_rate": 0.0,
        "total_pnl_pct": 0.0,
        "total_pnl_usd": 0.0,
    }
    if conn is None or not table_exists(conn, "simulated_trades"):
        return empty
    mode_clause = account_mode_clause("live" if is_live else "demo")
    clauses = [mode_clause]
    params: list[Any] = []
    if symbol:
        clauses.append("symbol = ?")
        params.append(symbol)
    if timeframe:
        clauses.append("timeframe = ?")
        params.append(timeframe)
    try:
        row = conn.execute(
            f"""
            SELECT COUNT(*) AS total_trades,
                   SUM(CASE WHEN pnl_pct > 0 THEN 1 ELSE 0 END) AS wins,
                   SUM(CASE WHEN pnl_pct <= 0 THEN 1 ELSE 0 END) AS losses,
                   COALESCE(SUM(pnl_pct), 0.0) AS total_pnl_pct,
                   COALESCE(SUM(pnl_usd), 0.0) AS total_pnl_usd
            FROM simulated_trades
            WHERE {' AND '.join(clauses)}
            """,
            tuple(params),
        ).fetchone()
        if not row or not row["total_trades"]:
            return empty
        tot = int(row["total_trades"] or 0)
        wins = int(row["wins"] or 0)
        losses = int(row["losses"] or 0)
        wr = (wins / tot) * 100.0 if tot > 0 else 0.0
        pnl_pct = float(row["total_pnl_pct"] or 0.0)
        pnl_usd = float(row["total_pnl_usd"] or 0.0)
        return {
            "total_trades": tot,
            "wins": wins,
            "losses": losses,
            "win_rate": round(wr, 1) if round_values else wr,
            "total_pnl_pct": round(pnl_pct, 2) if round_values else pnl_pct,
            "total_pnl_usd": round(pnl_usd, 2) if round_values else pnl_usd,
        }
    except sqlite3.OperationalError:
        return empty


def has_newer_demo_model(
    demo_meta: Optional[Dict[str, Any]],
    live_champ_meta: Optional[Dict[str, Any]],
) -> tuple[int, int, bool]:
    """Retorna `(demo_ver, live_ver, has_newer_demo_model)`."""
    demo_ver = int(demo_meta.get("version", 0)) if demo_meta else 0
    live_ver = int(live_champ_meta.get("version", 0)) if live_champ_meta else 0
    return demo_ver, live_ver, bool(demo_meta) and (not live_champ_meta or demo_ver > live_ver)
