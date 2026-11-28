"""
Repositório de Trades Executados (Paper / Testnet / Live) — FyNex Quant AI
==========================================================================
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class TradesRepoMixin:
    """Mixin de persistência para a tabela `simulated_trades`."""

    def record_trade(
        self,
        symbol: str,
        timeframe: str,
        model_version: int,
        entry_time: str,
        entry_price: float,
        exit_time: str,
        exit_price: float,
        reason: str,
        pnl_pct: float,
        pnl_usd: float,
        mode: str = "paper",
        order_id: str = "",
        quantity: float = 0.0,
    ) -> None:
        """Registra uma operação finalizada (Paper Trading ou Live Trading Binance)."""
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO simulated_trades (
                    symbol, timeframe, model_version, entry_time, entry_price,
                    exit_time, exit_price, reason, pnl_pct, pnl_usd,
                    mode, order_id, quantity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                symbol, timeframe, model_version, entry_time, entry_price,
                exit_time, exit_price, reason, pnl_pct, pnl_usd,
                mode, order_id, quantity,
            ))
            conn.commit()

    def get_trade_summary(
        self,
        symbol: str,
        timeframe: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retorna o resumo consolidado de desempenho das operações registradas."""
        clauses = ["symbol = ?"]
        params: List[Any] = [symbol]
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        if mode:
            clauses.append("mode = ?")
            params.append(mode)
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cursor = conn.cursor()
            cursor.execute(f"""
                SELECT COUNT(*) as total_trades,
                       SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) as wins,
                       SUM(CASE WHEN pnl_usd <= 0 THEN 1 ELSE 0 END) as losses,
                       SUM(pnl_pct) as total_pnl_pct,
                       SUM(pnl_usd) as total_pnl_usd
                FROM simulated_trades
                WHERE {' AND '.join(clauses)}
            """, tuple(params))
            row = cursor.fetchone()

        total = row["total_trades"] if row and row["total_trades"] else 0
        wins = row["wins"] if row and row["wins"] else 0
        losses = row["losses"] if row and row["losses"] else 0
        pnl_pct = row["total_pnl_pct"] if row and row["total_pnl_pct"] else 0.0
        pnl_usd = row["total_pnl_usd"] if row and row["total_pnl_usd"] else 0.0
        win_rate = (wins / total * 100.0) if total > 0 else 0.0

        return {
            "total_trades": total,
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "total_pnl_pct": pnl_pct,
            "total_pnl_usd": pnl_usd,
        }
