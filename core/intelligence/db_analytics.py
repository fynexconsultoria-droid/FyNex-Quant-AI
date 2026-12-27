"""
Analítica Avançada do Banco de Dados — Correlações & MAE/MFE (FyNex Quant AI)
=============================================================================
Duas tabelas leves e de alto valor decisório:
1. `cross_asset_correlations`: matriz rolante de correlação de Pearson e beta
   (30d e 90d) entre os principais ativos operados em 4h/1d, evitando risco
   duplicado disfarçado e revelando lideranças intermercados.
2. `trade_execution_analytics`: registra MAE (Maximum Adverse Excursion),
   MFE (Maximum Favorable Excursion), razão de captura de alvo e slippage real
   de cada trade encerrado (`xtb_trades` e `simulated_trades`) para calibrar
   TP/SL reais por ativo.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.database import TradingDatabase
from core.infra.sqlite import connect_sqlite
from core.logging_setup import DEFAULT_DB_PATH

CORE_CORRELATION_SYMBOLS: Tuple[str, ...] = (
    "BTC/USDT",
    "ETH/USDT",
    "XAU/USD",
    "US100/USD",
    "US500/USD",
    "OIL/USD",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "NVDA/USD",
    "AAPL/USD",
    "MSFT/USD",
)


class DatabaseAnalyticsStore:
    """Gerencia `cross_asset_correlations` e `trade_execution_analytics` no SQLite."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self.db = TradingDatabase(db_path=db_path)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self.db._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cross_asset_correlations (
                    symbol_a TEXT NOT NULL,
                    symbol_b TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    window_days INTEGER NOT NULL,
                    corr_pearson REAL NOT NULL,
                    beta_a_on_b REAL,
                    sample_size INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol_a, symbol_b, timeframe, window_days)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_corr_sym_a "
                "ON cross_asset_correlations (symbol_a, timeframe, window_days)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trade_execution_analytics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_source TEXT NOT NULL,
                    trade_id INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    mae_pct REAL NOT NULL,
                    mfe_pct REAL NOT NULL,
                    realized_pnl_pct REAL NOT NULL,
                    tp_capture_ratio REAL,
                    slippage_bps REAL DEFAULT 0.0,
                    candles_observed INTEGER NOT NULL DEFAULT 0,
                    recorded_at TEXT NOT NULL,
                    UNIQUE(trade_source, trade_id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_exec_analytics_sym "
                "ON trade_execution_analytics (symbol, recorded_at DESC)"
            )
            conn.commit()

    def refresh_correlations(
        self,
        *,
        timeframe: str = "4h",
        windows_days: Tuple[int, ...] = (30, 90),
        symbols: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Calcula e persiste correlação de Pearson e beta entre ativos a partir de `ohlcv_candles`."""
        tf = "1d" if str(timeframe).strip().lower() == "1d" else "4h"
        bars_per_day = 1 if tf == "1d" else 6
        max_bars = max(windows_days) * bars_per_day + 20
        sym_list = tuple(symbols) if symbols else CORE_CORRELATION_SYMBOLS

        returns_map: Dict[str, pd.Series] = {}
        with connect_sqlite(self.db_path, timeout=20.0, readonly=True) as conn:
            for sym in sym_list:
                rows = conn.execute(
                    """
                    SELECT timestamp, close
                    FROM ohlcv_candles
                    WHERE symbol = ? AND timeframe = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (sym, tf, max_bars),
                ).fetchall()
                if len(rows) < 25:
                    continue
                df = pd.DataFrame(rows, columns=["timestamp", "close"]).sort_values("timestamp")
                s = pd.Series(df["close"].astype(float).values, index=df["timestamp"].values)
                ret = s.pct_change().dropna()
                if len(ret) >= 20:
                    returns_map[sym] = ret

        if len(returns_map) < 2:
            return {"timeframe": tf, "pairs_updated": 0, "symbols_used": len(returns_map)}

        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        active_syms = sorted(returns_map.keys())
        upserts: List[Tuple[Any, ...]] = []

        for w_days in windows_days:
            w_bars = int(w_days) * bars_per_day
            for i, sym_a in enumerate(active_syms):
                for sym_b in active_syms[i + 1 :]:
                    joined = pd.concat([returns_map[sym_a], returns_map[sym_b]], axis=1, join="inner").dropna()
                    if len(joined) > w_bars:
                        joined = joined.iloc[-w_bars:]
                    n = len(joined)
                    if n < 15:
                        continue
                    a_vals = joined.iloc[:, 0].to_numpy(dtype=np.float64)
                    b_vals = joined.iloc[:, 1].to_numpy(dtype=np.float64)
                    std_a = float(np.std(a_vals))
                    std_b = float(np.std(b_vals))
                    if std_a <= 1e-12 or std_b <= 1e-12:
                        continue
                    corr = float(np.corrcoef(a_vals, b_vals)[0, 1])
                    if not np.isfinite(corr):
                        continue
                    beta_ab = float(np.cov(a_vals, b_vals, ddof=0)[0, 1] / (std_b * std_b))
                    beta_ba = float(np.cov(b_vals, a_vals, ddof=0)[0, 1] / (std_a * std_a))
                    upserts.append((sym_a, sym_b, tf, int(w_days), round(corr, 4), round(beta_ab, 4), n, now_str))
                    upserts.append((sym_b, sym_a, tf, int(w_days), round(corr, 4), round(beta_ba, 4), n, now_str))

        if upserts:
            with self.db._get_connection() as conn:
                conn.executemany(
                    """
                    INSERT INTO cross_asset_correlations (
                        symbol_a, symbol_b, timeframe, window_days,
                        corr_pearson, beta_a_on_b, sample_size, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol_a, symbol_b, timeframe, window_days) DO UPDATE SET
                        corr_pearson = excluded.corr_pearson,
                        beta_a_on_b = excluded.beta_a_on_b,
                        sample_size = excluded.sample_size,
                        updated_at = excluded.updated_at
                    """,
                    upserts,
                )
                conn.commit()

        return {
            "timeframe": tf,
            "symbols_used": len(active_syms),
            "pairs_updated": len(upserts) // 2,
        }

    def check_portfolio_correlation_conflicts(
        self,
        candidate_symbol: str,
        open_symbols: Sequence[str],
        *,
        timeframe: str = "4h",
        window_days: int = 30,
        threshold: float = 0.75,
    ) -> List[Dict[str, Any]]:
        """Retorna ativos abertos com |correlação| >= threshold em relação ao candidato."""
        cand = str(candidate_symbol or "").strip().upper()
        others = [str(s).strip().upper() for s in open_symbols if str(s).strip().upper() != cand]
        if not cand or not others:
            return []
        placeholders = ",".join("?" for _ in others)
        with connect_sqlite(self.db_path, timeout=10.0, readonly=True) as conn:
            rows = conn.execute(
                f"""
                SELECT symbol_b, corr_pearson, beta_a_on_b, sample_size
                FROM cross_asset_correlations
                WHERE symbol_a = ? AND timeframe = ? AND window_days = ?
                  AND symbol_b IN ({placeholders})
                  AND ABS(corr_pearson) >= ?
                ORDER BY ABS(corr_pearson) DESC
                """,
                (cand, timeframe, int(window_days), *others, float(threshold)),
            ).fetchall()
        return [
            {
                "symbol": str(r["symbol_b"]),
                "corr_pearson": round(float(r["corr_pearson"]), 3),
                "beta": round(float(r["beta_a_on_b"] or 0.0), 3),
                "sample_size": int(r["sample_size"]),
            }
            for r in rows
        ]

    @staticmethod
    def _parse_iso_to_ms(raw: Optional[str]) -> Optional[int]:
        if not raw:
            return None
        s = str(raw).strip().replace(" UTC", "").replace("Z", "+00:00")
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S%z"):
            try:
                dt = datetime.strptime(s[:19], fmt[: len(s[:19])]) if fmt != "%Y-%m-%dT%H:%M:%S%z" else datetime.fromisoformat(s)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return int(dt.timestamp() * 1000)
            except Exception:
                continue
        try:
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except Exception:
            return None

    def refresh_execution_analytics(self, *, limit: int = 200) -> Dict[str, Any]:
        """
        Calcula MAE (máxima excursão adversa) e MFE (máxima excursão favorável)
        para trades encerrados ainda não analisados em `xtb_trades` e `simulated_trades`.
        """
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        inserted = 0

        with connect_sqlite(self.db_path, timeout=20.0) as conn:
            sources: List[Tuple[str, List[Dict[str, Any]]]] = []
            tbls = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "xtb_trades" in tbls:
                rows = conn.execute(
                    """
                    SELECT t.id, t.symbol, t.side, t.entry_price, t.exit_price, t.pnl_pct,
                           t.opened_at, t.closed_at
                    FROM xtb_trades t
                    LEFT JOIN trade_execution_analytics a
                      ON a.trade_source = 'xtb_trades' AND a.trade_id = t.id
                    WHERE a.id IS NULL AND t.entry_price > 0 AND t.exit_price > 0
                    ORDER BY t.id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
                sources.append(("xtb_trades", [dict(r) for r in rows]))

            if "simulated_trades" in tbls:
                sim_cols = {
                    str(r[1]).lower()
                    for r in conn.execute("PRAGMA table_info(simulated_trades)").fetchall()
                }
                side_expr = "COALESCE(t.side, 'BUY')" if "side" in sim_cols else "'BUY'"
                rows = conn.execute(
                    f"""
                    SELECT t.id, t.symbol, {side_expr} AS side,
                           t.entry_price, t.exit_price, t.pnl_pct,
                           t.entry_time AS opened_at, t.exit_time AS closed_at
                    FROM simulated_trades t
                    LEFT JOIN trade_execution_analytics a
                      ON a.trade_source = 'simulated_trades' AND a.trade_id = t.id
                    WHERE a.id IS NULL AND t.entry_price > 0 AND t.exit_price > 0
                    ORDER BY t.id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
                sources.append(("simulated_trades", [dict(r) for r in rows]))

            for src_name, trade_rows in sources:
                for tr in trade_rows:
                    sym = str(tr["symbol"])
                    side = str(tr.get("side") or "BUY").upper()
                    entry = float(tr["entry_price"])
                    exit_px = float(tr["exit_price"])
                    t0 = self._parse_iso_to_ms(tr.get("opened_at"))
                    t1 = self._parse_iso_to_ms(tr.get("closed_at"))

                    candles = []
                    if t0 is not None and t1 is not None:
                        start_ms = min(t0, t1) - 14_400_000
                        end_ms = max(t0, t1) + 14_400_000
                        candles = conn.execute(
                            """
                            SELECT high, low FROM ohlcv_candles
                            WHERE symbol = ? AND timeframe = '4h'
                              AND timestamp >= ? AND timestamp <= ?
                            """,
                            (sym, start_ms, end_ms),
                        ).fetchall()

                    if candles:
                        max_hi = max(float(c["high"]) for c in candles)
                        min_lo = min(float(c["low"]) for c in candles)
                    else:
                        max_hi = max(entry, exit_px)
                        min_lo = min(entry, exit_px)

                    if side == "SELL":
                        mfe_pct = max(0.0, ((entry - min_lo) / entry) * 100.0)
                        mae_pct = max(0.0, ((max_hi - entry) / entry) * 100.0)
                        realized = ((entry - exit_px) / entry) * 100.0
                    else:
                        mfe_pct = max(0.0, ((max_hi - entry) / entry) * 100.0)
                        mae_pct = max(0.0, ((entry - min_lo) / entry) * 100.0)
                        realized = ((exit_px - entry) / entry) * 100.0

                    capture = round(realized / mfe_pct, 3) if mfe_pct > 0.05 else None
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO trade_execution_analytics (
                            trade_source, trade_id, symbol, side, entry_price, exit_price,
                            mae_pct, mfe_pct, realized_pnl_pct, tp_capture_ratio,
                            slippage_bps, candles_observed, recorded_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, ?)
                        """,
                        (
                            src_name,
                            int(tr["id"]),
                            sym,
                            side,
                            entry,
                            exit_px,
                            round(mae_pct, 3),
                            round(mfe_pct, 3),
                            round(realized, 3),
                            capture,
                            len(candles),
                            now_str,
                        ),
                    )
                    if (cur.rowcount or 0) > 0:
                        inserted += 1
            conn.commit()

        return {"analyzed_new_trades": inserted}

    def get_summary(self, *, timeframe: str = "4h", window_days: int = 30, top_pairs: int = 10) -> Dict[str, Any]:
        """Retorna resumo consolidado de correlações mais fortes e estatísticas MAE/MFE."""
        with connect_sqlite(self.db_path, timeout=10.0, readonly=True) as conn:
            corr_rows = conn.execute(
                """
                SELECT symbol_a, symbol_b, corr_pearson, beta_a_on_b, sample_size, updated_at
                FROM cross_asset_correlations
                WHERE timeframe = ? AND window_days = ? AND symbol_a < symbol_b
                ORDER BY ABS(corr_pearson) DESC
                LIMIT ?
                """,
                (timeframe, int(window_days), int(top_pairs)),
            ).fetchall()

            exec_agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_analyzed,
                    AVG(mae_pct) AS avg_mae_pct,
                    AVG(mfe_pct) AS avg_mfe_pct,
                    AVG(realized_pnl_pct) AS avg_realized_pct,
                    AVG(tp_capture_ratio) AS avg_capture_ratio
                FROM trade_execution_analytics
                """
            ).fetchone()

            by_sym = conn.execute(
                """
                SELECT symbol, COUNT(*) AS n, AVG(mae_pct) AS avg_mae, AVG(mfe_pct) AS avg_mfe,
                       AVG(realized_pnl_pct) AS avg_pnl
                FROM trade_execution_analytics
                GROUP BY symbol
                ORDER BY n DESC
                LIMIT 10
                """
            ).fetchall()

        return {
            "correlations": {
                "timeframe": timeframe,
                "window_days": int(window_days),
                "top_pairs": [
                    {
                        "pair": f"{r['symbol_a']} × {r['symbol_b']}",
                        "symbol_a": r["symbol_a"],
                        "symbol_b": r["symbol_b"],
                        "corr_pearson": round(float(r["corr_pearson"]), 3),
                        "beta": round(float(r["beta_a_on_b"] or 0.0), 3),
                        "sample_size": int(r["sample_size"]),
                    }
                    for r in corr_rows
                ],
            },
            "execution_analytics": {
                "total_analyzed": int(exec_agg["total_analyzed"] or 0) if exec_agg else 0,
                "avg_mae_pct": round(float(exec_agg["avg_mae_pct"] or 0.0), 3) if exec_agg else 0.0,
                "avg_mfe_pct": round(float(exec_agg["avg_mfe_pct"] or 0.0), 3) if exec_agg else 0.0,
                "avg_realized_pct": round(float(exec_agg["avg_realized_pct"] or 0.0), 3) if exec_agg else 0.0,
                "avg_tp_capture_ratio": round(float(exec_agg["avg_capture_ratio"] or 0.0), 3) if exec_agg else 0.0,
                "by_symbol": [
                    {
                        "symbol": r["symbol"],
                        "trades": int(r["n"]),
                        "avg_mae_pct": round(float(r["avg_mae"] or 0.0), 3),
                        "avg_mfe_pct": round(float(r["avg_mfe"] or 0.0), 3),
                        "avg_pnl_pct": round(float(r["avg_pnl"] or 0.0), 3),
                    }
                    for r in by_sym
                ],
            },
        }
