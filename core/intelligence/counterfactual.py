"""
Motor de Aprendizado Contrafactual — "O que teria acontecido se eu tivesse entrado?" (FyNex Quant AI)
=====================================================================================================
Registra sinais bloqueados/filtrados pela IA (por VIX, juros, política, confiança ou limite de risco)
e os avalia automaticamente N candles depois usando as velas reais em `ohlcv_candles`:

- `SAVED_LOSS`: o preço teria batido no Stop Loss antes do Take Profit (o filtro SALVOU a banca!)
- `MISSED_WIN`: o preço teria batido no Take Profit antes do Stop Loss (oportunidade perdida — filtro rígido)
- `NEUTRAL_HOLD`: nenhum dos alvos foi atingido dentro do horizonte

Multiplica a velocidade de aprendizado da IA sem arriscar capital real, alimentando
estatísticas de eficácia de filtros e o `AdaptiveExperienceEngine`.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

from core.infra.sqlite import SQLiteStoreBase, ensure_wal_mode
from core.infra.utils import utc_now_str
from core.logging_setup import DEFAULT_DB_PATH, logger
from core.markets.catalog import MARKET_INSTRUMENTS

_TF_MS = {
    "4h": 4 * 3600 * 1000,
    "1d": 24 * 3600 * 1000,
    "1h": 3600 * 1000,
}


def _infer_category(symbol: str) -> str:
    sym = (symbol or "BTC/USDT").strip().upper()
    inst = MARKET_INSTRUMENTS.get(sym, {})
    cat = str(inst.get("category") or "").strip().lower()
    if cat:
        return cat
    return "crypto" if sym.endswith("/USDT") else "forex"


class CounterfactualLearningStore(SQLiteStoreBase):
    """Persiste e resolve sinais bloqueados/filtrados contra velas reais futuras em `ohlcv_candles`."""

    _schema_name = "counterfactual_learning"
    _configure_pragmas = True

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        super().__init__(db_path=db_path)

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_counterfactual_outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    category TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    side TEXT NOT NULL,
                    candle_ts_ms INTEGER NOT NULL,
                    horizon_candles INTEGER NOT NULL DEFAULT 6,
                    entry_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    score_or_prob REAL NOT NULL DEFAULT 0.0,
                    block_source TEXT NOT NULL,
                    block_reason TEXT NOT NULL,
                    world_regime TEXT NOT NULL DEFAULT 'NEUTRAL_ROTATION',
                    macro_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    outcome TEXT NOT NULL DEFAULT '',
                    simulated_pnl_pct REAL DEFAULT 0.0,
                    resolved_at TEXT DEFAULT '',
                    bars_evaluated INTEGER DEFAULT 0,
                    UNIQUE(symbol, timeframe, side, candle_ts_ms)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_cf_status_sym_tf
                ON ai_counterfactual_outcomes(status, symbol, timeframe, candle_ts_ms)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_cf_resolved_source
                ON ai_counterfactual_outcomes(status, block_source, id DESC)
                """
            )

    def record_blocked_signal(
        self,
        *,
        symbol: str,
        timeframe: str,
        side: str,
        candle_ts_ms: int,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        block_source: str,
        block_reason: str,
        score_or_prob: float = 0.0,
        macro_snapshot: Optional[Dict[str, Any]] = None,
        horizon_candles: int = 6,
    ) -> Optional[int]:
        """Registra um sinal bloqueado/filtrado (idempotente por ativo/tf/lado/candle)."""
        sym = (symbol or "BTC/USDT").strip().upper()
        tf = (timeframe or "4h").strip().lower()
        side_u = "SELL" if str(side or "BUY").strip().upper() == "SELL" else "BUY"
        ep, slp, tpp = float(entry_price or 0.0), float(sl_price or 0.0), float(tp_price or 0.0)
        if not (math.isfinite(ep) and ep > 0 and math.isfinite(slp) and slp > 0 and math.isfinite(tpp) and tpp > 0):
            return None
        ts_int = int(candle_ts_ms)
        if ts_int <= 0:
            return None

        from core.intelligence.adaptive_memory import classify_world_regime

        world_regime = classify_world_regime(macro_snapshot)
        compact_macro: Dict[str, Any] = {}
        if isinstance(macro_snapshot, dict):
            for k in (
                "dxy_change_pct", "us10y_change_pct", "sp500_change_pct", "nasdaq_change_pct",
                "vix_price", "inflation_fed_bias", "trade_policy_bias",
                "war_geopolitics_mentions", "news_sentiment_score",
            ):
                if k in macro_snapshot and macro_snapshot[k] is not None:
                    compact_macro[k] = macro_snapshot[k]

        now_str = utc_now_str()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO ai_counterfactual_outcomes (
                    created_at, symbol, category, timeframe, side, candle_ts_ms,
                    horizon_candles, entry_price, sl_price, tp_price, score_or_prob,
                    block_source, block_reason, world_regime, macro_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    now_str, sym, _infer_category(sym), tf, side_u, ts_int,
                    max(2, min(24, int(horizon_candles))), ep, slp, tpp,
                    round(float(score_or_prob or 0.0), 4),
                    str(block_source or "FILTER")[:40],
                    str(block_reason or "")[:240],
                    world_regime,
                    json.dumps(compact_macro),
                ),
            )
            # Retenção de 3.000 registros mais recentes
            conn.execute(
                """
                DELETE FROM ai_counterfactual_outcomes
                WHERE id NOT IN (SELECT id FROM ai_counterfactual_outcomes ORDER BY id DESC LIMIT 3000)
                """
            )
            return cur.lastrowid if cur.rowcount > 0 else None

    def evaluate_pending_counterfactuals(
        self,
        *,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        feed_adaptive_memory: bool = True,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """
        Avalia sinais bloqueados pendentes usando as velas reais em `ohlcv_candles`.
        Determina de forma conservadora (pior caso primeiro se SL e TP estiverem na mesma barra)
        se o filtro evitou prejuízo (`SAVED_LOSS`) ou perdeu ganho (`MISSED_WIN`).
        """
        resolved_count = 0
        saved_losses = 0
        missed_wins = 0
        neutral_holds = 0

        with self._connect() as conn:
            sql = "SELECT * FROM ai_counterfactual_outcomes WHERE status = 'PENDING'"
            params: List[Any] = []
            if symbol:
                sql += " AND symbol = ?"
                params.append(symbol.strip().upper())
            if timeframe:
                sql += " AND timeframe = ?"
                params.append(timeframe.strip().lower())
            sql += " ORDER BY candle_ts_ms ASC LIMIT ?"
            params.append(max(1, min(500, int(limit))))
            pending = conn.execute(sql, params).fetchall()

            to_learn: List[Dict[str, Any]] = []
            now_str = utc_now_str()

            for row in pending:
                sym = str(row["symbol"])
                tf = str(row["timeframe"])
                side = str(row["side"]).upper()
                ts_ms = int(row["candle_ts_ms"])
                horizon = int(row["horizon_candles"] or 6)
                ep = float(row["entry_price"])
                sl = float(row["sl_price"])
                tp = float(row["tp_price"])

                candles = conn.execute(
                    """
                    SELECT timestamp, high, low, close
                    FROM ohlcv_candles
                    WHERE symbol = ? AND timeframe = ? AND timestamp > ?
                    ORDER BY timestamp ASC
                    LIMIT ?
                    """,
                    (sym, tf, ts_ms, horizon),
                ).fetchall()

                if not candles:
                    continue

                outcome = ""
                sim_pnl_pct = 0.0
                bars_used = 0
                for idx, c in enumerate(candles, start=1):
                    bars_used = idx
                    hi = float(c["high"])
                    lo = float(c["low"])
                    if side == "BUY":
                        hit_sl = lo <= sl
                        hit_tp = hi >= tp
                        # Conservador: se ambos ocorrerem na mesma barra, assume SL
                        if hit_sl:
                            outcome = "SAVED_LOSS"
                            sim_pnl_pct = ((sl - ep) / ep) * 100.0
                            break
                        if hit_tp:
                            outcome = "MISSED_WIN"
                            sim_pnl_pct = ((tp - ep) / ep) * 100.0
                            break
                    else:
                        hit_sl = hi >= sl
                        hit_tp = lo <= tp
                        if hit_sl:
                            outcome = "SAVED_LOSS"
                            sim_pnl_pct = ((ep - sl) / ep) * 100.0
                            break
                        if hit_tp:
                            outcome = "MISSED_WIN"
                            sim_pnl_pct = ((ep - tp) / ep) * 100.0
                            break

                if not outcome:
                    if len(candles) < horizon:
                        continue  # Ainda dentro da janela de observação
                    last_c = float(candles[-1]["close"])
                    sim_pnl_pct = (((last_c - ep) / ep) if side == "BUY" else ((ep - last_c) / ep)) * 100.0
                    outcome = "NEUTRAL_HOLD"

                conn.execute(
                    """
                    UPDATE ai_counterfactual_outcomes
                    SET status = 'RESOLVED', outcome = ?, simulated_pnl_pct = ?,
                        resolved_at = ?, bars_evaluated = ?
                    WHERE id = ?
                    """,
                    (outcome, round(sim_pnl_pct, 3), now_str, bars_used, int(row["id"])),
                )
                resolved_count += 1
                if outcome == "SAVED_LOSS":
                    saved_losses += 1
                elif outcome == "MISSED_WIN":
                    missed_wins += 1
                else:
                    neutral_holds += 1

                if feed_adaptive_memory and outcome in ("SAVED_LOSS", "MISSED_WIN"):
                    try:
                        m_snap = json.loads(row["macro_json"] or "{}")
                    except Exception:
                        m_snap = {}
                    # Peso suavizado (0.35× de um trade real) para acelerar aprendizado sem sobrepor trades reais
                    to_learn.append({
                        "symbol": sym,
                        "category": str(row["category"]),
                        "side": side,
                        "pnl_usd": round((sim_pnl_pct / 100.0) * 10.0, 2),
                        "pnl_pct": round(sim_pnl_pct * 0.35, 3),
                        "macro_snapshot": m_snap,
                        "reason": f"CONTRAFACTUAL_{outcome}({row['block_source']})",
                    })

        if feed_adaptive_memory and to_learn:
            try:
                from core.intelligence.adaptive_memory import AdaptiveExperienceEngine

                eng = AdaptiveExperienceEngine(db_path=self.db_path)
                for item in to_learn:
                    eng.record_trade_outcome(**item)
            except Exception as err:
                logger.debug(f"[CONTRAFACTUAL] Falha ao alimentar AdaptiveExperienceEngine: {err}")

        return {
            "resolved": resolved_count,
            "saved_losses": saved_losses,
            "missed_wins": missed_wins,
            "neutral_holds": neutral_holds,
        }

    def get_summary(self, limit_recent: int = 10) -> Dict[str, Any]:
        """Retorna painel de eficácia dos filtros da IA (livramentos vs oportunidades perdidas)."""
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'PENDING' THEN 1 ELSE 0 END) AS pending,
                    SUM(CASE WHEN outcome = 'SAVED_LOSS' THEN 1 ELSE 0 END) AS saved_losses,
                    SUM(CASE WHEN outcome = 'MISSED_WIN' THEN 1 ELSE 0 END) AS missed_wins,
                    SUM(CASE WHEN outcome = 'NEUTRAL_HOLD' THEN 1 ELSE 0 END) AS neutral_holds
                FROM ai_counterfactual_outcomes
                """
            ).fetchone()
            by_src = conn.execute(
                """
                SELECT
                    block_source,
                    COUNT(*) AS n,
                    SUM(CASE WHEN outcome = 'SAVED_LOSS' THEN 1 ELSE 0 END) AS saved,
                    SUM(CASE WHEN outcome = 'MISSED_WIN' THEN 1 ELSE 0 END) AS missed
                FROM ai_counterfactual_outcomes
                WHERE status = 'RESOLVED'
                GROUP BY block_source
                ORDER BY n DESC
                """
            ).fetchall()
            recent = conn.execute(
                """
                SELECT id, created_at, symbol, timeframe, side, block_source, block_reason,
                       world_regime, status, outcome, simulated_pnl_pct
                FROM ai_counterfactual_outcomes
                ORDER BY id DESC LIMIT ?
                """,
                (max(1, min(50, int(limit_recent))),),
            ).fetchall()

        saved = int(agg["saved_losses"] or 0) if agg else 0
        missed = int(agg["missed_wins"] or 0) if agg else 0
        decided = saved + missed
        filter_precision = round((saved / decided) * 100.0, 1) if decided > 0 else 0.0

        sources_list = []
        for r in by_src:
            s_v = int(r["saved"] or 0)
            m_v = int(r["missed"] or 0)
            sources_list.append({
                "block_source": str(r["block_source"]),
                "resolved": int(r["n"] or 0),
                "saved_losses": s_v,
                "missed_wins": m_v,
                "filter_precision_pct": round((s_v / (s_v + m_v)) * 100.0, 1) if (s_v + m_v) > 0 else 0.0,
            })

        return {
            "total_recorded": int(agg["total"] or 0) if agg else 0,
            "pending": int(agg["pending"] or 0) if agg else 0,
            "saved_losses": saved,
            "missed_wins": missed,
            "neutral_holds": int(agg["neutral_holds"] or 0) if agg else 0,
            "filter_precision_pct": filter_precision,
            "by_block_source": sources_list,
            "recent": [dict(r) for r in recent],
        }
