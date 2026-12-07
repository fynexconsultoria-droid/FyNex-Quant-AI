"""
Repositório de Expansão de Dados & Registro de Modelos (FyNex Quant AI — Fase 1)
================================================================================
Gerencia as tabelas analíticas e de governança introduzidas na Fase 1:
`spread_ticks_agg`, `news_sentiment`, `feature_store`, `labels`, `datasets` e `model_registry`,
além de rotina de manutenção semanal e validação de integridade de séries OHLCV.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.infra.utils import utc_now_str


def validate_candle_series(
    df: pd.DataFrame,
    *,
    expected_step_ms: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Filtra candles inválidos (NaN/Inf, preços <= 0, high < low, duplicatas) e reporta
    estatísticas de qualidade incluindo lacunas temporais maiores que 3x o passo esperado.
    """
    stats = {"input_rows": int(len(df)), "dropped_invalid": 0, "dropped_duplicates": 0, "gaps_detected": 0}
    if df is None or df.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "spread"]), stats

    work = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    if "spread" not in work.columns:
        work["spread"] = 0.0
    else:
        work["spread"] = pd.to_numeric(work["spread"], errors="coerce").fillna(0.0).clip(lower=0.0)

    valid_mask = (
        np.isfinite(work["open"])
        & np.isfinite(work["high"])
        & np.isfinite(work["low"])
        & np.isfinite(work["close"])
        & np.isfinite(work["volume"])
        & (work["open"] > 0.0)
        & (work["high"] > 0.0)
        & (work["low"] > 0.0)
        & (work["close"] > 0.0)
        & (work["high"] >= work["low"])
        & (work["high"] >= work[["open", "close"]].max(axis=1))
        & (work["low"] <= work[["open", "close"]].min(axis=1))
        & (work["volume"] >= 0.0)
    )
    stats["dropped_invalid"] = int((~valid_mask).sum())
    work = work.loc[valid_mask].copy()

    before_dedup = len(work)
    work = work.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    stats["dropped_duplicates"] = int(before_dedup - len(work))

    if expected_step_ms and expected_step_ms > 0 and len(work) >= 2:
        ts = work["timestamp"]
        if pd.api.types.is_datetime64_any_dtype(ts):
            ts_utc = pd.to_datetime(ts, utc=True)
            ts_ms = ((ts_utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).to_numpy(dtype=np.int64)
        else:
            ts_ms = pd.to_numeric(ts, errors="coerce").to_numpy(dtype=float)
        diffs = np.diff(ts_ms)
        stats["gaps_detected"] = int(np.sum(diffs > (expected_step_ms * 3)))

    return work, stats


class ExpansionRepoMixin:
    """Mixin de persistência para as tabelas da Fase 1 (spread, news, datasets, model_registry)."""

    def save_spread_agg(
        self,
        symbol: str,
        timeframe: str,
        timestamp_ms: int,
        avg_spread: float,
        max_spread: float,
        min_spread: float = 0.0,
        samples: int = 1,
    ) -> None:
        now = utc_now_str()
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            conn.execute(
                """
                INSERT INTO spread_ticks_agg
                (symbol, timeframe, timestamp, avg_spread, max_spread, min_spread, samples, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe, timestamp) DO UPDATE SET
                    avg_spread = excluded.avg_spread,
                    max_spread = MAX(spread_ticks_agg.max_spread, excluded.max_spread),
                    min_spread = CASE
                        WHEN spread_ticks_agg.min_spread <= 0 THEN excluded.min_spread
                        ELSE MIN(spread_ticks_agg.min_spread, excluded.min_spread)
                    END,
                    samples = spread_ticks_agg.samples + excluded.samples,
                    recorded_at = excluded.recorded_at
                """,
                (
                    str(symbol),
                    str(timeframe),
                    int(timestamp_ms),
                    float(max(0.0, avg_spread)),
                    float(max(0.0, max_spread)),
                    float(max(0.0, min_spread)),
                    max(1, int(samples)),
                    now,
                ),
            )
            conn.commit()

    def save_news_sentiment_batch(self, items: Sequence[Dict[str, Any]]) -> int:
        if not items:
            return 0
        now = utc_now_str()
        rows = []
        for it in items:
            title = str(it.get("title") or "").strip()
            source = str(it.get("source") or "rss").strip()
            if not title:
                continue
            rows.append(
                (
                    str(it.get("published_at") or now),
                    int(it.get("published_ts_ms") or 0),
                    source,
                    title,
                    str(it.get("category") or "macro"),
                    str(it.get("symbol") or "GLOBAL"),
                    float(it.get("sentiment_score") or 0.0),
                    str(it.get("sentiment_label") or "neutral"),
                    str(it.get("url") or ""),
                    now,
                )
            )
        if not rows:
            return 0
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            before = conn.total_changes
            conn.executemany(
                """
                INSERT INTO news_sentiment
                (published_at, published_ts_ms, source, title, category, symbol,
                 sentiment_score, sentiment_label, url, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, title, published_ts_ms) DO UPDATE SET
                    sentiment_score = excluded.sentiment_score,
                    sentiment_label = excluded.sentiment_label,
                    category = excluded.category
                """,
                rows,
            )
            conn.commit()
            return conn.total_changes - before

    def register_dataset(
        self,
        *,
        dataset_id: str,
        version: str,
        content_hash: str,
        timeframe: str,
        symbols: Sequence[str],
        start_ts_ms: int,
        end_ts_ms: int,
        row_count: int,
        feature_version: str = "v2",
        notes: str = "",
    ) -> None:
        now = utc_now_str()
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            conn.execute(
                """
                INSERT INTO datasets
                (dataset_id, version, content_hash, timeframe, symbols_json,
                 start_ts_ms, end_ts_ms, row_count, feature_version, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    row_count = excluded.row_count,
                    end_ts_ms = excluded.end_ts_ms,
                    notes = excluded.notes
                """,
                (
                    str(dataset_id),
                    str(version),
                    str(content_hash),
                    str(timeframe),
                    json.dumps(list(symbols)),
                    int(start_ts_ms),
                    int(end_ts_ms),
                    int(row_count),
                    str(feature_version),
                    str(notes),
                    now,
                ),
            )
            conn.commit()

    def register_model_entry(
        self,
        *,
        model_key: str,
        symbol: str,
        timeframe: str,
        version: int,
        architecture: str,
        metrics: Dict[str, Any],
        dataset_id: str = "",
        artifact_path: str = "",
        artifact_sha256: str = "",
        status: str = "candidate",
    ) -> None:
        now = utc_now_str()
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            conn.execute(
                """
                INSERT INTO model_registry
                (model_key, symbol, timeframe, version, architecture, dataset_id,
                 artifact_path, artifact_sha256, status, roc_auc, log_loss, brier_score,
                 profit_factor, pf_ci_low, deflated_sharpe, buy_signals, metrics_json,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_key, version) DO UPDATE SET
                    status = excluded.status,
                    roc_auc = excluded.roc_auc,
                    log_loss = excluded.log_loss,
                    brier_score = excluded.brier_score,
                    profit_factor = excluded.profit_factor,
                    pf_ci_low = excluded.pf_ci_low,
                    deflated_sharpe = excluded.deflated_sharpe,
                    buy_signals = excluded.buy_signals,
                    metrics_json = excluded.metrics_json,
                    updated_at = excluded.updated_at
                """,
                (
                    str(model_key),
                    str(symbol),
                    str(timeframe),
                    int(version),
                    str(architecture),
                    str(dataset_id),
                    str(artifact_path),
                    str(artifact_sha256),
                    str(status),
                    float(metrics.get("roc_auc", 0.5) or 0.5),
                    float(metrics.get("log_loss", 0.6931) or 0.6931),
                    float(metrics.get("brier_score", 0.25) or 0.25),
                    float(metrics.get("profit_factor", 0.0) or 0.0),
                    float(metrics.get("pf_ci_low", 0.0) or 0.0),
                    float(metrics.get("deflated_sharpe", 0.0) or 0.0),
                    int(metrics.get("buy_signals", 0) or 0),
                    json.dumps(metrics, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            conn.commit()

    def list_registered_models(
        self,
        *,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cur = conn.execute(
                f"""
                SELECT model_key, symbol, timeframe, version, architecture, dataset_id,
                       status, roc_auc, log_loss, brier_score, profit_factor, pf_ci_low,
                       deflated_sharpe, buy_signals, updated_at
                FROM model_registry
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def record_shadow_prediction(
        self,
        *,
        symbol: str,
        timeframe: str,
        candle_timestamp: int,
        entry_price: float,
        champion_prob_up: float,
        prob_lgbm: Optional[float],
        prob_seqnet: Optional[float],
        prob_ensemble: float,
        q10: Optional[float] = None,
        q50: Optional[float] = None,
        q90: Optional[float] = None,
        vol_pred: Optional[float] = None,
        regime: str = "normal",
        risk_multiplier: float = 1.0,
        would_enter: bool = False,
        threshold_used: float = 0.55,
        tp_pct: Optional[float] = None,
        sl_pct: Optional[float] = None,
        horizon_candles: Optional[int] = None,
    ) -> None:
        now = utc_now_str()
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            conn.execute(
                """
                INSERT INTO shadow_predictions
                (symbol, timeframe, candle_timestamp, recorded_at, entry_price, champion_prob_up,
                 prob_lgbm, prob_seqnet, prob_ensemble, q10, q50, q90, vol_pred,
                 regime, risk_multiplier, would_enter, threshold_used, tp_pct, sl_pct, horizon_candles)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe, candle_timestamp) DO UPDATE SET
                    recorded_at = excluded.recorded_at,
                    champion_prob_up = excluded.champion_prob_up,
                    prob_lgbm = excluded.prob_lgbm,
                    prob_seqnet = excluded.prob_seqnet,
                    prob_ensemble = excluded.prob_ensemble,
                    q10 = excluded.q10,
                    q50 = excluded.q50,
                    q90 = excluded.q90,
                    vol_pred = excluded.vol_pred,
                    regime = excluded.regime,
                    risk_multiplier = excluded.risk_multiplier,
                    would_enter = excluded.would_enter,
                    threshold_used = excluded.threshold_used,
                    tp_pct = COALESCE(excluded.tp_pct, shadow_predictions.tp_pct),
                    sl_pct = COALESCE(excluded.sl_pct, shadow_predictions.sl_pct),
                    horizon_candles = COALESCE(excluded.horizon_candles, shadow_predictions.horizon_candles)
                """,
                (
                    str(symbol),
                    str(timeframe),
                    int(candle_timestamp),
                    now,
                    float(entry_price),
                    float(champion_prob_up),
                    float(prob_lgbm) if prob_lgbm is not None else None,
                    float(prob_seqnet) if prob_seqnet is not None else None,
                    float(prob_ensemble),
                    float(q10) if q10 is not None else None,
                    float(q50) if q50 is not None else None,
                    float(q90) if q90 is not None else None,
                    float(vol_pred) if vol_pred is not None else None,
                    str(regime),
                    float(risk_multiplier),
                    1 if would_enter else 0,
                    float(threshold_used),
                    float(tp_pct) if tp_pct is not None else None,
                    float(sl_pct) if sl_pct is not None else None,
                    int(horizon_candles) if horizon_candles is not None else None,
                ),
            )
            conn.commit()

    def resolve_pending_shadow_predictions(
        self,
        symbol: str,
        timeframe: str,
        *,
        default_tp_pct: float = 0.015,
        default_sl_pct: float = 0.008,
        default_horizon: int = 12,
    ) -> int:
        """Resolve previsões shadow pendentes usando Triple Barrier sobre `ohlcv_candles` fechados."""
        now = utc_now_str()
        resolved_count = 0
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            pending = conn.execute(
                """
                SELECT id, candle_timestamp, entry_price, would_enter, tp_pct, sl_pct, horizon_candles
                FROM shadow_predictions
                WHERE symbol = ? AND timeframe = ? AND outcome IS NULL
                ORDER BY candle_timestamp ASC
                LIMIT 200
                """,
                (symbol, timeframe),
            ).fetchall()
            if not pending:
                return 0

            for row in pending:
                sid = int(row["id"])
                ts0 = int(row["candle_timestamp"])
                entry = float(row["entry_price"])
                would_enter = int(row["would_enter"] or 0)
                tp = float(row["tp_pct"] or default_tp_pct)
                sl = float(row["sl_pct"] or default_sl_pct)
                horizon = max(1, int(row["horizon_candles"] or default_horizon))
                if entry <= 0.0:
                    continue

                future = conn.execute(
                    """
                    SELECT high, low, close
                    FROM ohlcv_candles
                    WHERE symbol = ? AND timeframe = ? AND timestamp > ?
                    ORDER BY timestamp ASC
                    LIMIT ?
                    """,
                    (symbol, timeframe, ts0, horizon),
                ).fetchall()
                if not future:
                    continue

                tp_px = entry * (1.0 + tp)
                sl_px = entry * (1.0 - sl)
                outcome = None
                exit_px = float(future[-1]["close"])
                for bar in future:
                    hi = float(bar["high"])
                    lo = float(bar["low"])
                    hit_sl = lo <= sl_px
                    hit_tp = hi >= tp_px
                    if hit_sl and hit_tp:
                        outcome = "SL"
                        exit_px = sl_px
                        break
                    if hit_sl:
                        outcome = "SL"
                        exit_px = sl_px
                        break
                    if hit_tp:
                        outcome = "TP"
                        exit_px = tp_px
                        break

                if outcome is None:
                    if len(future) < horizon:
                        continue
                    outcome = "TIME"
                    exit_px = float(future[-1]["close"])

                actual_up = 1 if outcome == "TP" else 0
                is_correct = 1 if would_enter == actual_up else 0
                conn.execute(
                    """
                    UPDATE shadow_predictions
                    SET actual_close = ?, outcome = ?, is_correct = ?, resolved_at = ?
                    WHERE id = ?
                    """,
                    (exit_px, outcome, is_correct, now, sid),
                )
                resolved_count += 1
            if resolved_count > 0:
                conn.commit()
        return resolved_count

    def get_shadow_scoreboard(self, *, symbol: Optional[str] = None, timeframe: Optional[str] = None) -> Dict[str, Any]:
        """Retorna placar agregado Champion × Shadow v5 sobre previsões resolvidas."""
        clauses = ["outcome IS NOT NULL"]
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}"
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            r = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_resolved,
                    SUM(CASE WHEN would_enter = 1 THEN 1 ELSE 0 END) AS shadow_entries,
                    SUM(CASE WHEN would_enter = 1 AND outcome = 'TP' THEN 1 ELSE 0 END) AS shadow_tp,
                    SUM(CASE WHEN would_enter = 1 AND outcome = 'SL' THEN 1 ELSE 0 END) AS shadow_sl,
                    SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) AS shadow_correct,
                    AVG(prob_ensemble) AS avg_prob_ensemble,
                    AVG(champion_prob_up) AS avg_prob_champion
                FROM shadow_predictions
                {where}
                """,
                params,
            ).fetchone()
        total = int((r["total_resolved"] if r else 0) or 0)
        entries = int((r["shadow_entries"] if r else 0) or 0)
        tp = int((r["shadow_tp"] if r else 0) or 0)
        sl = int((r["shadow_sl"] if r else 0) or 0)
        correct = int((r["shadow_correct"] if r else 0) or 0)
        return {
            "total_resolved": total,
            "shadow_entries": entries,
            "shadow_tp": tp,
            "shadow_sl": sl,
            "shadow_win_rate": round(tp / entries, 4) if entries > 0 else 0.0,
            "shadow_accuracy": round(correct / total, 4) if total > 0 else 0.0,
            "avg_prob_ensemble": round(float(r["avg_prob_ensemble"] or 0.0), 4) if r and r["avg_prob_ensemble"] is not None else None,
            "avg_prob_champion": round(float(r["avg_prob_champion"] or 0.0), 4) if r and r["avg_prob_champion"] is not None else None,
        }

    def get_shadow_summary(self, *, symbol: Optional[str] = None, timeframe: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        clauses = []
        params: List[Any] = []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if timeframe:
            clauses.append("timeframe = ?")
            params.append(timeframe)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cur = conn.execute(
                f"""
                SELECT symbol, timeframe, candle_timestamp, recorded_at, entry_price,
                       champion_prob_up, prob_lgbm, prob_seqnet, prob_ensemble,
                       q10, q50, q90, vol_pred, regime, risk_multiplier, would_enter, threshold_used
                FROM shadow_predictions
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def record_security_event(
        self,
        *,
        channel: str,
        action: str,
        actor: str,
        allowed: bool = True,
        detail: str = "",
    ) -> None:
        now = utc_now_str()
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            conn.execute(
                """
                INSERT INTO security_audit_log (created_at, channel, action, actor, allowed, detail)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, str(channel)[:40], str(action)[:80], str(actor)[:80], 1 if allowed else 0, str(detail)[:400]),
            )
            conn.commit()

    def list_security_events(self, *, limit: int = 50, only_blocked: bool = False) -> List[Dict[str, Any]]:
        where = "WHERE allowed = 0" if only_blocked else ""
        with self._get_connection() as conn:  # type: ignore[attr-defined]
            cur = conn.execute(
                f"""
                SELECT id, created_at, channel, action, actor, allowed, detail
                FROM security_audit_log
                {where}
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def run_db_maintenance(self, *, vacuum: bool = False) -> Dict[str, Any]:
        """Executa `ANALYZE`, checkpoint WAL e opcionalmente `VACUUM`."""
        with self._get_connection(write_immediate=True) as conn:  # type: ignore[attr-defined]
            conn.execute("ANALYZE;")
            conn.commit()
        with self._get_connection(write_immediate=False) as conn:  # type: ignore[attr-defined]
            wal = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            if vacuum:
                conn.isolation_level = None
                conn.execute("VACUUM;")
        return {"analyzed": True, "vacuumed": bool(vacuum), "wal_checkpoint": list(wal) if wal else []}
