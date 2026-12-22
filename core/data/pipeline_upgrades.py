"""
Pipeline Avançado de Banco de Dados e Coleta de Dados (FyNex Quant AI)
======================================================================
Implementa as 5 melhorias estruturais de dados e resiliência:
  1. `sync_mt5_candles_incremental` — Coleta incremental de candles fechados
     diretamente da Exness MT5 (`source='exness_mt5'`), eliminando divergência Yahoo vs. corretora.
  2. `sync_feature_store_and_labels` — Popula `feature_store` e `labels` (Triple Barrier)
     de forma incremental e versionada (sem data leakage).
  3. `get_hourly_spread_profile` — Perfil estatístico de spread real da Exness por
     `(ativo × hora UTC)` a partir de `spread_ticks_agg` (coleta a cada 15 min).
  4. `audit_and_heal_data_quality` — Auditoria automática de frescor, lacunas e anomalias
     em `ohlcv_candles`, com backfill automático via MT5 quando conectado.
  5. `sync_cloud_backup_and_retention` — Cópia automática do backup compactado `.db.gz`
     para pasta em nuvem (OneDrive / Google Drive) + retenção segura de tabelas de alta frequência.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from core.database import TradingDatabase, timeframe_to_ms
from core.infra.sqlite import ensure_column, sqlite_connection
from core.infra.utils import utc_now_str
from core.logging_setup import BASE_DIR, DEFAULT_DB_PATH, logger
from strategy_config import get_strategy_profile

MT5_CORE_SYNC_SYMBOLS: Tuple[str, ...] = (
    "BTC/USDT",
    "XAU/USD",
    "XAG/USD",
    "COPPER/USD",
    "OIL/USD",
    "US500/USD",
    "US100/USD",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "AAPL/USD",
    "NVDA/USD",
    "MSFT/USD",
    "JPM/USD",
    "KO/USD",
    "PYPL/USD",
    "BA/USD",
)

FEATURE_STORE_SYMBOLS: Tuple[str, ...] = (
    "BTC/USDT",
    "XAU/USD",
    "COPPER/USD",
    "OIL/USD",
    "US500/USD",
    "US100/USD",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
)

FEATURE_VERSION = "v5_causal_40"
LABEL_VERSION = "tb_atr_v2"
CLOUD_BACKUP_RETENTION = 14
HIGH_FREQ_RETENTION_DAYS = 180


def _ensure_ohlcv_source_column(db_path: str) -> None:
    try:
        with sqlite_connection(db_path, timeout=10.0, write_immediate=True) as conn:
            ensure_column(conn, "ohlcv_candles", "source", "TEXT DEFAULT 'external'")
    except Exception:
        pass


# =====================================================================
# 1. Coleta Incremental Direta da Exness MT5
# =====================================================================

def sync_mt5_candles_incremental(
    *,
    db_path: str = DEFAULT_DB_PATH,
    symbols: Sequence[str] = MT5_CORE_SYNC_SYMBOLS,
    timeframes: Sequence[str] = ("4h", "1d"),
    target_candles: int = 120,
) -> Dict[str, Any]:
    """
    Puxa candles fechados diretamente do terminal MetaTrader 5 da Exness
    e atualiza `ohlcv_candles` marcando `source = 'exness_mt5'`.
    """
    summary: Dict[str, Any] = {
        "mt5_connected": False,
        "symbols_synced": 0,
        "candles_saved": 0,
        "errors": [],
    }
    try:
        from core import mt5 as mt5_broker

        health = mt5_broker.get_mt5_health()
        if not health.get("connected"):
            return summary
        summary["mt5_connected"] = True
    except Exception as exc:
        summary["errors"].append(f"mt5_check: {exc}")
        return summary

    _ensure_ohlcv_source_column(db_path)
    db = TradingDatabase(db_path=db_path)

    for sym in symbols:
        sym_saved_any = False
        for tf in timeframes:
            try:
                df = mt5_broker.fetch_mt5_history_df(sym, timeframe=tf, target_candles=int(target_candles))
                if df is None or getattr(df, "empty", True) or len(df) < 2:
                    continue
                saved = db.save_candles(sym, tf, df, drop_last_open=True)
                if saved > 0:
                    sym_saved_any = True
                    summary["candles_saved"] += int(saved)
                    # Marca origem dos candles recentes vindos direto da Exness MT5
                    try:
                        ts_col = df["timestamp"].iloc[:-1]
                        if len(ts_col) > 0:
                            min_ts = int(pd.Timestamp(ts_col.iloc[0]).timestamp() * 1000)
                            if tf == "1d":
                                dt_min = datetime.fromtimestamp(min_ts / 1000, tz=timezone.utc).replace(
                                    hour=0, minute=0, second=0, microsecond=0
                                )
                                min_ts = int(dt_min.timestamp() * 1000)
                            with sqlite_connection(db_path, timeout=10.0, write_immediate=True) as conn:
                                conn.execute(
                                    """
                                    UPDATE ohlcv_candles
                                    SET source = 'exness_mt5'
                                    WHERE symbol = ? AND timeframe = ? AND timestamp >= ?
                                    """,
                                    (sym, tf, min_ts),
                                )
                    except Exception:
                        pass
            except Exception as exc:
                summary["errors"].append(f"{sym}/{tf}: {str(exc)[:80]}")
        if sym_saved_any:
            summary["symbols_synced"] += 1

    return summary


# =====================================================================
# 2. População Incremental de `feature_store` e `labels`
# =====================================================================

def _ts_to_ms(raw: Any) -> Optional[int]:
    if isinstance(raw, pd.Timestamp):
        if pd.isna(raw):
            return None
        return int(raw.timestamp() * 1000)
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    try:
        v = int(raw)
        return v * 1000 if 0 < v < 100_000_000_000 else v
    except Exception:
        return None


def sync_feature_store_and_labels(
    *,
    db_path: str = DEFAULT_DB_PATH,
    symbols: Sequence[str] = FEATURE_STORE_SYMBOLS,
    timeframes: Sequence[str] = ("4h",),
    lookback_candles: int = 600,
    max_new_per_series: int = 250,
) -> Dict[str, Any]:
    """
    Calcula e grava incrementalmente features causais em `feature_store`
    e rótulos Triple Barrier resolvidos em `labels`.
    """
    from core.ml.features import build_features
    from core.ml.labeling import create_target_for_profile

    db = TradingDatabase(db_path=db_path)
    now_str = utc_now_str()
    result: Dict[str, Any] = {
        "series_processed": 0,
        "features_upserted": 0,
        "labels_upserted": 0,
        "errors": [],
    }

    for sym in symbols:
        for tf in timeframes:
            try:
                df = db.get_recent_candles(sym, tf, limit=int(lookback_candles))
                if df is None or df.empty or len(df) < 120:
                    continue

                feat_df, feat_cols = build_features(df)
                if feat_df is None or feat_df.empty or not feat_cols:
                    continue

                profile = get_strategy_profile(tf)
                labeled_df = create_target_for_profile(feat_df.copy(), profile)

                with sqlite_connection(db_path, timeout=10.0, readonly=True) as conn:
                    last_f_row = conn.execute(
                        "SELECT MAX(timestamp) FROM feature_store WHERE symbol = ? AND timeframe = ? AND feature_version = ?",
                        (sym, tf, FEATURE_VERSION),
                    ).fetchone()
                    last_l_row = conn.execute(
                        "SELECT MAX(timestamp) FROM labels WHERE symbol = ? AND timeframe = ? AND profile_key = ? AND label_version = ?",
                        (sym, tf, tf, LABEL_VERSION),
                    ).fetchone()
                last_f_ts = int(last_f_row[0] or 0) if last_f_row and last_f_row[0] is not None else 0
                last_l_ts = int(last_l_row[0] or 0) if last_l_row and last_l_row[0] is not None else 0

                feat_rows: List[Tuple[Any, ...]] = []
                tail_feat = feat_df.tail(int(max_new_per_series))
                for _, row in tail_feat.iterrows():
                    ts_ms = _ts_to_ms(row.get("timestamp"))
                    if ts_ms is None or ts_ms <= last_f_ts:
                        continue
                    f_dict: Dict[str, float] = {}
                    for col in feat_cols:
                        val = row.get(col)
                        try:
                            fv = float(val)
                            if math.isfinite(fv):
                                f_dict[col] = round(fv, 6)
                        except (TypeError, ValueError):
                            continue
                    if not f_dict:
                        continue
                    feat_rows.append(
                        (sym, tf, ts_ms, FEATURE_VERSION, json.dumps(f_dict, separators=(",", ":")), now_str)
                    )

                label_rows: List[Tuple[Any, ...]] = []
                tgt_col = (
                    "Target"
                    if (labeled_df is not None and "Target" in labeled_df.columns)
                    else ("target" if (labeled_df is not None and "target" in labeled_df.columns) else None)
                )
                if labeled_df is not None and not labeled_df.empty and tgt_col is not None:
                    tail_lbl = labeled_df.dropna(subset=[tgt_col]).tail(int(max_new_per_series))
                    for _, row in tail_lbl.iterrows():
                        ts_ms = _ts_to_ms(row.get("timestamp"))
                        if ts_ms is None or ts_ms <= last_l_ts:
                            continue
                        try:
                            tgt = int(round(float(row[tgt_col])))
                        except (TypeError, ValueError):
                            continue
                        b_ret = row.get("barrier_ret") if "barrier_ret" in row else row.get("future_return")
                        b_bars = row.get("barrier_bars") if "barrier_bars" in row else profile.horizon_candles
                        try:
                            b_ret_f = round(float(b_ret), 6) if b_ret is not None and math.isfinite(float(b_ret)) else None
                        except (TypeError, ValueError):
                            b_ret_f = None
                        try:
                            b_bars_i = int(b_bars) if b_bars is not None else int(profile.horizon_candles)
                        except (TypeError, ValueError):
                            b_bars_i = int(profile.horizon_candles)
                        label_rows.append(
                            (sym, tf, ts_ms, tf, LABEL_VERSION, tgt, b_ret_f, b_bars_i, now_str)
                        )

                if feat_rows or label_rows:
                    with sqlite_connection(db_path, timeout=12.0, write_immediate=True) as conn:
                        if feat_rows:
                            conn.executemany(
                                """
                                INSERT OR REPLACE INTO feature_store
                                    (symbol, timeframe, timestamp, feature_version, features_json, created_at)
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                feat_rows,
                            )
                        if label_rows:
                            conn.executemany(
                                """
                                INSERT OR REPLACE INTO labels
                                    (symbol, timeframe, timestamp, profile_key, label_version, target, barrier_ret, barrier_bars, created_at)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                label_rows,
                            )
                    result["features_upserted"] += len(feat_rows)
                    result["labels_upserted"] += len(label_rows)
                result["series_processed"] += 1
            except Exception as exc:
                result["errors"].append(f"{sym}/{tf}: {str(exc)[:80]}")

    return result


# =====================================================================
# 3. Mapa de Spread & Liquidez da Exness por Horário
# =====================================================================

def get_hourly_spread_profile(
    symbol: str,
    *,
    hour_utc: Optional[int] = None,
    db_path: str = DEFAULT_DB_PATH,
    lookback_days: int = 30,
) -> Dict[str, Any]:
    """
    Analisa `spread_ticks_agg` para um ativo e retorna:
      - `global_avg_spread`: spread médio geral do ativo;
      - `hour_avg_spread`, `hour_p90_spread`, `hour_samples` para a hora UTC solicitada;
      - `is_expensive_hour`: True se o spread naquela hora for >= 1.6x a média global (com >= 3 amostras);
      - `by_hour`: mapa `{0..23: avg_spread}`.
    """
    sym = str(symbol or "").strip().upper()
    target_h = int(datetime.now(timezone.utc).hour if hour_utc is None else hour_utc) % 24
    cutoff_ms = int((datetime.now(timezone.utc) - timedelta(days=max(1, int(lookback_days)))).timestamp() * 1000)

    by_hour_vals: Dict[int, List[float]] = {}
    all_vals: List[float] = []
    try:
        with sqlite_connection(db_path, timeout=5.0, readonly=True) as conn:
            rows = conn.execute(
                """
                SELECT timestamp, avg_spread
                FROM spread_ticks_agg
                WHERE symbol = ? AND timestamp >= ? AND avg_spread > 0
                """,
                (sym, cutoff_ms),
            ).fetchall()
        for r in rows:
            ts_ms = int(r[0] or 0)
            sp = float(r[1] or 0.0)
            if ts_ms <= 0 or not math.isfinite(sp) or sp <= 0:
                continue
            h = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).hour
            by_hour_vals.setdefault(h, []).append(sp)
            all_vals.append(sp)
    except Exception:
        pass

    global_avg = statistics.mean(all_vals) if all_vals else 0.0
    h_vals = sorted(by_hour_vals.get(target_h, []))
    h_avg = statistics.mean(h_vals) if h_vals else 0.0
    h_p90 = h_vals[int(round(0.9 * (len(h_vals) - 1)))] if h_vals else 0.0
    ratio = (h_avg / global_avg) if (global_avg > 0 and h_avg > 0) else 1.0
    expensive = bool(len(h_vals) >= 3 and global_avg > 0 and ratio >= 1.6)

    return {
        "symbol": sym,
        "hour_utc": target_h,
        "total_samples": len(all_vals),
        "global_avg_spread": round(global_avg, 6),
        "hour_samples": len(h_vals),
        "hour_avg_spread": round(h_avg, 6),
        "hour_p90_spread": round(h_p90, 6),
        "hour_vs_global_ratio": round(ratio, 3),
        "is_expensive_hour": expensive,
        "by_hour": {h: round(statistics.mean(vs), 6) for h, vs in sorted(by_hour_vals.items())},
    }


# =====================================================================
# 4. Auditor de Qualidade de Dados & Backfill Automático
# =====================================================================

def audit_and_heal_data_quality(
    *,
    db_path: str = DEFAULT_DB_PATH,
    symbols: Sequence[str] = FEATURE_STORE_SYMBOLS,
    timeframe: str = "4h",
    auto_heal: bool = True,
) -> Dict[str, Any]:
    """
    Verifica frescor, lacunas temporais e anomalias OHLCV em `ohlcv_candles`.
    Quando `auto_heal=True`, tenta corrigir séries atrasadas/com lacunas puxando do MT5.
    """
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    tf_ms = max(60_000, timeframe_to_ms(timeframe))
    stale_series: List[Dict[str, Any]] = []
    gap_series: List[Dict[str, Any]] = []
    anomalies: List[Dict[str, Any]] = []
    to_heal: List[str] = []

    with sqlite_connection(db_path, timeout=8.0, readonly=True) as conn:
        for sym in symbols:
            rows = conn.execute(
                """
                SELECT timestamp, open, high, low, close
                FROM ohlcv_candles
                WHERE symbol = ? AND timeframe = ?
                ORDER BY timestamp DESC
                LIMIT 100
                """,
                (sym, timeframe),
            ).fetchall()
            if not rows:
                stale_series.append({"symbol": sym, "age_hours": None, "reason": "sem_dados"})
                to_heal.append(sym)
                continue

            newest_ts = int(rows[0][0])
            age_hours = (now_ms - newest_ts) / 3_600_000.0
            is_crypto = sym.endswith("/USDT") or sym.endswith("/USDC")
            max_age_h = 18.0 if is_crypto else 96.0  # 96h tolera fim de semana + feriado curto
            if age_hours > max_age_h:
                stale_series.append({"symbol": sym, "age_hours": round(age_hours, 1), "reason": "desatualizado"})
                to_heal.append(sym)

            # Checa lacunas e saltos absurdos (outliers) nas últimas 100 velas
            ordered = list(reversed(rows))
            big_gaps = 0
            bad_rows = 0
            prev_ts = None
            prev_close = None
            # Forex/Stocks têm pausa normal de fim de semana (~52h); tolera até 72h antes de contar gap
            gap_threshold_ms = tf_ms * 3 if is_crypto else max(tf_ms * 4, 72 * 3_600_000)
            for ts, o, h, lo, c in ordered:
                if o <= 0 or h <= 0 or lo <= 0 or c <= 0 or h < lo:
                    bad_rows += 1
                if prev_ts is not None and (ts - prev_ts) > gap_threshold_ms:
                    big_gaps += 1
                if prev_close is not None and prev_close > 0 and c > 0:
                    jump = abs(c - prev_close) / prev_close
                    if jump > (0.45 if is_crypto else 0.30):
                        bad_rows += 1
                prev_ts = ts
                prev_close = c

            if big_gaps >= 2:
                gap_series.append({"symbol": sym, "gaps": big_gaps})
                if sym not in to_heal:
                    to_heal.append(sym)
            if bad_rows > 0:
                anomalies.append({"symbol": sym, "bad_rows": bad_rows})

    healed_candles = 0
    if auto_heal and to_heal:
        heal_res = sync_mt5_candles_incremental(
            db_path=db_path,
            symbols=to_heal,
            timeframes=(timeframe,),
            target_candles=180,
        )
        healed_candles = int(heal_res.get("candles_saved", 0))

    healthy = not stale_series and not anomalies
    return {
        "checked_at": utc_now_str(),
        "timeframe": timeframe,
        "symbols_checked": len(symbols),
        "healthy": healthy,
        "stale_series": stale_series,
        "gap_series": gap_series,
        "anomalies": anomalies,
        "healed_candles": healed_candles,
    }


# =====================================================================
# 5. Backup Offsite na Nuvem (OneDrive / Google Drive) + Retenção SQLite
# =====================================================================

def detect_cloud_backup_dir(override_dir: Optional[str] = None) -> Optional[str]:
    """Localiza pasta de sincronização em nuvem (env `FYNEX_CLOUD_BACKUP_DIR`, OneDrive ou Google Drive)."""
    env_dir = str(override_dir or os.environ.get("FYNEX_CLOUD_BACKUP_DIR") or "").strip()
    if env_dir:
        return env_dir
    home = Path.home()
    for folder_name in ("OneDrive", "OneDrive - Personal", "Google Drive", "Dropbox"):
        cand = home / folder_name
        if cand.exists() and cand.is_dir():
            return str(cand / "FyNex_Backups")
    return None


def sync_cloud_backup_and_retention(
    *,
    db_path: str = DEFAULT_DB_PATH,
    backups_dir: Optional[str] = None,
    cloud_dir: Optional[str] = None,
    retention_days: int = HIGH_FREQ_RETENTION_DAYS,
    cloud_keep: int = CLOUD_BACKUP_RETENTION,
) -> Dict[str, Any]:
    """
    1. Copia o backup compactado `.db.gz` mais recente para a pasta em nuvem (OneDrive/Google Drive)
       mantendo os últimos `cloud_keep` arquivos.
    2. Aplica retenção segura (> `retention_days` dias) apenas nas tabelas de telemetria
       de alta frequência (`news_sentiment`, `orderflow_metrics`, `spread_ticks_agg` e
       `telegram_outbox` já enviados), preservando 100% dos candles e trades.
    """
    bdir = Path(backups_dir or os.path.join(BASE_DIR, "backups"))
    out: Dict[str, Any] = {
        "cloud_dir": None,
        "cloud_copied": None,
        "cloud_removed": 0,
        "pruned_rows": {},
    }

    # 1. Cópia offsite para pasta sincronizada em nuvem
    target_cloud = detect_cloud_backup_dir(override_dir=cloud_dir)
    if target_cloud and bdir.exists():
        gz_files = sorted(bdir.glob("trading_data_*.db.gz"), key=lambda x: x.stat().st_mtime, reverse=True)
        if gz_files:
            latest_gz = gz_files[0]
            try:
                cpath = Path(target_cloud)
                cpath.mkdir(parents=True, exist_ok=True)
                dest = cpath / latest_gz.name
                out["cloud_dir"] = str(cpath)
                if (not dest.exists()) or (dest.stat().st_size != latest_gz.stat().st_size):
                    tmp_dest = cpath / (latest_gz.name + ".tmp")
                    shutil.copy2(latest_gz, tmp_dest)
                    os.replace(tmp_dest, dest)
                    out["cloud_copied"] = dest.name
                existing_cloud = sorted(
                    cpath.glob("trading_data_*.db.gz"),
                    key=lambda x: x.stat().st_mtime,
                    reverse=True,
                )
                for old_f in existing_cloud[max(1, int(cloud_keep)):]:
                    try:
                        old_f.unlink()
                        out["cloud_removed"] += 1
                    except OSError:
                        pass
            except Exception as exc:
                logger.warning("Aviso ao copiar backup para nuvem (%s): %s", target_cloud, exc)

    # 2. Retenção inteligente nas tabelas de alta frequência (preserva candles e trades!)
    if db_path and os.path.exists(db_path):
        cutoff_ms = int((datetime.now(timezone.utc) - timedelta(days=max(30, int(retention_days)))).timestamp() * 1000)
        outbox_cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite_connection(db_path, timeout=12.0, write_immediate=True) as conn:
                tables = {
                    r[0]
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "news_sentiment" in tables:
                    cur = conn.execute(
                        "DELETE FROM news_sentiment WHERE published_ts_ms > 0 AND published_ts_ms < ?",
                        (cutoff_ms,),
                    )
                    out["pruned_rows"]["news_sentiment"] = int(cur.rowcount or 0)
                if "orderflow_metrics" in tables:
                    cur = conn.execute(
                        "DELETE FROM orderflow_metrics WHERE timestamp_ms > 0 AND timestamp_ms < ?",
                        (cutoff_ms,),
                    )
                    out["pruned_rows"]["orderflow_metrics"] = int(cur.rowcount or 0)
                if "spread_ticks_agg" in tables:
                    cur = conn.execute(
                        "DELETE FROM spread_ticks_agg WHERE timestamp > 0 AND timestamp < ?",
                        (cutoff_ms,),
                    )
                    out["pruned_rows"]["spread_ticks_agg"] = int(cur.rowcount or 0)
                if "telegram_outbox" in tables:
                    cur = conn.execute(
                        "DELETE FROM telegram_outbox WHERE status IN ('SENT', 'DROPPED') AND created_at < ?",
                        (outbox_cutoff_iso,),
                    )
                    out["pruned_rows"]["telegram_outbox"] = int(cur.rowcount or 0)
        except Exception as exc:
            logger.warning("Aviso na retenção de tabelas SQLite: %s", exc)

    return out
