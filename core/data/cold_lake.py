"""
Camada Fria Analítica (Data Lake Local) — FyNex Quant AI
========================================================
Exporta e lê séries históricas `ohlcv_candles` (4h e 1d) em arquivos
particionados por `timeframe/symbol` fora do `trading_data.db`:
- Usa Apache Parquet (ZSTD) automaticamente quando `pyarrow` estiver instalado;
- Usa `.csv.gz` comprimido como fallback nativo sem dependências extras
  (5×–8× menor que SQLite e sem disputar lock com o robô ao vivo).
"""

from __future__ import annotations

import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from core.infra.sqlite import connect_sqlite
from core.logging_setup import BASE_DIR, DEFAULT_DB_PATH

DEFAULT_LAKE_DIR = os.path.join(BASE_DIR, "data_lake", "ohlcv")


def _has_parquet_engine() -> bool:
    return bool(importlib.util.find_spec("pyarrow")) or bool(importlib.util.find_spec("fastparquet"))


def _safe_symbol_filename(symbol: str) -> str:
    return str(symbol or "").strip().upper().replace("/", "_").replace(":", "_").replace(" ", "_")


def _load_manifest(manifest_path: Path) -> Dict[str, Any]:
    if manifest_path.exists():
        try:
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"format": "parquet" if _has_parquet_engine() else "csv.gz", "series": {}}


def export_ohlcv_to_cold_lake(
    *,
    db_path: str = DEFAULT_DB_PATH,
    lake_dir: str = DEFAULT_LAKE_DIR,
    timeframes: Tuple[str, ...] = ("4h", "1d"),
    force: bool = False,
) -> Dict[str, Any]:
    """
    Exporta incrementalmente todas as séries `ohlcv_candles` (4h/1d) do SQLite
    para a camada fria particionada (`data_lake/ohlcv/<tf>/<SYMBOL>.parquet|csv.gz`).
    Só reescreve uma partição quando a contagem de linhas ou último timestamp mudar.
    """
    use_parquet = _has_parquet_engine()
    fmt = "parquet" if use_parquet else "csv.gz"
    root = Path(lake_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    manifest = _load_manifest(manifest_path)
    manifest["format"] = fmt
    series_meta: Dict[str, Any] = manifest.setdefault("series", {})

    exported = 0
    skipped = 0
    total_rows = 0
    total_bytes = 0

    tf_list = tuple(str(t).strip().lower() for t in timeframes if str(t).strip())
    if not tf_list:
        return {"format": fmt, "exported": 0, "skipped": 0, "total_rows": 0, "total_size_mb": 0.0}

    placeholders = ",".join("?" for _ in tf_list)
    with connect_sqlite(db_path, timeout=20.0, readonly=True) as conn:
        pairs = conn.execute(
            f"""
            SELECT symbol, timeframe, COUNT(*) AS n_rows, MAX(timestamp) AS max_ts
            FROM ohlcv_candles
            WHERE timeframe IN ({placeholders})
            GROUP BY symbol, timeframe
            ORDER BY timeframe, symbol
            """,
            tf_list,
        ).fetchall()

        for row in pairs:
            sym = str(row["symbol"])
            tf = str(row["timeframe"])
            n_rows = int(row["n_rows"] or 0)
            max_ts = int(row["max_ts"] or 0)
            if n_rows <= 0:
                continue

            key = f"{sym}|{tf}"
            tf_dir = root / tf
            tf_dir.mkdir(parents=True, exist_ok=True)
            ext = ".parquet" if use_parquet else ".csv.gz"
            out_file = tf_dir / f"{_safe_symbol_filename(sym)}{ext}"

            prev = series_meta.get(key) or {}
            if (
                not force
                and out_file.exists()
                and prev.get("rows") == n_rows
                and prev.get("max_ts") == max_ts
                and prev.get("format") == fmt
            ):
                skipped += 1
                total_rows += n_rows
                total_bytes += out_file.stat().st_size
                continue

            df = pd.read_sql_query(
                """
                SELECT timestamp, open, high, low, close, volume
                FROM ohlcv_candles
                WHERE symbol = ? AND timeframe = ?
                ORDER BY timestamp ASC
                """,
                conn,
                params=(sym, tf),
            )
            if df.empty:
                continue

            if use_parquet:
                df.to_parquet(out_file, index=False, compression="zstd")
            else:
                df.to_csv(out_file, index=False, compression="gzip")

            fsize = out_file.stat().st_size
            series_meta[key] = {
                "symbol": sym,
                "timeframe": tf,
                "rows": n_rows,
                "max_ts": max_ts,
                "format": fmt,
                "file": str(out_file.relative_to(root)).replace("\\", "/"),
                "size_bytes": fsize,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
            exported += 1
            total_rows += n_rows
            total_bytes += fsize

    manifest["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    manifest["total_series"] = len(series_meta)
    manifest["total_rows"] = total_rows
    manifest["total_size_mb"] = round(total_bytes / (1024 * 1024), 2)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "lake_dir": str(root),
        "format": fmt,
        "exported": exported,
        "skipped": skipped,
        "total_series": len(series_meta),
        "total_rows": total_rows,
        "total_size_mb": manifest["total_size_mb"],
    }


def load_ohlcv_from_cold_lake(
    symbol: str,
    timeframe: str = "4h",
    *,
    lake_dir: str = DEFAULT_LAKE_DIR,
) -> pd.DataFrame:
    """Carrega uma série histórica OHLCV diretamente da camada fria (Parquet ou CSV.GZ)."""
    tf = str(timeframe or "4h").strip().lower()
    base = Path(lake_dir) / tf / _safe_symbol_filename(symbol)
    pq_file = base.with_suffix(".parquet")
    gz_file = Path(f"{base}.csv.gz")

    if pq_file.exists() and _has_parquet_engine():
        df = pd.read_parquet(pq_file)
    elif gz_file.exists():
        df = pd.read_csv(gz_file, compression="gzip")
    else:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
    return df


def get_cold_lake_stats(lake_dir: str = DEFAULT_LAKE_DIR) -> Dict[str, Any]:
    """Retorna estatísticas resumidas do Data Lake local."""
    root = Path(lake_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return {
            "ready": False,
            "lake_dir": str(root),
            "format": "parquet" if _has_parquet_engine() else "csv.gz",
            "total_series": 0,
            "total_rows": 0,
            "total_size_mb": 0.0,
        }
    m = _load_manifest(manifest_path)
    return {
        "ready": True,
        "lake_dir": str(root),
        "format": m.get("format", "csv.gz"),
        "total_series": int(m.get("total_series", len(m.get("series") or {}))),
        "total_rows": int(m.get("total_rows", 0)),
        "total_size_mb": float(m.get("total_size_mb", 0.0)),
        "updated_at": m.get("updated_at", ""),
        "sample_series": list((m.get("series") or {}).keys())[:10],
    }
