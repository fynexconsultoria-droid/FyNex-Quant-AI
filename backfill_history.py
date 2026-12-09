"""
Backfill Incremental e Retomável de Histórico OHLCV (FyNex Quant AI — Fase 1)
=============================================================================
Expande a base `ohlcv_candles` (e opcionalmente exporta Parquet compactado)
baixando blocos de datas via MetaTrader 5 (`copy_rates_range`) com:
- Checkpoint persistente em `account_settings` (`backfill_cursor:<symbol>:<tf>`)
- Validação de integridade (`validate_candle_series`) antes do UPSERT
- Respeito ao orçamento de disco e memória (processamento em blocos por ativo)

Uso:
    python backfill_history.py --symbols XAU/USD US500/USD OIL/USD EUR/USD --timeframes 4h 1h
    python backfill_history.py --symbols EUR/USD GBP/USD USD/JPY --timeframes 4h --years 8
    python backfill_history.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from core.data.expansion_repo import validate_candle_series
from core.database import TradingDatabase, timeframe_to_ms
from core.logging_setup import DEFAULT_DB_PATH, logger
from core.mt5.market import fetch_mt5_history_range_df

DEFAULT_PRIORITY_SYMBOLS: List[str] = [
    "XAU/USD",
    "US500/USD",
    "US100/USD",
    "OIL/USD",
    "BTC/USDT",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/BRL",
    "USD/CHF",
    "DE40/USD",
    "JP225/USD",
    "IBOV/BRL",
    "NVDA/USD",
    "AAPL/USD",
    "MSFT/USD",
    "AMZN/USD",
    "GOOGL/USD",
    "TSLA/USD",
]

DEFAULT_YEARS_BY_TF: Dict[str, int] = {
    "1d": 10,
    "4h": 8,
    "1h": 5,
    "15m": 2,
}

DEFAULT_CHUNK_DAYS_BY_TF: Dict[str, int] = {
    "1d": 730,
    "4h": 365,
    "1h": 120,
    "15m": 45,
}


def _checkpoint_key(symbol: str, timeframe: str) -> str:
    return f"backfill_cursor:{symbol}:{timeframe}"


def backfill_symbol_timeframe(
    db: TradingDatabase,
    symbol: str,
    timeframe: str,
    *,
    years: Optional[int] = None,
    chunk_days: Optional[int] = None,
    reset_checkpoint: bool = False,
    dry_run: bool = False,
    fetcher: Callable[..., Any] = fetch_mt5_history_range_df,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Executa backfill incremental em blocos cronológicos reversos/progressivos com checkpoint.
    Retorna estatísticas do processo (blocos, linhas salvas, inválidas e lacunas).
    """
    tf = str(timeframe).strip().lower()
    step_ms = timeframe_to_ms(tf)
    target_years = int(years if years is not None else DEFAULT_YEARS_BY_TF.get(tf, 5))
    c_days = int(chunk_days if chunk_days is not None else DEFAULT_CHUNK_DAYS_BY_TF.get(tf, 180))

    end_dt = (now_utc or datetime.now(timezone.utc)).replace(microsecond=0)
    # Exclui o candle ainda aberto subtraindo 1 passo completo
    end_dt = end_dt - timedelta(milliseconds=step_ms)
    start_dt = end_dt - timedelta(days=365 * max(1, target_years))

    cp_key = _checkpoint_key(symbol, tf)
    cursor_dt = start_dt
    if not reset_checkpoint:
        saved_cp = db.get_account_setting(cp_key, "")
        if saved_cp:
            try:
                parsed = datetime.fromisoformat(saved_cp.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                if parsed > cursor_dt:
                    cursor_dt = parsed
            except ValueError:
                pass

    summary: Dict[str, Any] = {
        "symbol": symbol,
        "timeframe": tf,
        "start_utc": cursor_dt.isoformat(),
        "end_utc": end_dt.isoformat(),
        "chunks": 0,
        "rows_fetched": 0,
        "rows_saved": 0,
        "dropped_invalid": 0,
        "gaps_detected": 0,
        "dry_run": bool(dry_run),
    }

    if cursor_dt >= end_dt:
        summary["status"] = "up_to_date"
        return summary

    cur = cursor_dt
    while cur < end_dt:
        nxt = min(end_dt, cur + timedelta(days=max(1, c_days)))
        summary["chunks"] += 1
        if not dry_run:
            df_chunk = fetcher(symbol, tf, cur, nxt)
            if df_chunk is not None and not df_chunk.empty:
                clean_df, qstats = validate_candle_series(df_chunk, expected_step_ms=step_ms)
                summary["rows_fetched"] += int(qstats["input_rows"])
                summary["dropped_invalid"] += int(qstats["dropped_invalid"])
                summary["gaps_detected"] += int(qstats["gaps_detected"])
                if not clean_df.empty:
                    saved = db.save_candles(symbol, tf, clean_df, drop_last_open=False)
                    summary["rows_saved"] += int(saved)
            db.set_account_setting(cp_key, nxt.isoformat())
        cur = nxt

    summary["status"] = "ok"
    return summary


def export_candles_to_parquet(
    db: TradingDatabase,
    symbol: str,
    timeframe: str,
    output_dir: str = "data/parquet",
) -> Optional[str]:
    """Exporta série OHLCV para Parquet compactado (ZSTD/Snappy) se `pyarrow` estiver instalado."""
    df = db.get_recent_candles(symbol, timeframe, limit=250000, include_spread=True)
    if df is None or df.empty:
        return None
    os.makedirs(output_dir, exist_ok=True)
    safe_sym = symbol.replace("/", "_").replace(":", "_")
    out_path = os.path.join(output_dir, f"{safe_sym}_{timeframe}.parquet")
    df.to_parquet(out_path, index=False, compression="snappy")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill incremental de histórico OHLCV — FyNex Quant AI")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_PRIORITY_SYMBOLS)
    parser.add_argument("--timeframes", nargs="+", default=["4h", "1d"])
    parser.add_argument("--years", type=int, default=None, help="Sobrescreve anos de histórico para todos os timeframes")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--reset-checkpoint", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--export-parquet", action="store_true")
    parser.add_argument("--parquet-dir", default="data/parquet")
    args = parser.parse_args()

    db = TradingDatabase(db_path=args.db_path)
    report: List[Dict[str, Any]] = []
    for sym in args.symbols:
        for tf in args.timeframes:
            res = backfill_symbol_timeframe(
                db,
                sym,
                tf,
                years=args.years,
                reset_checkpoint=args.reset_checkpoint,
                dry_run=args.dry_run,
            )
            if args.export_parquet and not args.dry_run:
                try:
                    res["parquet_path"] = export_candles_to_parquet(db, sym, tf, output_dir=args.parquet_dir)
                except Exception as exc:
                    res["parquet_error"] = str(exc)
            logger.info(f"[BACKFILL] {sym} {tf}: {res['status']} | +{res['rows_saved']} candles")
            report.append(res)

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
