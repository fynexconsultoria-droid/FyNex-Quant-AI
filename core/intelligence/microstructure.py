"""
Motor de Microestrutura Real, Fluxo Institucional & Backfill Global (FyNex Quant AI — Fase 2)
=============================================================================================
Expande o banco de dados e a inteligência decisória com:
1. `orderflow_metrics`: Funding Rate, Open Interest e Long/Short Ratio de Cripto
   (Binance Futures API pública, sem API key) para evitar comprar em euforia alavancada.
2. `spread_ticks_agg`: telemetria histórica de spread real por ativo/horário na Exness MT5
   para detectar e evitar entradas em horários de spread aberto/ilíquido.
3. `sync_global_ohlcv_backfill`: completa a cobertura histórica `1d` e `4h` das bolsas
   globais (DAX, Nikkei, Ibovespa) e moedas (`AUD/USD`, `USD/BRL`, `USD/CHF`).
"""

from __future__ import annotations

import json
import math
import statistics
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from core.infra.sqlite import SQLiteStoreBase, ensure_wal_mode
from core.infra.utils import utc_now_str
from core.logging_setup import DEFAULT_DB_PATH, logger
from core.markets.catalog import MARKET_INSTRUMENTS

CRYPTO_ORDERFLOW_SYMBOLS: Tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT")
GLOBAL_EXPANSION_SYMBOLS: Tuple[str, ...] = (
    "DE40/USD",
    "JP225/USD",
    "IBOV/BRL",
    "AUD/USD",
    "USD/BRL",
    "USD/CHF",
)
SPREAD_TRACK_SYMBOLS: Tuple[str, ...] = (
    "BTC/USDT",
    "XAU/USD",
    "XAG/USD",
    "COPPER/USD",
    "US500/USD",
    "US100/USD",
    "OIL/USD",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/BRL",
    "AAPL/USD",
    "NVDA/USD",
    "MSFT/USD",
    "JPM/USD",
    "KO/USD",
)


def _fetch_json(url: str, timeout: float = 6.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "FyNexQuantAI/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if not (200 <= resp.status < 300):
            return None
        raw = resp.read(2_000_000)
        return json.loads(raw.decode("utf-8", errors="ignore") or "null")


class MicrostructureStore(SQLiteStoreBase):
    """Persiste e analisa Funding Rate, Open Interest, Long/Short Ratio e Spreads reais da corretora."""

    _schema_name = "microstructure_orderflow"
    _configure_pragmas = True

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        super().__init__(db_path=db_path)

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orderflow_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    funding_rate REAL NOT NULL DEFAULT 0.0,
                    open_interest REAL NOT NULL DEFAULT 0.0,
                    long_short_ratio REAL NOT NULL DEFAULT 1.0,
                    mark_price REAL NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL DEFAULT 'binance_futures',
                    recorded_at TEXT NOT NULL,
                    UNIQUE(symbol, timestamp_ms)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_orderflow_sym_ts
                ON orderflow_metrics(symbol, timestamp_ms DESC)
                """
            )

    def upsert_orderflow_rows(self, rows: List[Dict[str, Any]]) -> int:
        if not rows:
            return 0
        now_str = utc_now_str()
        batch: List[Tuple[Any, ...]] = []
        for r in rows:
            sym = str(r.get("symbol") or "").strip().upper()
            ts = int(r.get("timestamp_ms") or 0)
            if not sym or ts <= 0:
                continue
            fr = float(r.get("funding_rate") or 0.0)
            oi = float(r.get("open_interest") or 0.0)
            ls = float(r.get("long_short_ratio") or 1.0)
            mp = float(r.get("mark_price") or 0.0)
            if not all(math.isfinite(x) for x in (fr, oi, ls, mp)):
                continue
            batch.append((sym, ts, fr, oi, ls, mp, str(r.get("source") or "binance_futures"), now_str))
        if not batch:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO orderflow_metrics
                    (symbol, timestamp_ms, funding_rate, open_interest, long_short_ratio, mark_price, source, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timestamp_ms) DO UPDATE SET
                    funding_rate = excluded.funding_rate,
                    open_interest = CASE WHEN excluded.open_interest > 0 THEN excluded.open_interest ELSE orderflow_metrics.open_interest END,
                    long_short_ratio = CASE WHEN excluded.long_short_ratio > 0 THEN excluded.long_short_ratio ELSE orderflow_metrics.long_short_ratio END,
                    mark_price = CASE WHEN excluded.mark_price > 0 THEN excluded.mark_price ELSE orderflow_metrics.mark_price END,
                    recorded_at = excluded.recorded_at
                """,
                batch,
            )
        return len(batch)

    def sync_crypto_orderflow(
        self,
        symbols: Sequence[str] = CRYPTO_ORDERFLOW_SYMBOLS,
        *,
        limit_funding: int = 120,
        timeout: float = 6.0,
    ) -> Dict[str, int]:
        """Sincroniza Funding Rate histórico + Open Interest + Long/Short Ratio via Binance Futures (gratuita)."""
        results: Dict[str, int] = {}
        for sym in symbols:
            sym_u = sym.strip().upper()
            b_sym = sym_u.replace("/", "")
            rows_to_save: List[Dict[str, Any]] = []
            latest_oi = 0.0
            latest_ls = 1.0
            latest_mp = 0.0

            # 1. Open Interest atual
            try:
                oi_data = _fetch_json(f"https://fapi.binance.com/fapi/v1/openInterest?symbol={b_sym}", timeout=timeout)
                if isinstance(oi_data, dict):
                    latest_oi = float(oi_data.get("openInterest") or 0.0)
            except Exception:
                pass

            # 2. Global Long/Short Account Ratio (4h)
            try:
                ls_data = _fetch_json(
                    f"https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol={b_sym}&period=4h&limit=10",
                    timeout=timeout,
                )
                if isinstance(ls_data, list) and ls_data:
                    latest_ls = float(ls_data[-1].get("longShortRatio") or 1.0)
            except Exception:
                pass

            # 3. Premium Index (Funding ao vivo + Mark Price)
            try:
                pi = _fetch_json(f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={b_sym}", timeout=timeout)
                if isinstance(pi, dict):
                    latest_mp = float(pi.get("markPrice") or 0.0)
                    ts_now = int(pi.get("time") or int(datetime.now(timezone.utc).timestamp() * 1000))
                    # Arredonda para bucket de 4h para evitar spam
                    bucket_4h = (ts_now // (4 * 3600 * 1000)) * (4 * 3600 * 1000)
                    rows_to_save.append({
                        "symbol": sym_u,
                        "timestamp_ms": bucket_4h,
                        "funding_rate": float(pi.get("lastFundingRate") or 0.0),
                        "open_interest": latest_oi,
                        "long_short_ratio": latest_ls,
                        "mark_price": latest_mp,
                        "source": "binance_fapi_live",
                    })
            except Exception:
                pass

            # 4. Histórico recente de Funding Rate (8h cada -> 120 pts = ~40 dias!)
            try:
                fr_hist = _fetch_json(
                    f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={b_sym}&limit={max(10, min(500, int(limit_funding)))}",
                    timeout=timeout,
                )
                if isinstance(fr_hist, list):
                    for item in fr_hist:
                        rows_to_save.append({
                            "symbol": sym_u,
                            "timestamp_ms": int(item.get("fundingTime") or 0),
                            "funding_rate": float(item.get("fundingRate") or 0.0),
                            "open_interest": 0.0,
                            "long_short_ratio": 1.0,
                            "mark_price": float(item.get("markPrice") or 0.0),
                            "source": "binance_fapi_hist",
                        })
            except Exception as exc:
                logger.debug(f"[ORDERFLOW] Falha fundingRate {sym_u}: {exc}")

            results[sym_u] = self.upsert_orderflow_rows(rows_to_save)
        return results

    def record_spread_sample(
        self,
        *,
        symbol: str,
        spread_pct: float,
        timeframe: str = "4h",
        timestamp_ms: Optional[int] = None,
    ) -> bool:
        """Agrega amostra de spread real (%) no bucket de `timeframe` na tabela `spread_ticks_agg`."""
        from core.database import TradingDatabase

        sym_u = (symbol or "").strip().upper()
        sp = float(spread_pct or 0.0)
        if not sym_u or not (math.isfinite(sp) and sp >= 0.0):
            return False
        TradingDatabase(db_path=self.db_path)
        now_ms = int(timestamp_ms or int(datetime.now(timezone.utc).timestamp() * 1000))
        tf_clean = "1d" if str(timeframe).strip().lower() == "1d" else "4h"
        step = (24 if tf_clean == "1d" else 4) * 3600 * 1000
        bucket_ts = (now_ms // step) * step
        now_str = utc_now_str()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT avg_spread, max_spread, min_spread, samples FROM spread_ticks_agg "
                "WHERE symbol = ? AND timeframe = ? AND timestamp = ?",
                (sym_u, tf_clean, bucket_ts),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO spread_ticks_agg
                        (symbol, timeframe, timestamp, avg_spread, max_spread, min_spread, samples, recorded_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (sym_u, tf_clean, bucket_ts, round(sp, 6), round(sp, 6), round(sp, 6), now_str),
                )
            else:
                n = int(row["samples"] or 1)
                new_avg = ((float(row["avg_spread"]) * n) + sp) / (n + 1)
                new_max = max(float(row["max_spread"]), sp)
                new_min = min(float(row["min_spread"]), sp)
                conn.execute(
                    """
                    UPDATE spread_ticks_agg
                    SET avg_spread = ?, max_spread = ?, min_spread = ?, samples = ?, recorded_at = ?
                    WHERE symbol = ? AND timeframe = ? AND timestamp = ?
                    """,
                    (round(new_avg, 6), round(new_max, 6), round(new_min, 6), n + 1, now_str, sym_u, tf_clean, bucket_ts),
                )
        return True

    def sync_live_mt5_spreads(self, symbols: Sequence[str] = SPREAD_TRACK_SYMBOLS) -> Dict[str, float]:
        """Captura spread real atual (%) direto do terminal Exness MT5 conectado e grava em `spread_ticks_agg`."""
        captured: Dict[str, float] = {}
        try:
            from core import mt5 as mt5_broker

            summary = mt5_broker.get_mt5_account_summary()
            if not summary.get("connected"):
                return captured
            for sym in symbols:
                try:
                    tick = mt5_broker.fetch_mt5_ticker(sym)
                    if not tick:
                        continue
                    bid = float(tick.get("bid") or 0.0)
                    ask = float(tick.get("ask") or 0.0)
                    if bid > 0 and ask >= bid:
                        sp_pct = ((ask - bid) / ask) * 100.0
                        if self.record_spread_sample(symbol=sym, spread_pct=sp_pct, timeframe="4h"):
                            captured[sym] = round(sp_pct, 5)
                except Exception:
                    continue
        except Exception as exc:
            logger.debug(f"[SPREAD SYNC] MT5 indisponível para captura de spread: {exc}")
        return captured

    def evaluate_microstructure_risk(
        self,
        *,
        symbol: str,
        side: str,
        live_spread_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Avalia risco de microestrutura antes de abrir posição:
        - Funding Rate extremo / euforia alavancada (Cripto)
        - Long/Short Ratio lotado demais na mesma direção
        - Spread atual anômalo (> 2.2× mediana histórica em `spread_ticks_agg`)
        """
        sym_u = (symbol or "BTC/USDT").strip().upper()
        side_u = "SELL" if str(side or "BUY").strip().upper() == "SELL" else "BUY"
        conf_adj = 0.0
        size_mult = 1.0
        warnings: List[str] = []
        latest_fr: Optional[float] = None
        latest_ls: Optional[float] = None
        median_spread: Optional[float] = None

        with self._connect() as conn:
            of_row = conn.execute(
                "SELECT funding_rate, open_interest, long_short_ratio FROM orderflow_metrics "
                "WHERE symbol = ? ORDER BY timestamp_ms DESC LIMIT 1",
                (sym_u,),
            ).fetchone()
            if of_row:
                latest_fr = float(of_row["funding_rate"] or 0.0)
                latest_ls = float(of_row["long_short_ratio"] or 1.0)
                if side_u == "BUY" and latest_fr >= 0.0005:
                    conf_adj += 0.03
                    size_mult *= 0.80
                    warnings.append(f"Funding extremo positivo ({latest_fr * 100:+.3f}%) — euforia long")
                elif side_u == "SELL" and latest_fr <= -0.0005:
                    conf_adj += 0.03
                    size_mult *= 0.80
                    warnings.append(f"Funding extremo negativo ({latest_fr * 100:+.3f}%) — short lotado")
                if side_u == "BUY" and latest_ls >= 2.2:
                    conf_adj += 0.015
                    size_mult *= 0.90
                    warnings.append(f"Long/Short lotado ({latest_ls:.2f})")
                elif side_u == "SELL" and 0.0 < latest_ls <= 0.55:
                    conf_adj += 0.015
                    size_mult *= 0.90
                    warnings.append(f"Short crowding ({latest_ls:.2f})")

            tbl_sp = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='spread_ticks_agg'"
            ).fetchone()
            if tbl_sp:
                sp_rows = conn.execute(
                    "SELECT avg_spread FROM spread_ticks_agg WHERE symbol = ? ORDER BY timestamp DESC LIMIT 30",
                    (sym_u,),
                ).fetchall()
                vals = [float(r["avg_spread"]) for r in sp_rows if float(r["avg_spread"] or 0.0) > 0]
                if vals:
                    median_spread = float(statistics.median(vals))
                    if live_spread_pct is not None and live_spread_pct > (median_spread * 2.2) and live_spread_pct > 0.05:
                        conf_adj += 0.025
                        size_mult *= 0.80
                        warnings.append(
                            f"Spread atual ({live_spread_pct:.3f}%) > 2.2× mediana ({median_spread:.3f}%)"
                        )

        return {
            "symbol": sym_u,
            "side": side_u,
            "funding_rate": latest_fr,
            "long_short_ratio": latest_ls,
            "median_spread_pct": round(median_spread, 5) if median_spread is not None else None,
            "confidence_adj": round(min(0.06, conf_adj), 4),
            "size_multiplier": round(max(0.65, min(1.0, size_mult)), 3),
            "warnings": warnings,
        }

    def get_status(self) -> Dict[str, Any]:
        with self._connect() as conn:
            of_rows = conn.execute(
                """
                SELECT o.symbol, COUNT(*) AS cnt,
                       (SELECT funding_rate FROM orderflow_metrics o2 WHERE o2.symbol = o.symbol ORDER BY o2.timestamp_ms DESC LIMIT 1) AS latest_fr,
                       (SELECT open_interest FROM orderflow_metrics o2 WHERE o2.symbol = o.symbol AND o2.open_interest > 0 ORDER BY o2.timestamp_ms DESC LIMIT 1) AS latest_oi,
                       (SELECT long_short_ratio FROM orderflow_metrics o2 WHERE o2.symbol = o.symbol AND o2.long_short_ratio != 1.0 ORDER BY o2.timestamp_ms DESC LIMIT 1) AS latest_ls
                FROM orderflow_metrics o
                GROUP BY o.symbol
                ORDER BY o.symbol
                """
            ).fetchall()
            sp_cnt = 0
            sp_syms = 0
            tbl_sp = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='spread_ticks_agg'"
            ).fetchone()
            if tbl_sp:
                row_sp = conn.execute("SELECT COUNT(*), COUNT(DISTINCT symbol) FROM spread_ticks_agg").fetchone()
                sp_cnt = int(row_sp[0] or 0)
                sp_syms = int(row_sp[1] or 0)

        of_map = {
            str(r["symbol"]): {
                "rows": int(r["cnt"]),
                "funding_rate_pct": round(float(r["latest_fr"] or 0.0) * 100.0, 4),
                "open_interest": round(float(r["latest_oi"] or 0.0), 2),
                "long_short_ratio": round(float(r["latest_ls"] or 1.0), 3),
            }
            for r in of_rows
        }
        return {
            "orderflow_symbols": len(of_map),
            "orderflow_total_rows": sum(v["rows"] for v in of_map.values()),
            "orderflow": of_map,
            "spread_agg_rows": sp_cnt,
            "spread_agg_symbols": sp_syms,
        }


def sync_global_ohlcv_backfill(
    db_path: str = DEFAULT_DB_PATH,
    symbols: Sequence[str] = GLOBAL_EXPANSION_SYMBOLS,
    *,
    timeout: float = 10.0,
) -> Dict[str, Dict[str, int]]:
    """
    Expande o histórico de `ohlcv_candles` (`1d` 5 anos + `4h` 60-730 dias) para bolsas
    internacionais (DAX, Nikkei, Ibovespa) e moedas (`AUD/USD`, `USD/BRL`, `USD/CHF`)
    via Yahoo Finance chart API (100% compatível com o esquema `ohlcv_candles`).
    """
    from core.database import TradingDatabase

    db = TradingDatabase(db_path=db_path)
    report: Dict[str, Dict[str, int]] = {}

    for sym in symbols:
        sym_u = sym.strip().upper()
        inst = MARKET_INSTRUMENTS.get(sym_u) or {}
        yticker = inst.get("yahoo")
        if not yticker:
            continue
        sym_res: Dict[str, int] = {"1d": 0, "4h": 0}
        for tf, interval, rng in (("1d", "1d", "5y"), ("4h", "1h", "730d")):
            url = (
                f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.request.quote(str(yticker))}"
                f"?interval={interval}&range={rng}"
            )
            try:
                data = _fetch_json(url, timeout=timeout)
                res_list = ((data or {}).get("chart") or {}).get("result") or []
                if not res_list:
                    continue
                res0 = res_list[0]
                ts_list = res0.get("timestamp") or []
                q0 = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
                opens = q0.get("open") or []
                highs = q0.get("high") or []
                lows = q0.get("low") or []
                closes = q0.get("close") or []
                vols = q0.get("volume") or []
                recs = []
                for i, t in enumerate(ts_list):
                    if i >= len(closes):
                        break
                    o, h, l_v, c_v = opens[i], highs[i], lows[i], closes[i]
                    v = vols[i] if i < len(vols) and vols[i] is not None else 0.0
                    if None in (o, h, l_v, c_v) or float(c_v) <= 0:
                        continue
                    recs.append({
                        "timestamp": int(t) * 1000,
                        "open": float(o),
                        "high": float(h),
                        "low": float(l_v),
                        "close": float(c_v),
                        "volume": float(v or 0.0),
                    })
                if not recs:
                    continue
                df = pd.DataFrame(recs).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
                if tf == "4h":
                    # Agrega barras 1h em candles 4h fechados de forma determinística
                    df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
                    df = df.set_index("dt").resample("4h").agg({
                        "open": "first",
                        "high": "max",
                        "low": "min",
                        "close": "last",
                        "volume": "sum",
                    }).dropna(subset=["open", "high", "low", "close"]).reset_index()
                    df["timestamp"] = (df["dt"].astype("int64") // 10**6).astype("int64")
                    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
                if len(df) >= 5:
                    db.save_candles(sym_u, tf, df, drop_last_open=True)
                    sym_res[tf] = int(len(df) - 1)
            except Exception as exc:
                logger.debug(f"[GLOBAL BACKFILL] Falha {sym_u} ({tf}): {exc}")
        report[sym_u] = sym_res
    return report
