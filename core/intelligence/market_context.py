"""
Contexto de Valorização, Reação de Abertura/Fechamento e Viés de Abertura (FyNex Quant AI)
==========================================================================================
Expande o SQLite com duas tabelas materializadas de consulta em < 1 ms:
1. `asset_valuation_snapshots`: valorização e desvalorização de cada ativo em valor
   nominal (delta de preço) E percentual (`4h`, `24h`, `7d`, `30d`), posição na faixa de
   30 dias, z-score de exaustão e ranking de força relativa dentro da categoria.
2. `session_open_close_reactions`: histórico das aberturas e fechamentos de sessão
   (gap nominal e %, reação na 1ª vela da abertura, reação na vela de fechamento,
   preenchimento de gap) para medir a reação real do mercado e prever se a próxima
   sessão tende a abrir em **ALTA** ou em **BAIXA** (`predict_next_open_bias`).
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from core.database import TradingDatabase
from core.infra.sqlite import SQLiteStoreBase, ensure_wal_mode
from core.infra.utils import finite_float as _sf
from core.infra.utils import utc_now_str
from core.logging_setup import DEFAULT_DB_PATH, logger
from core.markets.catalog import MARKET_INSTRUMENTS


def _infer_category(symbol: str) -> str:
    sym = (symbol or "BTC/USDT").strip().upper()
    inst = MARKET_INSTRUMENTS.get(sym, {})
    cat = str(inst.get("category") or "").strip().lower()
    if cat:
        return cat
    return "crypto" if sym.endswith("/USDT") else "forex"


def _session_profile_for_category(category: str) -> tuple[str, int]:
    """Retorna `(nome_sessao, hora_utc_abertura)` representativa por classe de ativo."""
    cat = (category or "").strip().lower()
    if cat in ("stocks", "indices"):
        return "US_SESSION", 13  # 13:30 UTC (NY Open)
    if cat in ("forex", "commodities", "metals", "energy"):
        return "LONDON_NY", 8    # 08:00 UTC (London Open)
    return "DAILY_UTC", 0        # 00:00 UTC (Crypto 24/7)


def _classify_valuation_state(ret_24h_pct: float, ret_7d_pct: float, range_pos_30d: float) -> str:
    combo = 0.60 * ret_24h_pct + 0.40 * (ret_7d_pct / 3.0)
    if combo >= 2.0 and range_pos_30d >= 0.65:
        return "STRONG_APPRECIATION"
    if combo >= 0.5:
        return "APPRECIATION"
    if combo <= -2.0 and range_pos_30d <= 0.35:
        return "STRONG_DEPRECIATION"
    if combo <= -0.5:
        return "DEPRECIATION"
    return "NEUTRAL"


class MarketContextStore(SQLiteStoreBase):
    """Armazena e consulta valorização/desvalorização, níveis-chave (PDH/PDL/PWH/PWL) e reações de abertura/fechamento."""

    _schema_name = "market_context_v2"
    _configure_pragmas = True

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        super().__init__(db_path=db_path)

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS asset_valuation_snapshots (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    category TEXT NOT NULL,
                    as_of_ts INTEGER NOT NULL,
                    last_price REAL NOT NULL,
                    delta_4h REAL NOT NULL DEFAULT 0.0,
                    ret_4h_pct REAL NOT NULL DEFAULT 0.0,
                    delta_24h REAL NOT NULL DEFAULT 0.0,
                    ret_24h_pct REAL NOT NULL DEFAULT 0.0,
                    delta_7d REAL NOT NULL DEFAULT 0.0,
                    ret_7d_pct REAL NOT NULL DEFAULT 0.0,
                    delta_30d REAL NOT NULL DEFAULT 0.0,
                    ret_30d_pct REAL NOT NULL DEFAULT 0.0,
                    high_30d REAL NOT NULL DEFAULT 0.0,
                    low_30d REAL NOT NULL DEFAULT 0.0,
                    dist_high_30d_pct REAL NOT NULL DEFAULT 0.0,
                    dist_low_30d_pct REAL NOT NULL DEFAULT 0.0,
                    range_pos_30d REAL NOT NULL DEFAULT 0.5,
                    return_zscore_24h REAL NOT NULL DEFAULT 0.0,
                    relative_strength_rank REAL NOT NULL DEFAULT 0.5,
                    valuation_state TEXT NOT NULL DEFAULT 'NEUTRAL',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, timeframe)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS session_open_close_reactions (
                    symbol TEXT NOT NULL,
                    session_name TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    prev_close REAL NOT NULL,
                    session_open REAL NOT NULL,
                    session_close REAL NOT NULL,
                    open_gap_abs REAL NOT NULL DEFAULT 0.0,
                    open_gap_pct REAL NOT NULL DEFAULT 0.0,
                    first_bar_reaction_abs REAL NOT NULL DEFAULT 0.0,
                    first_bar_reaction_pct REAL NOT NULL DEFAULT 0.0,
                    close_reaction_abs REAL NOT NULL DEFAULT 0.0,
                    close_reaction_pct REAL NOT NULL DEFAULT 0.0,
                    session_return_abs REAL NOT NULL DEFAULT 0.0,
                    session_return_pct REAL NOT NULL DEFAULT 0.0,
                    open_direction TEXT NOT NULL DEFAULT 'FLAT',
                    gap_filled INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, session_name, session_date)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_socr_sym_date
                ON session_open_close_reactions(symbol, session_date DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS key_price_levels (
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    as_of_ts INTEGER NOT NULL,
                    last_price REAL NOT NULL,
                    pdh REAL NOT NULL DEFAULT 0.0,
                    pdl REAL NOT NULL DEFAULT 0.0,
                    pwh REAL NOT NULL DEFAULT 0.0,
                    pwl REAL NOT NULL DEFAULT 0.0,
                    support_30d REAL NOT NULL DEFAULT 0.0,
                    resistance_30d REAL NOT NULL DEFAULT 0.0,
                    dist_pdh_pct REAL NOT NULL DEFAULT 0.0,
                    dist_pdl_pct REAL NOT NULL DEFAULT 0.0,
                    dist_pwh_pct REAL NOT NULL DEFAULT 0.0,
                    dist_pwl_pct REAL NOT NULL DEFAULT 0.0,
                    dist_resistance_pct REAL NOT NULL DEFAULT 0.0,
                    dist_support_pct REAL NOT NULL DEFAULT 0.0,
                    level_zone TEXT NOT NULL DEFAULT 'MID_RANGE',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (symbol, timeframe)
                )
                """
            )

    def refresh_symbol_from_candles(
        self,
        symbol: str,
        df: pd.DataFrame,
        timeframe: str = "4h",
    ) -> Optional[Dict[str, Any]]:
        """Calcula e persiste valorização/desvalorização e histórico de aberturas/fechamentos."""
        if df is None or len(df) < 10:
            return None

        work = df.copy()
        if "timestamp" in work.columns:
            work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True, errors="coerce")
            work = work.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if len(work) < 10:
            return None

        sym = symbol.strip().upper()
        cat = _infer_category(sym)
        closes = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=float)
        highs = pd.to_numeric(work["high"], errors="coerce").to_numpy(dtype=float)
        lows = pd.to_numeric(work["low"], errors="coerce").to_numpy(dtype=float)

        last_price = float(closes[-1])
        if not (np.isfinite(last_price) and last_price > 0.0):
            return None

        # Estima passos por janela conforme timeframe
        tf_bars_per_day = {"1h": 24, "4h": 6, "1d": 1, "30m": 48, "15m": 96}.get(timeframe, 6)
        b_4h = max(1, int(round(tf_bars_per_day / 6)))
        b_24h = max(1, tf_bars_per_day)
        b_7d = max(2, tf_bars_per_day * 7)
        b_30d = max(5, tf_bars_per_day * 30)

        def _delta_and_ret(bars_back: int) -> tuple[float, float]:
            idx = max(0, len(closes) - 1 - bars_back)
            ref = float(closes[idx])
            if not (np.isfinite(ref) and ref > 0.0):
                return 0.0, 0.0
            delta = last_price - ref
            ret_pct = (delta / ref) * 100.0
            return round(delta, 6), round(ret_pct, 4)

        d4, r4 = _delta_and_ret(b_4h)
        d24, r24 = _delta_and_ret(b_24h)
        d7, r7 = _delta_and_ret(b_7d)
        d30, r30 = _delta_and_ret(b_30d)

        win_30 = min(len(closes), b_30d)
        high_30 = float(np.nanmax(highs[-win_30:]))
        low_30 = float(np.nanmin(lows[-win_30:]))
        dist_h = ((last_price - high_30) / high_30 * 100.0) if high_30 > 0 else 0.0
        dist_l = ((last_price - low_30) / low_30 * 100.0) if low_30 > 0 else 0.0
        span_30 = max(high_30 - low_30, 1e-9)
        range_pos = float(np.clip((last_price - low_30) / span_30, 0.0, 1.0))

        # Z-score do retorno 24h contra janela recente
        if len(closes) > b_24h + 10:
            roll_rets = (closes[b_24h:] - closes[:-b_24h]) / np.maximum(closes[:-b_24h], 1e-9) * 100.0
            roll_rets = roll_rets[np.isfinite(roll_rets)]
            if len(roll_rets) >= 10:
                std_r = float(np.std(roll_rets[-60:]))
                mean_r = float(np.mean(roll_rets[-60:]))
                z_24h = float((r24 - mean_r) / std_r) if std_r > 1e-6 else 0.0
            else:
                z_24h = 0.0
        else:
            z_24h = 0.0

        val_state = _classify_valuation_state(r24, r7, range_pos)
        as_of_ts = int(work["timestamp"].iloc[-1].timestamp() * 1000)
        now_str = utc_now_str()

        # Extrai reações de abertura e fechamento por dia de sessão (últimos 45 dias)
        sess_name, open_hour = _session_profile_for_category(cat)
        work["_date"] = work["timestamp"].dt.strftime("%Y-%m-%d")
        work["_hour"] = work["timestamp"].dt.hour
        session_rows: List[tuple] = []
        dates = list(dict.fromkeys(work["_date"].tolist()))[-45:]
        prev_sess_close: Optional[float] = None

        for d_str in dates:
            day_df = work[work["_date"] == d_str]
            if day_df.empty:
                continue
            # Seleciona vela de abertura da sessão (>= open_hour se existir, senão primeira vela do dia)
            after_open = day_df[day_df["_hour"] >= open_hour]
            first_row = after_open.iloc[0] if not after_open.empty else day_df.iloc[0]
            last_row = day_df.iloc[-1]

            s_open = float(first_row["open"])
            s_first_close = float(first_row["close"])
            s_last_open = float(last_row["open"])
            s_close = float(last_row["close"])
            day_high = float(day_df["high"].max())
            day_low = float(day_df["low"].min())

            ref_prev = prev_sess_close if (prev_sess_close and prev_sess_close > 0) else s_open
            gap_abs = s_open - ref_prev
            gap_pct = (gap_abs / ref_prev * 100.0) if ref_prev > 0 else 0.0
            first_react_abs = s_first_close - s_open
            first_react_pct = (first_react_abs / s_open * 100.0) if s_open > 0 else 0.0
            close_react_abs = s_close - s_last_open
            close_react_pct = (close_react_abs / s_last_open * 100.0) if s_last_open > 0 else 0.0
            sess_ret_abs = s_close - s_open
            sess_ret_pct = (sess_ret_abs / s_open * 100.0) if s_open > 0 else 0.0

            if gap_pct >= 0.12 or (abs(gap_pct) < 0.02 and first_react_pct >= 0.15):
                o_dir = "UP"
            elif gap_pct <= -0.12 or (abs(gap_pct) < 0.02 and first_react_pct <= -0.15):
                o_dir = "DOWN"
            else:
                o_dir = "FLAT"

            gap_filled = 0
            if gap_abs > 0 and day_low <= ref_prev:
                gap_filled = 1
            elif gap_abs < 0 and day_high >= ref_prev:
                gap_filled = 1

            session_rows.append(
                (
                    sym,
                    sess_name,
                    d_str,
                    round(ref_prev, 6),
                    round(s_open, 6),
                    round(s_close, 6),
                    round(gap_abs, 6),
                    round(gap_pct, 4),
                    round(first_react_abs, 6),
                    round(first_react_pct, 4),
                    round(close_react_abs, 6),
                    round(close_react_pct, 4),
                    round(sess_ret_abs, 6),
                    round(sess_ret_pct, 4),
                    o_dir,
                    gap_filled,
                    now_str,
                )
            )
            prev_sess_close = s_close

        # Calcula níveis-chave de preço: PDH/PDL (dia anterior), PWH/PWL (semana anterior) e Suporte/Resistência 30d
        all_dates = list(dict.fromkeys(work["_date"].tolist()))
        prev_day_df = work[work["_date"] == all_dates[-2]] if len(all_dates) >= 2 else work[work["_date"] == all_dates[-1]]
        pdh = float(prev_day_df["high"].max()) if not prev_day_df.empty else high_30
        pdl = float(prev_day_df["low"].min()) if not prev_day_df.empty else low_30

        work["_week"] = work["timestamp"].dt.strftime("%G-W%V")
        all_weeks = list(dict.fromkeys(work["_week"].tolist()))
        prev_week_df = work[work["_week"] == all_weeks[-2]] if len(all_weeks) >= 2 else work.tail(min(len(work), b_7d))
        pwh = float(prev_week_df["high"].max()) if not prev_week_df.empty else high_30
        pwl = float(prev_week_df["low"].min()) if not prev_week_df.empty else low_30

        recent_highs = highs[-win_30:]
        recent_lows = lows[-win_30:]
        resistance_30d = float(np.nanpercentile(recent_highs, 95)) if len(recent_highs) >= 5 else high_30
        support_30d = float(np.nanpercentile(recent_lows, 5)) if len(recent_lows) >= 5 else low_30

        dist_pdh_pct = ((pdh - last_price) / last_price) * 100.0
        dist_pdl_pct = ((last_price - pdl) / last_price) * 100.0
        dist_pwh_pct = ((pwh - last_price) / last_price) * 100.0
        dist_pwl_pct = ((last_price - pwl) / last_price) * 100.0
        dist_res_pct = ((resistance_30d - last_price) / last_price) * 100.0
        dist_sup_pct = ((last_price - support_30d) / last_price) * 100.0

        if (0.0 <= dist_res_pct <= 0.50) or (0.0 <= dist_pdh_pct <= 0.35):
            level_zone = "NEAR_RESISTANCE"
        elif (0.0 <= dist_sup_pct <= 0.50) or (0.0 <= dist_pdl_pct <= 0.35):
            level_zone = "NEAR_SUPPORT"
        elif last_price > pdh and dist_res_pct > 0.50:
            level_zone = "BREAKOUT_ABOVE_PDH"
        elif last_price < pdl and dist_sup_pct > 0.50:
            level_zone = "BREAKDOWN_BELOW_PDL"
        else:
            level_zone = "MID_RANGE"

        with self._connect(write_immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO key_price_levels (
                    symbol, timeframe, as_of_ts, last_price,
                    pdh, pdl, pwh, pwl, support_30d, resistance_30d,
                    dist_pdh_pct, dist_pdl_pct, dist_pwh_pct, dist_pwl_pct,
                    dist_resistance_pct, dist_support_pct, level_zone, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe) DO UPDATE SET
                    as_of_ts = excluded.as_of_ts,
                    last_price = excluded.last_price,
                    pdh = excluded.pdh,
                    pdl = excluded.pdl,
                    pwh = excluded.pwh,
                    pwl = excluded.pwl,
                    support_30d = excluded.support_30d,
                    resistance_30d = excluded.resistance_30d,
                    dist_pdh_pct = excluded.dist_pdh_pct,
                    dist_pdl_pct = excluded.dist_pdl_pct,
                    dist_pwh_pct = excluded.dist_pwh_pct,
                    dist_pwl_pct = excluded.dist_pwl_pct,
                    dist_resistance_pct = excluded.dist_resistance_pct,
                    dist_support_pct = excluded.dist_support_pct,
                    level_zone = excluded.level_zone,
                    updated_at = excluded.updated_at
                """,
                (
                    sym, timeframe, as_of_ts, round(last_price, 6),
                    round(pdh, 6), round(pdl, 6), round(pwh, 6), round(pwl, 6),
                    round(support_30d, 6), round(resistance_30d, 6),
                    round(dist_pdh_pct, 3), round(dist_pdl_pct, 3),
                    round(dist_pwh_pct, 3), round(dist_pwl_pct, 3),
                    round(dist_res_pct, 3), round(dist_sup_pct, 3),
                    level_zone, now_str,
                ),
            )
            conn.execute(
                """
                INSERT INTO asset_valuation_snapshots (
                    symbol, timeframe, category, as_of_ts, last_price,
                    delta_4h, ret_4h_pct, delta_24h, ret_24h_pct,
                    delta_7d, ret_7d_pct, delta_30d, ret_30d_pct,
                    high_30d, low_30d, dist_high_30d_pct, dist_low_30d_pct,
                    range_pos_30d, return_zscore_24h, relative_strength_rank,
                    valuation_state, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe) DO UPDATE SET
                    category = excluded.category,
                    as_of_ts = excluded.as_of_ts,
                    last_price = excluded.last_price,
                    delta_4h = excluded.delta_4h,
                    ret_4h_pct = excluded.ret_4h_pct,
                    delta_24h = excluded.delta_24h,
                    ret_24h_pct = excluded.ret_24h_pct,
                    delta_7d = excluded.delta_7d,
                    ret_7d_pct = excluded.ret_7d_pct,
                    delta_30d = excluded.delta_30d,
                    ret_30d_pct = excluded.ret_30d_pct,
                    high_30d = excluded.high_30d,
                    low_30d = excluded.low_30d,
                    dist_high_30d_pct = excluded.dist_high_30d_pct,
                    dist_low_30d_pct = excluded.dist_low_30d_pct,
                    range_pos_30d = excluded.range_pos_30d,
                    return_zscore_24h = excluded.return_zscore_24h,
                    valuation_state = excluded.valuation_state,
                    updated_at = excluded.updated_at
                """,
                (
                    sym, timeframe, cat, as_of_ts, round(last_price, 6),
                    d4, r4, d24, r24, d7, r7, d30, r30,
                    round(high_30, 6), round(low_30, 6), round(dist_h, 3), round(dist_l, 3),
                    round(range_pos, 4), round(z_24h, 3), 0.5, val_state, now_str,
                ),
            )
            if session_rows:
                conn.executemany(
                    """
                    INSERT INTO session_open_close_reactions (
                        symbol, session_name, session_date,
                        prev_close, session_open, session_close,
                        open_gap_abs, open_gap_pct,
                        first_bar_reaction_abs, first_bar_reaction_pct,
                        close_reaction_abs, close_reaction_pct,
                        session_return_abs, session_return_pct,
                        open_direction, gap_filled, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, session_name, session_date) DO UPDATE SET
                        prev_close = excluded.prev_close,
                        session_open = excluded.session_open,
                        session_close = excluded.session_close,
                        open_gap_abs = excluded.open_gap_abs,
                        open_gap_pct = excluded.open_gap_pct,
                        first_bar_reaction_abs = excluded.first_bar_reaction_abs,
                        first_bar_reaction_pct = excluded.first_bar_reaction_pct,
                        close_reaction_abs = excluded.close_reaction_abs,
                        close_reaction_pct = excluded.close_reaction_pct,
                        session_return_abs = excluded.session_return_abs,
                        session_return_pct = excluded.session_return_pct,
                        open_direction = excluded.open_direction,
                        gap_filled = excluded.gap_filled,
                        updated_at = excluded.updated_at
                    """,
                    session_rows,
                )

        # Atualiza ranking de força relativa na categoria
        self._recompute_relative_strength_ranks(timeframe=timeframe)

        return {
            "symbol": sym,
            "timeframe": timeframe,
            "category": cat,
            "last_price": round(last_price, 6),
            "delta_24h": d24,
            "ret_24h_pct": r24,
            "delta_7d": d7,
            "ret_7d_pct": r7,
            "valuation_state": val_state,
            "level_zone": level_zone,
            "pdh": round(pdh, 6),
            "pdl": round(pdl, 6),
            "sessions_recorded": len(session_rows),
        }

    def _recompute_relative_strength_ranks(self, timeframe: str = "4h") -> None:
        with self._connect(write_immediate=True) as conn:
            rows = conn.execute(
                "SELECT symbol, category, ret_24h_pct, ret_7d_pct FROM asset_valuation_snapshots WHERE timeframe = ?",
                (timeframe,),
            ).fetchall()
            by_cat: Dict[str, List[tuple[str, float]]] = {}
            for r in rows:
                score = 0.55 * float(r["ret_24h_pct"]) + 0.45 * (float(r["ret_7d_pct"]) / 3.0)
                by_cat.setdefault(str(r["category"]), []).append((str(r["symbol"]), score))
            for _cat, items in by_cat.items():
                items.sort(key=lambda x: x[1])
                n = len(items)
                for idx, (sym, _sc) in enumerate(items):
                    rank = round((idx / max(1, n - 1)) if n > 1 else 0.5, 4)
                    conn.execute(
                        "UPDATE asset_valuation_snapshots SET relative_strength_rank = ? WHERE symbol = ? AND timeframe = ?",
                        (rank, sym, timeframe),
                    )

    def get_key_levels(self, symbol: str, timeframe: str = "4h") -> Optional[Dict[str, Any]]:
        sym = symbol.strip().upper()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM key_price_levels WHERE symbol = ? AND timeframe = ?",
                (sym, timeframe),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM key_price_levels WHERE symbol = ? ORDER BY as_of_ts DESC LIMIT 1",
                    (sym,),
                ).fetchone()
            return dict(row) if row else None

    def get_valuation(self, symbol: str, timeframe: str = "4h") -> Optional[Dict[str, Any]]:
        sym = symbol.strip().upper()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM asset_valuation_snapshots WHERE symbol = ? AND timeframe = ?",
                (sym, timeframe),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM asset_valuation_snapshots WHERE symbol = ? ORDER BY as_of_ts DESC LIMIT 1",
                    (sym,),
                ).fetchone()
            return dict(row) if row else None

    def predict_next_open_bias(
        self,
        symbol: str,
        *,
        timeframe: str = "4h",
        macro_snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Analisa valorização/desvalorização + reação histórica nas aberturas e fechamentos +
        contexto macro para estimar se o mercado tende a abrir em **ALTA** ou em **BAIXA**.
        """
        sym = symbol.strip().upper()
        val = self.get_valuation(sym, timeframe=timeframe)
        with self._connect() as conn:
            hist = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM session_open_close_reactions WHERE symbol = ? ORDER BY session_date DESC LIMIT 20",
                    (sym,),
                ).fetchall()
            ]

        score = 0.0
        reasons: List[str] = []

        # 1. Reação do último fechamento (fechou forte comprando ou vendendo?)
        last_close_react = 0.0
        continuation_rate = 0.50
        gap_fill_rate = 0.50
        if hist:
            latest = hist[0]
            last_close_react = float(latest.get("close_reaction_pct") or 0.0)
            last_open_react = float(latest.get("first_bar_reaction_pct") or 0.0)
            # Continuidade histórica: quando abre em alta/baixa, a sessão segue na mesma direção?
            dir_matches = [
                1
                for h in hist
                if (h["open_direction"] == "UP" and float(h["session_return_pct"]) > 0)
                or (h["open_direction"] == "DOWN" and float(h["session_return_pct"]) < 0)
            ]
            non_flat = [h for h in hist if h["open_direction"] in ("UP", "DOWN")]
            if non_flat:
                continuation_rate = len(dir_matches) / len(non_flat)
                gap_fill_rate = sum(int(h["gap_filled"]) for h in non_flat) / len(non_flat)

            if last_close_react >= 0.25:
                score += min(28.0, last_close_react * 18.0)
                reasons.append(f"Fechamento comprador ({last_close_react:+.2f}%)")
            elif last_close_react <= -0.25:
                score += max(-28.0, last_close_react * 18.0)
                reasons.append(f"Fechamento vendedor ({last_close_react:+.2f}%)")

            if abs(last_open_react) >= 0.30:
                score += float(np.clip(last_open_react * 8.0, -15.0, 15.0))

        # 2. Valorização / Desvalorização (em preço e %) + força relativa
        if val:
            r4 = float(val.get("ret_4h_pct") or 0.0)
            r24 = float(val.get("ret_24h_pct") or 0.0)
            d24 = float(val.get("delta_24h") or 0.0)
            rs_rank = float(val.get("relative_strength_rank") or 0.5)
            z24 = float(val.get("return_zscore_24h") or 0.0)

            score += float(np.clip(r4 * 12.0, -22.0, 22.0))
            score += float(np.clip(r24 * 6.0, -20.0, 20.0))
            score += (rs_rank - 0.5) * 20.0

            # Penaliza exaustão extrema (esticou > 2.2 desvios -> risco de abertura em realização)
            if z24 >= 2.2:
                score -= 14.0
                reasons.append(f"Exaustão de alta (z={z24:+.1f})")
            elif z24 <= -2.2:
                score += 14.0
                reasons.append(f"Exaustão de queda (z={z24:+.1f})")
            elif abs(r24) >= 0.5:
                tag = "Valorização" if d24 >= 0 else "Desvalorização"
                reasons.append(f"{tag} 24h {d24:+.4g} ({r24:+.2f}%)")

        # 3. Contexto intermercado pré-abertura (S&P/Nasdaq/DXY/VIX/Notícias)
        if isinstance(macro_snapshot, dict):
            sp = _sf(macro_snapshot.get("sp500_change_pct"), 0.0) or 0.0
            nq = _sf(macro_snapshot.get("nasdaq_change_pct"), 0.0) or 0.0
            dxy = _sf(macro_snapshot.get("dxy_change_pct"), 0.0) or 0.0
            news = _sf(macro_snapshot.get("news_sentiment_score"), 0.0) or 0.0
            cat = _infer_category(sym)
            if cat in ("stocks", "indices", "crypto"):
                macro_push = (0.45 * sp + 0.35 * nq - 0.25 * dxy) * 10.0 + news * 12.0
            else:
                macro_push = (-0.50 * dxy + 0.25 * sp) * 10.0 + news * 10.0
            score += float(np.clip(macro_push, -25.0, 25.0))
            if abs(macro_push) >= 6.0:
                reasons.append(f"Pré-mercado macro {'positivo' if macro_push > 0 else 'negativo'}")

        score = float(np.clip(score, -100.0, 100.0))
        open_up_prob = float(np.clip(0.5 + score / 200.0, 0.10, 0.90))
        if score >= 15.0:
            expected_open = "BULLISH_OPEN"
        elif score <= -15.0:
            expected_open = "BEARISH_OPEN"
        else:
            expected_open = "NEUTRAL_OPEN"

        return {
            "symbol": sym,
            "expected_open": expected_open,
            "open_bias_score": round(score, 1),
            "open_up_prob": round(open_up_prob, 3),
            "gap_continuation_rate": round(continuation_rate, 3),
            "gap_fill_rate": round(gap_fill_rate, 3),
            "last_close_reaction_pct": round(last_close_react, 3),
            "valuation": val,
            "reasons": reasons[:4],
        }

    def evaluate_entry_context(
        self,
        *,
        symbol: str,
        side: str,
        timeframe: str = "4h",
        macro_snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Traduz valorização/desvalorização + viés de abertura/fechamento em ajustes prontos
        (`confidence_adj`, `size_multiplier`, `score_delta`) para a inferência e scanners.
        """
        side_u = "SELL" if str(side or "BUY").strip().upper() == "SELL" else "BUY"
        open_eval = self.predict_next_open_bias(symbol, timeframe=timeframe, macro_snapshot=macro_snapshot)
        score = float(open_eval["open_bias_score"])
        aligned_score = score if side_u == "BUY" else -score

        conf_adj = 0.0
        size_mult = 1.0
        score_delta = 0.0
        notes = list(open_eval.get("reasons") or [])

        if aligned_score >= 25.0:
            conf_adj = -0.025  # Abertura e valorização a favor -> facilita entrada
            size_mult = 1.08
            score_delta = +6.0
        elif aligned_score >= 12.0:
            conf_adj = -0.01
            size_mult = 1.03
            score_delta = +3.0
        elif aligned_score <= -25.0:
            conf_adj = +0.04   # Abertura e valorização fortemente contra -> exige mais rigor
            size_mult = 0.80
            score_delta = -7.0
        elif aligned_score <= -12.0:
            conf_adj = +0.02
            size_mult = 0.90
            score_delta = -3.5

        levels = self.get_key_levels(symbol, timeframe=timeframe)
        level_zone = str((levels or {}).get("level_zone") or "MID_RANGE")
        if levels:
            dist_res = float(levels.get("dist_resistance_pct") or 99.0)
            dist_sup = float(levels.get("dist_support_pct") or 99.0)
            dist_pdh = float(levels.get("dist_pdh_pct") or 99.0)
            dist_pdl = float(levels.get("dist_pdl_pct") or 99.0)
            if side_u == "BUY":
                if level_zone == "NEAR_RESISTANCE" or (0.0 <= dist_res <= 0.45) or (0.0 <= dist_pdh <= 0.30):
                    conf_adj += 0.03
                    size_mult *= 0.85
                    score_delta -= 6.0
                    notes.append(f"Próximo à resistência/PDH (+{min(dist_res, dist_pdh):.2f}%)")
                elif level_zone in ("NEAR_SUPPORT", "BREAKOUT_ABOVE_PDH"):
                    conf_adj -= 0.015
                    score_delta += 4.0
                    notes.append("Suporte/Rompimento PDH favorável")
            else:
                if level_zone == "NEAR_SUPPORT" or (0.0 <= dist_sup <= 0.45) or (0.0 <= dist_pdl <= 0.30):
                    conf_adj += 0.03
                    size_mult *= 0.85
                    score_delta -= 6.0
                    notes.append(f"Próximo ao suporte/PDL (-{min(dist_sup, dist_pdl):.2f}%)")
                elif level_zone in ("NEAR_RESISTANCE", "BREAKDOWN_BELOW_PDL"):
                    conf_adj -= 0.015
                    score_delta += 4.0
                    notes.append("Resistência/Rompimento PDL favorável")

        conf_adj = float(np.clip(conf_adj, -0.04, 0.08))
        size_mult = float(np.clip(size_mult, 0.65, 1.15))

        return {
            "expected_open": open_eval["expected_open"],
            "open_bias_score": open_eval["open_bias_score"],
            "open_up_prob": open_eval["open_up_prob"],
            "gap_continuation_rate": open_eval["gap_continuation_rate"],
            "level_zone": level_zone,
            "key_levels": levels,
            "confidence_adj": round(conf_adj, 4),
            "size_multiplier": round(size_mult, 3),
            "score_delta": round(score_delta, 2),
            "valuation_state": (open_eval.get("valuation") or {}).get("valuation_state", "NEUTRAL"),
            "notes": notes[:4],
        }


def refresh_all_symbols_context(
    db_path: str = DEFAULT_DB_PATH,
    timeframe: str = "4h",
    symbols: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """Atualiza `asset_valuation_snapshots` e `session_open_close_reactions` para todos os ativos no SQLite."""
    db = TradingDatabase(db_path=db_path)
    store = MarketContextStore(db_path=db_path)
    if symbols is None:
        with db._get_connection() as conn:
            rows = conn.execute(
                "SELECT DISTINCT symbol FROM ohlcv_candles WHERE timeframe = ? ORDER BY symbol",
                (timeframe,),
            ).fetchall()
            target_syms = [str(r["symbol"]) for r in rows]
    else:
        target_syms = [str(s) for s in symbols]

    results: List[Dict[str, Any]] = []
    for sym in target_syms:
        try:
            df = db.get_recent_candles(sym, timeframe, limit=400)
            res = store.refresh_symbol_from_candles(sym, df, timeframe=timeframe)
            if res:
                results.append(res)
        except Exception as exc:
            logger.debug(f"[MARKET CONTEXT] Falha ao atualizar {sym}: {exc}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Atualiza Valorização & Reação de Abertura/Fechamento (FyNex)")
    parser.add_argument("--timeframe", type=str, default="4h")
    parser.add_argument("--db-path", type=str, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    store = MarketContextStore(db_path=args.db_path)
    updated = refresh_all_symbols_context(db_path=args.db_path, timeframe=args.timeframe)
    print("=" * 94)
    print(f"  FyNex Quant AI — Valorização/Desvalorização & Previsão de Abertura ({args.timeframe} | {len(updated)} ativos)")
    print("=" * 94)
    for item in updated:
        bias = store.predict_next_open_bias(item["symbol"], timeframe=args.timeframe)
        print(
            f"  {item['symbol']:<11s} | Preço: {item['last_price']:>10.4f} | "
            f"24h: {item['delta_24h']:>+9.4g} ({item['ret_24h_pct']:>+6.2f}%) | "
            f"7d: {item['ret_7d_pct']:>+6.2f}% | "
            f"Abertura: {bias['expected_open']:<13s} (Score {bias['open_bias_score']:>+5.1f} | "
            f"P(Alta) {bias['open_up_prob']*100:4.1f}%)"
        )
    print("=" * 94)


if __name__ == "__main__":
    main()
