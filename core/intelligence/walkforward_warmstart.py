"""
Warm-Start Walk-Forward OOF para Memória Adaptativa e Error Learning (FyNex Quant AI)
=====================================================================================
Acelera o aprendizado da IA sem vazamento de dados (zero look-ahead bias):
1. Divide o histórico do ativo em folds temporais com purge (`horizon_candles`).
2. Treina estimador base exclusivamente no passado de cada fold e gera sinais
   estritamente fora da amostra (OOF) — suportando `LONG` e `SHORT`.
3. Simula trades deduplicados com custos reais (taxa + slippage) e alimenta:
   - `AdaptiveExperienceEngine` (regimes globais + pesos EWMA dos drivers)
   - `ErrorLearningStore` (lições automáticas sobre erros OOF)
4. Idempotente via tabela `ai_warmstart_runs` (não duplica episódios se reexecutado).
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from core.database import TradingDatabase
from core.error_learning import ErrorLearningStore
from core.infra.sqlite import connect_sqlite, ensure_wal_mode
from core.infra.utils import utc_now_str
from core.intelligence.adaptive_memory import AdaptiveExperienceEngine
from core.logging_setup import DEFAULT_DB_PATH, logger
from core.market_data import prepare_training_history
from core.ml.calibration import deduplicate_signal_mask
from core.ml.features import build_features
from core.ml.intermarket_features import load_intermarket_benchmarks
from core.ml.labeling import create_target_for_profile
from core.ml.training import _build_estimator, _combine_sample_weights, _fit_with_weights
from strategy_config import PAPER_FEE_PCT, PAPER_SLIPPAGE_PCT, get_strategy_profile


def _ensure_warmstart_table(db_path: str) -> None:
    ensure_wal_mode(db_path)
    with connect_sqlite(db_path, timeout=15.0) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_warmstart_runs (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                side TEXT NOT NULL,
                last_candle_ts INTEGER NOT NULL,
                trades_replayed INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                losses INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (symbol, timeframe, side)
            )
            """
        )


def _macro_snapshot_from_features(row: pd.Series) -> Dict[str, Any]:
    """Reconstrói um snapshot macro causal aproximado a partir das features intermercado da vela."""
    vix_norm = float(row.get("vix_level_norm", 0.0) or 0.0)
    # vix_level_norm = (vix - 20) / 10 no builder intermercado -> reconstrói nível aproximado
    vix_price = max(10.0, 20.0 + vix_norm * 10.0) if vix_norm != 0.0 else 18.0
    dxy_ret_5 = float(row.get("dxy_ret_5", 0.0) or 0.0) * 100.0
    sp500_trend = float(row.get("sp500_trend_ratio", 0.0) or 0.0) * 100.0
    return {
        "available": True,
        "vix_price": round(vix_price, 2),
        "dxy_change_pct": round(dxy_ret_5, 3),
        "sp500_change_pct": round(sp500_trend, 3),
        "nasdaq_change_pct": round(sp500_trend * 1.15, 3),
        "us10y_change_pct": 0.0,
        "news_sentiment_score": 0.0,
    }


def run_walkforward_warmstart(
    symbol: str,
    timeframe: str = "4h",
    *,
    sides: Tuple[str, ...] = ("LONG", "SHORT"),
    db_path: str = DEFAULT_DB_PATH,
    limit: int = 4000,
    n_splits: int = 5,
    model_type: str = "hgb",
    prob_threshold: float = 0.54,
    notional_usd: float = 50.0,
    fee_pct: float = PAPER_FEE_PCT,
    slippage_pct: float = PAPER_SLIPPAGE_PCT,
    max_trades_per_side: int = 120,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Executa replay walk-forward estritamente fora da amostra (OOF) para um ativo e alimenta
    `AdaptiveExperienceEngine` e `ErrorLearningStore` de forma idempotente.
    """
    _ensure_warmstart_table(db_path)
    db = TradingDatabase(db_path=db_path)
    raw_df = db.get_recent_candles(symbol, timeframe, limit=int(limit))
    if raw_df is None or len(raw_df) < 180:
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "status": "skipped",
            "reason": f"histórico insuficiente ({0 if raw_df is None else len(raw_df)} < 180 candles)",
            "sides": {},
        }

    clean_df = prepare_training_history(raw_df.copy(), timeframe, allow_weekend_gaps=True)
    if len(clean_df) < 180:
        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "status": "skipped",
            "reason": f"histórico limpo insuficiente ({len(clean_df)} < 180 candles)",
            "sides": {},
        }

    try:
        bench_dfs = load_intermarket_benchmarks(db, timeframe=timeframe, limit=max(len(clean_df), 4000))
    except Exception:
        bench_dfs = None

    feat_df, feature_cols = build_features(clean_df, benchmark_dfs=bench_dfs or None)
    profile = get_strategy_profile(timeframe)
    roundtrip_cost = 2.0 * (float(fee_pct) + float(slippage_pct))

    adaptive = AdaptiveExperienceEngine(db_path=db_path)
    err_store = ErrorLearningStore(db_path=db_path)
    side_reports: Dict[str, Any] = {}

    for raw_side in sides:
        side_u = "SHORT" if str(raw_side).strip().upper() == "SHORT" else "LONG"
        trade_side = "SELL" if side_u == "SHORT" else "BUY"

        dataset = create_target_for_profile(
            feat_df,
            profile,
            mode="triple_barrier",
            cost_buffer_pct=roundtrip_cost,
            side=side_u,
        )
        if len(dataset) < 150 or dataset["Target"].nunique() < 2:
            side_reports[side_u] = {"status": "skipped", "reason": "amostras ou classes insuficientes"}
            continue

        last_ts = int(pd.Timestamp(dataset["timestamp"].iloc[-1]).timestamp() * 1000) if "timestamp" in dataset.columns else len(dataset)
        if not force:
            with connect_sqlite(db_path, timeout=15.0) as conn:
                prev = conn.execute(
                    "SELECT last_candle_ts, trades_replayed FROM ai_warmstart_runs WHERE symbol = ? AND timeframe = ? AND side = ?",
                    (symbol, timeframe, side_u),
                ).fetchone()
            if prev is not None and int(prev["last_candle_ts"]) >= last_ts:
                side_reports[side_u] = {
                    "status": "already_replayed",
                    "trades_replayed": int(prev["trades_replayed"]),
                }
                continue

        X = dataset[feature_cols]
        y = dataset["Target"].astype(int)
        bars_arr = dataset["_barrier_bars"].to_numpy(dtype=float) if "_barrier_bars" in dataset.columns else None
        rets_arr = dataset["_barrier_ret"].to_numpy(dtype=float) if "_barrier_ret" in dataset.columns else None

        gap = max(2, int(profile.horizon_candles))
        splits = min(int(n_splits), max(2, len(dataset) // 80))
        tscv = TimeSeriesSplit(n_splits=splits)

        oof_probs = np.full(len(dataset), np.nan, dtype=float)
        for tr_idx, va_idx in tscv.split(X):
            tr_end = int(tr_idx[-1]) - gap
            if tr_end < 60:
                continue
            tr_slice = tr_idx[tr_idx <= tr_end]
            y_tr = y.iloc[tr_slice]
            if y_tr.nunique() < 2:
                continue
            est = _build_estimator(model_type, gap=gap)
            w_tr = _combine_sample_weights(len(y_tr), None)
            _fit_with_weights(est, X.iloc[tr_slice], y_tr, w_tr)
            classes = list(getattr(est, "classes_", [0, 1]))
            if 1 not in classes:
                continue
            p_va = est.predict_proba(X.iloc[va_idx])[:, classes.index(1)]
            oof_probs[va_idx] = p_va

        valid_mask = np.isfinite(oof_probs)
        if int(valid_mask.sum()) < 20:
            side_reports[side_u] = {"status": "skipped", "reason": "poucas previsões OOF válidas"}
            continue

        # Limiar adaptativo: usa prob_threshold ou quantil 85% se o modelo for mais conservador
        valid_p = oof_probs[valid_mask]
        eff_th = float(prob_threshold)
        if int((valid_p >= eff_th).sum()) < 5:
            eff_th = max(0.45, float(np.quantile(valid_p, 0.88)))

        raw_sig_mask = valid_mask & (oof_probs >= eff_th)
        sig_mask = deduplicate_signal_mask(raw_sig_mask, bars_arr, default_hold_bars=gap)
        sig_indices = np.flatnonzero(sig_mask)
        if len(sig_indices) > max_trades_per_side:
            sig_indices = sig_indices[-max_trades_per_side:]

        wins = 0
        losses = 0
        total_pnl_usd = 0.0

        for idx in sig_indices:
            row = dataset.iloc[int(idx)]
            prob_val = float(oof_probs[int(idx)])
            raw_ret = float(rets_arr[int(idx)]) if rets_arr is not None else (profile.tp_pct if int(y.iloc[int(idx)]) == 1 else -profile.sl_pct)
            net_ret = raw_ret - roundtrip_cost
            pnl_pct = net_ret * 100.0
            pnl_usd = notional_usd * net_ret
            total_pnl_usd += pnl_usd
            if net_ret > 0:
                wins += 1
                reason = "WARMSTART_OOF_TP"
            else:
                losses += 1
                reason = "WARMSTART_OOF_SL"

            macro_snap = _macro_snapshot_from_features(row)
            adaptive.record_trade_outcome(
                symbol=symbol,
                side=trade_side,
                pnl_usd=pnl_usd,
                pnl_pct=pnl_pct,
                reason=reason,
                macro_snapshot=macro_snap,
            )

            if net_ret <= 0:
                try:
                    params = {
                        c: float(row[c])
                        for c in feature_cols
                        if c in row.index and np.isfinite(float(row[c]))
                    }
                    params["prob_up"] = prob_val
                    ts_ms = int(pd.Timestamp(row["timestamp"]).timestamp() * 1000) if "timestamp" in row.index else None
                    err_store.record_error_postmortem(
                        source="WARMSTART_OOF_LOSS",
                        symbol=symbol,
                        timeframe=timeframe,
                        params=params,
                        outcome_reason=reason,
                        pnl_pct=pnl_pct,
                        pnl_usd=pnl_usd,
                        candle_timestamp=ts_ms,
                        model_version=0,
                        prob_up=prob_val,
                    )
                except Exception:
                    pass

        replayed = wins + losses
        with connect_sqlite(db_path, timeout=15.0) as conn:
            conn.execute(
                """
                INSERT INTO ai_warmstart_runs
                    (symbol, timeframe, side, last_candle_ts, trades_replayed, wins, losses, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timeframe, side) DO UPDATE SET
                    last_candle_ts = excluded.last_candle_ts,
                    trades_replayed = excluded.trades_replayed,
                    wins = excluded.wins,
                    losses = excluded.losses,
                    updated_at = excluded.updated_at
                """,
                (symbol, timeframe, side_u, last_ts, replayed, wins, losses, utc_now_str()),
            )

        wr = (wins / replayed * 100.0) if replayed > 0 else 0.0
        logger.info(
            f"⚡ [WARM-START OOF] {symbol} ({timeframe} | {side_u}): "
            f"{replayed} trades OOF reprocessados ({wins}W/{losses}L | WR {wr:.1f}% | PnL ${total_pnl_usd:+.2f})"
        )
        side_reports[side_u] = {
            "status": "completed",
            "trades_replayed": replayed,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(wr, 1),
            "sim_pnl_usd": round(total_pnl_usd, 2),
            "threshold_used": round(eff_th, 3),
        }

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "status": "ok",
        "sides": side_reports,
    }


def run_batch_warmstart(
    symbols: Iterable[str],
    timeframe: str = "4h",
    *,
    sides: Tuple[str, ...] = ("LONG", "SHORT"),
    db_path: str = DEFAULT_DB_PATH,
    force: bool = False,
) -> List[Dict[str, Any]]:
    results = []
    for sym in symbols:
        try:
            results.append(
                run_walkforward_warmstart(
                    sym,
                    timeframe=timeframe,
                    sides=sides,
                    db_path=db_path,
                    force=force,
                )
            )
        except Exception as exc:
            logger.warning(f"⚠️ [WARM-START] Falha em {sym}: {exc}")
            results.append({"symbol": sym, "timeframe": timeframe, "status": "error", "error": str(exc)})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm-Start Walk-Forward OOF (FyNex Quant AI)")
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["BTC/USDT", "XAU/USD", "US100/USD", "US500/USD", "OIL/USD", "NVDA/USD", "AAPL/USD"],
        help="Lista de ativos para replay OOF",
    )
    parser.add_argument("--timeframe", type=str, default="4h", help="Timeframe (padrão: 4h)")
    parser.add_argument("--sides", type=str, default="both", choices=["long", "short", "both"])
    parser.add_argument("--force", action="store_true", help="Reexecuta mesmo se já reprocessado")
    parser.add_argument("--db-path", type=str, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    sides_tuple = ("LONG", "SHORT") if args.sides == "both" else (args.sides.upper(),)
    rep = run_batch_warmstart(
        args.symbols,
        timeframe=args.timeframe,
        sides=sides_tuple,
        db_path=args.db_path,
        force=args.force,
    )
    print("=" * 80)
    print(f"  FyNex Quant AI — Warm-Start Walk-Forward OOF ({args.timeframe})")
    print("=" * 80)
    for item in rep:
        print(f"  • {item['symbol']:<11s} -> {item['status']}")
        for s_name, s_info in (item.get("sides") or {}).items():
            if s_info.get("status") == "completed":
                print(
                    f"      {s_name:<5s}: {s_info['trades_replayed']:3d} trades OOF "
                    f"({s_info['wins']}W/{s_info['losses']}L | WR {s_info['win_rate_pct']:4.1f}% | "
                    f"PnL ${s_info['sim_pnl_usd']:+.2f})"
                )
            else:
                print(f"      {s_name:<5s}: {s_info.get('status')} ({s_info.get('reason', s_info.get('trades_replayed', ''))})")
    print("=" * 80)


if __name__ == "__main__":
    main()
