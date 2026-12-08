"""
Serviço de Status do Bot e Consulta de Candles (FyNex Quant AI)
===============================================================
"""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

from core import forex_market, mt5 as mt5_broker

logger = logging.getLogger("QuantTradingBot")
from core.database import timeframe_to_seconds
from core.infra.sqlite import sqlite_readonly_optional, table_exists
from core.ml import DynamicCalibrator, ModelPersistence
from dashboard.bot_controller import _check_is_bot_running, get_all_accounts_bot_status
from dashboard.services.db_queries import (
    account_mode_clause,
    fetch_bot_state,
    fetch_open_position,
    has_newer_demo_model,
)
from strategy_config import get_strategy_profile


def query_status_metrics(
    conn: Optional[sqlite3.Connection],
    symbol: str,
    timeframe: str,
    account: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], Dict[str, Any], float]:
    latest_candle = None
    rolling_acc: Dict[str, Any] = {"total": 0, "correct": 0, "accuracy_pct": 50.0}
    trade_stats: Dict[str, Any] = {
        "total_trades": 0, "wins": 0, "losses": 0,
        "win_rate": 0.0, "total_pnl_pct": 0.0, "total_pnl_usd": 0.0,
    }
    paper_pnl_usd = 0.0
    if conn is None:
        return latest_candle, rolling_acc, trade_stats, paper_pnl_usd

    cursor = conn.cursor()
    if table_exists(conn, "ohlcv_candles"):
        try:
            c_row = cursor.execute(
                """
                SELECT datetime_utc, close, open, high, low, volume, timestamp
                FROM ohlcv_candles
                WHERE symbol = ? AND timeframe = ?
                ORDER BY timestamp DESC LIMIT 1
                """,
                (symbol, timeframe),
            ).fetchone()
            if c_row:
                latest_candle = dict(c_row)
        except sqlite3.OperationalError:
            pass

    if table_exists(conn, "predictions"):
        try:
            p_rows = cursor.execute(
                """
                SELECT prediction, is_correct
                FROM predictions
                WHERE symbol = ? AND timeframe = ? AND is_correct IS NOT NULL
                ORDER BY id DESC LIMIT 30
                """,
                (symbol, timeframe),
            ).fetchall()
            if p_rows:
                total_eval = len(p_rows)
                correct_eval = sum(1 for r in p_rows if r["is_correct"] == 1)
                buy_rows = [r for r in p_rows if r["prediction"] == 1]
                buy_total = len(buy_rows)
                buy_hits = sum(1 for r in buy_rows if r["is_correct"] == 1)
                rolling_acc = {
                    "total": total_eval,
                    "correct": correct_eval,
                    "accuracy_pct": (correct_eval / total_eval * 100.0),
                    "buy_total": buy_total,
                    "buy_precision_pct": (buy_hits / buy_total * 100.0) if buy_total > 0 else None,
                }
        except sqlite3.OperationalError:
            pass

    if table_exists(conn, "simulated_trades"):
        try:
            mode_sql = account_mode_clause(account)
            mode_filter = f" AND {mode_sql}" if mode_sql else ""
            t_row = cursor.execute(
                f"""
                SELECT COUNT(*) as total_trades,
                       SUM(CASE WHEN pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
                       SUM(CASE WHEN pnl_pct <= 0 THEN 1 ELSE 0 END) as losses,
                       SUM(pnl_pct) as total_pnl_pct,
                       SUM(pnl_usd) as total_pnl_usd
                FROM simulated_trades
                WHERE symbol = ? AND timeframe = ?{mode_filter}
                """,
                (symbol, timeframe),
            ).fetchone()
            if t_row and t_row["total_trades"]:
                tot = t_row["total_trades"]
                wins = t_row["wins"] or 0
                losses = t_row["losses"] or 0
                trade_stats = {
                    "total_trades": tot,
                    "wins": wins,
                    "losses": losses,
                    "win_rate": (wins / tot * 100.0) if tot > 0 else 0.0,
                    "total_pnl_pct": t_row["total_pnl_pct"] or 0.0,
                    "total_pnl_usd": t_row["total_pnl_usd"] or 0.0,
                }

            p_row = cursor.execute(
                "SELECT COALESCE(SUM(pnl_usd), 0.0) AS paper_pnl FROM simulated_trades WHERE LOWER(COALESCE(mode, 'paper')) != 'live'"
            ).fetchone()
            paper_pnl_usd = float(p_row["paper_pnl"] or 0.0) if p_row else 0.0
        except sqlite3.OperationalError:
            pass
    return latest_candle, rolling_acc, trade_stats, paper_pnl_usd


def build_calibration_status(
    bot_state: Optional[Dict[str, Any]],
    symbol: str,
    timeframe: str,
    rolling_acc: Dict[str, Any],
) -> Dict[str, Any]:
    if bot_state and bot_state["symbol"] == symbol and bot_state["timeframe"] == timeframe:
        return {
            "mode": bot_state["calibration_mode"],
            "badge": bot_state["calibration_badge"],
            "threshold": float(bot_state["active_confidence"]) * 100.0,
            "base_threshold": float(bot_state["base_confidence"]) * 100.0,
            "description": bot_state["calibration_desc"],
        }
    profile = get_strategy_profile(timeframe)
    c_res = DynamicCalibrator.get_calibration(
        rolling_accuracy=rolling_acc["accuracy_pct"],
        evaluated_count=rolling_acc["total"],
        base_threshold=profile.confidence,
        buy_precision_pct=rolling_acc.get("buy_precision_pct"),
        buy_evaluated_count=rolling_acc.get("buy_total"),
    )
    return {
        "mode": c_res["mode"],
        "badge": c_res["badge"],
        "threshold": float(c_res["threshold"]) * 100.0,
        "base_threshold": float(profile.confidence) * 100.0,
        "description": c_res["description"],
    }


def build_bot_status(
    *,
    db_path: str,
    models_dir: str,
    symbol: str,
    timeframe: Optional[str],
    account: Optional[str],
) -> Dict[str, Any]:
    bot_running, bot_pid = _check_is_bot_running(account=account)
    all_bots = get_all_accounts_bot_status()

    with sqlite_readonly_optional(db_path) as conn:
        bot_state = fetch_bot_state(conn, account=account)
        active_symbol = symbol or (bot_state["symbol"] if bot_state else "BTC/USDT")
        active_tf = timeframe or (bot_state["timeframe"] if bot_state else "1h")
        latest_candle, rolling_acc, trade_stats, paper_pnl_usd = query_status_metrics(
            conn, active_symbol, active_tf, account=account
        )
        open_position = fetch_open_position(conn, active_symbol, active_tf, account=account)

    model_storage = ModelPersistence(models_dir=models_dir)
    demo_meta = model_storage.load_metadata(active_symbol, active_tf)
    live_champ_meta = model_storage.load_live_champion_metadata(active_symbol, active_tf)
    meta = (live_champ_meta or demo_meta) if account == "live" else demo_meta
    model_source = "live_champion" if (account == "live" and live_champ_meta) else "demo_latest"
    model_info = {
        "version": int(meta.get("version", 1)) if meta else (bot_state["model_version"] if bot_state else 1),
        "accuracy": (float(meta.get("accuracy", 0.5)) * 100.0) if meta else (
            float(bot_state["model_accuracy"]) * 100.0 if bot_state else 50.0
        ),
        "saved_at": meta.get("saved_at") if meta else None,
        "promoted_at": meta.get("promoted_at") if meta else None,
        "features": meta.get("feature_cols", []) if meta else [],
        "symbol": active_symbol,
        "timeframe": active_tf,
        "source": model_source,
        "is_explicit_champion": bool(account == "live" and live_champ_meta),
    }

    demo_ver, live_ver, newer_demo = has_newer_demo_model(demo_meta, live_champ_meta)
    calib_status = build_calibration_status(bot_state, active_symbol, active_tf, rolling_acc)
    mt5_cfg = mt5_broker.load_mt5_config()
    broker_summary = {
        "provider": mt5_cfg["broker_provider"],
        "has_credentials": mt5_cfg["has_credentials"],
        "login": mt5_cfg["login_str"],
        "server": mt5_cfg["server"],
        "is_demo": mt5_cfg["is_demo"],
        "trading_mode": mt5_cfg["trading_mode"],
        "default_lot": mt5_cfg["default_lot"],
        "trade_amount_usd": mt5_cfg["trade_amount_usd"],
        "package_installed": mt5_broker.is_mt5_package_available(),
    }

    from core.trading.broker_equity import fetch_exness_account_equity

    acc_kind = "live" if (account or "demo").strip().lower() == "live" else "demo"
    exness_eq = fetch_exness_account_equity(account=acc_kind, db_path=db_path)
    sim_cap = (
        float(exness_eq["equity_usd"])
        if (acc_kind == "demo" and exness_eq.get("equity_usd") is not None and float(exness_eq["equity_usd"]) > 0)
        else (1000.0 + paper_pnl_usd)
    )

    return {
        "account": account or "demo",
        "bot_online": bot_running,
        "bot_pid": bot_pid,
        "bots": all_bots,
        "symbol": active_symbol,
        "timeframe": active_tf,
        "bot_active_timeframe": bot_state["timeframe"] if bot_state else active_tf,
        "latest_price": latest_candle["close"] if latest_candle else 0.0,
        "latest_update": latest_candle["datetime_utc"] if latest_candle else None,
        "model": model_info,
        "demo_model_version": demo_ver or None,
        "live_champion_version": live_ver or None,
        "has_newer_demo_model": newer_demo,
        "rolling_accuracy": rolling_acc,
        "calibration": calib_status,
        "trade_stats": trade_stats,
        "simulated_capital": round(sim_cap, 2),
        "exness_equity": exness_eq,
        "open_position": open_position,
        "broker": broker_summary,
    }


def load_crypto_candles(
    *,
    db_path: str,
    symbol: str,
    timeframe: str,
    limit: int,
    source: str,
) -> List[Dict[str, Any]]:
    candles: List[Dict[str, Any]] = []
    with sqlite_readonly_optional(db_path) as conn:
        if conn is not None and table_exists(conn, "ohlcv_candles"):
            try:
                rows = conn.execute(
                    """
                    SELECT timestamp, open, high, low, close, volume
                    FROM ohlcv_candles
                    WHERE symbol = ? AND timeframe = ?
                    ORDER BY timestamp DESC LIMIT ?
                    """,
                    (symbol, timeframe, limit),
                ).fetchall()
                for r in reversed(rows):
                    candles.append({
                        "time": int(r["timestamp"] / 1000),
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "close": float(r["close"]),
                        "volume": float(r["volume"]),
                    })
            except sqlite3.OperationalError:
                pass

    if source == "auto":
        try:
            tf_sec = timeframe_to_seconds(timeframe)
        except Exception:
            tf_sec = 60
        now_sec = int(time.time())
        is_stale = (not candles) or ((now_sec - candles[-1]["time"]) > max(180, tf_sec * 3))
        if is_stale:
            try:
                live_candles = forex_market.fetch_forex_candles(
                    symbol=symbol, timeframe=timeframe, limit=limit
                )
                if live_candles:
                    return live_candles
            except Exception as exc:
                logger.warning(f"[CANDLES] Fallback ao vivo falhou para {symbol} ({timeframe}): {exc}")

    return candles


def load_predictions(
    *,
    db_path: str,
    symbol: str,
    timeframe: str,
    limit: int = 15,
) -> List[Dict[str, Any]]:
    """Retorna as últimas previsões e seus status de validação."""
    with sqlite_readonly_optional(db_path) as conn:
        if conn is None or not table_exists(conn, "predictions"):
            return []
        try:
            rows = conn.execute(
                """
                SELECT id, symbol, timeframe, predicted_at, model_version, prediction, prob_up, prob_down,
                       entry_price, actual_close, actual_direction, is_correct
                FROM predictions
                WHERE symbol = ? AND timeframe = ?
                ORDER BY id DESC LIMIT ?
                """,
                (symbol, timeframe, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            return []


def load_trades(
    *,
    db_path: str,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    limit: int = 20,
    account: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retorna histórico de operações executadas (filtrável por par, timeframe e conta demo/live)."""
    with sqlite_readonly_optional(db_path) as conn:
        if conn is None or not table_exists(conn, "simulated_trades"):
            return []
        try:
            clauses = []
            params: List[Any] = []
            if symbol:
                clauses.append("symbol = ?")
                params.append(symbol)
            if timeframe:
                clauses.append("timeframe = ?")
                params.append(timeframe)
            mode_sql = account_mode_clause(account)
            if mode_sql:
                clauses.append(mode_sql)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            rows = conn.execute(
                f"SELECT * FROM simulated_trades {where_sql} ORDER BY id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            return []
