"""
Serviço de Analytics Financeiro Consolidado e Exportação CSV (FyNex Quant AI)
=============================================================================
Decomposto em funções puras: carga unificada, posições abertas, KPIs do período,
curva de equity/drawdown/Sharpe, breakdowns por ativo/categoria/motivo, heatmap
de 35 dias e serialização CSV segura contra formula injection.
"""

from __future__ import annotations

import csv
import io
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from core.exchange.connection import TICKER_CACHE
from core.infra.sqlite import sqlite_readonly_optional, table_exists
from core.infra.utils import parse_utc_str, to_float as _safe_float
from core.markets.catalog import MARKET_INSTRUMENTS
from core.markets.xtb_desk import DEFAULT_XTB_CAPITAL_USD, XTBDeskStore
from core.markets.yahoo_feed import FOREX_QUOTE_CACHE
from dashboard.services.db_queries import account_mode_clause

PERIOD_DAYS: Dict[str, Optional[float]] = {
    "24h": 1.0,
    "7d": 7.0,
    "30d": 30.0,
    "90d": 90.0,
    "all": None,
}

CATEGORY_LABELS: Dict[str, str] = {
    "forex": "Forex (Moedas)",
    "commodities": "Metais & Commodities",
    "indices": "Índices Globais",
    "crypto": "Criptomoedas",
}

REASON_LABELS: Dict[str, str] = {
    "TAKE_PROFIT": "Take Profit",
    "STOP_LOSS": "Stop Loss",
    "BREAKEVEN": "Breakeven",
    "TRAILING_STOP": "Trailing Stop",
    "MANUAL": "Fechamento Manual",
    "SIGNAL": "Sinal da IA",
    "OUTRO": "Outro",
}


def infer_category(symbol: str, raw_cat: Optional[str] = None) -> str:
    cat = (raw_cat or "").strip().lower()
    if cat in CATEGORY_LABELS:
        return cat
    inst = MARKET_INSTRUMENTS.get((symbol or "").upper())
    if inst and inst.get("category") in CATEGORY_LABELS:
        return str(inst["category"])
    sym_u = (symbol or "").upper()
    if sym_u.endswith("/USDT") or sym_u.endswith("/USDC"):
        return "crypto"
    if sym_u.startswith(("XAU/", "XAG/", "XPT/", "OIL/", "BRENT/", "NATGAS/", "COPPER/", "REMX/")):
        return "commodities"
    if sym_u.startswith(("US500/", "US100/", "DAX/", "SPX/")):
        return "indices"
    return "forex"


def normalize_reason(raw_reason: Optional[str], pnl_usd: float) -> str:
    r = (raw_reason or "").strip().upper()
    if "TAKE" in r or r == "TP":
        return "TAKE_PROFIT"
    if "BREAKEVEN" in r or r == "BE":
        return "BREAKEVEN"
    if "TRAIL" in r:
        return "TRAILING_STOP"
    if "STOP" in r or r == "SL":
        return "STOP_LOSS"
    if "MANUAL" in r:
        return "MANUAL"
    if "SIGNAL" in r or "AI" in r or "SELL" in r:
        return "SIGNAL"
    if not r:
        return "TAKE_PROFIT" if pnl_usd > 0 else ("STOP_LOSS" if pnl_usd < 0 else "BREAKEVEN")
    return "OUTRO"


def csv_safe(val: Any) -> str:
    s = str(val if val is not None else "")
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def load_unified_trades(
    conn: sqlite3.Connection,
    source: str,
    account: str = "all",
) -> List[Dict[str, Any]]:
    trades: List[Dict[str, Any]] = []

    if account != "live" and source in ("all", "xtb") and table_exists(conn, "xtb_trades"):
        try:
            rows = conn.execute(
                """
                SELECT id, symbol, category, side, lots, leverage,
                       entry_price, exit_price, margin_usd, pnl_usd, pnl_pct,
                       reason, opened_at, closed_at
                FROM xtb_trades
                ORDER BY closed_at ASC, id ASC
                """
            ).fetchall()
            for r in rows:
                dt = parse_utc_str(r["closed_at"]) or parse_utc_str(r["opened_at"])
                pnl_usd = _safe_float(r["pnl_usd"], 0.0)
                sym = str(r["symbol"] or "")
                trades.append({
                    "uid": f"xtb_{r['id']}",
                    "source": "xtb",
                    "source_label": "Mesa XTB (Demo)",
                    "symbol": sym,
                    "category": infer_category(sym, r["category"]),
                    "side": str(r["side"] or "BUY").upper(),
                    "size_label": f"{_safe_float(r['lots'], 0.0):.2f} lotes ({int(_safe_float(r['leverage'], 1.0))}x)",
                    "notional_margin_usd": _safe_float(r["margin_usd"], 0.0),
                    "entry_price": _safe_float(r["entry_price"], 0.0),
                    "exit_price": _safe_float(r["exit_price"], 0.0),
                    "pnl_usd": round(pnl_usd, 2),
                    "pnl_pct": round(_safe_float(r["pnl_pct"], 0.0), 2),
                    "reason": normalize_reason(r["reason"], pnl_usd),
                    "raw_reason": str(r["reason"] or ""),
                    "opened_at": str(r["opened_at"] or ""),
                    "closed_at": str(r["closed_at"] or ""),
                    "_dt": dt,
                })
        except sqlite3.OperationalError:
            pass

    if source in ("all", "bot") and table_exists(conn, "simulated_trades"):
        try:
            mode_sql = account_mode_clause(account if account in ("demo", "live") else None)
            where_sql = f"WHERE {mode_sql}" if mode_sql else ""
            rows = conn.execute(
                f"""
                SELECT id, symbol, timeframe, entry_time, exit_time,
                       entry_price, exit_price, reason, pnl_pct, pnl_usd,
                       mode, quantity
                FROM simulated_trades
                {where_sql}
                ORDER BY exit_time ASC, id ASC
                """
            ).fetchall()
            for r in rows:
                dt = parse_utc_str(r["exit_time"]) or parse_utc_str(r["entry_time"])
                pnl_usd = _safe_float(r["pnl_usd"], 0.0)
                sym = str(r["symbol"] or "BTC/USDT")
                qty = _safe_float(r["quantity"], 0.0)
                entry_p = _safe_float(r["entry_price"], 0.0)
                mode_tag = str(r["mode"] or "paper").upper()
                trades.append({
                    "uid": f"bot_{r['id']}",
                    "source": "bot",
                    "source_label": f"Robô ({mode_tag})",
                    "symbol": sym,
                    "category": infer_category(sym, "crypto"),
                    "side": "BUY",
                    "size_label": f"{qty:.5f} un." if qty > 0 else f"${entry_p:,.2f}",
                    "notional_margin_usd": round(qty * entry_p, 2) if qty > 0 and entry_p > 0 else 50.0,
                    "entry_price": entry_p,
                    "exit_price": _safe_float(r["exit_price"], 0.0),
                    "pnl_usd": round(pnl_usd, 2),
                    "pnl_pct": round(_safe_float(r["pnl_pct"], 0.0), 2),
                    "reason": normalize_reason(r["reason"], pnl_usd),
                    "raw_reason": str(r["reason"] or ""),
                    "opened_at": str(r["entry_time"] or ""),
                    "closed_at": str(r["exit_time"] or ""),
                    "_dt": dt,
                })
        except sqlite3.OperationalError:
            pass

    trades.sort(key=lambda t: (t["_dt"] or datetime(1970, 1, 1, tzinfo=timezone.utc), t["uid"]))
    return trades


def compute_open_positions_metrics(
    conn: sqlite3.Connection,
    source: str,
    account: str = "all",
) -> Tuple[int, float, float, List[Dict[str, Any]]]:
    """Retorna `(count, used_margin_usd, floating_pnl_usd, open_items)` usando cotações em cache."""
    open_items: List[Dict[str, Any]] = []
    used_margin = 0.0
    floating_pnl = 0.0

    if account != "live" and source in ("all", "xtb") and table_exists(conn, "xtb_positions"):
        try:
            rows = conn.execute(
                """
                SELECT id, symbol, category, side, lots, contract_size, leverage,
                       entry_price, margin_usd, sl_price, tp_price, opened_at
                FROM xtb_positions
                ORDER BY opened_at DESC
                """
            ).fetchall()
            for r in rows:
                sym = str(r["symbol"] or "")
                side = str(r["side"] or "BUY").upper()
                entry = _safe_float(r["entry_price"], 0.0)
                lots = _safe_float(r["lots"], 0.0)
                csize = _safe_float(r["contract_size"], 1.0)
                margin = _safe_float(r["margin_usd"], 0.0)
                used_margin += margin

                cur_price = entry
                q = FOREX_QUOTE_CACHE.peek(sym)
                if isinstance(q, dict):
                    cand = _safe_float(q.get("bid") if side == "BUY" else q.get("ask"), 0.0) or _safe_float(q.get("price"), 0.0)
                    if cand > 0:
                        cur_price = cand
                else:
                    tq = TICKER_CACHE.peek(f"ticker:0:{sym}") or TICKER_CACHE.peek(f"ticker:1:{sym}")
                    if isinstance(tq, dict):
                        cand = _safe_float(tq.get("bid") if side == "BUY" else tq.get("ask"), 0.0) or _safe_float(tq.get("last"), 0.0)
                        if cand > 0:
                            cur_price = cand

                pnl = XTBDeskStore.calculate_pnl_usd(sym, side, lots, csize, entry, cur_price)
                floating_pnl += pnl
                open_items.append({
                    "source": "xtb",
                    "symbol": sym,
                    "category": infer_category(sym, r["category"]),
                    "side": side,
                    "margin_usd": round(margin, 2),
                    "entry_price": entry,
                    "current_price": cur_price,
                    "floating_pnl_usd": round(pnl, 2),
                    "opened_at": str(r["opened_at"] or ""),
                })
        except sqlite3.OperationalError:
            pass

    if source in ("all", "bot") and table_exists(conn, "open_positions"):
        try:
            mode_sql = account_mode_clause(account if account in ("demo", "live") else None)
            mode_filter = f" AND {mode_sql}" if mode_sql else ""
            rows = conn.execute(
                f"""
                SELECT symbol, mode, entry_price, quantity, entry_time
                FROM open_positions
                WHERE status = 'OPEN'{mode_filter}
                """
            ).fetchall()
            for r in rows:
                sym = str(r["symbol"] or "BTC/USDT")
                entry = _safe_float(r["entry_price"], 0.0)
                qty = _safe_float(r["quantity"], 0.0)
                cost = qty * entry
                used_margin += cost
                cur_price = entry
                tq = TICKER_CACHE.peek(f"ticker:0:{sym}") or TICKER_CACHE.peek(f"ticker:1:{sym}")
                if isinstance(tq, dict):
                    cand = _safe_float(tq.get("bid"), 0.0) or _safe_float(tq.get("last"), 0.0)
                    if cand > 0:
                        cur_price = cand
                pnl = (cur_price - entry) * qty
                floating_pnl += pnl
                open_items.append({
                    "source": "bot",
                    "symbol": sym,
                    "category": infer_category(sym, "crypto"),
                    "side": "BUY",
                    "margin_usd": round(cost, 2),
                    "entry_price": entry,
                    "current_price": cur_price,
                    "floating_pnl_usd": round(pnl, 2),
                    "opened_at": str(r["entry_time"] or ""),
                })
        except sqlite3.OperationalError:
            pass

    return len(open_items), round(used_margin, 2), round(floating_pnl, 2), open_items


def _compute_period_kpis(period_trades: List[Dict[str, Any]], realized_period: float) -> Dict[str, Any]:
    total_trades = len(period_trades)
    wins = sum(1 for t in period_trades if t["pnl_usd"] > 0)
    losses = sum(1 for t in period_trades if t["pnl_usd"] < 0)
    breakevens = total_trades - wins - losses
    win_rate_pct = round((wins / total_trades) * 100.0, 1) if total_trades > 0 else 0.0

    gross_profit = round(sum(t["pnl_usd"] for t in period_trades if t["pnl_usd"] > 0), 2)
    gross_loss = round(abs(sum(t["pnl_usd"] for t in period_trades if t["pnl_usd"] < 0)), 2)
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = 9.99
    else:
        profit_factor = 0.0

    avg_win = round(gross_profit / wins, 2) if wins > 0 else 0.0
    avg_loss = round(gross_loss / losses, 2) if losses > 0 else 0.0
    payoff_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else (9.99 if avg_win > 0 else 0.0)
    expectancy_usd = round(realized_period / total_trades, 2) if total_trades > 0 else 0.0
    best_trade = round(max((t["pnl_usd"] for t in period_trades), default=0.0), 2)
    worst_trade = round(min((t["pnl_usd"] for t in period_trades), default=0.0), 2)

    current_streak = 0
    for t in reversed(period_trades):
        p = t["pnl_usd"]
        if p == 0:
            continue
        if current_streak == 0:
            current_streak = 1 if p > 0 else -1
        elif (current_streak > 0 and p > 0) or (current_streak < 0 and p < 0):
            current_streak += 1 if p > 0 else -1
        else:
            break

    return {
        "total_trades": total_trades,
        "wins": wins,
        "losses": losses,
        "breakevens": breakevens,
        "win_rate_pct": win_rate_pct,
        "gross_profit_usd": gross_profit,
        "gross_loss_usd": gross_loss,
        "profit_factor": profit_factor,
        "avg_win_usd": avg_win,
        "avg_loss_usd": avg_loss,
        "payoff_ratio": payoff_ratio,
        "expectancy_usd": expectancy_usd,
        "best_trade_usd": best_trade,
        "worst_trade_usd": worst_trade,
        "current_streak": current_streak,
    }


def _build_equity_curve_and_sharpe(
    period_trades: List[Dict[str, Any]],
    *,
    period_start_capital: float,
    source_key: str,
    open_count: int,
    floating_pnl: float,
    now: datetime,
) -> Tuple[List[Dict[str, Any]], float, float, float]:
    equity_curve: List[Dict[str, Any]] = []
    running_equity = period_start_capital
    peak_equity = max(running_equity, 1.0)
    max_dd_usd = 0.0
    max_dd_pct = 0.0

    start_label = (
        period_trades[0]["closed_at"][:10]
        if period_trades and period_trades[0]["closed_at"]
        else now.strftime("%Y-%m-%d")
    )
    equity_curve.append({
        "label": "Início",
        "date": start_label,
        "equity": round(running_equity, 2),
        "cumulative_pnl": 0.0,
        "drawdown_pct": 0.0,
        "trade_pnl": 0.0,
        "symbol": "Capital Base",
        "source": source_key,
    })

    trade_returns: List[float] = []
    cum_pnl = 0.0
    for idx, t in enumerate(period_trades, start=1):
        prev_eq = max(running_equity, 1.0)
        pnl = t["pnl_usd"]
        trade_returns.append(pnl / prev_eq)
        running_equity += pnl
        cum_pnl += pnl
        if running_equity > peak_equity:
            peak_equity = running_equity
        dd_usd = max(0.0, peak_equity - running_equity)
        dd_pct = (dd_usd / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        max_dd_usd = max(max_dd_usd, dd_usd)
        max_dd_pct = max(max_dd_pct, dd_pct)
        dt = t["_dt"]
        equity_curve.append({
            "label": dt.strftime("%d/%m %H:%M") if dt else f"#{idx}",
            "date": dt.strftime("%Y-%m-%d") if dt else "",
            "equity": round(running_equity, 2),
            "cumulative_pnl": round(cum_pnl, 2),
            "drawdown_pct": round(-dd_pct, 2),
            "trade_pnl": round(pnl, 2),
            "symbol": t["symbol"],
            "source": t["source_label"],
        })

    if open_count > 0 or len(equity_curve) == 1:
        live_eq = round(running_equity + floating_pnl, 2)
        if live_eq > peak_equity:
            peak_equity = live_eq
        live_dd_pct = ((peak_equity - live_eq) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
        equity_curve.append({
            "label": "Agora (Vivo)",
            "date": now.strftime("%Y-%m-%d"),
            "equity": live_eq,
            "cumulative_pnl": round(cum_pnl + floating_pnl, 2),
            "drawdown_pct": round(-max(0.0, live_dd_pct), 2),
            "trade_pnl": round(floating_pnl, 2),
            "symbol": f"{open_count} aberta(s)" if open_count else "Sem posição aberta",
            "source": "Ao Vivo",
        })

    sharpe_ratio = 0.0
    if len(trade_returns) >= 2:
        mean_r = sum(trade_returns) / len(trade_returns)
        var_r = sum((r - mean_r) ** 2 for r in trade_returns) / (len(trade_returns) - 1)
        std_r = math.sqrt(max(0.0, var_r))
        if std_r > 1e-9:
            sharpe_ratio = round((mean_r / std_r) * math.sqrt(min(len(trade_returns), 252)), 2)

    return equity_curve, round(max_dd_usd, 2), round(max_dd_pct, 2), sharpe_ratio


def _build_breakdowns(
    period_trades: List[Dict[str, Any]],
    open_items: List[Dict[str, Any]],
    now: datetime,
) -> Dict[str, List[Dict[str, Any]]]:
    daily_map: Dict[str, Dict[str, Any]] = {}
    monthly_map: Dict[str, Dict[str, Any]] = {}
    asset_map: Dict[str, Dict[str, Any]] = {}
    cat_map: Dict[str, Dict[str, Any]] = {}
    reason_map: Dict[str, Dict[str, Any]] = {}

    for t in period_trades:
        dt = t["_dt"]
        day_key = dt.strftime("%Y-%m-%d") if dt else now.strftime("%Y-%m-%d")
        mon_key = day_key[:7]
        pnl = t["pnl_usd"]
        is_win = 1 if pnl > 0 else 0
        is_loss = 1 if pnl < 0 else 0

        d_entry = daily_map.setdefault(day_key, {"date": day_key, "pnl_usd": 0.0, "trades": 0, "wins": 0, "losses": 0})
        d_entry["pnl_usd"] = round(d_entry["pnl_usd"] + pnl, 2)
        d_entry["trades"] += 1
        d_entry["wins"] += is_win
        d_entry["losses"] += is_loss

        m_entry = monthly_map.setdefault(mon_key, {"month": mon_key, "pnl_usd": 0.0, "trades": 0, "wins": 0})
        m_entry["pnl_usd"] = round(m_entry["pnl_usd"] + pnl, 2)
        m_entry["trades"] += 1
        m_entry["wins"] += is_win

        sym = t["symbol"]
        a_entry = asset_map.setdefault(sym, {
            "symbol": sym, "category": t["category"], "trades": 0, "wins": 0, "losses": 0,
            "pnl_usd": 0.0, "gross_profit": 0.0, "gross_loss": 0.0,
        })
        a_entry["trades"] += 1
        a_entry["wins"] += is_win
        a_entry["losses"] += is_loss
        a_entry["pnl_usd"] = round(a_entry["pnl_usd"] + pnl, 2)
        if pnl > 0:
            a_entry["gross_profit"] = round(a_entry["gross_profit"] + pnl, 2)
        elif pnl < 0:
            a_entry["gross_loss"] = round(a_entry["gross_loss"] + abs(pnl), 2)

        cat = t["category"]
        c_entry = cat_map.setdefault(cat, {
            "category": cat, "label": CATEGORY_LABELS.get(cat, cat.title()),
            "trades": 0, "pnl_usd": 0.0, "volume_margin_usd": 0.0,
        })
        c_entry["trades"] += 1
        c_entry["pnl_usd"] = round(c_entry["pnl_usd"] + pnl, 2)
        c_entry["volume_margin_usd"] = round(c_entry["volume_margin_usd"] + max(1.0, t["notional_margin_usd"]), 2)

        rk = t["reason"]
        r_entry = reason_map.setdefault(rk, {
            "reason": rk, "label": REASON_LABELS.get(rk, rk.title()), "count": 0, "pnl_usd": 0.0,
        })
        r_entry["count"] += 1
        r_entry["pnl_usd"] = round(r_entry["pnl_usd"] + pnl, 2)

    if not cat_map and open_items:
        for op in open_items:
            cat = op["category"]
            c_entry = cat_map.setdefault(cat, {
                "category": cat, "label": CATEGORY_LABELS.get(cat, cat.title()),
                "trades": 0, "pnl_usd": 0.0, "volume_margin_usd": 0.0,
            })
            c_entry["trades"] += 1
            c_entry["pnl_usd"] = round(c_entry["pnl_usd"] + op["floating_pnl_usd"], 2)
            c_entry["volume_margin_usd"] = round(c_entry["volume_margin_usd"] + max(1.0, op["margin_usd"]), 2)

    daily_pnl = sorted(daily_map.values(), key=lambda x: x["date"])
    monthly_pnl = [
        {**m, "win_rate_pct": round((m["wins"] / m["trades"]) * 100.0, 1) if m["trades"] > 0 else 0.0}
        for m in sorted(monthly_map.values(), key=lambda x: x["month"])
    ]
    asset_breakdown = [
        {
            **a,
            "win_rate_pct": round((a["wins"] / a["trades"]) * 100.0, 1) if a["trades"] > 0 else 0.0,
            "avg_pnl_usd": round(a["pnl_usd"] / a["trades"], 2) if a["trades"] > 0 else 0.0,
        }
        for a in asset_map.values()
    ]
    asset_breakdown.sort(key=lambda x: (-x["pnl_usd"], -x["trades"]))

    total_vol = sum(c["volume_margin_usd"] for c in cat_map.values()) or 1.0
    category_allocation = [
        {**c, "share_pct": round((c["volume_margin_usd"] / total_vol) * 100.0, 1)}
        for c in sorted(cat_map.values(), key=lambda x: -x["volume_margin_usd"])
    ]

    total_reasons = sum(r["count"] for r in reason_map.values()) or 1
    exit_reasons = [
        {**r, "share_pct": round((r["count"] / total_reasons) * 100.0, 1)}
        for r in sorted(reason_map.values(), key=lambda x: -x["count"])
    ]

    return {
        "daily_pnl": daily_pnl,
        "monthly_pnl": monthly_pnl,
        "asset_breakdown": asset_breakdown,
        "category_allocation": category_allocation,
        "exit_reasons": exit_reasons,
    }


def _build_calendar_35d(all_trades: List[Dict[str, Any]], now: datetime) -> List[Dict[str, Any]]:
    daily_cal: Dict[str, Dict[str, Any]] = {}
    for t in all_trades:
        dt = t["_dt"]
        if not dt:
            continue
        dk = dt.strftime("%Y-%m-%d")
        ce = daily_cal.setdefault(dk, {"pnl_usd": 0.0, "trades": 0, "wins": 0})
        ce["pnl_usd"] = round(ce["pnl_usd"] + t["pnl_usd"], 2)
        ce["trades"] += 1
        if t["pnl_usd"] > 0:
            ce["wins"] += 1

    today_utc = now.date()
    return [
        {
            "date": (d := today_utc - timedelta(days=offset)).strftime("%Y-%m-%d"),
            "day_label": d.strftime("%d/%m"),
            "weekday": d.weekday(),
            **(info := daily_cal.get(d.strftime("%Y-%m-%d"), {"pnl_usd": 0.0, "trades": 0, "wins": 0})),
        }
        for offset in range(34, -1, -1)
    ]


def build_finance_overview(
    db_path: str,
    period: str = "30d",
    source: str = "all",
    now_utc: Optional[datetime] = None,
    account: str = "all",
) -> Dict[str, Any]:
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    period_key = period if period in PERIOD_DAYS else "30d"
    account_key = account if account in ("all", "demo", "live") else "all"
    source_key = "bot" if account_key == "live" else (source if source in ("all", "xtb", "bot") else "all")

    all_trades: List[Dict[str, Any]] = []
    open_count, used_margin, floating_pnl, open_items = 0, 0.0, 0.0, []

    with sqlite_readonly_optional(db_path) as conn:
        if conn is not None:
            all_trades = load_unified_trades(conn, source_key, account=account_key)
            open_count, used_margin, floating_pnl, open_items = compute_open_positions_metrics(
                conn, source_key, account=account_key
            )

    days_window = PERIOD_DAYS[period_key]
    cutoff = (now - timedelta(days=days_window)) if days_window is not None else None
    base_capital = 0.0 if account_key == "live" else (DEFAULT_XTB_CAPITAL_USD if source_key in ("all", "xtb") else 1000.0)

    prior_pnl = 0.0
    period_trades: List[Dict[str, Any]] = []
    for t in all_trades:
        dt = t["_dt"]
        if cutoff is not None and dt is not None and dt < cutoff:
            prior_pnl += t["pnl_usd"]
        else:
            period_trades.append(t)

    period_start_capital = round(base_capital + prior_pnl, 2)
    realized_total_all_time = round(sum(t["pnl_usd"] for t in all_trades), 2)
    realized_period = round(sum(t["pnl_usd"] for t in period_trades), 2)
    net_period_pnl = round(realized_period + floating_pnl, 2)
    balance_usd = round(base_capital + realized_total_all_time, 2)
    equity_usd = round(balance_usd + floating_pnl, 2)
    free_margin_usd = round(max(0.0, equity_usd - used_margin), 2)
    margin_level_pct = round((equity_usd / used_margin) * 100.0, 1) if used_margin > 0 else None
    roi_pct = round((net_period_pnl / period_start_capital) * 100.0, 2) if period_start_capital > 0 else 0.0

    kpis = _compute_period_kpis(period_trades, realized_period)
    equity_curve, max_dd_usd, max_dd_pct, sharpe_ratio = _build_equity_curve_and_sharpe(
        period_trades,
        period_start_capital=period_start_capital,
        source_key=source_key,
        open_count=open_count,
        floating_pnl=floating_pnl,
        now=now,
    )
    breakdowns = _build_breakdowns(period_trades, open_items, now)
    calendar_35d = _build_calendar_35d(all_trades, now)
    ledger = [{k: v for k, v in t.items() if k != "_dt"} for t in reversed(period_trades[-250:])]

    return {
        "summary": {
            "account": account_key,
            "period": period_key,
            "source": source_key,
            "starting_capital_usd": period_start_capital,
            "balance_usd": balance_usd,
            "equity_usd": equity_usd,
            "realized_pnl_usd": realized_period,
            "realized_all_time_usd": realized_total_all_time,
            "floating_pnl_usd": floating_pnl,
            "net_pnl_usd": net_period_pnl,
            "roi_pct": roi_pct,
            "used_margin_usd": used_margin,
            "free_margin_usd": free_margin_usd,
            "margin_level_pct": margin_level_pct,
            "open_positions_count": open_count,
            **kpis,
            "max_drawdown_usd": max_dd_usd,
            "max_drawdown_pct": max_dd_pct,
            "sharpe_ratio": sharpe_ratio,
        },
        "equity_curve": equity_curve,
        **breakdowns,
        "calendar_35d": calendar_35d,
        "open_positions": open_items,
        "ledger": ledger,
    }


def build_finance_csv(data: Dict[str, Any]) -> bytes:
    """Serializa o extrato financeiro em CSV UTF-8 com BOM e proteção contra formula injection."""
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf, delimiter=";")
    writer.writerow([
        "Fechamento_UTC", "Origem", "Ativo", "Classe", "Lado",
        "Volume", "Entrada", "Saida", "Motivo", "PnL_USD", "ROI_Pct",
    ])
    for row in data["ledger"]:
        writer.writerow([
            csv_safe(row.get("closed_at", "")),
            csv_safe(row.get("source_label", "")),
            csv_safe(row.get("symbol", "")),
            csv_safe(CATEGORY_LABELS.get(row.get("category", ""), row.get("category", ""))),
            csv_safe(row.get("side", "")),
            csv_safe(row.get("size_label", "")),
            f"{_safe_float(row.get('entry_price'), 0.0):.6f}",
            f"{_safe_float(row.get('exit_price'), 0.0):.6f}",
            csv_safe(row.get("reason", "")),
            f"{_safe_float(row.get('pnl_usd'), 0.0):.2f}",
            f"{_safe_float(row.get('pnl_pct'), 0.0):.2f}",
        ])
    return buf.getvalue().encode("utf-8")
