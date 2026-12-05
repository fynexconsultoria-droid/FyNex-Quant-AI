"""
Serviço de Contas (Demo vs Conta Real) e Governança de Modelos (FyNex Quant AI)
===============================================================================
"""

from __future__ import annotations

import logging
import re
import sqlite3
from typing import Any, Dict, Optional

from core import mt5 as mt5_broker
from core.database import TradingDatabase

logger = logging.getLogger("QuantTradingBot")
from core.infra.sqlite import sqlite_readonly_optional, table_exists
from core.markets.xtb_desk import DEFAULT_XTB_CAPITAL_USD
from core.ml import ModelPersistence, promote_and_record_champion
from core.trading.live_approvals import LiveOrderApprovalStore
from dashboard.bot_controller import get_all_accounts_bot_status
from dashboard.schemas import OPERATIONAL_TIMEFRAME_PATTERN, SYMBOL_PATTERN
from dashboard.services.db_queries import (
    fetch_bot_state,
    fetch_open_position,
    has_newer_demo_model,
    query_account_trade_summary,
)

_SYMBOL_RE = re.compile(SYMBOL_PATTERN)
_TF_RE = re.compile(OPERATIONAL_TIMEFRAME_PATTERN)


def build_live_readiness(symbol: str, champion_meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    import trading_bot

    mt5_cfg = mt5_broker.load_mt5_config()
    has_mt5_real = bool(mt5_cfg["has_credentials"]) and not bool(mt5_cfg["is_demo"])
    has_keys = bool(mt5_cfg["has_credentials"])
    is_prod_keys = has_mt5_real
    live_flag_enabled = bool(getattr(trading_bot, "LIVE_TRADING_ENABLED", False))
    has_champion = champion_meta is not None

    broker_detail = (
        f"Exness MT5 Produção ({mt5_cfg['server']} • #{mt5_cfg['login_str']})"
        if has_mt5_real
        else (
            f"Exness MT5 Demo ({mt5_cfg['server']})"
            if mt5_cfg["has_credentials"]
            else "Configure sua conta Exness no MetaTrader 5"
        )
    )

    checks = [
        {
            "key": "broker_keys",
            "label": "Corretora Exness / MetaTrader 5 (Produção)",
            "ok": is_prod_keys,
            "detail": broker_detail,
        },
        {
            "key": "champion_model",
            "label": "Modelo Campeão Promovido",
            "ok": has_champion,
            "detail": (
                f"v{champion_meta['version']} ({float(champion_meta.get('accuracy', 0.0)) * 100:.1f}%)"
                if has_champion
                else "Promova o melhor modelo treinado da Conta Demo"
            ),
        },
        {
            "key": "live_safety_lock",
            "label": "Trava de Segurança LIVE_TRADING_ENABLED",
            "ok": live_flag_enabled,
            "detail": (
                "Liberada para envio de ordens reais"
                if live_flag_enabled
                else "Bloqueada por segurança (LIVE_TRADING_ENABLED = False em trading_bot.py)"
            ),
        },
        {
            "key": "risk_limits",
            "label": "Gestão de Risco & SL/TP Nativo MT5",
            "ok": True,
            "detail": (
                f"Alocação ${mt5_cfg['trade_amount_usd']:.0f} • Perda máx/dia ${mt5_cfg['max_daily_loss_usd']:.0f} "
                f"• Lote padrão {mt5_cfg['default_lot']:.2f}"
            ),
        },
    ]
    return {
        "ready": all(c["ok"] for c in checks),
        "has_keys": has_keys,
        "is_production_keys": is_prod_keys,
        "live_trading_enabled": live_flag_enabled,
        "has_promoted_champion": has_champion,
        "symbol": symbol,
        "checks": checks,
    }


def format_model_card(meta: Optional[Dict[str, Any]], *, is_explicit_champion: bool = False) -> Optional[Dict[str, Any]]:
    if not meta:
        return None
    val = meta.get("validation") if isinstance(meta.get("validation"), dict) else {}
    return {
        "version": int(meta.get("version", 1)),
        "accuracy_pct": round(float(meta.get("accuracy", 0.5)) * 100.0, 2),
        "precision_buy_pct": round(float(val.get("precision_buy", meta.get("accuracy", 0.5))) * 100.0, 2),
        "profit_factor": round(float(val.get("profit_factor", 0.0)), 2),
        "roc_auc": round(float(val.get("roc_auc", 0.5)), 3),
        "model_type": str(val.get("model_type", meta.get("model_type", "ensemble"))),
        "saved_at": meta.get("saved_at"),
        "promoted_at": meta.get("promoted_at"),
        "promoted_by": meta.get("promoted_by"),
        "notes": meta.get("notes", ""),
        "is_explicit_champion": is_explicit_champion,
        "symbol": meta.get("symbol"),
        "timeframe": meta.get("timeframe"),
    }


def _read_account_policy_from_conn(conn: Optional[sqlite3.Connection]) -> Dict[str, Any]:
    policy = {
        "auto_promote_to_live": True,
        "demo_always_on_training": True,
        "live_high_potential_only": True,
        "live_min_confidence_pct": 72,
        "live_min_potential_score": 78,
        "live_min_risk_reward": 1.5,
        "live_micro_compound_enabled": True,
        "live_compound_alloc_pct": 40,
        "live_min_order_usdt": 10.0,
    }
    if conn is None or not table_exists(conn, "account_settings"):
        return policy
    try:
        rows = conn.execute(
            """
            SELECT key, value FROM account_settings
            WHERE key IN (
                'auto_promote_to_live', 'demo_always_on_training', 'live_high_potential_only',
                'live_min_confidence_pct', 'live_min_potential_score', 'live_min_risk_reward',
                'live_micro_compound_enabled', 'live_compound_alloc_pct', 'live_min_order_usdt'
            )
            """
        ).fetchall()
        smap = {str(r["key"]): str(r["value"]).strip() for r in rows}
        truthy = ("1", "true", "yes", "sim", "on")
        if "auto_promote_to_live" in smap:
            policy["auto_promote_to_live"] = smap["auto_promote_to_live"].lower() in truthy
        if "demo_always_on_training" in smap:
            policy["demo_always_on_training"] = smap["demo_always_on_training"].lower() in truthy
        if "live_high_potential_only" in smap:
            policy["live_high_potential_only"] = smap["live_high_potential_only"].lower() in truthy
        if "live_min_confidence_pct" in smap:
            policy["live_min_confidence_pct"] = max(60, min(90, int(float(smap["live_min_confidence_pct"]))))
        if "live_min_potential_score" in smap:
            policy["live_min_potential_score"] = max(60, min(95, int(float(smap["live_min_potential_score"]))))
        if "live_min_risk_reward" in smap:
            policy["live_min_risk_reward"] = max(1.1, min(4.0, round(float(smap["live_min_risk_reward"]), 2)))
        if "live_micro_compound_enabled" in smap:
            policy["live_micro_compound_enabled"] = smap["live_micro_compound_enabled"].lower() in truthy
        if "live_compound_alloc_pct" in smap:
            policy["live_compound_alloc_pct"] = max(20, min(65, int(float(smap["live_compound_alloc_pct"]))))
        if "live_min_order_usdt" in smap:
            policy["live_min_order_usdt"] = max(5.0, min(50.0, round(float(smap["live_min_order_usdt"]), 2)))
    except (sqlite3.OperationalError, ValueError, TypeError):
        pass
    return policy


def build_accounts_overview(
    *,
    db_path: str,
    models_dir: str,
    symbol: str,
    timeframe: str,
) -> Dict[str, Any]:
    bots = get_all_accounts_bot_status()
    model_storage = ModelPersistence(models_dir=models_dir)
    demo_meta = model_storage.load_metadata(symbol, timeframe)
    live_champ_meta = model_storage.load_live_champion_metadata(symbol, timeframe)
    available_versions = model_storage.list_available_versions(symbol, timeframe)

    demo_model = format_model_card(demo_meta, is_explicit_champion=False)
    live_model = (
        format_model_card(live_champ_meta, is_explicit_champion=True)
        if live_champ_meta
        else format_model_card(demo_meta, is_explicit_champion=False)
    )
    _, _, newer_demo = has_newer_demo_model(demo_meta, live_champ_meta)

    demo_state = live_state = None
    demo_trades_pair = query_account_trade_summary(None, is_live=False)
    demo_trades_all = query_account_trade_summary(None, is_live=False)
    live_trades_pair = query_account_trade_summary(None, is_live=True)
    live_trades_all = query_account_trade_summary(None, is_live=True)
    demo_open_pos = live_open_pos = None
    xtb_realized = 0.0
    policy = _read_account_policy_from_conn(None)
    promotions: list[Dict[str, Any]] = []

    with sqlite_readonly_optional(db_path) as conn:
        if conn is not None:
            demo_state = fetch_bot_state(conn, "demo")
            live_state = fetch_bot_state(conn, "live")
            demo_trades_pair = query_account_trade_summary(conn, is_live=False, symbol=symbol, timeframe=timeframe)
            demo_trades_all = query_account_trade_summary(conn, is_live=False)
            live_trades_pair = query_account_trade_summary(conn, is_live=True, symbol=symbol, timeframe=timeframe)
            live_trades_all = query_account_trade_summary(conn, is_live=True)
            demo_open_pos = fetch_open_position(conn, symbol, timeframe, account="demo")
            live_open_pos = fetch_open_position(conn, symbol, timeframe, account="live")
            if table_exists(conn, "xtb_trades"):
                try:
                    base_id = 0
                    if table_exists(conn, "account_settings"):
                        br = conn.execute(
                            "SELECT value FROM account_settings WHERE key = 'xtb_pnl_baseline_id'"
                        ).fetchone()
                        if br and br["value"]:
                            try:
                                base_id = max(0, int(float(br["value"])))
                            except (TypeError, ValueError):
                                base_id = 0
                    if base_id > 0:
                        xr = conn.execute(
                            "SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM xtb_trades WHERE id > ?",
                            (base_id,),
                        ).fetchone()
                    else:
                        xr = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM xtb_trades").fetchone()
                    xtb_realized = float(xr["s"] or 0.0) if xr else 0.0
                except sqlite3.OperationalError:
                    pass
            policy = _read_account_policy_from_conn(conn)
            if table_exists(conn, "model_promotions"):
                try:
                    pr_rows = conn.execute(
                        """
                        SELECT id, symbol, timeframe, model_version, model_type, accuracy,
                               precision_buy, profit_factor, promoted_by, notes, promoted_at
                        FROM model_promotions
                        ORDER BY id DESC LIMIT 15
                        """
                    ).fetchall()
                    promotions = [dict(r) for r in pr_rows]
                except sqlite3.OperationalError:
                    pass

    mt5_cfg = mt5_broker.load_mt5_config()
    readiness = build_live_readiness(symbol, live_champ_meta)
    try:
        pending_approvals_count = LiveOrderApprovalStore(db_path).count_pending()
    except Exception as exc:
        logger.warning(f"[ACCOUNTS] Falha ao contar aprovações pendentes: {exc}")
        pending_approvals_count = 0

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "demo": {
            "account": "demo",
            "label": "Conta Demo • Treinamento IA",
            "bot_online": bots["demo"]["running"],
            "bot_pid": bots["demo"]["pid"],
            "bot_state": demo_state,
            "trading_mode": (demo_state.get("trading_mode") if demo_state else "paper"),
            "has_broker_demo": bool(mt5_cfg["has_credentials"]) and bool(mt5_cfg["is_demo"]),
            "broker_server": mt5_cfg["server"] if mt5_cfg["is_demo"] else "",
            "simulated_capital_usd": round(DEFAULT_XTB_CAPITAL_USD + demo_trades_all["total_pnl_usd"], 2),
            "xtb_simulated_capital_usd": round(DEFAULT_XTB_CAPITAL_USD + xtb_realized, 2),
            "trade_stats": demo_trades_pair,
            "trade_stats_all": demo_trades_all,
            "open_position": demo_open_pos,
            "active_model": demo_model,
            "log_file": "logs/trading_bot_demo.log",
        },
        "live": {
            "account": "live",
            "label": "Conta Real • Dinheiro Real",
            "bot_online": bots["live"]["running"],
            "bot_pid": bots["live"]["pid"],
            "bot_state": live_state,
            "trading_mode": "live",
            "has_keys": bool(readiness["is_production_keys"]),
            "broker_server": mt5_cfg["server"] if readiness["is_production_keys"] else "",
            "is_production_keys": readiness["is_production_keys"],
            "trade_amount_usdt": mt5_cfg["trade_amount_usd"],
            "max_daily_loss_usdt": mt5_cfg["max_daily_loss_usd"],
            "max_trades_per_day": mt5_cfg["max_trades_per_day"],
            "default_lot": mt5_cfg["default_lot"],
            "trade_stats": live_trades_pair,
            "trade_stats_all": live_trades_all,
            "open_position": live_open_pos,
            "champion_model": live_model,
            "has_explicit_champion": live_champ_meta is not None,
            "has_newer_demo_model": newer_demo,
            "pending_approvals_count": pending_approvals_count,
            "readiness": readiness,
            "log_file": "logs/trading_bot_live.log",
        },
        "policy": {
            "auto_evolve_both_accounts": policy["auto_promote_to_live"],
            **policy,
        },
        "available_versions": available_versions,
        "promotions": promotions,
    }


def update_account_policy_service(
    *,
    db_path: str,
    models_dir: str,
    payload: Any,
) -> Dict[str, Any]:
    from dashboard.bot_controller import ensure_demo_training_bot_running, set_demo_manual_pause

    db = TradingDatabase(db_path=db_path)
    db.set_account_setting("auto_promote_to_live", "1" if payload.auto_promote_to_live else "0")

    if payload.demo_always_on_training is not None:
        db.set_account_setting("demo_always_on_training", "1" if payload.demo_always_on_training else "0")
        if payload.demo_always_on_training:
            set_demo_manual_pause(False)
            try:
                ensure_demo_training_bot_running()
            except Exception:
                pass
    if payload.live_high_potential_only is not None:
        db.set_account_setting("live_high_potential_only", "1" if payload.live_high_potential_only else "0")
    if payload.live_min_confidence_pct is not None:
        db.set_account_setting("live_min_confidence_pct", str(max(60, min(90, int(payload.live_min_confidence_pct)))))
    if payload.live_min_potential_score is not None:
        db.set_account_setting("live_min_potential_score", str(max(60, min(95, int(payload.live_min_potential_score)))))
    if payload.live_micro_compound_enabled is not None:
        db.set_account_setting("live_micro_compound_enabled", "1" if payload.live_micro_compound_enabled else "0")
    if payload.live_compound_alloc_pct is not None:
        db.set_account_setting("live_compound_alloc_pct", str(max(20, min(65, int(payload.live_compound_alloc_pct)))))

    synced_version = None
    if payload.auto_promote_to_live and payload.symbol and payload.timeframe:
        sym = payload.symbol.strip().upper()
        tf = payload.timeframe.strip().lower()
        if _SYMBOL_RE.match(sym) and _TF_RE.match(tf):
            storage = ModelPersistence(models_dir=models_dir)
            d_ver, l_ver, _ = has_newer_demo_model(
                storage.load_metadata(sym, tf),
                storage.load_live_champion_metadata(sym, tf),
            )
            if d_ver > l_ver:
                try:
                    promote_and_record_champion(
                        storage,
                        db,
                        symbol=sym,
                        timeframe=tf,
                        version=d_ver,
                        promoted_by="auto",
                        notes="Sincronização imediata ao ativar auto-evolução nas duas contas",
                        fallback_accuracy=0.5,
                    )
                    synced_version = d_ver
                except Exception as sync_err:
                    logger.warning(f"[ACCOUNTS] Auto-promoção imediata rejeitada pelo gate: {sync_err}")
                    synced_version = None

    demo_always = db.is_demo_always_on_enabled()
    live_pol = db.get_live_potential_policy()

    return {
        "status": "updated",
        "synced_version": synced_version,
        "policy": {
            "auto_promote_to_live": bool(payload.auto_promote_to_live),
            "auto_evolve_both_accounts": bool(payload.auto_promote_to_live),
            "demo_always_on_training": demo_always,
            **live_pol,
        },
        "message": (
            f"Política atualizada: Demo {'sempre treinando 24/7' if demo_always else 'sob demanda'} • "
            f"Conta Real {'Sniper (Só Alto Potencial: ≥' + str(live_pol['live_min_confidence_pct']) + '% IA / ' + str(live_pol['live_min_potential_score']) + ' pts)' if live_pol['live_high_potential_only'] else 'filtro padrão'}"
            + (f" • Modelo v{synced_version} sincronizado!" if synced_version else ".")
        ),
    }
