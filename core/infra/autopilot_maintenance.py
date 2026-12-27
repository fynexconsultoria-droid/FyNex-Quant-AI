"""
Agendador Autopiloto 24/7 — Operação Sem Intervenção (FyNex Quant AI)
=====================================================================
Garante que o sistema possa rodar 7+ dias contínuos sem intervenção manual:
1. A cada 4 horas:
   - Sincroniza Funding Rate, Open Interest e Long/Short Ratio (Binance Futures)
   - Captura spreads reais ao vivo da Exness MT5 (`spread_ticks_agg`)
   - Avalia sinais contrafactuais pendentes (`ai_counterfactual_outcomes`)
2. A cada 24 horas:
   - Atualiza séries macro oficiais FRED (`10Y-2Y`, `FEDFUNDS`, `UNRATE`) e calendário `market_events`
   - Executa backup online atômico do SQLite em `backups/` (rotação automática de 7 dias)
     + `PRAGMA wal_checkpoint(TRUNCATE)` + `ANALYZE` + `PRAGMA optimize`
3. A cada verificação (60s):
   - Vigia se o botão "Algo Trading" do MetaTrader 5 está ativado (alerta imediato no Telegram se desligado!)
   - Dispara o Resumo Diário consolidado às 21h (BRT) no Telegram automaticamente.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.database import TradingDatabase
from core.infra.sqlite import maintain_sqlite_database
from core.logging_setup import BASE_DIR, DEFAULT_DB_PATH, logger

SPREAD_MAP_INTERVAL_SEC = 15 * 60.0        # 15 minutos (mapa de spread real Exness por horário)
MICROSTRUCTURE_INTERVAL_SEC = 4 * 3600.0   # 4 horas
MACRO_CALENDAR_INTERVAL_SEC = 24 * 3600.0  # 24 horas
DB_BACKUP_INTERVAL_SEC = 24 * 3600.0       # 24 horas
DEFAULT_BACKUP_RETENTION_DAYS = 7

_AUTOPILOT_LOCK = threading.Lock()
_LAST_ALGO_TRADING_STATE: Optional[bool] = None
_LAST_ALGO_ALERT_TS: float = 0.0
_ALGO_ALERT_REMIND_SEC = 4 * 3600.0


def _read_ts(db: TradingDatabase, key: str) -> float:
    try:
        raw = db.get_account_setting(key, "0")
        return float(raw or 0.0)
    except Exception:
        return 0.0


def _write_ts(db: TradingDatabase, key: str, ts: float) -> None:
    try:
        db.set_account_setting(key, f"{float(ts):.0f}")
    except Exception:
        pass


def prune_old_telemetry_rows(db_path: str, *, keep_days: int = 90) -> Dict[str, int]:
    """Remove registros antigos de telemetria (`spread_ticks_agg`, `orderflow_metrics`, `session_open_close_reactions`)."""
    removed: Dict[str, int] = {}
    cutoff_ms = int((time.time() - max(7, int(keep_days)) * 86400.0) * 1000)
    cutoff_date = datetime.fromtimestamp(time.time() - max(30, int(keep_days) * 2) * 86400.0, tz=timezone.utc).strftime("%Y-%m-%d")
    try:
        from core.infra.sqlite import connect_sqlite

        with connect_sqlite(db_path, timeout=15.0) as conn:
            for tbl, sql, arg in (
                ("spread_ticks_agg", "DELETE FROM spread_ticks_agg WHERE timestamp < ?", cutoff_ms),
                ("orderflow_metrics", "DELETE FROM orderflow_metrics WHERE timestamp_ms < ?", cutoff_ms),
                ("session_open_close_reactions", "DELETE FROM session_open_close_reactions WHERE session_date < ?", cutoff_date),
            ):
                try:
                    cur = conn.execute(sql, (arg,))
                    removed[tbl] = int(cur.rowcount or 0)
                except Exception:
                    removed[tbl] = 0
    except Exception:
        pass
    return removed


def rotate_daily_backups(backup_dir: str, keep: int = DEFAULT_BACKUP_RETENTION_DAYS) -> int:
    """Mantém apenas os `keep` backups diários mais recentes em `backup_dir` (.db e .db.gz)."""
    p = Path(backup_dir)
    if not p.exists():
        return 0
    files = sorted(
        list(p.glob("trading_data_*.db")) + list(p.glob("trading_data_*.db.gz")),
        key=lambda x: x.stat().st_mtime,
        reverse=True,
    )
    removed = 0
    for old in files[max(1, int(keep)):]:
        try:
            old.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def run_autopilot_tick(
    *,
    db_path: str = DEFAULT_DB_PATH,
    backup_dir: Optional[str] = None,
    now_ts: Optional[float] = None,
    probe_network: bool = True,
    notify_fn: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Executa todas as rotinas autônomas vencidas (idempotente, isolado contra exceções).
    Retorna lista de eventos executados para telemetria e testes.
    """
    global _LAST_ALGO_TRADING_STATE, _LAST_ALGO_ALERT_TS

    now = float(now_ts) if now_ts is not None else time.time()
    events: List[Dict[str, Any]] = []
    db = TradingDatabase(db_path=db_path)

    def _notify(msg: str) -> None:
        if notify_fn is not None:
            try:
                notify_fn(msg)
            except Exception:
                pass
            return
        try:
            from core.notifications.telegram import send_telegram_message

            send_telegram_message(msg)
        except Exception:
            pass

    # 1. Watchdog do botão "Algo Trading" no MetaTrader 5 (evita retcode=10027 silencioso por dias!)
    try:
        from core import mt5 as mt5_broker

        acct = mt5_broker.get_mt5_account_summary()
        if acct and acct.get("connected"):
            algo_on = bool(acct.get("algo_trading_enabled", True))
            with _AUTOPILOT_LOCK:
                prev_algo = _LAST_ALGO_TRADING_STATE
                last_alert = _LAST_ALGO_ALERT_TS
                _LAST_ALGO_TRADING_STATE = algo_on

            if not algo_on and (prev_algo is None or prev_algo is True or (now - last_alert) >= _ALGO_ALERT_REMIND_SEC):
                with _AUTOPILOT_LOCK:
                    _LAST_ALGO_ALERT_TS = now
                _notify(
                    "⚠️ ALGO TRADING DESATIVADO NO METATRADER 5!\n\n"
                    f"• Conta conectada: Exness {acct.get('account_type', 'DEMO')} (login {acct.get('login')})\n"
                    "• Problema: o botão 'Algo Trading' no topo do MT5 está vermelho (retcode 10027).\n"
                    "• Ação: clique em 'Algo Trading' no MetaTrader 5 para liberar as operações da IA."
                )
                events.append({"task": "mt5_algo_trading_disabled", "login": acct.get("login")})
            elif algo_on and prev_algo is False:
                _notify(
                    f"✅ ALGO TRADING REATIVADO NO METATRADER 5!\n"
                    f"• Conta Exness {acct.get('account_type', 'DEMO')} (login {acct.get('login')}) pronta para operar."
                )
                events.append({"task": "mt5_algo_trading_recovered", "login": acct.get("login")})
    except Exception as exc:
        logger.debug(f"[AUTOPILOT] Aviso watchdog Algo Trading MT5: {exc}")

    # 1.5 A cada 15 minutos: Mapa de Spread & Liquidez real da Exness MT5 por horário
    last_sp = _read_ts(db, "autopilot_last_spread_map_ts")
    if (now - last_sp) >= SPREAD_MAP_INTERVAL_SEC:
        _write_ts(db, "autopilot_last_spread_map_ts", now)
        try:
            from core.intelligence.microstructure import MicrostructureStore

            sp_15m = MicrostructureStore(db_path=db_path).sync_live_mt5_spreads()
            if sp_15m:
                events.append({"task": "mt5_spread_map_15m", "spreads_captured": len(sp_15m)})
        except Exception as exc:
            logger.debug(f"[AUTOPILOT] Falha na coleta 15m de spreads MT5: {exc}")

    # 2. A cada 4 horas: Microestrutura + Candles MT5 incrementais + Feature Store / Labels + Contrafactual
    last_ms = _read_ts(db, "autopilot_last_microstructure_ts")
    if (now - last_ms) >= MICROSTRUCTURE_INTERVAL_SEC:
        _write_ts(db, "autopilot_last_microstructure_ts", now)
        try:
            from core.data.pipeline_upgrades import (
                sync_feature_store_and_labels,
                sync_mt5_candles_incremental,
            )
            from core.intelligence.counterfactual import CounterfactualLearningStore
            from core.intelligence.market_context import refresh_all_symbols_context
            from core.intelligence.microstructure import MicrostructureStore

            ms = MicrostructureStore(db_path=db_path)
            of_res = ms.sync_crypto_orderflow() if probe_network else {}
            sp_res = ms.sync_live_mt5_spreads()
            mt5_c_res = sync_mt5_candles_incremental(db_path=db_path, target_candles=80) if probe_network else {"candles_saved": 0}
            fs_res = sync_feature_store_and_labels(db_path=db_path, max_new_per_series=80)
            cf_res = CounterfactualLearningStore(db_path=db_path).evaluate_pending_counterfactuals(
                feed_adaptive_memory=True
            )
            mc_res = refresh_all_symbols_context(db_path=db_path, timeframe="4h")
            corr_pairs = 0
            exec_analyzed = 0
            try:
                from core.intelligence.db_analytics import DatabaseAnalyticsStore

                db_an = DatabaseAnalyticsStore(db_path=db_path)
                corr_pairs = int(db_an.refresh_correlations(timeframe="4h").get("pairs_updated", 0))
                exec_analyzed = int(db_an.refresh_execution_analytics().get("analyzed_new_trades", 0))
            except Exception as an_err:
                logger.debug(f"[AUTOPILOT] Falha no analytics 4h (correlação/MAE-MFE): {an_err}")
            events.append({
                "task": "microstructure_4h_sync",
                "orderflow_synced": len(of_res),
                "spreads_captured": len(sp_res),
                "mt5_candles_saved": int(mt5_c_res.get("candles_saved", 0)),
                "features_upserted": int(fs_res.get("features_upserted", 0)),
                "labels_upserted": int(fs_res.get("labels_upserted", 0)),
                "counterfactual_resolved": int(cf_res.get("resolved", 0)),
                "market_context_updated": len(mc_res),
                "corr_pairs_updated": corr_pairs,
                "exec_analytics_added": exec_analyzed,
            })
        except Exception as exc:
            logger.debug(f"[AUTOPILOT] Falha no sync 4h de microestrutura: {exc}")

    # 3. A cada 24 horas: Séries Macro (OHLCV + FRED) e Calendário Econômico de Alto Impacto
    last_mac = _read_ts(db, "autopilot_last_macro_sync_ts")
    if (now - last_mac) >= MACRO_CALENDAR_INTERVAL_SEC:
        _write_ts(db, "autopilot_last_macro_sync_ts", now)
        try:
            from core.intelligence.macro_calendar import MacroCalendarStore

            mc = MacroCalendarStore(db_path=db_path)
            ohlcv_res = mc.sync_from_ohlcv_candles(limit_per_series=60)
            fred_res = mc.sync_fred_public_series(max_rows=120) if probe_network else {}
            ev_added = mc.seed_upcoming_macro_calendar(months_ahead=6)
            events.append({
                "task": "macro_calendar_24h_sync",
                "ohlcv_series": len(ohlcv_res),
                "fred_series": len(fred_res),
                "events_added": ev_added,
            })
        except Exception as exc:
            logger.debug(f"[AUTOPILOT] Falha no sync 24h de macro/calendário: {exc}")

    # 4. A cada 24 horas: Backup online atômico do SQLite (rotação 7 dias) + WAL checkpoint + optimize
    last_bak = _read_ts(db, "autopilot_last_db_backup_ts")
    if (now - last_bak) >= DB_BACKUP_INTERVAL_SEC and os.path.exists(db_path):
        _write_ts(db, "autopilot_last_db_backup_ts", now)
        try:
            bdir = backup_dir or os.path.join(BASE_DIR, "backups")
            day_tag = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y%m%d")
            bak_file = os.path.join(bdir, f"trading_data_{day_tag}.db.gz")
            maint = maintain_sqlite_database(
                db_path,
                vacuum=False,
                analyze=True,
                backup_path=bak_file,
                compress_gzip=True,
            )
            pruned_rows = prune_old_telemetry_rows(db_path, keep_days=90)
            pruned = rotate_daily_backups(bdir, keep=DEFAULT_BACKUP_RETENTION_DAYS)
            lake_exported = 0
            try:
                from core.data.cold_lake import export_ohlcv_to_cold_lake

                lake_res = export_ohlcv_to_cold_lake(db_path=db_path)
                lake_exported = int(lake_res.get("exported", 0))
            except Exception as lake_err:
                logger.debug(f"[AUTOPILOT] Falha no sync 24h do Data Lake: {lake_err}")
            events.append({
                "task": "sqlite_daily_backup_and_maintenance",
                "integrity": maint.get("integrity"),
                "backup_path": maint.get("backup_path", bak_file),
                "backup_size_mb": maint.get("backup_size_mb", 0.0),
                "pruned_old_backups": pruned,
                "pruned_telemetry_rows": sum(pruned_rows.values()),
                "cold_lake_exported": lake_exported,
            })
            if maint.get("integrity") != "ok":
                _notify(f"🚨 ALERTA DE INTEGRIDADE DO BANCO SQLITE: {maint.get('integrity')}")
            # Auditoria diária de qualidade de dados + backfill automático + retenção/nuvem
            try:
                from core.data.pipeline_upgrades import (
                    audit_and_heal_data_quality,
                    sync_cloud_backup_and_retention,
                )

                dq = audit_and_heal_data_quality(db_path=db_path, auto_heal=bool(probe_network))
                events.append({
                    "task": "data_quality_24h_audit",
                    "healthy": dq.get("healthy"),
                    "stale_count": len(dq.get("stale_series") or []),
                    "healed_candles": int(dq.get("healed_candles", 0)),
                })
                if not dq.get("healthy") and not os.environ.get("PYTEST_CURRENT_TEST"):
                    stale_txt = ", ".join(s["symbol"] for s in (dq.get("stale_series") or [])[:5]) or "nenhuma"
                    anom_txt = ", ".join(a["symbol"] for a in (dq.get("anomalies") or [])[:5]) or "nenhuma"
                    _notify(
                        "🩺 AUDITORIA DE QUALIDADE DE DADOS (SQLite)\n"
                        f"• Séries atrasadas: {stale_txt}\n"
                        f"• Anomalias OHLCV: {anom_txt}\n"
                        f"• Candles recuperados via MT5: {dq.get('healed_candles', 0)}"
                    )
                if not os.environ.get("PYTEST_CURRENT_TEST"):
                    sync_cloud_backup_and_retention(db_path=db_path, backups_dir=bdir)
            except Exception as dq_err:
                logger.debug(f"[AUTOPILOT] Aviso na auditoria/nuvem 24h: {dq_err}")
        except Exception as exc:
            logger.warning(f"[AUTOPILOT] Falha no backup diário SQLite: {exc}")

    # 5. Resumo Diário consolidado automático no Telegram às 21h (BRT)
    try:
        from core.notifications.daily_summary import maybe_send_scheduled_daily_summary

        now_dt = datetime.fromtimestamp(now, tz=timezone.utc)
        if maybe_send_scheduled_daily_summary(db_path=db_path, now_utc=now_dt):
            events.append({"task": "daily_summary_21h_sent"})
    except Exception as exc:
        logger.debug(f"[AUTOPILOT] Aviso no resumo diário agendado: {exc}")

    # 6. Watchdog de Inatividade de Sinais (> 48h sem abrir/fechar trade em dias úteis, cooldown 24h)
    try:
        now_dt = datetime.fromtimestamp(now, tz=timezone.utc)
        last_inact_alert = _read_ts(db, "autopilot_last_inactivity_alert_ts")
        if now_dt.weekday() < 5 and (now - last_inact_alert) >= 86400.0 and not os.environ.get("PYTEST_CURRENT_TEST"):
            with db._get_connection() as conn:
                ts_candidates: List[float] = []
                for q_sql in (
                    "SELECT MAX(opened_at) FROM xtb_positions",
                    "SELECT MAX(closed_at) FROM xtb_trades",
                    "SELECT MAX(exit_time) FROM simulated_trades",
                ):
                    try:
                        val = conn.execute(q_sql).fetchone()[0]
                        if val:
                            dt_parsed = datetime.strptime(str(val)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                            ts_candidates.append(dt_parsed.timestamp())
                    except Exception:
                        pass
                if ts_candidates:
                    hours_idle = (now - max(ts_candidates)) / 3600.0
                    if hours_idle >= 48.0:
                        _write_ts(db, "autopilot_last_inactivity_alert_ts", now)
                        max_p_row = conn.execute(
                            "SELECT ROUND(MAX(prob_up)*100.0, 1) FROM predictions "
                            "WHERE symbol = 'BTC/USDT' AND timeframe = '4h' AND predicted_at >= datetime('now', '-48 hours')"
                        ).fetchone()
                        max_p_txt = f"{max_p_row[0]}%" if (max_p_row and max_p_row[0] is not None) else "n/a"
                        _notify(
                            f"⏳ ALERTA DE INATIVIDADE DE SINAIS ({hours_idle:.0f}h sem trades)\n"
                            f"• Nenhuma operação aberta/fechada nas últimas {hours_idle:.1f}h.\n"
                            f"• Maior prob. BTC 4h (48h): {max_p_txt}\n"
                            f"• Verifique filtros de guarda ou liquidez de mercado no Dashboard."
                        )
                        events.append({"task": "inactivity_48h_alert_sent", "hours_idle": round(hours_idle, 1)})
    except Exception as exc:
        logger.debug(f"[AUTOPILOT] Aviso no watchdog de inatividade: {exc}")

    return events


def reset_autopilot_runtime_state() -> None:
    """Auxiliar para testes unitários limparem estado em memória."""
    global _LAST_ALGO_TRADING_STATE, _LAST_ALGO_ALERT_TS
    with _AUTOPILOT_LOCK:
        _LAST_ALGO_TRADING_STATE = None
        _LAST_ALGO_ALERT_TS = 0.0
