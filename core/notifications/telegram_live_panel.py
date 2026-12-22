"""
Painel Ao Vivo de Telemetria IA & Servidor no Telegram (FyNex Quant AI)
=======================================================================
Gera e mantém atualizada (via `editMessageText`, sem poluir o chat) uma
mensagem executiva fixada no Telegram com acompanhamento em tempo real:
  1. Servidor & Infraestrutura (API Local, CPU, RAM, Bateria/Tomada, MT5 Exness)
  2. Cérebro da IA (Modelo ativo, Heartbeat, última previsão, Shadow v5 ONNX/LGBM, Regime)
  3. Operações & Performance (Saldo/Equity Exness, posições abertas e placar de trades)
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import psutil

from core.database import TradingDatabase
from core.infra.sqlite import sqlite_connection
from core.logging_setup import DEFAULT_DB_PATH, DEFAULT_MODELS_DIR
from core.notifications.telegram import (
    edit_telegram_message,
    pin_telegram_message,
    send_telegram_message,
)
from core.notifications.tg_format import (
    HtmlMessage,
    card,
    duration,
    esc,
    mini_bar,
    money,
    parse_utc,
    pnl_icon,
    section,
    status_dot,
    table,
)

logger = logging.getLogger("QuantTradingBot")

LIVE_PANEL_MSG_ID_KEY = "telegram_live_panel_msg_id"
LIVE_PANEL_ENABLED_KEY = "telegram_live_panel_enabled"

LIVE_PANEL_KEYBOARD: Dict[str, Any] = {
    "inline_keyboard": [
        [
            {"text": "🔄 Atualizar Agora", "callback_data": "cmd:aovivo"},
            {"text": "📌 Novo Painel Fixo", "callback_data": "cmd:aovivo_novo"},
        ],
        [
            {"text": "🤖 Status IA", "callback_data": "cmd:status"},
            {"text": "🧠 IA v5 & Shadow", "callback_data": "cmd:v5"},
        ],
        [
            {"text": "📈 Operações", "callback_data": "cmd:operacoes"},
            {"text": "🌐 Conexões", "callback_data": "cmd:servidor"},
        ],
        [
            {"text": "🎛️ Controle Total", "callback_data": "cmd:controle"},
            {"text": "🏠 Menu Principal", "callback_data": "cmd:menu"},
        ],
    ]
}


def _safe_server_metrics() -> Dict[str, Any]:
    cpu_pct = 0.0
    ram_pct = 0.0
    ram_used_gb = 0.0
    ram_total_gb = 0.0
    uptime_sec = 0.0
    power_label = "N/A"
    try:
        cpu_pct = float(psutil.cpu_percent(interval=0.1))
    except Exception:
        pass
    try:
        vm = psutil.virtual_memory()
        ram_pct = float(vm.percent)
        ram_used_gb = vm.used / (1024 ** 3)
        ram_total_gb = vm.total / (1024 ** 3)
    except Exception:
        pass
    try:
        uptime_sec = max(0.0, time.time() - float(psutil.boot_time()))
    except Exception:
        pass
    try:
        batt = psutil.sensors_battery()
        if batt is None:
            power_label = "AC (Desktop)"
        else:
            plug_txt = "Tomada" if batt.power_plugged else "Bateria"
            power_label = f"{int(round(batt.percent))}% ({plug_txt})"
    except Exception:
        pass
    return {
        "cpu_pct": cpu_pct,
        "ram_pct": ram_pct,
        "ram_used_gb": ram_used_gb,
        "ram_total_gb": ram_total_gb,
        "uptime_sec": uptime_sec,
        "power_label": power_label,
    }


def _read_ai_snapshot(db_path: str) -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "bot": {},
        "pred": {},
        "shadow": {},
        "trades_summary": {"total": 0, "wins": 0, "losses": 0, "pnl_usd": 0.0},
        "open_local": [],
    }
    if not db_path or not os.path.exists(db_path):
        return snap
    try:
        with sqlite_connection(db_path, timeout=5.0, readonly=True) as conn:
            tables = {
                r[0]
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "bot_state" in tables:
                row = conn.execute("SELECT * FROM bot_state ORDER BY id DESC LIMIT 1").fetchone()
                if row:
                    snap["bot"] = dict(row)
            if "predictions" in tables:
                row = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 1").fetchone()
                if row:
                    snap["pred"] = dict(row)
            if "shadow_predictions" in tables:
                row = conn.execute("SELECT * FROM shadow_predictions ORDER BY id DESC LIMIT 1").fetchone()
                if row:
                    snap["shadow"] = dict(row)
            if "xtb_trades" in tables:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS n,
                           SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) AS wins,
                           SUM(CASE WHEN pnl_usd < 0 THEN 1 ELSE 0 END) AS losses,
                           COALESCE(SUM(pnl_usd), 0.0) AS pnl
                    FROM xtb_trades
                    """
                ).fetchone()
                if row:
                    snap["trades_summary"] = {
                        "total": int(row["n"] or 0),
                        "wins": int(row["wins"] or 0),
                        "losses": int(row["losses"] or 0),
                        "pnl_usd": float(row["pnl"] or 0.0),
                    }
            if "xtb_positions" in tables:
                rows = conn.execute(
                    "SELECT symbol, side, lots, entry_price, sl_price, tp_price, mt5_ticket "
                    "FROM xtb_positions WHERE COALESCE(status, 'OPEN') = 'OPEN' ORDER BY id DESC LIMIT 5"
                ).fetchall()
                snap["open_local"] = [dict(r) for r in rows]
    except Exception as exc:
        logger.debug("Aviso ao ler snapshot IA para painel ao vivo: %s", exc)
    return snap


def build_live_telemetry_panel(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    probe_network: bool = True,
) -> HtmlMessage:
    """Constrói o card HTML executivo do Painel Ao Vivo (IA + Servidor + Operações)."""
    from core.infra.connectivity_hub import collect_connectivity_hub

    hub = collect_connectivity_hub(
        db_path=db_path,
        probe_network=probe_network,
        force_refresh=False,
    )
    sys_m = _safe_server_metrics()
    ai_s = _read_ai_snapshot(db_path)

    api = hub.get("api") or {}
    bots = hub.get("bots") or {}
    mt5 = hub.get("mt5") or {}
    db_info = hub.get("database") or {}
    health_score = int(hub.get("health_score", 0))

    # --- 1. Bloco Servidor & Infraestrutura ---
    api_txt = (
        f"ON ({api.get('latency_ms')}ms)"
        if api.get("online")
        else f"OFF ({api.get('error') or 'sem resposta'})"
    )
    demo_txt = f"ON (PID {bots.get('demo_pid')})" if bots.get("demo_running") else "OFF"
    live_txt = f"ON (PID {bots.get('live_pid')})" if bots.get("live_running") else "STANDBY"
    mt5_txt = (
        f"ON • {str(mt5.get('mode') or 'DEMO').upper()} ({mt5.get('latency_ms')}ms)"
        if mt5.get("connected")
        else ("AGUARDANDO" if mt5.get("configured") else "N/CFG")
    )

    srv_rows: List[Tuple[str, str]] = [
        ("API Local", f"{status_dot(api.get('online'))} {api_txt}"),
        ("Robô Demo", f"{status_dot(bots.get('demo_running'))} {demo_txt}"),
        ("Robô Live", f"{'💎' if bots.get('live_running') else '🛡️'} {live_txt}"),
        ("Exness MT5", f"{status_dot(mt5.get('connected'), warn=bool(mt5.get('configured') and not mt5.get('connected')))} {mt5_txt}"),
        ("CPU / RAM", f"{sys_m['cpu_pct']:.0f}% {mini_bar(sys_m['cpu_pct'])} | {sys_m['ram_pct']:.0f}% ({sys_m['ram_used_gb']:.1f}/{sys_m['ram_total_gb']:.0f}G)"),
        ("Energia", f"{sys_m['power_label']} · Up {duration(sys_m['uptime_sec'])}"),
        ("Banco DB", f"{status_dot(db_info.get('ok'))} {int(db_info.get('candles') or 0):,} velas ({db_info.get('size_mb', 0)} MB)"),
    ]
    sec_server = section(f"🖥️ SERVIDOR & INFRAESTRUTURA — SAÚDE {health_score}%", [table(srv_rows)])

    # --- 2. Bloco Cérebro IA em Tempo Real ---
    bot = ai_s["bot"]
    pred = ai_s["pred"]
    sh = ai_s["shadow"]

    hb_age_txt = "—"
    hb_dt = parse_utc(bot.get("updated_at"))
    if hb_dt is not None:
        age_s = max(0.0, (datetime.now(timezone.utc) - hb_dt).total_seconds())
        hb_age_txt = f"há {duration(age_s)}"

    model_ver = bot.get("model_version") or "—"
    tf_label = bot.get("timeframe") or "4h"
    sym_label = bot.get("symbol") or "BTC/USDT"
    act_conf = float(bot.get("active_confidence") or 0.65) * 100.0
    cal_mode = bot.get("calibration_mode") or "CALIBRAÇÃO"

    ai_lines: List[str] = [
        f"• <b>Motor Ativo:</b> <code>v{esc(model_ver)}</code> ({esc(sym_label)} • {esc(tf_label)}) · Heartbeat <b>{esc(hb_age_txt)}</b>",
        f"• <b>Régua de Confiança:</b> <code>{act_conf:.0f}%</code> ({esc(cal_mode)})",
    ]
    if pred:
        p_up = float(pred.get("prob_up") or 0.0) * 100.0
        p_dn = float(pred.get("prob_down") or (1.0 - float(pred.get("prob_up") or 0.0))) * 100.0
        p_price = float(pred.get("entry_price") or 0.0)
        p_dir = "COMPRA" if int(pred.get("prediction") or 0) == 1 else "AGUARDAR"
        ai_lines.append(
            f"• <b>Última Inferência:</b> {esc(p_dir)} @ <code>{money(p_price)}</code> "
            f"(↑<code>{p_up:.1f}%</code> / ↓<code>{p_dn:.1f}%</code>)"
        )
    if sh:
        ens = float(sh.get("prob_ensemble") or 0.0) * 100.0
        lgb = float(sh.get("prob_lgbm") or 0.0) * 100.0
        seq = float(sh.get("prob_seqnet") or 0.0) * 100.0
        reg = str(sh.get("regime") or "—")
        ai_lines.append(
            f"• <b>Shadow v5:</b> Ensemble <code>{ens:.1f}%</code> "
            f"(LGBM <code>{lgb:.1f}%</code> · ONNX <code>{seq:.1f}%</code>) · Regime <code>{esc(reg)}</code>"
        )
    sec_ai = section("🧠 CÉREBRO IA (TEMPO REAL)", ai_lines)

    # --- 3. Bloco Conta Exness & Operações ---
    mt5_positions: List[Dict[str, Any]] = []
    bal_val: Optional[float] = None
    eq_val: Optional[float] = None
    free_m_val: Optional[float] = None
    if probe_network and mt5.get("connected") and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            from core.mt5 import get_mt5_health, list_mt5_open_positions

            mh = get_mt5_health()
            if mh.get("connected"):
                bal_val = float(mh.get("balance") or 0.0)
                eq_val = float(mh.get("equity") or 0.0)
                free_m_val = float(mh.get("free_margin") or 0.0)
                mt5_positions = list_mt5_open_positions() or []
        except Exception:
            pass

    op_lines: List[str] = []
    if bal_val is not None and eq_val is not None:
        flt = eq_val - bal_val
        op_lines.append(
            f"• <b>Exness ({esc(str(mt5.get('mode') or 'DEMO').upper())}):</b> "
            f"Saldo <code>{money(bal_val)}</code> · Equity <code>{money(eq_val)}</code> "
            f"({pnl_icon(flt)} <code>{money(flt, signed=True)}</code>)"
        )
        if free_m_val is not None:
            op_lines.append(f"• <b>Margem Livre:</b> <code>{money(free_m_val)}</code>")

    ts = ai_s["trades_summary"]
    if ts["total"] > 0:
        wr = (ts["wins"] / ts["total"]) * 100.0
        op_lines.append(
            f"• <b>Histórico Fechado:</b> <code>{ts['total']}</code> trades "
            f"(<code>{ts['wins']}G / {ts['losses']}P</code> · WR <code>{wr:.1f}%</code>) · "
            f"{pnl_icon(ts['pnl_usd'])} <code>{money(ts['pnl_usd'], signed=True)}</code>"
        )
    else:
        op_lines.append("• <b>Histórico Fechado:</b> nenhuma operação concluída ainda")

    if mt5_positions:
        op_lines.append(f"• <b>Posições Abertas ({len(mt5_positions)}):</b>")
        for p in mt5_positions[:4]:
            pnl_p = float(p.get("profit_usd") or 0.0) + float(p.get("swap_usd") or 0.0)
            op_lines.append(
                f"   {pnl_icon(pnl_p)} <code>{esc(p.get('symbol'))}</code> {esc(p.get('side'))} "
                f"{p.get('lots')}L → <code>{money(pnl_p, signed=True)}</code>"
            )
    elif ai_s["open_local"]:
        op_lines.append(f"• <b>Posições Abertas ({len(ai_s['open_local'])}):</b>")
        for p in ai_s["open_local"][:4]:
            op_lines.append(
                f"   ▫️ <code>{esc(p.get('symbol'))}</code> {esc(p.get('side'))} {p.get('lots')}L @ <code>{p.get('entry_price')}</code>"
            )
    else:
        op_lines.append("• <b>Posições Abertas:</b> nenhuma (IA aguardando setup)")

    sec_ops = section("💼 CONTA & OPERAÇÕES AO VIVO", op_lines)

    return card(
        "📡 PAINEL AO VIVO — FYNEX QUANT AI",
        [sec_server, sec_ai, sec_ops],
        subtitle="Atualização automática a cada 60s · Toque nos botões abaixo para navegar",
        footer_extra="Monitoramento 24/7",
    )


def publish_or_refresh_live_panel(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    probe_network: bool = True,
    force_new: bool = False,
    pin_new: bool = True,
) -> Dict[str, Any]:
    """
    Atualiza a mensagem fixada do Painel Ao Vivo no Telegram via `editMessageText`.
    Se `force_new=True` (ou se não houver mensagem salva), envia uma nova e fixa no topo.
    """
    db = TradingDatabase(db_path=db_path)
    panel_html = build_live_telemetry_panel(
        db_path=db_path,
        models_dir=models_dir,
        probe_network=probe_network,
    )

    saved_id_raw = db.get_account_setting(LIVE_PANEL_MSG_ID_KEY, "0")
    try:
        saved_id = int(saved_id_raw or 0)
    except (TypeError, ValueError):
        saved_id = 0

    if not force_new and saved_id > 0:
        ed = edit_telegram_message(
            saved_id,
            panel_html,
            reply_markup=LIVE_PANEL_KEYBOARD,
            parse_mode="HTML",
        )
        if ed.get("ok"):
            return {"ok": True, "mode": "edited", "message_id": saved_id}
        if not ed.get("not_found"):
            return {"ok": False, "mode": "edit_failed", "message_id": saved_id, "error": ed.get("error")}

    res = send_telegram_message(
        panel_html,
        reply_markup=LIVE_PANEL_KEYBOARD,
        parse_mode="HTML",
        disable_notification=not force_new,
    )
    msg_id = res.get("message_id")
    if res.get("sent") and msg_id:
        db.set_account_setting(LIVE_PANEL_MSG_ID_KEY, str(msg_id))
        db.set_account_setting(LIVE_PANEL_ENABLED_KEY, "1")
        if pin_new:
            pin_telegram_message(int(msg_id), disable_notification=True)
        return {"ok": True, "mode": "sent_new", "message_id": int(msg_id)}
    return {"ok": False, "mode": "send_failed", "error": res.get("error")}


def is_live_panel_enabled(db_path: str = DEFAULT_DB_PATH) -> bool:
    try:
        db = TradingDatabase(db_path=db_path)
        raw = str(db.get_account_setting(LIVE_PANEL_ENABLED_KEY, "1") or "1").strip().lower()
        return raw in ("1", "true", "yes", "sim", "on")
    except Exception:
        return True
