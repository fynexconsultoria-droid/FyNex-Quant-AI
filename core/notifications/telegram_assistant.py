"""
Central Interativa Telegram, Alertas IA/Mercado & Monitor de Servidor API/Site (FyNex Quant AI)
===============================================================================================
Amplia a comunicação bidirecional no Telegram para o administrador autorizado:
1. Comandos interativos (`/status`, `/mercado`, `/metas`, `/microcaixa`, `/operacoes`,
   `/servidor`, `/site`, `/api`, `/pendentes`, `/resumo`, `/ajuda`) + teclado inline rápido.
2. Respostas em linguagem natural via `core.ai_chat` para qualquer pergunta sobre IA,
   ativos, operações, erros, metas ou conectividade.
3. Monitor proativo 24/7 (daemon no servidor) que vigia e alerta automaticamente sobre:
   - Subida/encerramento, quedas e recuperação do Servidor da API e do Site Público;
   - Mudanças de regime de mercado (4h), detecção de estagnação/drift e metas batidas;
   - Boletim periódico (4h) consolidado de IA + Mercado + Conectividade.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from core.database import TradingDatabase
from core.infra.sqlite import sqlite_connection
from core.logging_setup import DEFAULT_DB_PATH, DEFAULT_MODELS_DIR
from core.notifications.telegram import (
    flush_telegram_outbox,
    get_telegram_config,
    get_telegram_delivery_health,
    send_telegram_message,
    set_telegram_bot_commands,
)

logger = logging.getLogger("QuantTradingBot")

TELEGRAM_BOT_COMMANDS: List[Dict[str, str]] = [
    {"command": "aovivo", "description": "Painel ao vivo (IA, Servidor, MT5 e Operacoes em tempo real)"},
    {"command": "menu", "description": "Menu principal interativo da FyNex IA"},
    {"command": "controle", "description": "Controle remoto total (ligar/parar robo, Kill-Switch, treinar)"},
    {"command": "v5", "description": "IA v5: Rede Neural ONNX, LightGBM Global, Shadow e Drift"},
    {"command": "aprendizado", "description": "Evolucao dos pesos globais (juros, bolsas, politica) e licoes"},
    {"command": "status", "description": "Status da IA, robos 4h/1d e modelos ativos"},
    {"command": "mercado", "description": "Panorama macro, bolsas, VIX, curva 10Y-2Y e politica"},
    {"command": "eventos", "description": "Calendario economico (FOMC, CPI, Payroll, COPOM)"},
    {"command": "microcaixa", "description": "Banca base R$ 300 -> escada 2x -> 4x (Demo e Real)"},
    {"command": "operacoes", "description": "Posicoes abertas e resultado das ultimas operacoes"},
    {"command": "metas", "description": "Progresso das 8 metas infinitas, XP e anti-estagnacao"},
    {"command": "servidor", "description": "Central de conexoes (API, Site, MT5, Feeds, DB)"},
    {"command": "reconectar", "description": "Auto-healing: reconecta MT5, limpa feeds e checa robos"},
    {"command": "pendentes", "description": "Ordens da Conta Real aguardando aprovacao"},
    {"command": "pausar", "description": "Ativa Kill-Switch STOP (trava novas entradas)"},
    {"command": "retomar", "description": "Remove Kill-Switch STOP (libera entradas)"},
    {"command": "resumo", "description": "Resumo consolidado completo do dia"},
]

MENU_INLINE_KEYBOARD: Dict[str, Any] = {
    "inline_keyboard": [
        [
            {"text": "📡 Painel Ao Vivo", "callback_data": "cmd:aovivo"},
            {"text": "🌐 Conexões (8)", "callback_data": "cmd:servidor"},
        ],
        [
            {"text": "🧠 IA v5 & Shadow", "callback_data": "cmd:v5"},
            {"text": "🎛️ Controle Total", "callback_data": "cmd:controle"},
        ],
        [
            {"text": "🤖 Status IA", "callback_data": "cmd:status"},
            {"text": "🌍 Mercado 4h", "callback_data": "cmd:mercado"},
        ],
        [
            {"text": "🧠 Aprendizado IA", "callback_data": "cmd:aprendizado"},
            {"text": "💰 Banca R$ 300", "callback_data": "cmd:microcaixa"},
        ],
        [
            {"text": "📈 Operações", "callback_data": "cmd:operacoes"},
            {"text": "📅 Eventos Macro", "callback_data": "cmd:eventos"},
        ],
        [
            {"text": "🎯 Metas & XP", "callback_data": "cmd:metas"},
            {"text": "🔧 Reconectar", "callback_data": "cmd:reconectar"},
        ],
        [
            {"text": "📊 Resumo Hoje", "callback_data": "cmd:resumo"},
        ],
    ]
}

_MONITOR_LOCK = threading.Lock()
_MONITOR_THREAD: Optional[threading.Thread] = None
_MONITOR_STOP_EVENT = threading.Event()
_MONITOR_STATE: Dict[str, Any] = {
    "running": False,
    "started_at": None,
    "last_poll_at": None,
    "last_health_check_at": None,
    "last_api_online": None,
    "last_site_online": None,
    "last_mt5_connected": None,
    "last_yahoo_online": None,
    "last_regime": None,
    "last_world_regime": None,
    "alerted_event_keys": [],
    "last_stagnation_alert_ts": 0.0,
    "last_pulse_ts": 0.0,
    "last_connectivity": None,
    "commands_handled_count": 0,
}

_SERVER_QUESTION_RE = re.compile(
    r"\b(servidor|server|api|site|online|offline|no ar|fora do ar|conexao|conectado|dashboard|painel|health|latencia|ping)\b",
    re.IGNORECASE,
)


def _strip_md_bold(text: str) -> str:
    """Limpa markdown pesado (`**`, `` ` ``) mantendo legibilidade limpa em texto puro do Telegram."""
    return str(text or "").replace("**", "").replace("`", "")


def _parse_bool(raw: Optional[str], default: bool) -> bool:
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "sim", "on")


def _parse_int(raw: Optional[str], default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(float(str(raw).strip()))))
    except Exception:
        return default


def get_telegram_assistant_preferences(db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Lê preferências persistentes do Assistente Telegram e alertas de conectividade/mercado."""
    db = TradingDatabase(db_path=db_path)
    tg_cfg = get_telegram_config()
    return {
        **tg_cfg,
        "assistant_enabled": _parse_bool(db.get_account_setting("telegram_assistant_enabled", "1"), True),
        "connectivity_alerts_enabled": _parse_bool(
            db.get_account_setting("telegram_connectivity_alerts_enabled", "1"), True
        ),
        "market_pulse_enabled": _parse_bool(db.get_account_setting("telegram_market_pulse_enabled", "1"), True),
        "market_pulse_minutes": _parse_int(db.get_account_setting("telegram_market_pulse_minutes", "240"), 240, 30, 1440),
    }


def save_telegram_assistant_preferences(
    *,
    assistant_enabled: Optional[bool] = None,
    connectivity_alerts_enabled: Optional[bool] = None,
    market_pulse_enabled: Optional[bool] = None,
    market_pulse_minutes: Optional[int] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Persiste preferências do Assistente Telegram no SQLite (`account_settings`)."""
    db = TradingDatabase(db_path=db_path)
    if assistant_enabled is not None:
        db.set_account_setting("telegram_assistant_enabled", "1" if assistant_enabled else "0")
    if connectivity_alerts_enabled is not None:
        db.set_account_setting("telegram_connectivity_alerts_enabled", "1" if connectivity_alerts_enabled else "0")
    if market_pulse_enabled is not None:
        db.set_account_setting("telegram_market_pulse_enabled", "1" if market_pulse_enabled else "0")
    if market_pulse_minutes is not None:
        mins = max(30, min(1440, int(market_pulse_minutes)))
        db.set_account_setting("telegram_market_pulse_minutes", str(mins))
    return get_telegram_assistant_preferences(db_path=db_path)


def probe_http_endpoint(url: str, timeout: float = 4.0) -> Dict[str, Any]:
    """Sonda HTTP de um endpoint (API ou Site) retornando status, código HTTP e latência em ms."""
    target = str(url or "").strip()
    if not target:
        return {"configured": False, "online": False, "url": "", "http_status": None, "latency_ms": None, "error": "URL não configurada"}
    t0 = time.monotonic()
    req = urllib.request.Request(target, headers={"User-Agent": "FyNex-HealthCheck/1.0"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
            code = int(getattr(resp, "status", 200))
            return {
                "configured": True,
                "online": 200 <= code < 500,
                "url": target,
                "http_status": code,
                "latency_ms": dt_ms,
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        # 401/403 no site público com Basic Auth significa que o servidor HTTP está de pé e respondendo!
        is_alive = exc.code in (401, 403)
        return {
            "configured": True,
            "online": is_alive,
            "url": target,
            "http_status": int(exc.code),
            "latency_ms": dt_ms,
            "error": None if is_alive else f"HTTP {exc.code}: {exc.reason}",
        }
    except Exception as exc:
        dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        return {
            "configured": True,
            "online": False,
            "url": target,
            "http_status": None,
            "latency_ms": dt_ms,
            "error": str(exc)[:140],
        }


def check_connectivity_status(
    *,
    db_path: str = DEFAULT_DB_PATH,
    api_url: Optional[str] = None,
    site_url: Optional[str] = None,
    probe_network: bool = True,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Consolida saúde em tempo real dos 8 elos críticos via `core.infra.connectivity_hub`:
    API Local, Site Público, Exness MT5, Yahoo Finance, Binance Multi-Mirror,
    Telegram Bot API, Robôs (Demo 4h / Conta Real) e Banco SQLite.
    """
    from core.infra.connectivity_hub import collect_connectivity_hub

    snap = collect_connectivity_hub(
        db_path=db_path,
        api_url=api_url,
        site_url=site_url,
        probe_network=probe_network,
        force_refresh=force_refresh,
    )
    with _MONITOR_LOCK:
        _MONITOR_STATE["last_connectivity"] = snap
        _MONITOR_STATE["last_health_check_at"] = snap["checked_at"]
    return snap


def build_menu_message() -> str:
    return (
        "🤖 FyNex Quant AI v5 — Central Interativa & Controle Total (Swing 4h–2d)\n"
        "━━━━━━━━━━━━━━━━━━━━━━\n"
        "📡 Tempo Real:\n"
        "• /aovivo — Painel ao vivo (IA, Servidor, CPU/RAM, Energia, MT5 e Operações)\n\n"
        "📊 Consultas & Inteligência:\n"
        "• /v5 — Rede Neural ONNX, LightGBM Global, Placar Shadow e Drift\n"
        "• /status — Saúde da IA, robôs 4h/1d e modelos ativos\n"
        "• /mercado — Macro, Bolsas, DXY, VIX, Ouro, Petróleo e BTC\n"
        "• /microcaixa — Banca base US$ 50 (R$ 285) → Escada 2× → 4×\n"
        "• /operacoes — Posições abertas e PnL recente\n"
        "• /metas — 8 Metas Infinitas, XP e Anti-Estagnação\n"
        "• /servidor — Central de Conexões (API, Site, MT5, Feeds, DB)\n"
        "• /resumo — Relatório executivo consolidado de hoje\n\n"
        "🎛️ Controle Remoto Total:\n"
        "• /controle — Painel com botões (iniciar/parar/reiniciar robô, treinar IA, Auto-Exec Live)\n"
        "• /pausar | /retomar — Ativa ou remove o Kill-Switch (STOP)\n"
        "• /pendentes — Aprovar ou rejeitar ordens da Conta Real\n"
        "• /reconectar — Auto-Healing de conexões\n\n"
        "💬 Você também pode enviar qualquer pergunta livre por texto."
    )


def build_connectivity_report(
    *,
    db_path: str = DEFAULT_DB_PATH,
    api_url: Optional[str] = None,
    site_url: Optional[str] = None,
    probe_network: bool = True,
) -> str:
    st = check_connectivity_status(
        db_path=db_path,
        api_url=api_url,
        site_url=site_url,
        probe_network=probe_network,
        force_refresh=probe_network,
    )
    api = st["api"]
    site = st["site"]
    bots = st["bots"]
    mt5 = st["mt5"]
    feeds = st.get("feeds") or {}
    yahoo = feeds.get("yahoo") or {}
    binance = feeds.get("binance") or {}
    tg_api = (st.get("notifications") or {}).get("telegram") or {}
    db = st["database"]
    score = int(st.get("health_score", 100 if st["overall_ok"] else 50))

    api_line = (
        f"🟢 ONLINE (HTTP {api['http_status']} • {api['latency_ms']}ms)"
        if api["online"]
        else f"🔴 OFFLINE ({api['error'] or 'sem resposta'})"
    )
    if site["configured"]:
        site_line = (
            f"🟢 ONLINE (HTTP {site['http_status']} • {site['latency_ms']}ms)\n   URL: {site['url']}"
            if site["online"]
            else f"🔴 OFFLINE ({site['error'] or 'inacessível'})\n   URL: {site['url']}"
        )
    else:
        site_line = "⚪ Local (configure FYNEX_PUBLIC_SITE_URL ou no painel)"

    mt5_lat = f" • {mt5['latency_ms']}ms" if mt5.get("latency_ms") is not None else ""
    mt5_line = (
        f"🟢 CONECTADO ({mt5['mode'].upper()} • {mt5['server'] or 'Exness'}{mt5_lat})"
        if mt5["connected"]
        else ("🟡 Configurado, aguardando terminal MT5" if mt5["configured"] else "⚪ Sem credenciais MT5")
    )
    yahoo_line = (
        f"🟢 ONLINE ({yahoo.get('latency_ms')}ms)"
        if yahoo.get("online")
        else f"🔴 DEGRADADO ({yahoo.get('error') or 'failover ativo'})"
    )
    binance_line = (
        f"🟢 ONLINE ({binance.get('latency_ms')}ms)"
        if binance.get("online")
        else f"🔴 OFFLINE ({binance.get('error') or 'sem resposta'})"
    )
    tg_line = (
        f"🟢 ONLINE {tg_api.get('bot_username') or ''} ({tg_api.get('latency_ms')}ms)"
        if tg_api.get("online")
        else ("⚪ Não configurado" if not tg_api.get("configured") else f"🔴 ERRO ({tg_api.get('error')})")
    )
    demo_line = f"🟢 RODANDO (PID {bots['demo_pid']})" if bots["demo_running"] else "🔴 PARADO"
    live_line = f"💎 RODANDO (PID {bots['live_pid']})" if bots["live_running"] else "🛡️ EM ESPERA (protegido)"
    db_line = f"🟢 OK ({db['candles']:,} velas • {db['size_mb']} MB)" if db["ok"] else "🔴 ERRO"

    header = (
        f"🌐 CENTRAL DE CONEXÕES — SAÚDE {score}%"
        if st["overall_ok"]
        else f"🚨 ALERTA DE CONEXÕES — SAÚDE {score}%"
    )
    return (
        f"{header}\n"
        f"Verificado em: {st['checked_at']}\n\n"
        f"• Servidor API Local: {api_line}\n"
        f"• Site Público: {site_line}\n"
        f"• Exness MT5: {mt5_line}\n"
        f"• Feed Yahoo Finance: {yahoo_line}\n"
        f"• Feed Binance Mirrors: {binance_line}\n"
        f"• Telegram Bot API: {tg_line}\n"
        f"• Robô IA Demo (4h): {demo_line}\n"
        f"• Robô Conta Real: {live_line}\n"
        f"• Banco SQLite: {db_line}\n\n"
        f"Envie /reconectar para executar Auto-Healing de todas as conexões."
    )


def build_auto_heal_report(
    *,
    db_path: str = DEFAULT_DB_PATH,
    probe_network: bool = True,
) -> str:
    """Executa Auto-Healing de conexões e formata o relatório para o Telegram."""
    from core.infra.connectivity_hub import run_auto_heal

    res = run_auto_heal(db_path=db_path, probe_network=probe_network)
    hub = res["hub"]
    act_lines = [
        f"{'✅' if a.get('ok') else '⚠️'} {a.get('component')}: {a.get('action')}"
        + (f" ({a.get('detail')})" if a.get("detail") else "")
        for a in (res.get("actions") or [])
    ]
    return (
        f"🔧 AUTO-HEALING DE CONEXÕES CONCLUÍDO\n"
        f"Score Atual de Saúde: {hub['health_score']}%\n\n"
        + ("\n".join(act_lines) if act_lines else "• Nenhum reparo pendente.")
        + f"\n\n• API: {'🟢 ON' if hub['api']['online'] else '🔴 OFF'} | "
        f"MT5: {'🟢 ON' if hub['mt5']['connected'] else '🟡 OFF'} | "
        f"Robô Demo 4h: {'🟢 ON' if hub['bots']['demo_running'] else '🔴 OFF'}"
    )


def build_ai_status_report(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
) -> str:
    from core.intelligence.ai_goals import AIGoalsStore, evaluate_goal_posture
    from dashboard.training_jobs import get_evolution_curriculum_status

    gs = AIGoalsStore(db_path=db_path, models_dir=models_dir).evaluate_all_goals(auto_escalate=True)
    post = evaluate_goal_posture(db_path=db_path, models_dir=models_dir)
    curr = get_evolution_curriculum_status(db_path=db_path)
    stag = post.get("stagnation") or {}
    conn = check_connectivity_status(db_path=db_path, probe_network=False)

    demo_st = f"🟢 ONLINE (PID {conn['bots']['demo_pid']})" if conn["bots"]["demo_running"] else "🔴 OFFLINE"
    live_st = f"💎 ONLINE (PID {conn['bots']['live_pid']})" if conn["bots"]["live_running"] else "🛡️ PROTEGIDA (off)"
    stag_st = "🔥 Platô detectado -> Fase 5 ativa" if stag.get("stagnation_detected") else "🟢 Expansão ativa"

    return (
        f"🤖 STATUS DA FYNEX QUANT AI (Swing 4h–2d)\n\n"
        f"• Patente: Nível {gs['infinite_level']} — {gs['rank_title']} ({gs['total_xp']:,} XP)\n"
        f"• Postura Atual: {post['label']} ({post['score_delta']:+.1f} pts)\n"
        f"• Regime 4h ({post['regime']['symbol']}): {post['regime']['label']} (ADX {post['regime']['adx_14']})\n"
        f"• Anti-Estagnação: {stag_st}\n"
        f"• Robô Demo 4h: {demo_st} | Conta Real: {live_st}\n"
        f"• Base SQLite: {conn['database']['candles']:,} velas ({conn['database']['size_mb']} MB)\n"
        f"• Próxima Fase ({curr['total_phases']} fases): {curr['next_phase']['label']}"
    )


def build_market_report(*, db_path: str = DEFAULT_DB_PATH) -> str:
    from core import macro_intelligence
    from core.intelligence.ai_goals import detect_market_regime

    regime = detect_market_regime(db_path=db_path, symbol="US500/USD", timeframe="4h")
    try:
        m = macro_intelligence.fetch_macro_snapshot()
    except Exception:
        m = {}

    if not m or not m.get("available", True):
        return (
            f"🌍 PANORAMA DE MERCADO (4h)\n\n"
            f"• Regime 4h ({regime['symbol']}): {regime['label']} (ADX {regime['adx_14']})\n"
            f"• Feed macro externo temporariamente indisponível — usando dados locais do SQLite."
        )

    extra_lines: List[str] = []
    try:
        from core.intelligence.adaptive_memory import classify_world_regime
        from core.intelligence.macro_calendar import MacroCalendarStore

        extra_lines.append(f"• Cenário Global IA: {classify_world_regime(m)}")
        mc_st = MacroCalendarStore(db_path=db_path).get_status()
        yc = mc_st.get("yield_curve_10y_2y")
        if yc is not None:
            yc_tag = "⚠️ INVERTIDA (alerta recessão)" if mc_st.get("yield_curve_inverted") else "🟢 Normal"
            extra_lines.append(f"• Curva de Juros EUA (10Y−2Y): {float(yc):+.2f}% ({yc_tag})")
        ups = mc_st.get("upcoming_high_impact_events") or []
        if ups:
            ev0 = ups[0]
            extra_lines.append(f"• Próximo Evento Alto Impacto: {ev0['title']} ({ev0['event_time_utc'][:16]} UTC)")
        from core.intelligence.microstructure import MicrostructureStore

        ms_st = MicrostructureStore(db_path=db_path).get_status()
        btc_of = (ms_st.get("orderflow") or {}).get("BTC/USDT")
        if btc_of:
            extra_lines.append(
                f"• Fluxo BTC Futuros: Funding {btc_of['funding_rate_pct']:+.4f}% | "
                f"L/S Ratio {btc_of['long_short_ratio']:.2f} | Spreads DB: {ms_st['spread_agg_symbols']} ativos"
            )
    except Exception:
        pass
    extra_block = ("\n" + "\n".join(extra_lines)) if extra_lines else ""

    return (
        f"🌍 PANORAMA DE MERCADO & MACRO (Swing 4h–2d)\n\n"
        f"• Regime Técnico 4h ({regime['symbol']}): {regime['label']} (ADX {regime['adx_14']})\n"
        f"• Macro Global: {m.get('badge', '')} {m.get('regime', 'NEUTRO')} (Score {float(m.get('macro_score', 0)):+.1f})\n"
        f"• S&P 500: {float(m.get('sp500_change_pct', 0)):+.2f}% | Nasdaq: {float(m.get('nasdaq_change_pct', 0)):+.2f}%\n"
        f"• Dólar (DXY): {float(m.get('dxy_change_pct', 0)):+.2f}% | Juros EUA 10Y: {float(m.get('us10y_yield', 0)):.2f}%\n"
        f"• VIX: {float(m.get('vix_value', 0)):.1f} ({float(m.get('vix_change_pct', 0)):+.1f}%) | Fear & Greed: {m.get('fear_greed_value', '--')}\n"
        f"• Notícias & Fed: {float(m.get('news_sentiment_score', 0)):+.2f} | Ajuste filtro IA: {float(m.get('confidence_adjustment', 0)):+.0%}"
        f"{extra_block}"
    )


def build_goals_report(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
) -> str:
    from core.intelligence.ai_goals import AIGoalsStore, evaluate_goal_posture

    gs = AIGoalsStore(db_path=db_path, models_dir=models_dir).evaluate_all_goals(auto_escalate=True)
    post = evaluate_goal_posture(db_path=db_path, models_dir=models_dir)
    stag = post.get("stagnation") or {}
    lines = [
        f"• {g['title']} (Nv.{g['tier']}): {g['current_value']} / {g['target_value']} {g['unit']} ({g['progress_pct']:.0f}%)"
        for g in gs["goals"]
    ]
    stag_line = (
        f"🔥 Platô detectado ({'; '.join(stag.get('reasons') or [])})"
        if stag.get("stagnation_detected")
        else "🟢 Expansão ativa (sem estagnação)"
    )
    return (
        f"🎯 METAS INFINITAS & EVOLUÇÃO (Nível {gs['infinite_level']} — {gs['rank_title']})\n"
        f"XP: {gs['total_xp']:,} / {gs['xp_next_level']:,} | Postura: {post['mode']}\n"
        f"Anti-Estagnação: {stag_line}\n\n"
        + "\n".join(lines)
    )


def build_micro_bankroll_report(*, db_path: str = DEFAULT_DB_PATH) -> str:
    from core.trading.broker_equity import fetch_exness_account_equity
    from core.trading.micro_bankroll import MicroBankrollManager

    blocks: List[str] = ["💰 MICRO-CAIXA — EXNESS DEMO & CONTA REAL (R$ 300 → R$ 600)"]
    for acc_key, title in (("demo", "🧪 CONTA DEMO (Treino)"), ("live", "💎 CONTA REAL (Live)")):
        snap = fetch_exness_account_equity(acc_key, db_path=db_path)
        eq_usd = snap.get("equity_usd")
        bal_usd = snap.get("balance_usd")
        free_usd = snap.get("free_margin_usd")
        p = MicroBankrollManager(db_path=db_path, account=acc_key).get_plan_status(
            current_equity_usd=eq_usd,
            realized_balance_usd=bal_usd,
            allow_cycle_advance=False,
        )
        st = p["stage"]
        cfg = p["config"]
        ladder = " → ".join(f"R$ {x['to_brl']:.0f}" for x in p.get("milestones_ladder", [])[:3])
        if eq_usd is not None:
            exness_line = (
                f"Exness ({snap.get('currency', 'USD')}): Saldo ${float(bal_usd or eq_usd):.2f} | "
                f"Equity ${float(eq_usd):.2f} | Livre ${float(free_usd or 0.0):.2f}"
            )
        else:
            exness_line = "Exness: aguardando conexão da conta"
        blocks.append(
            f"\n{title} — Ciclo #{p['cycle_number']} ({cfg['account_type'].upper()})\n"
            f"• {exness_line}\n"
            f"• Base → Alvo: R$ {cfg['initial_brl']:.2f} → R$ {p['target_equity_brl']:.2f} ({p['progress_pct']:.1f}%)\n"
            f"• Fase: {st['name']} | Degraus: {ladder}\n"
            f"• Risco/Trade: {p['risk_per_trade_pct']:.1f}% (R$ {p['risk_per_trade_brl']:.2f}) | Stop Diário: R$ {p['daily_loss_limit_brl']:.2f}"
        )
    return "\n".join(blocks)


def build_events_report(*, db_path: str = DEFAULT_DB_PATH) -> str:
    """Calendário econômico real de alto impacto (FOMC, CPI, Payroll, PCE, COPOM) + Curva de Juros."""
    from core.intelligence.macro_calendar import MacroCalendarStore

    st = MacroCalendarStore(db_path=db_path).get_status()
    yc = st.get("yield_curve_10y_2y")
    yc_line = (
        f"• Curva de Juros EUA (10Y − 2Y): {float(yc):+.2f}% "
        f"({'⚠️ INVERTIDA' if st.get('yield_curve_inverted') else '🟢 Normal'})"
        if yc is not None
        else "• Curva de Juros EUA (10Y − 2Y): aguardando sincronização"
    )
    ups = st.get("upcoming_high_impact_events") or []
    ev_lines = [
        f"• {e['event_time_utc'][:16]} UTC — {e['title']} [{e['symbol']}]"
        for e in ups[:8]
    ]
    ev_block = "\n".join(ev_lines) if ev_lines else "• Nenhum evento futuro cadastrado."
    return (
        f"📅 CALENDÁRIO ECONÔMICO & MACRO — FYNEX IA\n\n"
        f"{yc_line}\n"
        f"• Séries Macro no DB: {st['total_series']} ({st['total_observations']:,} observações)\n"
        f"• Trava pré-notícia: pausa entradas 2h antes de eventos HIGH\n\n"
        f"🔔 Próximos Eventos de Alto Impacto:\n{ev_block}"
    )


def build_trades_report(*, db_path: str = DEFAULT_DB_PATH) -> str:
    open_lines: List[str] = []
    recent_lines: List[str] = []
    pnl_total = 0.0
    wins = 0
    total = 0
    mt5_header = ""
    try:
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            from core import mt5 as mt5_broker

            acct = mt5_broker.get_mt5_account_summary()
            if acct.get("connected"):
                mt5_header = (
                    f"🏦 Exness {acct.get('account_type', 'DEMO')} ({acct.get('currency', 'USD')}): "
                    f"Saldo ${float(acct.get('balance_usd') or 0.0):.2f} | "
                    f"Equity ${float(acct.get('equity_usd') or 0.0):.2f} | "
                    f"Flutuante ${float(acct.get('floating_pnl_usd') or 0.0):+.2f}\n"
                )
                for p in (acct.get("positions") or [])[:6]:
                    open_lines.append(
                        f"• [MT5 #{p['ticket']}] {p['symbol']} {p['side']} ({p['lots']}L) @ {float(p['entry_price']):,.4f} "
                        f"| PnL ${float(p['profit_usd']):+.2f}"
                    )
    except Exception:
        pass
    try:
        if os.path.exists(db_path):
            with sqlite_connection(db_path, timeout=8.0, configure_pragmas=False) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "xtb_positions" in tables and not open_lines:
                    pos_rows = conn.execute(
                        "SELECT symbol, side, entry_price, sl_price, tp_price, lots, account FROM xtb_positions WHERE COALESCE(status,'OPEN')='OPEN' ORDER BY id DESC LIMIT 6"
                    ).fetchall()
                    for r in pos_rows:
                        open_lines.append(
                            f"• [{str(r['account'] or 'demo').upper()}] {r['symbol']} {r['side']} ({r['lots']}L) @ {float(r['entry_price']):,.4f} "
                            f"| TP {float(r['tp_price'] or 0):,.4f} / SL {float(r['sl_price'] or 0):,.4f}"
                        )
                if "xtb_trades" in tables:
                    tr_rows = conn.execute(
                        "SELECT symbol, side, pnl_usd, reason, closed_at FROM xtb_trades ORDER BY id DESC LIMIT 6"
                    ).fetchall()
                    for r in tr_rows:
                        p = float(r["pnl_usd"] or 0.0)
                        icon = "✅" if p >= 0 else "❌"
                        recent_lines.append(f"{icon} {r['symbol']} {r['side']}: ${p:+.2f} ({r['reason'] or 'CLOSED'})")
                    agg = conn.execute(
                        "SELECT COUNT(*) AS n, SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) AS w, COALESCE(SUM(pnl_usd), 0.0) AS s FROM xtb_trades"
                    ).fetchone()
                    if agg:
                        total += int(agg["n"] or 0)
                        wins += int(agg["w"] or 0)
                        pnl_total += float(agg["s"] or 0.0)
                if "simulated_trades" in tables:
                    agg_c = conn.execute(
                        "SELECT COUNT(*) AS n, SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) AS w, COALESCE(SUM(pnl_usd), 0.0) AS s FROM simulated_trades"
                    ).fetchone()
                    if agg_c:
                        total += int(agg_c["n"] or 0)
                        wins += int(agg_c["w"] or 0)
                        pnl_total += float(agg_c["s"] or 0.0)
    except Exception:
        pass

    wr = (wins / total * 100.0) if total > 0 else 0.0
    open_block = "\n".join(open_lines) if open_lines else "• Nenhuma posição aberta agora (aguardando setup 4h/1d)."
    rec_block = "\n".join(recent_lines) if recent_lines else "• Nenhuma operação fechada registrada."
    return (
        f"📈 OPERAÇÕES & RESULTADOS (Swing 4h–2d)\n\n"
        f"{mt5_header}"
        f"Resumo Consolidado: {total} trades | {wins}V ({wr:.1f}%) | PnL: ${pnl_total:+.2f}\n\n"
        f"Posições Abertas:\n{open_block}\n\n"
        f"Últimas Fechadas:\n{rec_block}"
    )


def build_pending_approvals_report(*, db_path: str = DEFAULT_DB_PATH) -> str:
    from core.trading.live_approvals import LiveOrderApprovalStore

    store = LiveOrderApprovalStore(db_path=db_path)
    pending = store.list_proposals(status="PENDING", limit=8)
    if not pending:
        return (
            "🔐 ORDENS PENDENTES (CONTA REAL)\n\n"
            "Nenhuma ordem aguardando aprovação no momento.\n"
            "A IA segue escaneando oportunidades em 4h/1d."
        )
    lines = [
        f"• #{p['id']} | {p['symbol']} ({p['timeframe']}) {p['side']} @ ${float(p['entry_price']):,.4f} "
        f"(Conf: {float(p['prob_up']) * 100:.1f}%) — /aprovar {p['id']} | /rejeitar {p['id']}"
        for p in pending
    ]
    return "🔐 ORDENS PENDENTES (CONTA REAL)\n\n" + "\n".join(lines)


def build_adaptive_learning_report(*, db_path: str = DEFAULT_DB_PATH) -> str:
    """Relatório completo da Memória Adaptativa (ganhos, perdas, pesos globais e regime mundial)."""
    from core.intelligence.adaptive_memory import AdaptiveExperienceEngine, classify_world_regime
    from core.macro_intelligence import get_cached_macro_snapshot

    eng = AdaptiveExperienceEngine(db_path=db_path)
    summary = eng.get_evolution_summary(limit_lessons=5)
    world_regime = classify_world_regime(get_cached_macro_snapshot())
    tg_health = get_telegram_delivery_health(db_path=db_path)
    cf_line = ""
    try:
        from core.intelligence.counterfactual import CounterfactualLearningStore

        cf = CounterfactualLearningStore(db_path=db_path).get_summary(limit_recent=1)
        cf_line = (
            f"• Contrafactual (Filtros): {cf['saved_losses']} livramento(s) × "
            f"{cf['missed_wins']} oport. perdida(s) (Precisão {cf['filter_precision_pct']:.1f}% | Pendentes: {cf['pending']})"
        )
    except Exception:
        cf_line = ""

    lines = [
        "🧠 APRENDIZADO CONTÍNUO — FYNEX IA",
        "",
        f"• Cenário Global Atual: {world_regime}",
        f"• Episódios Aprendidos: {summary['total_episodes']} ({summary['wins']}G / {summary['losses']}P | WR {summary['win_rate_pct']:.1f}% | PnL ${summary['total_pnl_usd']:+.2f})",
    ]
    if cf_line:
        lines.append(cf_line)
    lines.append(
        f"• Canal Telegram: {tg_health['success_rate_pct']:.1f}% entregas | Fila reenvio: {tg_health['outbox_pending']}"
    )

    w_cat = summary.get("weights_by_category") or {}
    if w_cat:
        lines.append("\n⚖️ Pesos Globais Evoluídos:")
        for cat, items in list(w_cat.items())[:3]:
            top_items = ", ".join(f"{it['driver']}={it['weight']:.2f}×" for it in items[:3])
            lines.append(f"• {cat.upper()}: {top_items}")
    else:
        lines.append("\n⚖️ Pesos Globais: linha base 1.00× (evoluem automaticamente a cada operação fechada).")

    lessons = summary.get("recent_lessons") or []
    if lessons:
        lines.append("\n📘 Últimas Lições Aprendidas:")
        for les in lessons[:5]:
            lines.append(f"• {les['lesson_summary']}")
    return "\n".join(lines)


def build_market_pulse_report(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
) -> str:
    """Boletim compacto 4h unificando Servidor/Site + Mercado + IA + Metas."""
    conn = check_connectivity_status(db_path=db_path, probe_network=True)
    from core.intelligence.ai_goals import AIGoalsStore, evaluate_goal_posture

    gs = AIGoalsStore(db_path=db_path, models_dir=models_dir).evaluate_all_goals(auto_escalate=True)
    post = evaluate_goal_posture(db_path=db_path, models_dir=models_dir)

    api_ok = "🟢 ON" if conn["api"]["online"] else "🔴 OFF"
    site_ok = (
        ("🟢 ON" if conn["site"]["online"] else "🔴 OFF")
        if conn["site"]["configured"]
        else "⚪ local"
    )
    demo_ok = "🟢 ON" if conn["bots"]["demo_running"] else "🔴 OFF"
    daily_pnl = gs["live_metrics"].get("daily_profit_usd", 0.0)
    daily_goal = next((g for g in gs["goals"] if g["code"] == "daily_profit_usd"), None)
    daily_tgt = float(daily_goal["target_value"]) if daily_goal else 25.0

    world_line = ""
    try:
        from core.intelligence.adaptive_memory import AdaptiveExperienceEngine, classify_world_regime
        from core.macro_intelligence import get_cached_macro_snapshot

        w_reg = classify_world_regime(get_cached_macro_snapshot())
        ev_sum = AdaptiveExperienceEngine(db_path=db_path).get_evolution_summary(limit_lessons=1)
        world_line = f"• Cenário Global: {w_reg} | Memória IA: {ev_sum['total_episodes']} episódios ({ev_sum['wins']}G/{ev_sum['losses']}P)\n"
    except Exception:
        world_line = ""

    return (
        f"📡 BOLETIM 4H — FYNEX QUANT AI\n\n"
        f"• Conectividade: API {api_ok} | Site {site_ok} | Robô Demo 4h {demo_ok}\n"
        f"• Regime 4h ({post['regime']['symbol']}): {post['regime']['label']} (ADX {post['regime']['adx_14']})\n"
        f"{world_line}"
        f"• Postura IA: {post['label']}\n"
        f"• Evolução: Nível {gs['infinite_level']} ({gs['total_xp']:,} XP) | Lucro Hoje: ${daily_pnl:+.2f} / ${daily_tgt:.2f}\n\n"
        f"Envie /aprendizado ou /menu para consultas rápidas."
    )


def dispatch_telegram_report(
    kind: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    probe_network: bool = True,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Gera `(mensagem, reply_markup)` para um comando ou tipo de relatório."""
    k = str(kind or "menu").strip().lower().lstrip("/")

    # Comandos de controle remoto total e relatórios IA v5 (módulo dedicado)
    from core.notifications.telegram_remote_control import execute_remote_control_command

    remote_res = execute_remote_control_command(k, db_path=db_path, models_dir=models_dir)
    if remote_res is not None:
        return remote_res

    if k in ("aovivo", "ao_vivo", "live_panel", "tempo_real", "painel_vivo"):
        from core.notifications.telegram_live_panel import (
            LIVE_PANEL_KEYBOARD,
            build_live_telemetry_panel,
        )

        return (
            build_live_telemetry_panel(
                db_path=db_path,
                models_dir=models_dir,
                probe_network=probe_network,
            ),
            LIVE_PANEL_KEYBOARD,
        )
    if k in ("aovivo_novo", "fixar_painel"):
        from core.notifications.telegram_live_panel import (
            LIVE_PANEL_KEYBOARD,
            publish_or_refresh_live_panel,
        )

        pub = publish_or_refresh_live_panel(
            db_path=db_path,
            models_dir=models_dir,
            probe_network=probe_network,
            force_new=True,
            pin_new=True,
        )
        if pub.get("ok"):
            return (
                "📌 PAINEL AO VIVO FIXADO NO TOPO\n"
                "Um novo painel de telemetria em tempo real foi publicado e fixado neste chat.\n"
                "Ele será atualizado automaticamente a cada 60 segundos sem poluir o histórico.",
                LIVE_PANEL_KEYBOARD,
            )
        return (
            f"⚠️ Não foi possível publicar o Painel Ao Vivo agora: {pub.get('error') or 'erro desconhecido'}",
            MENU_INLINE_KEYBOARD,
        )
    if k in ("start", "ajuda", "help", "menu"):
        return build_menu_message(), MENU_INLINE_KEYBOARD
    if k in ("status", "ia", "bot", "robo"):
        return build_ai_status_report(db_path=db_path, models_dir=models_dir), MENU_INLINE_KEYBOARD
    if k in ("aprendizado", "memoria", "licoes", "learning", "adaptive"):
        return build_adaptive_learning_report(db_path=db_path), MENU_INLINE_KEYBOARD
    if k in ("mercado", "macro", "market"):
        return build_market_report(db_path=db_path), MENU_INLINE_KEYBOARD
    if k in ("eventos", "calendario", "fomc", "cpi", "payroll", "agenda"):
        return build_events_report(db_path=db_path), MENU_INLINE_KEYBOARD
    if k in ("metas", "meta", "goals", "xp", "evolucao"):
        return build_goals_report(db_path=db_path, models_dir=models_dir), MENU_INLINE_KEYBOARD
    if k in ("microcaixa", "caixa", "micro", "dobra"):
        return build_micro_bankroll_report(db_path=db_path), MENU_INLINE_KEYBOARD
    if k in ("operacoes", "trades", "posicoes", "pnl"):
        return build_trades_report(db_path=db_path), MENU_INLINE_KEYBOARD
    if k in ("servidor", "site", "api", "conexao", "conexoes", "connectivity", "saude", "health"):
        return build_connectivity_report(db_path=db_path, probe_network=probe_network), MENU_INLINE_KEYBOARD
    if k in ("reconectar", "reconnect", "heal", "curar", "reparar"):
        return build_auto_heal_report(db_path=db_path, probe_network=probe_network), MENU_INLINE_KEYBOARD
    if k in ("pendentes", "ordens", "approvals"):
        return build_pending_approvals_report(db_path=db_path), MENU_INLINE_KEYBOARD
    if k in ("resumo", "summary", "daily_summary"):
        import alerts

        s = alerts.build_daily_summary(db_path=db_path)
        return f"📊 RESUMO CONSOLIDADO — FYNEX IA\n\n{s['message']}", MENU_INLINE_KEYBOARD
    if k in ("pulse", "boletim"):
        return build_market_pulse_report(db_path=db_path, models_dir=models_dir), MENU_INLINE_KEYBOARD
    return build_menu_message(), MENU_INLINE_KEYBOARD


def handle_telegram_admin_message(
    text: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    probe_network: bool = True,
) -> Tuple[str, Optional[Dict[str, Any]], str]:
    """
    Processa qualquer comando `/...` ou pergunta em linguagem natural enviada pelo
    administrador no Telegram e retorna `(resposta, reply_markup, intent)`.
    """
    raw = str(text or "").strip()
    if not raw:
        return build_menu_message(), MENU_INLINE_KEYBOARD, "menu"

    # Comandos slash (ex.: /status, /mercado@MeuBot, /servidor)
    if raw.startswith("/"):
        cmd_token = raw.split()[0].lstrip("/").split("@")[0].strip().lower()
        msg, markup = dispatch_telegram_report(
            cmd_token,
            db_path=db_path,
            models_dir=models_dir,
            probe_network=probe_network,
        )
        with _MONITOR_LOCK:
            _MONITOR_STATE["commands_handled_count"] = int(_MONITOR_STATE.get("commands_handled_count", 0)) + 1
        return msg, markup, f"cmd:{cmd_token}"

    # Perguntas livres sobre servidor / API / site / conexão
    if _SERVER_QUESTION_RE.search(raw):
        msg = build_connectivity_report(db_path=db_path, probe_network=probe_network)
        with _MONITOR_LOCK:
            _MONITOR_STATE["commands_handled_count"] = int(_MONITOR_STATE.get("commands_handled_count", 0)) + 1
        return msg, MENU_INLINE_KEYBOARD, "connectivity_qa"

    # Delega perguntas livres sobre IA, mercado, ativos, lucros, metas, erros para core.ai_chat
    from core import ai_chat

    ans = ai_chat.answer_ai_chat(raw, symbol="BTC/USDT", timeframe="4h", db_path=db_path)
    clean_reply = _strip_md_bold(ans.get("reply") or "Não consegui responder agora. Use /menu.")
    with _MONITOR_LOCK:
        _MONITOR_STATE["commands_handled_count"] = int(_MONITOR_STATE.get("commands_handled_count", 0)) + 1
    return clean_reply, MENU_INLINE_KEYBOARD, str(ans.get("intent") or "ai_chat")


def handle_telegram_callback_command(
    callback_data: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    probe_network: bool = True,
) -> Optional[Tuple[str, Optional[Dict[str, Any]], str]]:
    """Processa cliques nos botões inline `cmd:<comando>` do menu Telegram."""
    data = str(callback_data or "").strip()
    if not data.startswith("cmd:"):
        return None
    cmd_name = data.split(":", 1)[1].strip().lower()
    msg, markup = dispatch_telegram_report(
        cmd_name,
        db_path=db_path,
        models_dir=models_dir,
        probe_network=probe_network,
    )
    with _MONITOR_LOCK:
        _MONITOR_STATE["commands_handled_count"] = int(_MONITOR_STATE.get("commands_handled_count", 0)) + 1
    return msg, markup, f"callback:{cmd_name}"


def send_telegram_report_now(
    kind: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    probe_network: bool = True,
) -> Dict[str, Any]:
    """Gera e envia imediatamente um relatório escolhido para o Telegram."""
    msg, markup = dispatch_telegram_report(
        kind,
        db_path=db_path,
        models_dir=models_dir,
        probe_network=probe_network,
    )
    res = send_telegram_message(msg, reply_markup=markup)
    return {
        "kind": kind,
        "sent": bool(res.get("sent")),
        "error": res.get("error"),
        "preview": msg[:400],
    }


def notify_server_lifecycle(
    event: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Envia alerta automático no Telegram quando o servidor da API/Site inicia ou encerra."""
    prefs = get_telegram_assistant_preferences(db_path=db_path)
    if not prefs.get("configured") or not prefs.get("connectivity_alerts_enabled"):
        return {"sent": False, "skipped": True}

    port = int(os.environ.get("PORT", "8000") or "8000")
    site_url = prefs.get("public_site_url") or ""
    now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if event == "started":
        try:
            set_telegram_bot_commands(TELEGRAM_BOT_COMMANDS)
        except Exception:
            pass
        site_txt = f"\n• Site Público: {site_url}" if site_url else "\n• Site Público: modo local (127.0.0.1)"
        text = (
            f"🟢 SERVIDOR API & DASHBOARD ONLINE — FYNEX QUANT AI\n"
            f"Horário: {now_s}\n\n"
            f"• API Local: http://127.0.0.1:{port} (Online)"
            f"{site_txt}\n"
            f"• Operação: Swing 4h–2d • 8 Metas Infinitas • 5 Fases\n\n"
            f"Use /menu ou os botões abaixo para consultar a IA, o mercado ou o site a qualquer hora."
        )
        return send_telegram_message(text, reply_markup=MENU_INLINE_KEYBOARD)

    text = (
        f"🔴 SERVIDOR API & DASHBOARD ENCERRADO — FYNEX QUANT AI\n"
        f"Horário: {now_s}\n"
        f"• API Local (porta {port}) foi desligada."
        + (f"\n• Site Público ({site_url}) ficará indisponível até religar o servidor." if site_url else "")
    )
    return send_telegram_message(text)


def run_proactive_monitor_tick(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    probe_network: bool = True,
    now_ts: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Executa 1 rodada do monitor proativo:
    - Detecta queda/recuperação da API Local e do Site Público;
    - Detecta mudança de regime de mercado (4h) e alerta;
    - Detecta metas recém-batidas ou estagnação e alerta;
    - Envia boletim periódico 4h quando habilitado.
    """
    events: List[Dict[str, Any]] = []
    prefs = get_telegram_assistant_preferences(db_path=db_path)
    if not prefs.get("configured"):
        return events

    now_m = time.time() if now_ts is None else float(now_ts)

    # 0. Drena automaticamente fila de reenvio (SQLite + memória) caso a rede tenha oscilado antes
    try:
        replayed = flush_telegram_outbox(db_path=db_path, max_batch=5)
        if replayed > 0:
            events.append({"event": "outbox_replayed", "count": replayed})
    except Exception:
        pass

    # 0b. Aviso antecipado (<= 60 min) de Evento Econômico de Alto Impacto (FOMC, CPI, Payroll, COPOM)
    try:
        now_ms = int(now_m * 1000)
        horizon_ms = now_ms + 3600 * 1000
        with sqlite_connection(db_path, timeout=5.0, readonly=True) as conn:
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_events'"
            ).fetchone()
            soon_rows = (
                conn.execute(
                    """
                    SELECT id, event_time_utc, event_ts_ms, symbol, title
                    FROM market_events
                    WHERE impact = 'HIGH' AND event_ts_ms >= ? AND event_ts_ms <= ?
                    ORDER BY event_ts_ms ASC LIMIT 3
                    """,
                    (now_ms, horizon_ms),
                ).fetchall()
                if tbl
                else []
            )
        for ev in soon_rows:
            ev_key = f"{ev['id']}:{ev['event_ts_ms']}"
            with _MONITOR_LOCK:
                already = list(_MONITOR_STATE.get("alerted_event_keys") or [])
                if ev_key in already:
                    continue
                already.append(ev_key)
                _MONITOR_STATE["alerted_event_keys"] = already[-64:]
            mins_left = max(1, int((int(ev["event_ts_ms"]) - now_ms) / 60000))
            ev_msg = (
                f"⏰ EVENTO ECONÔMICO DE ALTO IMPACTO EM ~{mins_left} MIN!\n\n"
                f"• Evento: {ev['title']}\n"
                f"• Ativo/Escopo: {ev['symbol']} | Horário: {str(ev['event_time_utc'])[:16]} UTC\n"
                f"• Proteção IA: trava pré-notícia ativa para evitar violinadas."
            )
            send_telegram_message(ev_msg, reply_markup=MENU_INLINE_KEYBOARD)
            events.append({"event": "high_impact_event_soon", "title": str(ev["title"])})
    except Exception:
        pass

    # 1. Monitor de Conectividade (API + Site Público + Exness MT5 + Feeds) com Auto-Healing
    if prefs.get("connectivity_alerts_enabled"):
        from core.infra.connectivity_hub import record_connectivity_event, run_auto_heal

        conn = check_connectivity_status(db_path=db_path, probe_network=probe_network)
        api_on = bool(conn["api"]["online"])
        site_cfg = bool(conn["site"]["configured"])
        site_on = bool(conn["site"]["online"]) if site_cfg else None
        mt5_cfg = bool((conn.get("mt5") or {}).get("configured"))
        mt5_on = bool((conn.get("mt5") or {}).get("connected")) if mt5_cfg else None
        yahoo_on = bool(((conn.get("feeds") or {}).get("yahoo") or {}).get("online", True))

        with _MONITOR_LOCK:
            prev_api = _MONITOR_STATE["last_api_online"]
            prev_site = _MONITOR_STATE["last_site_online"]
            prev_mt5 = _MONITOR_STATE["last_mt5_connected"]
            prev_yahoo = _MONITOR_STATE["last_yahoo_online"]
            _MONITOR_STATE["last_api_online"] = api_on
            _MONITOR_STATE["last_site_online"] = site_on
            _MONITOR_STATE["last_mt5_connected"] = mt5_on
            _MONITOR_STATE["last_yahoo_online"] = yahoo_on

        if prev_api is not None and api_on != prev_api:
            record_connectivity_event("api", "ONLINE" if api_on else "DOWN", str(conn["api"].get("error") or "OK"), latency_ms=conn["api"].get("latency_ms"))
            msg = (
                f"✅ API RESTABELECIDA ONLINE ({conn['api']['url']} • {conn['api']['latency_ms']}ms)"
                if api_on
                else f"🚨 QUEDA DETECTADA NA API LOCAL ({conn['api']['url']} • erro: {conn['api']['error']})"
            )
            send_telegram_message(msg, reply_markup=MENU_INLINE_KEYBOARD)
            events.append({"event": "api_recovered" if api_on else "api_down", "online": api_on})

        if site_cfg and prev_site is not None and site_on != prev_site:
            record_connectivity_event("public_site", "ONLINE" if site_on else "DOWN", str(conn["site"].get("error") or "OK"), latency_ms=conn["site"].get("latency_ms"))
            msg = (
                f"✅ SITE PÚBLICO VOLTOU ONLINE!\nURL: {conn['site']['url']}\nLatência: {conn['site']['latency_ms']}ms (HTTP {conn['site']['http_status']})"
                if site_on
                else f"🚨 SITE PÚBLICO FORA DO AR!\nURL: {conn['site']['url']}\nErro: {conn['site']['error']}"
            )
            send_telegram_message(msg, reply_markup=MENU_INLINE_KEYBOARD)
            events.append({"event": "site_recovered" if site_on else "site_down", "online": site_on})

        if mt5_cfg and prev_mt5 is not None and mt5_on != prev_mt5:
            if not mt5_on:
                heal = run_auto_heal(db_path=db_path, reconnect_mt5=True, restart_demo_bot=False, clear_feed_caches=False, probe_network=probe_network)
                recovered = bool(heal["hub"]["mt5"].get("connected"))
                with _MONITOR_LOCK:
                    _MONITOR_STATE["last_mt5_connected"] = recovered
                msg = (
                    "🔄 EXNESS MT5 OSCILOU E FOI RECONECTADA AUTOMATICAMENTE!"
                    if recovered
                    else "🚨 QUEDA NA CONEXÃO EXNESS MT5! Auto-reconexão tentada — verifique o terminal MT5 ou envie /reconectar."
                )
                send_telegram_message(msg, reply_markup=MENU_INLINE_KEYBOARD)
                events.append({"event": "mt5_auto_healed" if recovered else "mt5_down", "online": recovered})
            else:
                record_connectivity_event("exness_mt5", "ONLINE", "Conexão Exness MT5 restabelecida")
                send_telegram_message("✅ CONEXÃO EXNESS MT5 RESTABELECIDA!", reply_markup=MENU_INLINE_KEYBOARD)
                events.append({"event": "mt5_recovered", "online": True})

        if prev_yahoo is not None and yahoo_on != prev_yahoo:
            record_connectivity_event("yahoo_feed", "ONLINE" if yahoo_on else "DEGRADED", "Feed Yahoo Finance")
            msg = (
                "✅ FEED DE MERCADO YAHOO FINANCE RESTABELECIDO!"
                if yahoo_on
                else "⚠️ FEED YAHOO FINANCE INSTÁVEL — Failover automático via Exness MT5 / SQLite ativado."
            )
            send_telegram_message(msg, reply_markup=MENU_INLINE_KEYBOARD)
            events.append({"event": "yahoo_recovered" if yahoo_on else "yahoo_degraded", "online": yahoo_on})

    # 2. Mudança de Regime 4h + Metas Recém-Batidas + Anti-Estagnação
    try:
        from core.intelligence.ai_goals import AIGoalsStore, evaluate_goal_posture

        gs = AIGoalsStore(db_path=db_path, models_dir=models_dir).evaluate_all_goals(auto_escalate=True)
        for comp in gs.get("newly_completed") or []:
            msg = (
                f"🏆 META BATIDA PELA IA! (+{comp['xp_earned']} XP)\n\n"
                f"• Meta: {comp['title']} (Nível {comp['tier_completed']})\n"
                f"• Atingido: {comp['achieved_value']} (alvo era {comp['old_target']})\n"
                f"• Novo alvo imediato: {comp['new_target']} (sem estagnar!)\n"
                f"• Patente: Nível {gs['infinite_level']} — {gs['rank_title']} ({gs['total_xp']:,} XP)"
            )
            send_telegram_message(msg, reply_markup=MENU_INLINE_KEYBOARD)
            events.append({"event": "goal_completed", "code": comp["code"]})

        post = evaluate_goal_posture(db_path=db_path, models_dir=models_dir)
        cur_regime = str(post["regime"].get("regime") or "TRANSITION")
        with _MONITOR_LOCK:
            prev_regime = _MONITOR_STATE["last_regime"]
            _MONITOR_STATE["last_regime"] = cur_regime

        if prev_regime is not None and cur_regime != prev_regime:
            msg = (
                f"🧭 MUDANÇA DE REGIME DE MERCADO (4h)\n\n"
                f"• {prev_regime} → {cur_regime}\n"
                f"• Diagnóstico: {post['regime']['label']} em {post['regime']['symbol']} (ADX {post['regime']['adx_14']})\n"
                f"• Nova Postura IA: {post['label']}"
            )
            send_telegram_message(msg, reply_markup=MENU_INLINE_KEYBOARD)
            events.append({"event": "regime_changed", "from": prev_regime, "to": cur_regime})

        # 2b. Alerta imediato de mudança de Cenário Global (Juros, Política, Guerras, Tarifas, VIX, Bolsas)
        try:
            from core.intelligence.adaptive_memory import classify_world_regime
            from core.macro_intelligence import get_cached_macro_snapshot

            macro_now = get_cached_macro_snapshot()
            cur_world = classify_world_regime(macro_now)
            with _MONITOR_LOCK:
                prev_world = _MONITOR_STATE.get("last_world_regime")
                _MONITOR_STATE["last_world_regime"] = cur_world
            if prev_world is not None and cur_world != prev_world:
                m_dxy = float((macro_now or {}).get("dxy_change_pct") or 0.0)
                m_10y = float((macro_now or {}).get("us10y_change_pct") or 0.0)
                m_sp = float((macro_now or {}).get("sp500_change_pct") or 0.0)
                m_vix = float((macro_now or {}).get("vix_price") or 0.0)
                w_msg = (
                    f"🌍 MUDANÇA NO CENÁRIO GLOBAL & POLÍTICA\n\n"
                    f"• {prev_world} → {cur_world}\n"
                    f"• S&P500: {m_sp:+.2f}% | DXY: {m_dxy:+.2f}% | US10Y: {m_10y:+.2f}% | VIX: {m_vix:.1f}\n"
                    f"• A IA recalibrou automaticamente os pesos adaptativos para este regime."
                )
                send_telegram_message(w_msg, reply_markup=MENU_INLINE_KEYBOARD)
                events.append({"event": "world_regime_changed", "from": prev_world, "to": cur_world})
        except Exception:
            pass

        # 3. Boletim periódico 4h (Mercado + IA + Conectividade)
        if prefs.get("market_pulse_enabled"):
            interval_sec = float(prefs.get("market_pulse_minutes", 240)) * 60.0
            with _MONITOR_LOCK:
                last_p = float(_MONITOR_STATE.get("last_pulse_ts") or 0.0)
            if last_p == 0.0:
                with _MONITOR_LOCK:
                    _MONITOR_STATE["last_pulse_ts"] = now_m
            elif (now_m - last_p) >= interval_sec:
                with _MONITOR_LOCK:
                    _MONITOR_STATE["last_pulse_ts"] = now_m
                pulse_msg = build_market_pulse_report(db_path=db_path, models_dir=models_dir)
                send_telegram_message(pulse_msg, reply_markup=MENU_INLINE_KEYBOARD)
                events.append({"event": "market_pulse_sent"})
        # 4. Autopiloto 7 Dias: sync 4h (microestrutura/spreads/contrafactual), sync 24h (FRED/eventos/backup SQLite),
        #    watchdog "Algo Trading" MT5 e Resumo Diário 21h BRT
        try:
            from core.infra.autopilot_maintenance import run_autopilot_tick

            ap_events = run_autopilot_tick(
                db_path=db_path,
                now_ts=now_m,
                probe_network=probe_network,
                notify_fn=lambda txt: send_telegram_message(txt, reply_markup=MENU_INLINE_KEYBOARD),
            )
            for ape in ap_events:
                events.append({"event": f"autopilot:{ape.get('task')}", **ape})
        except Exception as ap_err:
            logger.debug("Aviso no Autopiloto 24/7: %s", ap_err)
    except Exception as exc:
        logger.debug("Aviso no monitor proativo Telegram: %s", exc)

    return events


def get_telegram_monitor_status(db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Retorna estado atual do monitor Telegram + conectividade + preferências."""
    prefs = get_telegram_assistant_preferences(db_path=db_path)
    with _MONITOR_LOCK:
        st = dict(_MONITOR_STATE)
    return {
        "preferences": prefs,
        "monitor": st,
        "commands": TELEGRAM_BOT_COMMANDS,
    }


def _telegram_monitor_loop(db_path: str, models_dir: str, poll_sec: float = 1.5, health_sec: float = 60.0) -> None:
    logger.info("Central Interativa & Monitor Telegram iniciados (polling 1.5s | saúde API/Site 60s).")
    last_health = 0.0
    # Notifica startup com pequeno atraso para o Uvicorn já estar aceitando /healthz
    if not _MONITOR_STOP_EVENT.wait(3.0):
        try:
            notify_server_lifecycle("started", db_path=db_path)
        except Exception as err:
            logger.debug("Aviso ao enviar alerta de startup Telegram: %s", err)

    while not _MONITOR_STOP_EVENT.is_set():
        try:
            prefs = get_telegram_assistant_preferences(db_path=db_path)
            if prefs.get("configured") and prefs.get("assistant_enabled"):
                from core.trading.live_approvals import LiveOrderApprovalStore

                LiveOrderApprovalStore(db_path=db_path).poll_telegram_admin_commands()
                with _MONITOR_LOCK:
                    _MONITOR_STATE["last_poll_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

            now_m = time.monotonic()
            if (now_m - last_health) >= health_sec:
                last_health = now_m
                run_proactive_monitor_tick(db_path=db_path, models_dir=models_dir, probe_network=True)
                # Atualiza silenciosamente o Painel Ao Vivo fixado no topo (sem enviar nova mensagem)
                if prefs.get("configured") and prefs.get("assistant_enabled"):
                    try:
                        from core.notifications.telegram_live_panel import (
                            LIVE_PANEL_MSG_ID_KEY,
                            is_live_panel_enabled,
                            publish_or_refresh_live_panel,
                        )

                        if is_live_panel_enabled(db_path=db_path):
                            saved_mid = int(
                                TradingDatabase(db_path=db_path).get_account_setting(LIVE_PANEL_MSG_ID_KEY, "0") or 0
                            )
                            if saved_mid > 0:
                                publish_or_refresh_live_panel(
                                    db_path=db_path,
                                    models_dir=models_dir,
                                    probe_network=True,
                                    force_new=False,
                                    pin_new=False,
                                )
                    except Exception as lp_err:
                        logger.debug("Aviso ao atualizar Painel Ao Vivo Telegram: %s", lp_err)
        except Exception as exc:
            logger.debug("Aviso no loop do Monitor Telegram: %s", exc)

        _MONITOR_STOP_EVENT.wait(poll_sec)
    logger.info("Central Interativa & Monitor Telegram encerrados.")


def start_telegram_monitor(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    force: bool = False,
) -> bool:
    """Inicia a thread daemon de atendimento interativo e monitor de conectividade Telegram."""
    global _MONITOR_THREAD
    if not force and (
        os.environ.get("PYTEST_CURRENT_TEST")
        or os.environ.get("FYNEX_DISABLE_TELEGRAM_MONITOR", "").strip() in ("1", "true", "yes")
    ):
        return False

    with _MONITOR_LOCK:
        if _MONITOR_THREAD is not None and _MONITOR_THREAD.is_alive():
            return False
        _MONITOR_STOP_EVENT.clear()
        _MONITOR_STATE["running"] = True
        _MONITOR_STATE["started_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        _MONITOR_THREAD = threading.Thread(
            target=_telegram_monitor_loop,
            args=(db_path, models_dir),
            name="fynex-telegram-assistant-monitor",
            daemon=True,
        )
        _MONITOR_THREAD.start()
        return True


def stop_telegram_monitor(*, db_path: str = DEFAULT_DB_PATH) -> None:
    """Encerra o monitor Telegram e envia aviso de encerramento do servidor (fora de pytest)."""
    global _MONITOR_THREAD
    _MONITOR_STOP_EVENT.set()
    with _MONITOR_LOCK:
        t = _MONITOR_THREAD
        _MONITOR_THREAD = None
        was_running = bool(_MONITOR_STATE.get("running"))
        _MONITOR_STATE["running"] = False
    if t is not None and t.is_alive():
        t.join(timeout=2.0)
    if was_running and not os.environ.get("PYTEST_CURRENT_TEST"):
        try:
            notify_server_lifecycle("stopped", db_path=db_path)
        except Exception:
            pass
