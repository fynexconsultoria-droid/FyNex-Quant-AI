"""
Central de Controle Remoto & Relatórios Ricos IA v5 via Telegram (FyNex Quant AI)
=================================================================================
Permite controlar o robô, kill-switch, modo Auto-Exec Live (com confirmação em 2 etapas),
treinamento em segundo plano e consultar relatórios elaborados da IA v5 (Rede Neural ONNX,
LightGBM Global v3, Placar Shadow e Drift PSI/KS) diretamente pelo Telegram do administrador.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from core.database import TradingDatabase
from core.infra.env_store import get_env_value, read_env_file, update_env_keys
from core.logging_setup import BASE_DIR, DEFAULT_DB_PATH, DEFAULT_MODELS_DIR

CONTROL_INLINE_KEYBOARD: Dict[str, Any] = {
    "inline_keyboard": [
        [
            {"text": "▶️ Iniciar Demo 4h", "callback_data": "cmd:iniciar_demo"},
            {"text": "⏹️ Parar Robô", "callback_data": "cmd:parar_robo"},
        ],
        [
            {"text": "🔄 Reiniciar Demo", "callback_data": "cmd:reiniciar_robo"},
            {"text": "🎓 Treinar IA", "callback_data": "cmd:treinar"},
        ],
        [
            {"text": "🛑 Ativar Kill-Switch", "callback_data": "cmd:pausar"},
            {"text": "✅ Remover Kill-Switch", "callback_data": "cmd:retomar"},
        ],
        [
            {"text": "⚙️ Auto-Exec Live", "callback_data": "cmd:live_auto_menu"},
            {"text": "🧠 IA v5 & Shadow", "callback_data": "cmd:v5"},
        ],
        [
            {"text": "⬅️ Menu Principal", "callback_data": "cmd:menu"},
        ],
    ]
}

LIVE_AUTO_CONFIRM_KEYBOARD: Dict[str, Any] = {
    "inline_keyboard": [
        [
            {"text": "⚠️ CONFIRMAR: ATIVAR Auto-Exec Live", "callback_data": "cmd:live_auto_confirm_on"},
        ],
        [
            {"text": "🛡️ DESATIVAR Auto-Exec Live (Manual)", "callback_data": "cmd:live_auto_confirm_off"},
        ],
        [
            {"text": "⬅️ Voltar ao Controle", "callback_data": "cmd:controle"},
        ],
    ]
}


def _stop_file_path(base_dir: Optional[str] = None) -> str:
    return os.path.join(base_dir or BASE_DIR, "STOP")


def _env_file_path(env_path: Optional[str] = None) -> str:
    return env_path or os.path.join(BASE_DIR, ".env")


def build_v5_intelligence_report(
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    timeframe: str = "4h",
) -> str:
    """Relatório executivo elaborado da IA v5: Rede Neural ONNX + LightGBM Global v3 + Shadow + Drift."""
    db = TradingDatabase(db_path=db_path)
    sb = db.get_shadow_scoreboard(timeframe=timeframe)
    recent = db.get_shadow_summary(timeframe=timeframe, limit=4)
    registry = db.list_registered_models(timeframe=timeframe, limit=5)

    onnx_manifest = os.path.join(models_dir, f"seqnet_GLOBAL_MULTI_{timeframe}.json")
    onnx_ok = os.path.exists(onnx_manifest)
    ens_path = os.path.join(models_dir, f"ensemble_v5_GLOBAL_MULTI_{timeframe}.json")
    ens_data: Dict[str, Any] = {}
    if os.path.exists(ens_path):
        try:
            with open(ens_path, "r", encoding="utf-8") as f:
                ens_data = json.load(f)
        except Exception:
            ens_data = {}

    hm = ens_data.get("holdout_metrics") or {}
    drift = ens_data.get("drift_monitor") or {}
    weights = (ens_data.get("stacking") or {}).get("weights") or []

    w_line = (
        f"LGBM {weights[0]*100:.1f}% • SeqNet ONNX {weights[1]*100:.1f}%"
        if len(weights) >= 2
        else "Aguardando calibração"
    )
    drift_sev = str(drift.get("severity") or "ok").upper()
    drift_badge = "🟢" if drift_sev == "OK" else ("🟡" if drift_sev == "WARN" else "🔴")
    max_psi = float(drift.get("max_psi", 0.0) or 0.0)

    recent_lines: List[str] = []
    for r in recent:
        lg = f"{float(r['prob_lgbm'])*100:.1f}%" if r.get("prob_lgbm") is not None else "n/a"
        sq = f"{float(r['prob_seqnet'])*100:.1f}%" if r.get("prob_seqnet") is not None else "n/a"
        ens_p = float(r.get("prob_ensemble") or 0.0) * 100.0
        act = "ENTRAR" if r.get("would_enter") else "AGUARDAR"
        recent_lines.append(
            f"• {r['symbol']} ({r['regime']}): Ens {ens_p:.1f}% [LGBM {lg} | ONNX {sq}] → {act}"
        )
    recent_block = "\n".join(recent_lines) if recent_lines else "• Aguardando próximo candle fechado 4h."

    reg_lines: List[str] = []
    for m in registry[:3]:
        reg_lines.append(
            f"• {m['architecture']} v{m['version']}: AUC {float(m['roc_auc']):.3f} | "
            f"LogLoss {float(m['log_loss']):.3f} | PF {float(m['profit_factor']):.2f} ({m['status']})"
        )
    reg_block = "\n".join(reg_lines) if reg_lines else "• Nenhum modelo registrado ainda."

    return (
        f"🧠 CENTRAL IA v5 — REDE NEURAL & ENSEMBLE ({timeframe})\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"🔹 Rede Neural ONNX: {'✅ Ativa (sem PyTorch)' if onnx_ok else '⚪ Não exportada'}\n"
        f"🔹 Pesos Ensemble: {w_line}\n"
        f"🔹 Holdout v5: AUC {float(hm.get('roc_auc', 0.0)):.3f} | "
        f"LogLoss {float(hm.get('log_loss', 0.0)):.4f} | Brier {float(hm.get('brier_score', 0.0)):.4f}\n"
        f"🔹 Monitor Drift: {drift_badge} {drift_sev} (PSI máx: {max_psi:.3f})\n\n"
        f"👻 PLACAR MODO SHADOW (AO VIVO)\n"
        f"• Resolvidas: {sb['total_resolved']} | Entradas Shadow: {sb['shadow_entries']} "
        f"(TP {sb['shadow_tp']} × SL {sb['shadow_sl']})\n"
        f"• Win Rate Shadow: {sb['shadow_win_rate']*100:.1f}% | Acurácia: {sb['shadow_accuracy']*100:.1f}%\n\n"
        f"📡 ÚLTIMAS LEITURAS SHADOW\n{recent_block}\n\n"
        f"🗂️ MODEL REGISTRY\n{reg_block}"
    )


def build_control_center_report(
    *,
    db_path: str = DEFAULT_DB_PATH,
    base_dir: Optional[str] = None,
    env_path: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Mostra o Painel de Controle Remoto com estado atual e teclado de ações."""
    db = TradingDatabase(db_path=db_path)
    demo_st: Dict[str, Any] = {}
    live_st: Dict[str, Any] = {}
    try:
        with db._get_connection() as conn:
            for r in conn.execute("SELECT account, pid, symbol, timeframe FROM bot_account_state").fetchall():
                d = dict(r)
                if d.get("account") == "demo":
                    demo_st = d
                elif d.get("account") == "live":
                    live_st = d
    except Exception:
        pass
    stop_active = os.path.exists(_stop_file_path(base_dir))

    env_data = read_env_file(_env_file_path(env_path))
    auto_exec = str(get_env_value(env_data, "LIVE_AUTO_EXECUTE", "false")).strip().lower() in ("true", "1", "yes", "sim")
    init_brl = db.get_account_setting("micro_initial_brl", "285.00")
    usd_brl = float(db.get_account_setting("micro_usd_brl", "5.70") or "5.70")
    init_usd = float(init_brl or "285.00") / max(0.1, usd_brl)

    demo_pid = demo_st.get("pid")
    demo_lbl = f"🟢 Ativo (PID {demo_pid} • {demo_st.get('symbol', 'BTC/USDT')} {demo_st.get('timeframe', '4h')})" if demo_pid else "⚪ Parado"
    live_pid = live_st.get("pid")
    live_lbl = f"🟢 Ativo (PID {live_pid})" if live_pid else "⚪ Parado"

    text = (
        f"🎛️ PAINEL DE CONTROLE REMOTO — FYNEX QUANT AI\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"• Robô Demo: {demo_lbl}\n"
        f"• Robô Live: {live_lbl}\n"
        f"• Kill-Switch (STOP): {'🛑 ATIVO (novas entradas travadas)' if stop_active else '🟢 Desligado (operação liberada)'}\n"
        f"• Conta Real Auto-Exec: {'⚡ AUTOMÁTICO' if auto_exec else '🔐 MANUAL (exige sua aprovação)'}\n"
        f"• Banca Base: US$ {init_usd:.2f} (R$ {float(init_brl):.2f})\n\n"
        f"Use os botões abaixo ou os comandos /iniciar_demo, /parar_robo, /reiniciar_robo, /pausar, /retomar, /treinar e /v5."
    )
    return text, CONTROL_INLINE_KEYBOARD


def execute_remote_control_command(
    cmd: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    models_dir: str = DEFAULT_MODELS_DIR,
    base_dir: Optional[str] = None,
    env_path: Optional[str] = None,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Executa comandos de controle remoto e relatórios v5.
    Retorna `(mensagem, reply_markup)` ou `None` se o comando não for deste módulo.
    """
    k = str(cmd or "").strip().lower().lstrip("/")

    def _audit_action(action_name: str, detail_txt: str) -> None:
        try:
            TradingDatabase(db_path=db_path).record_security_event(
                channel="telegram_admin",
                action=action_name,
                actor="authorized_admin",
                allowed=True,
                detail=detail_txt,
            )
        except Exception:
            pass

    if k in ("seguranca", "security", "auditoria"):
        db = TradingDatabase(db_path=db_path)
        blocked = db.list_security_events(limit=5, only_blocked=True)
        env_d = read_env_file(_env_file_path(env_path))
        strict_priv = str(get_env_value(env_d, "TELEGRAM_STRICT_PRIVATE_ONLY", "true")).lower() in ("1", "true", "yes", "sim")
        admin_set = bool(get_env_value(env_d, "TELEGRAM_ADMIN_USER_ID", ""))
        dash_pwd = bool(get_env_value(env_d, "FYNEX_DASHBOARD_PASSWORD", ""))
        direct_live = str(get_env_value(env_d, "FYNEX_ALLOW_DIRECT_LIVE_BROKER_API", "false")).lower() in ("1", "true", "yes", "sim")
        b_lines = [f"• [{e['created_at']}] {e['channel']}/{e['action']} ({e['actor']})" for e in blocked]
        b_txt = "\n".join(b_lines) if b_lines else "• Nenhuma tentativa bloqueada registrada."
        return (
            f"🛡️ AUDITORIA DE SEGURANÇA — FYNEX QUANT AI\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"• Admin Único Telegram travado: {'✅ SIM (chat privado + user_id)' if (admin_set and strict_priv) else '⚠️ Parcial'}\n"
            f"• API Broker Live direta: {'⚠️ ABERTA' if direct_live else '🔒 BLOQUEADA (fail-closed)'}\n"
            f"• Senha no Dashboard: {'🔒 Configurada' if dash_pwd else 'ℹ️ Localhost apenas (defina FYNEX_DASHBOARD_PASSWORD para rede)'}\n"
            f"• Rate Limit API mutável: ✅ Ativo (30 req/min por IP)\n\n"
            f"🚫 ÚLTIMAS TENTATIVAS BLOQUEADAS\n{b_txt}",
            CONTROL_INLINE_KEYBOARD,
        )

    if k in ("v5", "shadow", "neural", "onnx", "drift"):
        return build_v5_intelligence_report(db_path=db_path, models_dir=models_dir), CONTROL_INLINE_KEYBOARD

    if k in ("controle", "control", "painel", "admin"):
        return build_control_center_report(db_path=db_path, base_dir=base_dir, env_path=env_path)

    if k in ("pausar", "stop", "killswitch", "travar"):
        sp = _stop_file_path(base_dir)
        now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(f"STOP ativado via Telegram em {now_s}\n")
        _audit_action("killswitch_on", "Arquivo STOP criado via Telegram")
        return (
            f"🛑 KILL-SWITCH ATIVADO ({now_s})\n\n"
            f"• Todas as NOVAS entradas (Demo e Conta Real) estão bloqueadas imediatamente.\n"
            f"• Posições já abertas continuam protegidas por SL/TP nativos no MT5.\n"
            f"• Envie /retomar ou clique em 'Remover Kill-Switch' para liberar.",
            CONTROL_INLINE_KEYBOARD,
        )

    if k in ("retomar", "resume", "destravar", "liberar"):
        sp = _stop_file_path(base_dir)
        if os.path.exists(sp):
            os.remove(sp)
            _audit_action("killswitch_off", "Arquivo STOP removido via Telegram")
            msg = "✅ KILL-SWITCH REMOVIDO!\n\nAs entradas da IA foram liberadas novamente (mantendo todas as travas de risco e aprovação)."
        else:
            msg = "🟢 O Kill-Switch já estava desligado — operação normal."
        return msg, CONTROL_INLINE_KEYBOARD

    if k in ("live_auto_menu", "live_auto", "auto_exec"):
        env_data = read_env_file(_env_file_path(env_path))
        cur = str(get_env_value(env_data, "LIVE_AUTO_EXECUTE", "false")).strip().lower() in ("true", "1", "yes", "sim")
        return (
            f"⚙️ EXECUÇÃO AUTOMÁTICA NA CONTA REAL\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"• Estado atual: {'⚡ ATIVADO (ordens reais automáticas)' if cur else '🔐 DESATIVADO (exige aprovação manual)'}\n\n"
            f"Escolha abaixo para confirmar a alteração no .env:",
            LIVE_AUTO_CONFIRM_KEYBOARD,
        )

    if k in ("live_auto_confirm_on", "live_auto_on"):
        update_env_keys({"LIVE_AUTO_EXECUTE": "true"}, _env_file_path(env_path))
        _audit_action("live_auto_execute_on", "LIVE_AUTO_EXECUTE=true confirmado via Telegram")
        return (
            "⚡ LIVE_AUTO_EXECUTE = TRUE salvo no .env.\n"
            "Ordens da Conta Real que passarem no gate quantitativo, Filtro 1h e Micro-Caixa serão executadas automaticamente.",
            CONTROL_INLINE_KEYBOARD,
        )

    if k in ("live_auto_confirm_off", "live_auto_off"):
        update_env_keys({"LIVE_AUTO_EXECUTE": "false"}, _env_file_path(env_path))
        _audit_action("live_auto_execute_off", "LIVE_AUTO_EXECUTE=false confirmado via Telegram")
        return (
            "🔐 LIVE_AUTO_EXECUTE = FALSE salvo no .env.\n"
            "Modo seguro restaurado: toda ordem na Conta Real volta a exigir sua aprovação manual.",
            CONTROL_INLINE_KEYBOARD,
        )

    if k in ("iniciar_demo", "start_demo", "ligar_robo"):
        try:
            from dashboard.bot_controller import start_bot

            res = start_bot(account="demo", timeframe="4h", symbol="BTC/USDT")
            return (
                f"▶️ ROBÔ DEMO 4H INICIADO\n• Status: {res.get('status', 'ok')}\n• Mensagem: {res.get('message', 'Executando em segundo plano.')}",
                CONTROL_INLINE_KEYBOARD,
            )
        except Exception as exc:
            return f"❌ Falha ao iniciar o Robô Demo: {exc}", CONTROL_INLINE_KEYBOARD

    if k in ("parar_robo", "stop_robo", "desligar_robo"):
        try:
            from dashboard.bot_controller import stop_bot

            res = stop_bot(account="demo")
            return (
                f"⏹️ ROBÔ DEMO ENCERRADO\n• Status: {res.get('status', 'ok')}\n• Mensagem: {res.get('message', 'Parado com segurança.')}",
                CONTROL_INLINE_KEYBOARD,
            )
        except Exception as exc:
            return f"❌ Falha ao parar o Robô Demo: {exc}", CONTROL_INLINE_KEYBOARD

    if k in ("reiniciar_robo", "restart_robo"):
        try:
            from dashboard.bot_controller import restart_bot

            res = restart_bot(account="demo", timeframe="4h", symbol="BTC/USDT")
            return (
                f"🔄 ROBÔ DEMO 4H REINICIADO\n• Status: {res.get('status', 'ok')}\n• Mensagem: {res.get('message', 'Recarregado com sucesso.')}",
                CONTROL_INLINE_KEYBOARD,
            )
        except Exception as exc:
            return f"❌ Falha ao reiniciar o Robô Demo: {exc}", CONTROL_INLINE_KEYBOARD

    if k in ("treinar", "train", "evoluir"):
        try:
            from dashboard.training_jobs import start_evolution_phase_job

            res = start_evolution_phase_job(offline=True, trigger="telegram")
            return (
                f"🎓 TREINAMENTO DA IA DISPARADO (CPU <= 3 threads)\n"
                f"• Status: {res.get('status', 'started')}\n"
                f"• Detalhe: {res.get('message', 'Treino em andamento em segundo plano.')}",
                CONTROL_INLINE_KEYBOARD,
            )
        except Exception as exc:
            return f"❌ Falha ao iniciar treinamento: {exc}", CONTROL_INLINE_KEYBOARD

    return None
