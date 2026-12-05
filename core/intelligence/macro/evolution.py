"""
Cálculo de Progresso e Maturidade de Evolução da IA (FyNex Quant AI)
====================================================================
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from core.infra.sqlite import sqlite_readonly_optional


def compute_ai_evolution_progress(
    db_path: str,
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
    macro_snapshot: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Calcula o progresso real de evolução e adaptação da IA ao mercado (0% a 100%)
    combinando 4 pilares persistidos no SQLite (somente leitura, sem criar tabelas).
    """
    candles_count = 0
    macro_snaps = 0
    learning_cycles = 0
    promoted_cycles = 0
    eval_total = 0
    eval_acc = 50.0
    model_version = 1

    try:
        with sqlite_readonly_optional(db_path, timeout=15.0) as conn:
            if conn is not None:
                existing_tables = {
                    r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "ohlcv_candles" in existing_tables:
                    r_c = conn.execute(
                        "SELECT COUNT(*) AS n FROM ohlcv_candles WHERE symbol = ? AND timeframe = ?",
                        (symbol, timeframe),
                    ).fetchone()
                    candles_count = int(r_c["n"] or 0) if r_c else 0

                if "macro_context_snapshots" in existing_tables:
                    r_m = conn.execute("SELECT COUNT(*) AS n FROM macro_context_snapshots").fetchone()
                    macro_snaps = int(r_m["n"] or 0) if r_m else 0

                if "learning_history" in existing_tables:
                    r_l = conn.execute(
                        "SELECT COUNT(*) AS n, COALESCE(SUM(promoted), 0) AS p, COALESCE(MAX(model_version), 1) AS mv FROM learning_history"
                    ).fetchone()
                    if r_l:
                        learning_cycles = int(r_l["n"] or 0)
                        promoted_cycles = int(r_l["p"] or 0)
                        model_version = max(1, int(r_l["mv"] or 1))

                if "predictions" in existing_tables:
                    p_rows = conn.execute(
                        "SELECT is_correct FROM predictions WHERE symbol = ? AND timeframe = ? AND is_correct IS NOT NULL ORDER BY id DESC LIMIT 40",
                        (symbol, timeframe),
                    ).fetchall()
                    if p_rows:
                        eval_total = len(p_rows)
                        eval_acc = sum(1 for r in p_rows if r["is_correct"] == 1) / eval_total * 100.0
    except Exception:
        pass

    pts_candles = min(30.0, (candles_count / 3000.0) * 30.0)
    pts_macro = min(20.0, (macro_snaps / 100.0) * 20.0)
    pts_cycles = min(25.0, ((learning_cycles + promoted_cycles * 0.5) / 15.0) * 25.0)
    if eval_total >= 5:
        acc_factor = max(0.0, min(1.0, (eval_acc - 40.0) / 25.0))
        sample_factor = min(1.0, eval_total / 30.0)
        pts_acc = acc_factor * sample_factor * 25.0
    else:
        pts_acc = 4.0

    progress_pct = round(max(5.0, min(100.0, pts_candles + pts_macro + pts_cycles + pts_acc)), 1)

    if progress_pct < 25.0:
        level, stage_name, next_milestone = 1, "Coleta & Observação", f"Acumular base de candles {timeframe} e snapshots macro"
    elif progress_pct < 50.0:
        level, stage_name, next_milestone = 2, "Aprendizado Base", "Completar novos ciclos de retreino com macro/notícias"
    elif progress_pct < 75.0:
        level, stage_name, next_milestone = 3, "Adaptação Multi-Fator", "Consolidar assertividade acima de 58% em múltiplos regimes"
    elif progress_pct < 90.0:
        level, stage_name, next_milestone = 4, "Alta Assertividade", "Atingir 100+ contextos macro (guerras/clima/commodities)"
    else:
        level, stage_name, next_milestone = 5, "Especialista Adaptativo", "Evolução contínua ativa em regime de alta maturidade"

    macro = macro_snapshot or {}
    macro_score = float(macro.get("macro_score", 0.0))
    war_m = int(macro.get("war_geopolitics_mentions", 0))
    oil_chg = abs(float(macro.get("oil_change_pct", 0.0)))
    if abs(macro_score) >= 45.0 or war_m >= 3 or oil_chg >= 2.5:
        adaptation_status = "🔄 Adaptando-se a Choque Global"
        adaptation_tone = "warning"
    else:
        adaptation_status = "🟢 Sincronizada com o Mercado"
        adaptation_tone = "healthy"

    result: Dict[str, Any] = {
        "progress_pct": progress_pct,
        "level": level,
        "stage_name": stage_name,
        "next_milestone": next_milestone,
        "adaptation_status": adaptation_status,
        "adaptation_tone": adaptation_tone,
        "pillars": {
            "candles_count": candles_count,
            "candles_target": 3000,
            "macro_snapshots": macro_snaps,
            "macro_target": 100,
            "learning_cycles": learning_cycles,
            "promoted_cycles": promoted_cycles,
            "eval_total": eval_total,
            "eval_accuracy_pct": round(eval_acc, 1),
            "model_version": model_version,
        },
    }
    try:
        import os

        if db_path and os.path.exists(db_path):
            from core.intelligence.ai_goals import AIGoalsStore, evaluate_goal_posture

            goals_data = AIGoalsStore(db_path=db_path).evaluate_all_goals(auto_escalate=False)
            posture_data = evaluate_goal_posture(db_path=db_path, auto_escalate=False)
            result["infinite_level"] = goals_data["infinite_level"]
            result["rank_title"] = goals_data["rank_title"]
            result["total_xp"] = goals_data["total_xp"]
            result["xp_next_level"] = goals_data["xp_next_level"]
            result["goals"] = goals_data["goals"]
            result["regime"] = posture_data["regime"]
            result["posture"] = {
                "mode": posture_data["mode"],
                "label": posture_data["label"],
                "reason": posture_data["reason"],
                "score_delta": posture_data["score_delta"],
            }
    except Exception:
        pass
    return result
