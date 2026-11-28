"""
Perfil Adaptativo e Avaliação de Lições de Erro (FyNex Quant AI)
================================================================
Lógica pura de agregação de causas recorrentes, decaimento por recuperação,
avaliação de setup atual contra lições aprendidas e montagem de relatório.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Dict, List, Optional

from core.error_learning.detectors import CAUSE_CATALOG, clean_params_dict, detect_risk_factors


def deduplicate_postmortem_rows(raw_rows: List[sqlite3.Row]) -> List[sqlite3.Row]:
    """Deduplica autópsias por `candle_timestamp`, priorizando `TRADE_LOSS`."""
    dedup_rows: List[sqlite3.Row] = []
    by_ts: Dict[int, sqlite3.Row] = {}
    for r in raw_rows:
        ts = r["candle_timestamp"]
        if ts is None:
            dedup_rows.append(r)
            continue
        ts_int = int(ts)
        prev = by_ts.get(ts_int)
        if prev is None:
            by_ts[ts_int] = r
        elif "TRADE_LOSS" not in str(prev["source"]).upper() and "TRADE_LOSS" in str(r["source"]).upper():
            by_ts[ts_int] = r
    dedup_rows.extend(by_ts.values())
    dedup_rows.sort(key=lambda r: int(r["id"]), reverse=True)
    return dedup_rows


def build_adaptive_profile(
    *,
    symbol: str,
    timeframe: str,
    lookback_days: int,
    dedup_rows: List[sqlite3.Row],
    recovery_wins: int,
) -> Dict[str, Any]:
    """Constrói o perfil adaptativo de penalidades/regras a partir de post-mortems deduplicados."""
    decay_factor = 0.5 if recovery_wins >= 3 else 1.0
    cause_counts: Dict[str, int] = {}
    cause_scores: Dict[str, float] = {}
    failed_timestamps: Dict[int, float] = {}

    for r in dedup_rows:
        is_trade_loss = "TRADE_LOSS" in str(r["source"]).upper()
        src_mult = 1.5 if is_trade_loss else 1.0
        sev = float(r["severity"] or 1.0)
        ts = r["candle_timestamp"]
        if ts is not None:
            ts_int = int(ts)
            boost = 2.2 if is_trade_loss else 1.7
            failed_timestamps[ts_int] = max(failed_timestamps.get(ts_int, 1.0), boost)

        try:
            causes = json.loads(r["causes_json"] or "[]")
        except Exception:
            causes = []
        seen_codes = set()
        for c in causes:
            code = str(c.get("code") or "")
            if not code or code == "UNCLASSIFIED_MARKET_NOISE" or code in seen_codes:
                continue
            seen_codes.add(code)
            cause_counts[code] = cause_counts.get(code, 0) + 1
            cause_scores[code] = round(
                cause_scores.get(code, 0.0) + float(c.get("weight", 1.0)) * src_mult * (sev / 1.5) * decay_factor,
                2,
            )

    recurring_causes: Dict[str, Dict[str, Any]] = {}
    active_rules: List[Dict[str, Any]] = []
    for code, cnt in sorted(cause_counts.items(), key=lambda kv: (kv[1], cause_scores.get(kv[0], 0.0)), reverse=True):
        if cnt < 2:
            continue
        score = cause_scores.get(code, float(cnt))
        action = "BLOQUEAR_REPETICAO" if (cnt >= 3 and decay_factor >= 1.0) else "APERTAR_FILTRO"
        if code == "SL_TOO_TIGHT":
            action = "ALARGAR_STOP_ATR"
        info = {
            "code": code,
            "label": CAUSE_CATALOG.get(code, {}).get("label", code),
            "count": cnt,
            "score": round(score, 2),
            "action": action,
            "advice": CAUSE_CATALOG.get(code, {}).get("advice", ""),
        }
        recurring_causes[code] = info
        active_rules.append(info)

    sl_tight_count = cause_counts.get("SL_TOO_TIGHT", 0)
    sl_atr_boost = 1.25 if sl_tight_count >= 3 else (1.15 if sl_tight_count >= 2 else 1.0)
    overconf_count = cause_counts.get("OVERCONFIDENT_MODEL", 0)
    base_overconf_penalty = 0.03 if overconf_count >= 3 else (0.015 if overconf_count >= 2 else 0.0)
    if decay_factor < 1.0:
        base_overconf_penalty = round(base_overconf_penalty * 0.5, 4)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "lookback_days": lookback_days,
        "total_errors_analyzed": len(dedup_rows),
        "recovery_win_streak": recovery_wins,
        "decay_factor": decay_factor,
        "cause_counts": cause_counts,
        "recurring_causes": recurring_causes,
        "active_rules": active_rules,
        "sl_atr_boost": sl_atr_boost,
        "base_confidence_penalty": round(base_overconf_penalty, 4),
        "failed_timestamps": failed_timestamps,
    }


def evaluate_setup_against_profile(
    profile: Dict[str, Any],
    *,
    features_row: Dict[str, Any],
    macro_snapshot: Optional[Dict[str, Any]] = None,
    sl_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Avalia o setup atual frente às regras recorrentes do perfil adaptativo."""
    recurring = profile["recurring_causes"]
    if not recurring and profile["base_confidence_penalty"] <= 0:
        return {
            "approved": True,
            "block_reasons": [],
            "confidence_penalty": 0.0,
            "size_multiplier": 1.0,
            "sl_atr_boost": 1.0,
            "matched_lessons": [],
            "profile": profile,
        }

    cur_params = clean_params_dict(
        features_row=features_row,
        macro_snapshot=macro_snapshot,
        extra={"sl_pct": sl_pct} if sl_pct is not None else None,
    )
    cur_factors = {f["code"]: f for f in detect_risk_factors(cur_params)}

    block_reasons: List[str] = []
    matched_lessons: List[str] = []
    conf_penalty = float(profile["base_confidence_penalty"])
    size_mult = 1.0

    matched_recurring: List[Dict[str, Any]] = []
    for code, rule in recurring.items():
        if code in ("OVERCONFIDENT_MODEL", "SL_TOO_TIGHT"):
            continue
        if code in cur_factors:
            matched_recurring.append(rule)
            matched_lessons.append(
                f"{rule['label']} (falhou {rule['count']}x nos últimos {profile['lookback_days']}d: {cur_factors[code]['detail']})"
            )
            if rule["action"] == "BLOQUEAR_REPETICAO":
                block_reasons.append(
                    f"Lição aprendida pela IA: '{rule['label']}' causou {rule['count']} erros recentes "
                    f"({cur_factors[code]['detail']}) — bloqueando repetição do erro."
                )
            else:
                conf_penalty += 0.03
                size_mult *= 0.80

    if len(matched_recurring) >= 2 and not block_reasons:
        labels = " + ".join(r["label"] for r in matched_recurring[:2])
        block_reasons.append(
            f"Lição aprendida pela IA: múltiplos fatores de erro recorrente simultâneos ({labels})."
        )

    return {
        "approved": len(block_reasons) == 0,
        "block_reasons": block_reasons,
        "confidence_penalty": round(min(0.08, conf_penalty), 4),
        "size_multiplier": round(max(0.60, min(1.0, size_mult)), 2),
        "sl_atr_boost": float(profile["sl_atr_boost"]),
        "matched_lessons": matched_lessons,
        "profile": profile,
    }


def format_error_learning_report(
    *,
    symbol: str,
    timeframe: str,
    profile: Dict[str, Any],
    rows: List[sqlite3.Row],
) -> Dict[str, Any]:
    """Formata o relatório de lições aprendidas para o Dashboard e AI Chat."""
    recent_errors: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["causes"] = json.loads(d.pop("causes_json", "[]") or "[]")
        except Exception:
            d["causes"] = []
        d["primary_label"] = CAUSE_CATALOG.get(d["primary_cause"], {}).get("label", d["primary_cause"])
        recent_errors.append(d)

    top_causes = [
        {
            "code": code,
            "label": CAUSE_CATALOG.get(code, {}).get("label", code),
            "count": cnt,
            "advice": CAUSE_CATALOG.get(code, {}).get("advice", ""),
        }
        for code, cnt in sorted(profile["cause_counts"].items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "total_errors_14d": profile["total_errors_analyzed"],
        "recovery_win_streak": profile["recovery_win_streak"],
        "sl_atr_boost": profile["sl_atr_boost"],
        "base_confidence_penalty_pct": round(profile["base_confidence_penalty"] * 100.0, 1),
        "active_rules": profile["active_rules"],
        "top_causes": top_causes,
        "recent_errors": recent_errors,
    }
