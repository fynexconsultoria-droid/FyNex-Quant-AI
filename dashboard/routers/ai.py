"""Rotas de Inteligência Artificial (Performance, Chat, Evolução, Lições de Erro e Treino)."""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from core import ai_chat, error_learning, macro_intelligence
from dashboard.schemas import (
    OPERATIONAL_TIMEFRAME_PATTERN,
    SYMBOL_PATTERN,
    TIMEFRAME_PATTERN,
    AiChatPayload,
    AiCustomGoalPayload,
    AiGoalUpdatePayload,
    AiTrainSchedulePayload,
)
from dashboard.security import require_csrf
from dashboard.services.runtime import get_db_path as _db_path
from dashboard.training_jobs import (
    get_auto_train_schedule,
    get_evolution_curriculum_status,
    get_train_state,
    start_evolution_phase_job,
    start_training_job,
    update_auto_train_schedule,
)

router = APIRouter(tags=["ai"])


@router.get("/api/ai/performance")
def get_ai_performance(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=TIMEFRAME_PATTERN),
):
    return ai_chat.get_performance_summary(db_path=_db_path(), symbol=symbol, timeframe=timeframe)


@router.post("/api/ai/chat", dependencies=[Depends(require_csrf)])
def post_ai_chat(payload: AiChatPayload):
    msg = (payload.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Digite uma pergunta para a IA.")
    if len(msg) > 500:
        msg = msg[:500]
    return ai_chat.answer_ai_chat(
        message=msg,
        db_path=_db_path(),
        symbol=payload.symbol or "BTC/USDT",
        timeframe=payload.timeframe or "4h",
    )


@router.get("/api/ai/learning-history")
def get_ai_learning_history(limit: int = Query(default=15, ge=1, le=100)):
    store = macro_intelligence.MacroLearningStore(_db_path())
    return {"items": store.get_learning_history(limit=limit)}


@router.get("/api/ai/evolution")
def get_ai_evolution(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=TIMEFRAME_PATTERN),
):
    macro = macro_intelligence.fetch_macro_snapshot()
    evo = macro_intelligence.compute_ai_evolution_progress(
        db_path=_db_path(), symbol=symbol, timeframe=timeframe, macro_snapshot=macro
    )
    return {"evolution": evo, "macro": macro}


@router.get("/api/ai/error-lessons")
def get_ai_error_lessons(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=TIMEFRAME_PATTERN),
    limit: int = Query(default=10, ge=1, le=50),
):
    store = error_learning.ErrorLearningStore(_db_path())
    return store.get_error_learning_report(symbol=symbol, timeframe=timeframe, limit=limit)


@router.get("/api/ai/train/status")
def get_ai_train_status():
    return get_train_state()


@router.get("/api/ai/train/schedule")
def get_ai_train_schedule():
    return get_auto_train_schedule(db_path=_db_path())


@router.post("/api/ai/train/schedule", dependencies=[Depends(require_csrf)])
def save_ai_train_schedule(payload: AiTrainSchedulePayload):
    interval_min = int(payload.interval_minutes or 60)
    if interval_min < 60 or interval_min > 1440:
        raise HTTPException(
            status_code=422,
            detail="Intervalo do auto-treino deve estar entre 60 min (1h) e 1440 min (24h).",
        )
    if payload.symbol is not None and not re.match(SYMBOL_PATTERN, payload.symbol.strip().upper()):
        raise HTTPException(status_code=422, detail="Símbolo inválido para auto-treino.")
    if payload.timeframe is not None and not re.match(OPERATIONAL_TIMEFRAME_PATTERN, payload.timeframe.strip().lower()):
        raise HTTPException(
            status_code=422,
            detail="Timeframe operacional inválido: opere apenas em 4h ou 1d (horizonte 4h até 2d).",
        )
    if payload.candles is not None and (payload.candles < 300 or payload.candles > 15000):
        raise HTTPException(status_code=422, detail="Quantidade de candles deve estar entre 300 e 15000.")

    sched = update_auto_train_schedule(
        enabled=bool(payload.enabled),
        interval_minutes=interval_min,
        symbol=payload.symbol,
        timeframe=payload.timeframe,
        candles=payload.candles,
        db_path=_db_path(),
    )
    return {
        "status": "updated",
        "message": (
            f"Auto-treino automático ativado: a cada {sched['interval_minutes'] // 60}h "
            f"({sched['symbol']} • {sched['timeframe']} • {sched['candles']} candles)."
            if sched["enabled"]
            else "Auto-treino automático pausado."
        ),
        "schedule": sched,
    }


@router.post("/api/ai/train", dependencies=[Depends(require_csrf)])
def start_ai_training(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=OPERATIONAL_TIMEFRAME_PATTERN),
    candles: int = Query(default=3000, ge=300, le=15000),
    offline: bool = Query(default=False),
):
    return start_training_job(symbol=symbol, timeframe=timeframe, candles=candles, offline=offline)


@router.get("/api/ai/goals")
def get_ai_goals():
    from core.intelligence.ai_goals import AIGoalsStore, evaluate_goal_posture

    db_p = _db_path()
    # P1-29: Endpoint GET estritamente somente-leitura (auto_escalate=False evita contenção de escrita SQLite)
    goals_state = AIGoalsStore(db_path=db_p).evaluate_all_goals(auto_escalate=False)
    posture = evaluate_goal_posture(db_path=db_p, auto_escalate=False)
    curriculum = get_evolution_curriculum_status(db_path=db_p)
    return {
        "goals_state": goals_state,
        "posture": posture,
        "curriculum": curriculum,
    }


@router.post("/api/ai/goals", dependencies=[Depends(require_csrf)])
def update_ai_goal_target(payload: AiGoalUpdatePayload):
    from core.intelligence.ai_goals import AIGoalsStore

    store = AIGoalsStore(db_path=_db_path())
    try:
        updated = store.update_goal_target(payload.code, payload.target_value)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "updated", "goals_state": updated}


@router.post("/api/ai/goals/custom", dependencies=[Depends(require_csrf)])
def create_custom_ai_goal(payload: AiCustomGoalPayload):
    """Cria uma nova meta progressiva personalizada que também sobe de nível automaticamente."""
    from core.intelligence.ai_goals import AIGoalsStore

    store = AIGoalsStore(db_path=_db_path())
    try:
        updated = store.add_custom_goal(
            code=payload.code,
            title=payload.title,
            target_value=payload.target_value,
            unit=payload.unit,
            step_mult=payload.step_mult,
            xp_reward=payload.xp_reward,
            description=payload.description,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "created", "goals_state": updated}


@router.post("/api/ai/train/evolution-phase", dependencies=[Depends(require_csrf)])
def trigger_ai_evolution_phase(offline: bool = Query(default=False)):
    return start_evolution_phase_job(offline=offline, trigger="manual")


@router.get("/api/ai/v5-status")
def get_ai_v5_status(
    symbol: str = Query(default="BTC/USDT", pattern=SYMBOL_PATTERN),
    timeframe: str = Query(default="4h", pattern=TIMEFRAME_PATTERN),
    limit: int = Query(default=20, ge=1, le=100),
):
    """Expõe o status da IA v5 (Modo Shadow ONNX + LightGBM Global v3, model_registry e monitor de drift)."""
    import json
    import os

    from core.database import TradingDatabase
    from core.logging_setup import DEFAULT_MODELS_DIR

    db = TradingDatabase(db_path=_db_path())
    scoreboard = db.get_shadow_scoreboard(symbol=symbol, timeframe=timeframe)
    scoreboard_all = db.get_shadow_scoreboard(timeframe=timeframe)
    recent_shadow = db.get_shadow_summary(symbol=symbol, timeframe=timeframe, limit=limit)
    registry = db.list_registered_models(timeframe=timeframe, limit=20)

    ensemble_info = None
    drift_info = None
    ens_path = os.path.join(DEFAULT_MODELS_DIR, f"ensemble_v5_GLOBAL_MULTI_{timeframe}.json")
    if os.path.exists(ens_path):
        try:
            with open(ens_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            ensemble_info = {
                "generated_at": raw.get("generated_at"),
                "sources": raw.get("sources"),
                "stacking": raw.get("stacking"),
                "holdout_metrics": raw.get("holdout_metrics"),
                "shadow_governance": raw.get("shadow_governance"),
            }
            drift_info = raw.get("drift_monitor")
        except Exception:
            pass

    onnx_manifest = os.path.join(DEFAULT_MODELS_DIR, f"seqnet_GLOBAL_MULTI_{timeframe}.json")
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "onnx_ready": os.path.exists(onnx_manifest),
        "scoreboard_symbol": scoreboard,
        "scoreboard_global": scoreboard_all,
        "recent_shadow": recent_shadow,
        "model_registry": registry,
        "ensemble_v5": ensemble_info,
        "drift_monitor": drift_info,
    }


@router.get("/api/ai/adaptive-memory")
def get_ai_adaptive_memory(limit: int = Query(default=15, ge=1, le=50)):
    """Retorna evolução dos pesos globais (juros, bolsas, dólar, VIX, política, notícias) e lições de ganhos/perdas."""
    from core.intelligence.adaptive_memory import AdaptiveExperienceEngine, classify_world_regime
    from core.macro_intelligence import get_cached_macro_snapshot

    engine = AdaptiveExperienceEngine(db_path=_db_path())
    summary = engine.get_evolution_summary(limit_lessons=limit)
    macro_snap = get_cached_macro_snapshot()
    summary["current_world_regime"] = classify_world_regime(macro_snap)
    try:
        from core.intelligence.counterfactual import CounterfactualLearningStore
        from core.intelligence.macro_calendar import MacroCalendarStore
        from core.intelligence.microstructure import MicrostructureStore

        summary["counterfactual"] = CounterfactualLearningStore(db_path=_db_path()).get_summary(limit_recent=10)
        summary["macro_database"] = MacroCalendarStore(db_path=_db_path()).get_status()
        summary["microstructure"] = MicrostructureStore(db_path=_db_path()).get_status()
    except Exception:
        pass
    return summary


@router.get("/api/ai/market-context")
def get_ai_market_context(limit: int = Query(default=14, ge=4, le=40)):
    """Retorna Progresso para Conta Real + Valorização/Desvalorização, Previsão de Abertura e PDH/PDL."""
    import glob
    import json
    import os

    from core.infra.sqlite import connect_sqlite
    from core.intelligence.market_context import MarketContextStore
    from core.logging_setup import DEFAULT_MODELS_DIR
    from core.macro_intelligence import get_cached_macro_snapshot

    db_path = _db_path()
    demo_trades = 0
    demo_pnl = 0.0
    try:
        with connect_sqlite(db_path, timeout=10.0) as conn:
            t_xtb = conn.execute("SELECT COUNT(1), COALESCE(SUM(pnl_usd), 0.0) FROM xtb_trades").fetchone()
            t_sim = conn.execute("SELECT COUNT(1), COALESCE(SUM(pnl_usd), 0.0) FROM simulated_trades").fetchone()
            demo_trades = int((t_xtb[0] if t_xtb else 0) + (t_sim[0] if t_sim else 0))
            demo_pnl = round(float((t_xtb[1] if t_xtb else 0.0) + (t_sim[1] if t_sim else 0.0)), 2)
    except Exception:
        pass

    approved_models = []
    try:
        for p in sorted(glob.glob(os.path.join(DEFAULT_MODELS_DIR, "metadata_*.json"))):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                v = d.get("validation") or {}
                if (
                    d.get("artifact_sha256")
                    and float(v.get("roc_auc") or 0.0) >= 0.52
                    and float(v.get("profit_factor") or 0.0) >= 1.15
                    and float(v.get("sim_pnl_pct") or 0.0) > 0.0
                    and int(v.get("buy_signals") or 0) >= 5
                    and float(v.get("holdout_precision_buy") or 0.0) > 0.0
                ):
                    approved_models.append(
                        {
                            "symbol": d.get("symbol"),
                            "timeframe": d.get("timeframe"),
                            "version": d.get("version"),
                            "profit_factor": round(float(v.get("profit_factor") or 0.0), 2),
                            "roc_auc": round(float(v.get("roc_auc") or 0.0), 3),
                        }
                    )
            except Exception:
                continue
    except Exception:
        pass

    assets = []
    try:
        mc = MarketContextStore(db_path=db_path)
        macro_snap = get_cached_macro_snapshot()
        with connect_sqlite(db_path, timeout=10.0) as conn:
            rows = conn.execute(
                """
                SELECT v.symbol, v.category, v.last_price, v.delta_24h, v.ret_24h_pct, v.ret_7d_pct,
                       v.valuation_state, v.relative_strength_rank,
                       k.pdh, k.pdl, k.level_zone, k.dist_resistance_pct, k.dist_support_pct
                FROM asset_valuation_snapshots v
                LEFT JOIN key_price_levels k ON k.symbol = v.symbol AND k.timeframe = v.timeframe
                WHERE v.timeframe = '4h'
                ORDER BY ABS(v.ret_24h_pct) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        for r in rows:
            sym = str(r["symbol"])
            bias = mc.predict_next_open_bias(sym, timeframe="4h", macro_snapshot=macro_snap)
            assets.append(
                {
                    "symbol": sym,
                    "category": r["category"],
                    "last_price": round(float(r["last_price"] or 0.0), 4),
                    "delta_24h": round(float(r["delta_24h"] or 0.0), 4),
                    "ret_24h_pct": round(float(r["ret_24h_pct"] or 0.0), 2),
                    "ret_7d_pct": round(float(r["ret_7d_pct"] or 0.0), 2),
                    "valuation_state": r["valuation_state"],
                    "expected_open": bias.get("expected_open", "NEUTRAL_OPEN"),
                    "open_up_prob": bias.get("open_up_prob", 0.5),
                    "open_bias_score": bias.get("open_bias_score", 0.0),
                    "pdh": round(float(r["pdh"] or 0.0), 4) if r["pdh"] is not None else None,
                    "pdl": round(float(r["pdl"] or 0.0), 4) if r["pdl"] is not None else None,
                    "level_zone": r["level_zone"] or "MID_RANGE",
                }
            )
    except Exception:
        pass

    goal_trades = 30
    return {
        "live_readiness": {
            "demo_trades": demo_trades,
            "goal_trades": goal_trades,
            "progress_pct": min(100, int(round(demo_trades / float(goal_trades) * 100.0))),
            "demo_pnl_usd": demo_pnl,
            "approved_models_count": len(approved_models),
            "approved_models": approved_models,
        },
        "assets": assets,
    }


@router.get("/api/ai/cashflows")
def get_ai_cashflows(
    account: str = Query(default="demo", pattern="^(demo|live)$"),
    limit: int = Query(default=20, ge=1, le=100),
):
    """Retorna depósitos, saques, capital líquido investido e PnL real de trading (sem distorção por aportes/retiradas)."""
    from core.trading.cashflow_tracker import AccountCashflowTracker
    from core.trading.micro_bankroll import MicroBankrollManager

    db_path = _db_path()
    tracker = AccountCashflowTracker(db_path=db_path)
    summary = tracker.get_summary(account=account, limit=limit)
    mb_cfg = MicroBankrollManager(db_path=db_path, account=account).get_config()
    summary["use_full_broker_balance"] = bool(mb_cfg.get("use_full_broker_balance", False))
    summary["initial_usd"] = mb_cfg.get("initial_usd")
    summary["high_water_usd"] = mb_cfg.get("high_water_usd")
    summary["ratchet_floor_usd"] = mb_cfg.get("ratchet_floor_usd")
    return summary


class ManualCashflowPayload(BaseModel):
    account: str = Field(default="demo", pattern="^(demo|live)$")
    flow_type: str = Field(..., pattern="^(DEPOSIT|WITHDRAWAL)$")
    amount_usd: float = Field(..., gt=0.0, le=1_000_000.0)
    comment: str = Field(default="", max_length=200)
    rebalance_bankroll: bool = True


@router.post("/api/ai/cashflows/manual", dependencies=[Depends(require_csrf)])
def record_manual_cashflow(payload: ManualCashflowPayload):
    """Registra manualmente um depósito ou saque e rebalanceia o gerenciamento de caixa."""
    from core.trading.cashflow_tracker import AccountCashflowTracker

    tracker = AccountCashflowTracker(db_path=_db_path())
    res = tracker.record_cashflow(
        account=payload.account,
        flow_type=payload.flow_type,
        amount_usd=payload.amount_usd,
        comment=payload.comment or "Registro manual via Dashboard",
        source="manual",
        rebalance_bankroll=payload.rebalance_bankroll,
    )
    return {"status": "ok", "cashflow": res, "summary": tracker.get_summary(account=payload.account)}


@router.get("/api/ai/db-analytics")
def get_ai_db_analytics(
    timeframe: str = Query(default="4h", pattern="^(4h|1d)$"),
    window_days: int = Query(default=30, ge=7, le=365),
):
    """Retorna estatísticas do Data Lake local, matriz de correlação intermercados e MAE/MFE real."""
    from core.data.cold_lake import get_cold_lake_stats
    from core.intelligence.db_analytics import DatabaseAnalyticsStore

    store = DatabaseAnalyticsStore(db_path=_db_path())
    summary = store.get_summary(timeframe=timeframe, window_days=window_days)
    summary["cold_lake"] = get_cold_lake_stats()
    return summary
