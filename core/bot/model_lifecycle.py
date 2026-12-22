"""
Ciclo de Vida de Modelos ML do Robô (FyNex Quant AI)
====================================================
Carga/treino inicial, hot-reload em disco (Demo latest e Live Champion),
retreino assíncrono em background com avaliação walk-forward OOS e promoção.
"""

from __future__ import annotations

import sys
import threading
from typing import Any

import pandas as pd

from core import error_learning
from core.logging_setup import logger
from core.market_data import get_latest_contiguous_segment
from core.ml import (
    InsufficientLabelsError,
    build_features,
    create_target_for_profile,
    load_intermarket_benchmarks,
    promote_and_record_champion,
    short_timeframe_key,
    should_promote_challenger,
    train_model,
)


def _tb_attr(name: str, default: Any) -> Any:
    """Resolve atributos via `trading_bot` para preservar monkeypatches de testes."""
    tb = sys.modules.get("trading_bot")
    if tb is not None and hasattr(tb, name):
        return getattr(tb, name)
    return default


def build_bot_features(runner: Any, build_fn: Any, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Constrói features (incluindo intermercado quando disponíveis no SQLite), preservando mocks 1-arg."""
    bench_dfs = None
    db = getattr(runner, "db", None)
    if db is not None and hasattr(db, "get_recent_candles"):
        try:
            bench_dfs = load_intermarket_benchmarks(
                db,
                timeframe=getattr(runner, "timeframe", "4h"),
                limit=max(len(df), 1200),
            )
        except Exception:
            bench_dfs = None
    if bench_dfs:
        try:
            return build_fn(df, benchmark_dfs=bench_dfs)
        except TypeError:
            return build_fn(df)
    return build_fn(df)


def load_or_train_initial_model(runner: Any, recent_df: pd.DataFrame) -> None:
    """Carrega modelo válido do disco ou treina o modelo inicial com Triple Barrier."""
    build_fn = _tb_attr("build_features", build_features)
    train_fn = _tb_attr("train_model", train_model)

    _, current_feature_cols = build_bot_features(runner, build_fn, recent_df.iloc[:40])
    if runner.account == "live":
        if runner.db.is_auto_evolution_enabled():
            demo_meta = runner.model_storage.load_metadata(runner.symbol, runner.timeframe)
            champ_meta = runner.model_storage.load_live_champion_metadata(runner.symbol, runner.timeframe)
            demo_ver = int(demo_meta.get("version", 0)) if demo_meta else 0
            champ_ver = int(champ_meta.get("version", 0)) if champ_meta else 0
            if demo_ver > champ_ver:
                try:
                    promote_and_record_champion(
                        runner.model_storage,
                        runner.db,
                        symbol=runner.symbol,
                        timeframe=runner.timeframe,
                        version=demo_ver,
                        promoted_by="auto",
                        notes="Sincronização automática inicial (Demo -> Conta Real)",
                        fallback_accuracy=0.5,
                    )
                except Exception as sync_err:
                    logger.debug(f"Sincronização inicial de campeão ignorada: {sync_err}")
        champ_meta = runner.model_storage.load_live_champion_metadata(runner.symbol, runner.timeframe)
        runner._loaded_champion_promoted_at = champ_meta.get("promoted_at") if champ_meta else None
        # P0-09: Conta Real NUNCA faz fallback para modelo Demo não promovido (fail-closed)
        saved_model_data = runner.model_storage.load_live_champion_model(
            runner.symbol, runner.timeframe, allow_fallback_to_latest=False
        )
    else:
        saved_model_data = runner.model_storage.load_latest_model(runner.symbol, runner.timeframe)

    runner.model = None
    runner.model_version = runner.model_storage.next_version(runner.symbol, runner.timeframe)
    runner.current_model_acc = 0.0
    runner.feature_cols = current_feature_cols
    runner.champion_metrics = None
    runner.observation_mode = False

    if saved_model_data is not None and saved_model_data[3] == current_feature_cols:
        loaded_model, loaded_ver, loaded_acc, loaded_cols = saved_model_data
        loaded_classes = list(getattr(loaded_model, "classes_", []))
        if len(loaded_classes) >= 2:
            runner.model, runner.model_version, runner.current_model_acc, runner.feature_cols = (
                loaded_model, loaded_ver, loaded_acc, loaded_cols
            )
            runner.champion_metrics = getattr(
                loaded_model, "validation_metrics_",
                {"accuracy": runner.current_model_acc, "precision_buy": runner.current_model_acc},
            )
        else:
            logger.warning(
                f"⚠️ Modelo salvo v{loaded_ver} é degenerado (classes={loaded_classes}). "
                f"Arquivando versões antigas e tentando retreinar..."
            )
            runner.model_storage.archive_incompatible_models(runner.symbol, runner.timeframe)
            runner.model_version = runner.model_storage.next_version(runner.symbol, runner.timeframe)
    elif saved_model_data is not None:
        loaded_cols = list(saved_model_data[3] or [])
        from core.ml.intermarket_features import INTERMARKET_FEATURE_COLUMNS

        # P2-08: Não arquivar modelos 45-features válidos apenas por indisponibilidade momentânea de benchmarks
        if set(loaded_cols) - set(current_feature_cols) <= set(INTERMARKET_FEATURE_COLUMNS) and set(current_feature_cols) <= set(loaded_cols):
            loaded_model, loaded_ver, loaded_acc, _ = saved_model_data
            loaded_classes = list(getattr(loaded_model, "classes_", []))
            if len(loaded_classes) >= 2:
                logger.warning(
                    f"⚠️ Benchmarks intermercado indisponíveis no boot; mantendo modelo v{loaded_ver} com preenchimento seguro 0.0."
                )
                runner.model, runner.model_version, runner.current_model_acc, runner.feature_cols = (
                    loaded_model, loaded_ver, loaded_acc, loaded_cols
                )
                runner.champion_metrics = getattr(
                    loaded_model, "validation_metrics_",
                    {"accuracy": runner.current_model_acc, "precision_buy": runner.current_model_acc},
                )
        if runner.model is None:
            logger.warning("⚠️ Schema de features mudou em relação ao modelo salvo. Arquivando modelos antigos.")
            runner.model_storage.archive_incompatible_models(runner.symbol, runner.timeframe)
            runner.model_version = runner.model_storage.next_version(runner.symbol, runner.timeframe)

    if runner.model is not None:
        load_or_reload_short_model(runner)
        return

    # Em Conta Real sem Campeão Live válido, permanece em Modo Observação (nunca treina e opera modelo não validado)
    if runner.account == "live":
        runner.observation_mode = True
        logger.warning(
            f"🛡️ [CONTA REAL — MODO OBSERVAÇÃO] Nenhum Campeão Live validado para {runner.symbol} ({runner.timeframe}). "
            "Treine/valide na Conta Demo e promova pelo gate antes de operar com dinheiro real."
        )
        return

    feat_df, runner.feature_cols = build_bot_features(runner, build_fn, recent_df)
    dataset = create_target_for_profile(
        feat_df,
        runner.profile,
        mode="triple_barrier",
        take_profit_pct=runner.take_profit_pct,
        stop_loss_pct=runner.stop_loss_pct,
        horizon_candles=runner.horizon_candles,
    )
    try:
        hard_weights = error_learning.compute_hard_example_multipliers(
            dataset, db_path=runner.db_path, symbol=runner.symbol, timeframe=runner.timeframe
        )
        runner.model, runner.current_model_acc = train_fn(
            dataset,
            runner.feature_cols,
            model_version=runner.model_version,
            horizon_candles=runner.horizon_candles,
            tp_pct=runner.take_profit_pct,
            sl_pct=runner.stop_loss_pct,
            confidence_threshold=runner.confidence_threshold,
            extra_sample_weights=hard_weights,
        )
        runner.champion_metrics = getattr(
            runner.model, "validation_metrics_",
            {"accuracy": runner.current_model_acc, "precision_buy": runner.current_model_acc},
        )
        runner.model_storage.save_model(
            runner.model,
            runner.model_version,
            runner.current_model_acc,
            runner.feature_cols,
            runner.symbol,
            runner.timeframe,
            extra_meta={"validation": runner.champion_metrics},
        )
        if runner.account == "live" or runner.db.is_auto_evolution_enabled():
            try:
                champ_info = promote_and_record_champion(
                    runner.model_storage,
                    runner.db,
                    symbol=runner.symbol,
                    timeframe=runner.timeframe,
                    version=runner.model_version,
                    promoted_by="auto",
                    notes=f"Evolução inicial automática ({runner.account.upper()} -> Demo & Conta Real)",
                    metrics=runner.champion_metrics,
                    fallback_accuracy=runner.current_model_acc,
                )
                runner._loaded_champion_promoted_at = champ_info.get("promoted_at")
            except Exception as init_promo_err:
                logger.debug(f"Auto-promoção inicial ignorada: {init_promo_err}")
        try:
            runner.macro_store.record_learning_cycle(
                symbol=runner.symbol,
                timeframe=runner.timeframe,
                model_version=runner.model_version,
                model_type=str((runner.champion_metrics or {}).get("model_type", "ensemble")),
                metrics=runner.champion_metrics or {},
                macro_score=float(runner.last_macro.get("macro_score", 0.0)),
                promoted=True,
                notes="Treinamento inicial do modelo",
            )
        except Exception:
            pass
    except InsufficientLabelsError as e:
        runner.observation_mode = True
        logger.warning(
            f"⚠️ [MODO OBSERVAÇÃO] {e} O robô continuará coletando candles sem abrir posições "
            f"até haver amostras válidas das duas classes."
        )


def background_retrain_worker(runner: Any, df_snapshot: pd.DataFrame, ver: int) -> None:
    """Thread de retreino do desafiante (avaliação OOS -> refit full -> promoção)."""
    build_fn = _tb_attr("build_features", build_features)
    train_fn = _tb_attr("train_model", train_model)
    promote_check_fn = _tb_attr("should_promote_challenger", should_promote_challenger)

    try:
        logger.info(f"\n🔄 [THREAD RETREINO] Treinando desafiante v{ver} em segundo plano...")
        feat_retrain_df, f_cols = build_bot_features(runner, build_fn, df_snapshot)
        retrain_dataset = create_target_for_profile(
            feat_retrain_df,
            runner.profile,
            mode="triple_barrier",
            take_profit_pct=runner.take_profit_pct,
            stop_loss_pct=runner.stop_loss_pct,
            horizon_candles=runner.horizon_candles,
        )
        hard_weights = error_learning.compute_hard_example_multipliers(
            retrain_dataset, db_path=runner.db_path, symbol=runner.symbol, timeframe=runner.timeframe
        )
        challenger_oos, new_acc = train_fn(
            retrain_dataset,
            f_cols,
            model_version=ver,
            horizon_candles=runner.horizon_candles,
            tp_pct=runner.take_profit_pct,
            sl_pct=runner.stop_loss_pct,
            confidence_threshold=runner.confidence_threshold,
            refit_full=False,
            extra_sample_weights=hard_weights,
        )
        with runner.model_lock:
            cur_champ_metrics = runner.champion_metrics
            cur_ver = runner.model_version

        chal_metrics = getattr(
            challenger_oos, "validation_metrics_",
            {"accuracy": new_acc, "precision_buy": new_acc},
        )
        promoted = promote_check_fn(chal_metrics, cur_champ_metrics)
        if promoted:
            oos_metrics = dict(chal_metrics) if isinstance(chal_metrics, dict) else {"accuracy": new_acc, "precision_buy": new_acc}
            oos_acc = float(new_acc)
            challenger_final, _ = train_fn(
                retrain_dataset,
                f_cols,
                model_version=ver,
                horizon_candles=runner.horizon_candles,
                tp_pct=runner.take_profit_pct,
                sl_pct=runner.stop_loss_pct,
                confidence_threshold=runner.confidence_threshold,
                refit_full=True,
                run_walk_forward_eval=False,
                extra_sample_weights=hard_weights,
            )
            # Preserva as métricas OOS validadas do challenger_oos (refit_full com run_walk_forward_eval=False retorna métricas zeradas)
            challenger_final.validation_metrics_ = oos_metrics
            chal_metrics = oos_metrics
            final_acc = oos_acc
            with runner.model_lock:
                runner.model = challenger_final
                runner.feature_cols = list(f_cols)
                runner.model_version = ver
                runner.current_model_acc = final_acc
                runner.champion_metrics = chal_metrics
                runner.observation_mode = False
            runner.model_storage.save_model(
                challenger_final, ver, final_acc, f_cols, runner.symbol, runner.timeframe,
                extra_meta={"validation": chal_metrics},
            )
            logger.info(
                f"🏆 [AUTO-EVOLUÇÃO {runner.account.upper()}] Modelo v{ver} venceu validação walk-forward "
                f"e foi salvo para evolução contínua."
            )
            if runner.account == "live" or runner.db.is_auto_evolution_enabled():
                try:
                    origin_label = "Conta Real" if runner.account == "live" else "Conta Demo"
                    promo_note = f"Auto-evolução sincronizada ({origin_label} -> Demo & Conta Real)"
                    champ_info = promote_and_record_champion(
                        runner.model_storage,
                        runner.db,
                        symbol=runner.symbol,
                        timeframe=runner.timeframe,
                        version=ver,
                        promoted_by="auto",
                        notes=promo_note,
                        metrics=chal_metrics,
                        fallback_accuracy=final_acc,
                    )
                    runner._loaded_champion_promoted_at = champ_info.get("promoted_at")
                    logger.info(
                        f"⚡ [DUAL-ACCOUNT SYNC] Modelo v{ver} ativado automaticamente na Conta Demo e na Conta Real!"
                    )
                except Exception as promo_err:
                    logger.warning(f"⚠️ Auto-promoção para Conta Real falhou: {promo_err}")
        else:
            logger.info(
                f"🛡️ [CAMPEÃO MANTIDO] Desafiante v{ver} (Prec.Compra {chal_metrics.get('precision_buy', 0)*100:.1f}%) "
                f"não superou o campeão v{cur_ver} ({(cur_champ_metrics or {}).get('precision_buy', 0)*100:.1f}%)."
            )
        try:
            runner.macro_store.record_learning_cycle(
                symbol=runner.symbol,
                timeframe=runner.timeframe,
                model_version=ver,
                model_type=str(chal_metrics.get("model_type", "ensemble")),
                metrics=chal_metrics,
                macro_score=float(runner.last_macro.get("macro_score", 0.0)),
                promoted=promoted,
                notes="Retreino contínuo automático em segundo plano",
            )
        except Exception:
            pass
    except InsufficientLabelsError as e:
        logger.warning(f"⚠️ [RETREINO IGNORADO] {e}")
    except Exception:
        logger.exception("Erro inesperado no retreino em background:")
    finally:
        with runner.model_lock:
            runner.retrain_in_progress = False


def maybe_trigger_retrain(runner: Any) -> None:
    """Dispara retreino em background quando atingir `retrain_every_n_candles`."""
    if runner.account == "live":
        runner._hot_reload_newer_disk_model()
        if not runner.db.is_auto_evolution_enabled():
            return
    if runner.candles_since_retrain < runner.retrain_every_n_candles or runner.retrain_in_progress:
        return
    retrain_raw = runner.db.get_recent_candles(runner.symbol, runner.timeframe, limit=1500)
    retrain_df = get_latest_contiguous_segment(retrain_raw, runner.timeframe)
    if len(retrain_df) < 200 and len(retrain_raw) >= 200:
        from core.market_data import prepare_training_history
        retrain_df = prepare_training_history(retrain_raw, runner.timeframe, allow_weekend_gaps=True)
    if len(retrain_df) < 200:
        logger.warning(
            f"Segmento histórico ({len(retrain_df)} candles) ainda curto para retreino; aguardando mais dados."
        )
        return
    runner.retrain_in_progress = True
    runner.candles_since_retrain = 0
    with runner.model_lock:
        next_ver = max(runner.model_version + 1, runner.model_storage.next_version(runner.symbol, runner.timeframe))
    threading_mod = _tb_attr("threading", threading)
    threading_mod.Thread(
        target=runner._background_retrain_worker,
        args=(retrain_df, next_ver),
        daemon=True,
    ).start()


def load_or_reload_short_model(runner: Any) -> None:
    """Carrega ou faz hot-reload do classificador SHORT dedicado (`<timeframe>_short`), quando disponível."""
    try:
        storage = getattr(runner, "model_storage", None)
        if storage is None:
            return
        short_tf = short_timeframe_key(runner.timeframe)
        if runner.account == "live":
            meta = storage.load_live_champion_metadata(runner.symbol, short_tf)
            if not meta:
                return
            disk_ver = int(meta.get("version", 0) or 0)
            with runner.model_lock:
                cur_ver = int(getattr(runner, "short_model_version", 0) or 0)
            if disk_ver == cur_ver and getattr(runner, "short_model", None) is not None:
                return
            loaded = storage.load_live_champion_model(
                runner.symbol, short_tf, allow_fallback_to_latest=False
            )
        else:
            meta = storage.load_metadata(runner.symbol, short_tf)
            if not meta:
                return
            val = meta.get("validation") if isinstance(meta.get("validation"), dict) else {}
            if val.get("roc_auc") is not None and float(val["roc_auc"]) < 0.51:
                return
            disk_ver = int(meta.get("version", 0) or 0)
            with runner.model_lock:
                cur_ver = int(getattr(runner, "short_model_version", 0) or 0)
            if disk_ver <= cur_ver and getattr(runner, "short_model", None) is not None:
                return
            loaded = storage.load_latest_model(runner.symbol, short_tf)
        if loaded is None:
            return
        s_model, s_ver, s_acc, s_cols = loaded
        if len(list(getattr(s_model, "classes_", []))) < 2:
            return
        s_metrics = getattr(
            s_model,
            "validation_metrics_",
            (meta.get("validation") if isinstance(meta, dict) else None) or {"accuracy": s_acc, "precision_buy": s_acc},
        )
        with runner.model_lock:
            runner.short_model = s_model
            runner.short_model_version = int(s_ver)
            runner.short_feature_cols = list(s_cols or [])
            runner.short_champion_metrics = dict(s_metrics) if isinstance(s_metrics, dict) else None
        logger.info(
            f"📉 [MODELO SHORT DEDICADO] {runner.symbol} ({short_tf}) v{s_ver} ativado "
            f"(Precisão: {float(s_metrics.get('precision_buy', s_acc) if isinstance(s_metrics, dict) else s_acc) * 100:.1f}%)."
        )
    except Exception as exc:
        logger.debug(f"Carga/hot-reload de modelo SHORT ignorada: {exc}")


def hot_reload_newer_disk_model(runner: Any) -> None:
    """Recarrega automaticamente um modelo mais novo salvo em disco (Demo latest ou Live champion)."""
    load_or_reload_short_model(runner)
    try:
        if runner.account == "live":
            meta = runner.model_storage.load_live_champion_metadata(runner.symbol, runner.timeframe)
            if not meta:
                return
            promoted_at = meta.get("promoted_at")
            disk_ver = int(meta.get("version", 0) or 0)
            with runner.model_lock:
                cur_ver = int(runner.model_version or 0)
            if disk_ver == cur_ver and promoted_at == runner._loaded_champion_promoted_at:
                return
            loaded = runner.model_storage.load_live_champion_model(
                runner.symbol, runner.timeframe, allow_fallback_to_latest=False
            )
            if loaded is None:
                return
            loaded_model, loaded_ver, loaded_acc, loaded_cols = loaded
            if loaded_cols and loaded_cols != runner.feature_cols:
                return
            if len(list(getattr(loaded_model, "classes_", []))) < 2:
                return
            with runner.model_lock:
                runner.model = loaded_model
                runner.model_version = loaded_ver
                runner.current_model_acc = loaded_acc
                runner.champion_metrics = getattr(
                    loaded_model, "validation_metrics_",
                    {"accuracy": loaded_acc, "precision_buy": loaded_acc},
                )
                runner.observation_mode = False
            runner._loaded_champion_promoted_at = promoted_at
            logger.info(
                f"💎 [HOT-RELOAD CAMPEÃO LIVE] Novo modelo promovido v{loaded_ver} ativado na Conta Real "
                f"(Prec.Compra: {loaded_acc * 100:.1f}%)."
            )
            return

        meta = runner.model_storage.load_metadata(runner.symbol, runner.timeframe)
        if not meta:
            return
        disk_ver = int(meta.get("version", 0) or 0)
        with runner.model_lock:
            cur_ver = int(runner.model_version or 0)
        if disk_ver <= cur_ver:
            return
        loaded = runner.model_storage.load_latest_model(runner.symbol, runner.timeframe)
        if loaded is None:
            return
        loaded_model, loaded_ver, loaded_acc, loaded_cols = loaded
        if loaded_cols != runner.feature_cols or len(list(getattr(loaded_model, "classes_", []))) < 2:
            return
        with runner.model_lock:
            runner.model = loaded_model
            runner.model_version = loaded_ver
            runner.current_model_acc = loaded_acc
            runner.champion_metrics = getattr(
                loaded_model, "validation_metrics_",
                {"accuracy": loaded_acc, "precision_buy": loaded_acc},
            )
            runner.observation_mode = False
        logger.info(
            f"🔄 [HOT-RELOAD MODELO] Modelo mais novo v{loaded_ver} detectado em disco e ativado em memória "
            f"(Prec.Compra: {loaded_acc * 100:.1f}%)."
        )
    except Exception as e:
        logger.debug(f"Hot-reload de modelo ignorado: {e}")
