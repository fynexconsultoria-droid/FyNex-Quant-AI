"""
Pacote de Machine Learning Quantitativo v2 (FyNex Quant AI)
===========================================================
Re-exporta toda a interface pública de ML v2 (45 features causais, Stacking
Cronológico Purgado, Calibração Híbrida Platt/Isotonic, Unicidade López de Prado
e Cross-Asset Rankers `CROSS/STOCKS`, `CROSS/MACRO`, `CROSS/CRYPTO`).
"""

from core.ml.calibration import (
    DynamicCalibrator,
    IsotonicCalibratedModel,
    PlattCalibratedModel,
    compute_equity_curve_stats,
    optimize_confidence_threshold,
)
from core.ml.cross_asset import (
    CROSS_CRYPTO_SYMBOL,
    CROSS_CRYPTO_UNIVERSE,
    CROSS_MACRO_SYMBOL,
    CROSS_MACRO_UNIVERSE,
    CROSS_STOCKS_SYMBOL,
    build_cross_asset_dataset,
    train_cross_asset_ranker,
)
from core.ml.features import FEATURE_COLUMNS, build_features
from core.ml.intermarket_features import (
    INTERMARKET_BENCHMARKS,
    INTERMARKET_FEATURE_COLUMNS,
    append_intermarket_features,
    load_intermarket_benchmarks,
)
from core.ml.labeling import (
    compute_sample_uniqueness_weights,
    create_target,
    create_target_for_profile,
)
from core.ml.persistence import ModelPersistence, promote_and_record_champion, short_timeframe_key
from core.ml.training import (
    ENGINE_VERSION,
    CausalWinsorScaler,
    ChronologicalStackingModel,
    InsufficientLabelsError,
    _base_et,
    _base_hgb,
    _base_logit,
    _base_rf,
    _build_estimator,
    _combine_sample_weights,
    _compute_recency_weights,
    _compute_validation_metrics,
    _empty_validation_metrics,
    _fit_calibrated_pipeline,
    _fit_with_weights,
    evaluate_model_on_dataset,
    evaluate_walk_forward,
    predict_prob_up,
    predict_signal,
    should_promote_challenger,
    train_model,
)

__all__ = [
    "ENGINE_VERSION",
    "CROSS_CRYPTO_SYMBOL",
    "CROSS_CRYPTO_UNIVERSE",
    "CROSS_MACRO_SYMBOL",
    "CROSS_MACRO_UNIVERSE",
    "CROSS_STOCKS_SYMBOL",
    "FEATURE_COLUMNS",
    "INTERMARKET_BENCHMARKS",
    "INTERMARKET_FEATURE_COLUMNS",
    "CausalWinsorScaler",
    "ChronologicalStackingModel",
    "ModelPersistence",
    "PlattCalibratedModel",
    "IsotonicCalibratedModel",
    "DynamicCalibrator",
    "InsufficientLabelsError",
    "append_intermarket_features",
    "build_cross_asset_dataset",
    "build_features",
    "compute_equity_curve_stats",
    "compute_sample_uniqueness_weights",
    "create_target",
    "create_target_for_profile",
    "load_intermarket_benchmarks",
    "promote_and_record_champion",
    "short_timeframe_key",
    "optimize_confidence_threshold",
    "predict_prob_up",
    "predict_signal",
    "_base_rf",
    "_base_et",
    "_base_hgb",
    "_base_logit",
    "_build_estimator",
    "_combine_sample_weights",
    "_compute_recency_weights",
    "_fit_with_weights",
    "_fit_calibrated_pipeline",
    "_compute_validation_metrics",
    "_empty_validation_metrics",
    "evaluate_model_on_dataset",
    "evaluate_walk_forward",
    "should_promote_challenger",
    "train_cross_asset_ranker",
    "train_model",
]
