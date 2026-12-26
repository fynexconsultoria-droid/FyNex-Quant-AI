"""
Operador Autônomo de Ações EUA (CFDs Exness) — Swing Trade (1d) + Intraday (1h)
================================================================================
- Opera exclusivamente ações líquidas dos EUA oferecidas pela corretora Exness
  (AAPL, NVDA, MSFT, AMZN, GOOGL, META, TSLA, NFLX, AMD, JPM, MA, DIS, KO, BA, PYPL, INTC)
- Verifica automaticamente o horário real da Bolsa de Nova York (NYSE/NASDAQ) com DST:
  Segunda a Sexta, 09:40–15:45 ET (evitando leilão de abertura e fechamento)
- Combina tendência primária diária (1d — Swing Trade) + timing horário (1h — Intraday)
  + volume anormal + filtro anti-gap + regime macro (S&P 500, VIX, DXY) + modelos ML treinados
- Aplica controle de concentração setorial (evita empilhar risco no mesmo setor),
  cooldown pós-Stop Loss, kill-switch STOP e limite diário de perda
- Executa na mesa simulada (`XTBDeskStore`) e envia sinais prontos no Copiloto (`XTBCopilotStore`)
  pronto para migração direta para Exness MT5 assim que a corretora for conectada.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import math
import os
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from ta.trend import EMAIndicator

import alerts
from core import forex_market, xtb_copilot
from core._scanner_common import ScannerTraderMixin
from core.database import TradingDatabase
from core.forex_ai_trader import _us_eastern_dt
from core.infra.utils import finite_float as _safe_float
from core.intelligence.intermarket import evaluate_intermarket_and_policy
from core.logging_setup import DEFAULT_MODELS_DIR
from core.ml import (
    CROSS_STOCKS_SYMBOL,
    ModelPersistence,
    build_features,
    load_intermarket_benchmarks,
    predict_prob_up,
)
from core.trading.risk import KILL_SWITCH_PATH

logger = logging.getLogger("QuantTradingBot")
_STOCK_CYCLE_LOCK = threading.Lock()

EXNESS_STOCK_SYMBOLS: Tuple[str, ...] = (
    "AAPL/USD",
    "NVDA/USD",
    "MSFT/USD",
    "AMZN/USD",
    "GOOGL/USD",
    "META/USD",
    "TSLA/USD",
    "NFLX/USD",
    "AMD/USD",
    "JPM/USD",
    "MA/USD",
    "DIS/USD",
    "KO/USD",
    "BA/USD",
    "PYPL/USD",
    "INTC/USD",
)


def is_us_stock_market_open(now_utc: Optional[datetime] = None) -> Tuple[bool, str]:
    """
    Verifica se o pregão regular das Bolsas dos EUA (NYSE/NASDAQ) está aberto
    no horário de Nova York (ET com DST automático):
    - Segunda a Sexta, 09:40 às 15:45 ET (evita primeiros 10 min de leilão/gap e últimos 15 min)
    - Sábado e Domingo: fechado.
    """
    dt_et = _us_eastern_dt(now_utc or datetime.now(timezone.utc))
    wd = dt_et.weekday()  # 0=Seg ... 4=Sex, 5=Sáb, 6=Dom
    mins = dt_et.hour * 60 + dt_et.minute

    if wd >= 5:
        return False, "Bolsa EUA (NYSE/NASDAQ) fechada (fim de semana — abre Segunda 09:30 NY)."
    if mins < (9 * 60 + 40):
        return False, "Bolsa EUA fora do pregão regular (pré-mercado/leilão — entrada liberada às 09:40 NY)."
    if mins >= (15 * 60 + 45):
        return False, "Bolsa EUA encerrando/fechada (after-hours — novas entradas encerradas às 15:45 NY)."
    return True, "Bolsa EUA (NYSE/NASDAQ) ABERTA (pregão regular ativo para Ações Exness)."


def _get_stock_sector(symbol: str) -> str:
    inst = forex_market.MARKET_INSTRUMENTS.get((symbol or "").upper(), {})
    return str(inst.get("sector", "other") or "other").lower()


def _compute_daily_trend(df_1d: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Extrai tendência primária de Swing Trade no gráfico diário (1d): EMA20/EMA50 + retorno 5d + RSI."""
    if df_1d is None or df_1d.empty or len(df_1d) < 35:
        return {"available": False, "direction": "NEUTRAL", "strength": 0.0, "rsi_1d": None, "ret_5d": 0.0}

    feat_1d, _ = build_features(df_1d)
    if feat_1d.empty:
        return {"available": False, "direction": "NEUTRAL", "strength": 0.0, "rsi_1d": None, "ret_5d": 0.0}

    row = feat_1d.iloc[-1]
    close_1d = _safe_float(row.get("close"), 0.0) or 0.0
    rsi_1d = _safe_float(row.get("rsi_14"))
    ret_5d = _safe_float(row.get("return_5"), 0.0) or 0.0
    adx_1d = _safe_float(row.get("adx_14"), 0.0) or 0.0

    ema_20 = None
    ema_50 = None
    try:
        ema_20 = _safe_float(EMAIndicator(close=df_1d["close"], window=20).ema_indicator().iloc[-1])
        if len(df_1d) >= 50:
            ema_50 = _safe_float(EMAIndicator(close=df_1d["close"], window=50).ema_indicator().iloc[-1])
    except Exception:
        pass

    direction = "NEUTRAL"
    strength = 0.0
    if close_1d > 0 and ema_20 is not None:
        above_20 = close_1d > ema_20
        above_50 = (ema_50 is None) or (close_1d > ema_50 and ema_20 >= ema_50)
        below_50 = (ema_50 is None) or (close_1d < ema_50 and ema_20 <= ema_50)
        if above_20 and above_50 and ret_5d > -0.01:
            direction = "BULL"
            strength = min(1.0, 0.5 + adx_1d)
        elif (not above_20) and below_50 and ret_5d < 0.01:
            direction = "BEAR"
            strength = min(1.0, 0.5 + adx_1d)

    return {
        "available": True,
        "direction": direction,
        "strength": round(strength, 3),
        "rsi_1d": round(rsi_1d, 1) if rsi_1d is not None else None,
        "ret_5d": round(ret_5d, 4),
    }


def evaluate_stock_opportunity(
    symbol: str,
    df_1h: Optional[pd.DataFrame] = None,
    df_1d: Optional[pd.DataFrame] = None,
    macro_snapshot: Optional[Dict[str, Any]] = None,
    ml_model_1h: Optional[Any] = None,
    ml_feature_cols_1h: Optional[List[str]] = None,
    ml_model_1d: Optional[Any] = None,
    ml_feature_cols_1d: Optional[List[str]] = None,
    benchmark_dfs_1h: Optional[Dict[str, pd.DataFrame]] = None,
    benchmark_dfs_1d: Optional[Dict[str, pd.DataFrame]] = None,
    cross_model_1h: Optional[Any] = None,
    cross_feature_cols_1h: Optional[List[str]] = None,
    cross_model_1d: Optional[Any] = None,
    cross_feature_cols_1d: Optional[List[str]] = None,
    primary_tf_label: str = "1h",
    short_ml_model_1h: Optional[Any] = None,
    short_ml_feature_cols_1h: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Avalia uma ação EUA (Exness) combinando Swing Trade (1d) + Swing/Intraday (`primary_tf_label`: 4h/1h),
    volume anormal, filtro anti-gap, regime macro (VIX/S&P500), features intermercado
    causais e modelos ML (por ativo + Cross-Asset Ranker).
    """
    has_1h = df_1h is not None and not df_1h.empty and len(df_1h) >= 35
    has_1d = df_1d is not None and not df_1d.empty and len(df_1d) >= 35
    if not has_1h and not has_1d:
        return None

    primary_df = df_1h if has_1h else df_1d
    primary_tf = (primary_tf_label or "1h") if has_1h else "1d"
    primary_bench = benchmark_dfs_1h if has_1h else benchmark_dfs_1d
    horizon_mode = "SWING_4H+1D" if (has_1h and has_1d and primary_tf == "4h") else (
        "SWING+INTRADAY" if (has_1h and has_1d) else (f"SWING_{primary_tf.upper()}" if has_1h else "SWING_1D")
    )

    feat_df, default_fcols = build_features(primary_df, benchmark_dfs=primary_bench)
    if feat_df.empty:
        return None
    row = feat_df.iloc[-1]

    rsi = _safe_float(row.get("rsi_14"))
    macd_diff = _safe_float(row.get("macd_diff"), 0.0) or 0.0
    ema_ratio = _safe_float(row.get("ema_trend_ratio"), 0.0) or 0.0
    sma_ratio = _safe_float(row.get("sma_ratio"), 0.0) or 0.0
    adx = _safe_float(row.get("adx_14"), 0.0) or 0.0
    bb_pos = _safe_float(row.get("bb_pos"))
    bb_width_raw = _safe_float(row.get("bb_width"))
    bb_width = 0.01 if bb_width_raw is None else bb_width_raw
    atr_pct = _safe_float(row.get("atr_pct"))
    ret_3 = _safe_float(row.get("return_3"), 0.0) or 0.0
    vol_z = _safe_float(row.get("volume_zscore_20"), 0.0) or 0.0
    close_price = _safe_float(row.get("close"), 0.0) or 0.0

    if close_price <= 0 or rsi is None or bb_pos is None or atr_pct is None or atr_pct <= 0:
        return None

    # 1. Travas conservadoras específicas para Ações EUA
    if adx < 0.16 and bb_width < 0.008:
        return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "horizon_mode": horizon_mode, "reason": "Lateralizado (ADX/BB baixos)"}

    max_atr = 0.075 if primary_tf == "1d" else (0.055 if primary_tf == "4h" else 0.045)
    if atr_pct > max_atr:
        return {
            "symbol": symbol,
            "side": "NEUTRAL",
            "score": 0.0,
            "horizon_mode": horizon_mode,
            "reason": f"Volatilidade extrema / balanço (ATR {atr_pct*100:.2f}%)",
        }

    # Filtro anti-gap extremo de abertura no 1h (evita entrar após gap > 3.5% de balanço/notícia)
    if primary_tf == "1h" and len(primary_df) >= 2:
        prev_close = _safe_float(primary_df["close"].iloc[-2], 0.0) or 0.0
        cur_open = _safe_float(primary_df["open"].iloc[-1], 0.0) or 0.0
        if prev_close > 0 and cur_open > 0:
            gap_pct = abs(cur_open - prev_close) / prev_close
            if gap_pct > 0.035:
                return {
                    "symbol": symbol,
                    "side": "NEUTRAL",
                    "score": 0.0,
                    "horizon_mode": horizon_mode,
                    "reason": f"Gap de abertura extremo ({gap_pct*100:.1f}%) — aguardando estabilização",
                }

    ema_50: Optional[float] = None
    if len(primary_df) >= 50:
        try:
            ema_50 = _safe_float(EMAIndicator(close=primary_df["close"], window=50).ema_indicator().iloc[-1])
        except Exception:
            ema_50 = None

    buy_pts = 0.0
    sell_pts = 0.0
    buy_reasons: List[str] = []
    sell_reasons: List[str] = []

    # 2. Tendência técnica primária (EMA 12/26 + SMA 9/21 + EMA 50)
    if ema_ratio > 0.0008:
        buy_pts += 20.0
        buy_reasons.append("EMA alta")
    elif ema_ratio < -0.0008:
        sell_pts += 20.0
        sell_reasons.append("EMA baixa")

    if sma_ratio > 0.0005:
        buy_pts += 15.0
    elif sma_ratio < -0.0005:
        sell_pts += 15.0

    if ema_50 is not None and ema_50 > 0:
        if close_price > ema_50:
            buy_pts += 10.0
            sell_pts -= 14.0
            buy_reasons.append("Acima EMA50")
        elif close_price < ema_50:
            sell_pts += 10.0
            buy_pts -= 14.0
            sell_reasons.append("Abaixo EMA50")

    # 3. Momentum MACD + RSI + ADX + Volume institucional
    if macd_diff > 0:
        buy_pts += 14.0
    elif macd_diff < 0:
        sell_pts += 14.0

    if 50.0 <= rsi <= 67.0:
        buy_pts += 12.0
    elif 33.0 <= rsi <= 50.0:
        sell_pts += 12.0

    # 4. Confluência Multi-Timeframe (Tendência Diária 1d para alinhar Swing + Intraday)
    daily_trend = _compute_daily_trend(df_1d) if has_1d else {"available": False, "direction": "NEUTRAL"}
    if daily_trend["available"]:
        if daily_trend["direction"] == "BULL":
            buy_pts += 14.0
            sell_pts -= 16.0
            buy_reasons.append("Swing 1D Alta")
        elif daily_trend["direction"] == "BEAR":
            sell_pts += 14.0
            buy_pts -= 16.0
            sell_reasons.append("Swing 1D Baixa")

    # 5. Inteligência Intermercados (Nasdaq, S&P500, US10Y, VIX, Terras Raras, Petróleo, DXY)
    #    + Política (Fed, Tarifas/Comércio, Fiscal/Eleições, Antitruste/Regulação e Geopolítica)
    im_info = evaluate_intermarket_and_policy(symbol, macro_snapshot)
    if macro_snapshot:
        buy_pts += float(im_info["buy_pts_delta"])
        sell_pts += float(im_info["sell_pts_delta"])
        if im_info["drivers"]:
            if im_info["combined_score"] >= 8.0:
                buy_reasons.extend(im_info["drivers"][:2])
            elif im_info["combined_score"] <= -8.0:
                sell_reasons.extend(im_info["drivers"][:2])

    # 6. Confluência Machine Learning (1h Intraday e/ou 1d Swing)
    # Target=0 inclui timeout lateral; p_up baixo atua como veto forte de compra (não gatilho artificial de SELL)
    ml_prob_1h: Optional[float] = None
    ml_prob_1d: Optional[float] = None

    if ml_model_1h is not None and has_1h:
        try:
            f_1h, cols_1h = (feat_df, default_fcols) if primary_tf == "1h" else build_features(df_1h, benchmark_dfs=benchmark_dfs_1h)
            use_cols = list(ml_feature_cols_1h) if ml_feature_cols_1h else list(cols_1h)
            if all(c in f_1h.columns for c in use_cols):
                X_1h = f_1h.iloc[-1:][use_cols]
                if not X_1h.empty and not X_1h.isna().values.any():
                    p_up = float(predict_prob_up(ml_model_1h, X_1h))
                    if math.isfinite(p_up):
                        ml_prob_1h = round(p_up, 4)
                        if p_up >= 0.50:
                            buy_pts += 12.0
                            sell_pts -= 10.0
                            buy_reasons.append(f"ML-1H {p_up*100:.0f}%")
                        elif p_up <= 0.20:
                            buy_pts -= 22.0
                            sell_reasons.append(f"ML-1H Veto BUY ({p_up*100:.0f}%)")
        except Exception as err:
            logger.debug(f"[AÇÕES IA ML-1H] Inferência ignorada para {symbol}: {err}")

    if ml_model_1d is not None and has_1d:
        try:
            f_1d, cols_1d = (feat_df, default_fcols) if primary_tf == "1d" else build_features(df_1d, benchmark_dfs=benchmark_dfs_1d)
            use_cols = list(ml_feature_cols_1d) if ml_feature_cols_1d else list(cols_1d)
            if all(c in f_1d.columns for c in use_cols):
                X_1d = f_1d.iloc[-1:][use_cols]
                if not X_1d.empty and not X_1d.isna().values.any():
                    p_up = float(predict_prob_up(ml_model_1d, X_1d))
                    if math.isfinite(p_up):
                        ml_prob_1d = round(p_up, 4)
                        if p_up >= 0.50:
                            buy_pts += 12.0
                            sell_pts -= 10.0
                            buy_reasons.append(f"ML-1D {p_up*100:.0f}%")
                        elif p_up <= 0.20:
                            buy_pts -= 22.0
                            sell_reasons.append(f"ML-1D Veto BUY ({p_up*100:.0f}%)")
        except Exception as err:
            logger.debug(f"[AÇÕES IA ML-1D] Inferência ignorada para {symbol}: {err}")

    # 6a-short. Classificador SHORT dedicado (`4h_short`) para Ações EUA
    ml_prob_short: Optional[float] = None
    if short_ml_model_1h is not None and has_1h and df_1h is not None:
        try:
            f_sh, cols_sh = (feat_df, default_fcols) if primary_tf == "1h" else build_features(df_1h, benchmark_dfs=benchmark_dfs_1h)
            use_scols = list(short_ml_feature_cols_1h) if short_ml_feature_cols_1h else list(cols_sh)
            row_sh = f_sh.iloc[-1:].copy()
            for sc in use_scols:
                if sc not in row_sh.columns:
                    row_sh[sc] = 0.0
            X_sh = row_sh[use_scols]
            if not X_sh.empty and not X_sh.isna().values.any():
                p_sh = float(predict_prob_up(short_ml_model_1h, X_sh))
                if math.isfinite(p_sh):
                    ml_prob_short = round(p_sh, 4)
                    if p_sh >= 0.44:
                        sell_pts += 14.0
                        buy_pts -= 12.0
                        sell_reasons.append(f"ML-4H SHORT {p_sh*100:.0f}%")
                    elif p_sh <= 0.18:
                        sell_pts -= 10.0
        except Exception as sh_err:
            logger.debug(f"[AÇÕES IA ML-SHORT] Inferência ignorada para {symbol}: {sh_err}")

    # 6a. Cross-Asset Opportunity Ranker (treinado em todas as Ações EUA combinadas)
    cross_prob_up: Optional[float] = None
    for tag, cx_mdl, cx_cols, has_tf, raw_tf_df, tf_bench in (
        ("Ranker-1H", cross_model_1h, cross_feature_cols_1h, has_1h, df_1h, benchmark_dfs_1h),
        ("Ranker-1D", cross_model_1d, cross_feature_cols_1d, has_1d, df_1d, benchmark_dfs_1d),
    ):
        if cx_mdl is None or not cx_cols or not has_tf or raw_tf_df is None:
            continue
        try:
            tf_key = "1h" if tag.endswith("1H") else "1d"
            f_cx, _ = (feat_df, default_fcols) if primary_tf == tf_key else build_features(raw_tf_df, benchmark_dfs=tf_bench)
            row_cx = f_cx.iloc[-1:].copy()
            if "cross_ret_5_rank" in cx_cols and "cross_ret_5_rank" not in row_cx.columns:
                row_cx["cross_ret_5_rank"] = 0.5
            if all(c in row_cx.columns for c in cx_cols):
                X_cx = row_cx[list(cx_cols)]
                if not X_cx.isna().values.any():
                    cp = float(predict_prob_up(cx_mdl, X_cx))
                    if math.isfinite(cp):
                        cross_prob_up = round(max(cross_prob_up or 0.0, cp), 4)
                        if cp >= 0.52:
                            buy_pts += 9.0
                            sell_pts -= 7.0
                            buy_reasons.append(f"{tag} {cp*100:.0f}%")
                        elif cp <= 0.20:
                            buy_pts -= 14.0
        except Exception as cx_err:
            logger.debug(f"[AÇÕES IA {tag}] Inferência ignorada para {symbol}: {cx_err}")

    # 6b. Confirmação de Força (ADX) e Volume Institucional aplicada após consenso 1H + 1D + Macro + ML
    if adx >= 0.22:
        if buy_pts > sell_pts:
            buy_pts += 12.0
            buy_reasons.append(f"ADX {adx*100:.0f}")
        elif sell_pts > buy_pts:
            sell_pts += 12.0
            sell_reasons.append(f"ADX {adx*100:.0f}")

    if vol_z >= 0.5:
        if buy_pts > sell_pts:
            buy_pts += 7.0
            buy_reasons.append(f"Vol +{vol_z:.1f}σ")
        elif sell_pts > buy_pts:
            sell_pts += 7.0
            sell_reasons.append(f"Vol +{vol_z:.1f}σ")

    if buy_pts == sell_pts:
        return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "horizon_mode": horizon_mode, "reason": "Sem direção dominante"}

    # 7. Travas anti-topo / anti-fundo / faca caindo
    rev_limit = 0.025 if primary_tf == "1d" else 0.012
    if buy_pts > sell_pts:
        if rsi > 70.0 or bb_pos > 0.94:
            return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "horizon_mode": horizon_mode, "reason": "Sobrecomprado (anti-topo)"}
        if ret_3 <= -rev_limit:
            return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "horizon_mode": horizon_mode, "reason": "Queda brusca recente (evitando faca caindo)"}
        side = "BUY"
        score = round(max(0.0, min(100.0, buy_pts)), 1)
        reasons = buy_reasons
    else:
        if rsi < 30.0 or bb_pos < 0.06:
            return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "horizon_mode": horizon_mode, "reason": "Sobrevendido (anti-fundo)"}
        if ret_3 >= rev_limit:
            return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "horizon_mode": horizon_mode, "reason": "Repique brusco contrário (evitando venda em disparo)"}
        side = "SELL"
        score = round(max(0.0, min(100.0, sell_pts)), 1)
        reasons = sell_reasons

    return {
        "symbol": symbol,
        "side": side,
        "score": score,
        "horizon_mode": horizon_mode,
        "primary_tf": primary_tf,
        "sector": _get_stock_sector(symbol),
        "close": close_price,
        "atr_pct": atr_pct,
        "rsi_14": round(rsi, 1),
        "adx_14": round(adx * 100.0, 1),
        "daily_trend": daily_trend.get("direction", "NEUTRAL"),
        "ml_prob_up_1h": ml_prob_1h,
        "ml_prob_up_1d": ml_prob_1d,
        "ml_prob_short": ml_prob_short,
        "cross_prob_up": cross_prob_up,
        "ml_active": (ml_prob_1h is not None) or (ml_prob_1d is not None) or (ml_prob_short is not None) or (cross_prob_up is not None),
        "features_snapshot": {
            "rsi_14": round(rsi, 2),
            "adx_14": round(adx, 4),
            "atr_pct": round(atr_pct, 5),
            "bb_pos": round(bb_pos, 4),
            "ema_trend_ratio": round(ema_ratio, 5),
            "return_3": round(ret_3, 5),
            "side": side,
        },
        "intermarket_score": im_info["intermarket_score"],
        "policy_score": im_info["policy_score"],
        "intermarket_regime": im_info["regime"],
        "intermarket_drivers": im_info["drivers"],
        "reason": ", ".join(reasons) or "Confluência técnica Ações EUA",
    }


class StockAITrader(ScannerTraderMixin):
    """
    Scanner e operador autônomo de Ações EUA (CFDs Exness) em modo híbrido Swing (1d) + Intraday (1h).
    Executa na mesa simulada (`XTBDeskStore`) e envia sinais no Copiloto (`XTBCopilotStore`).
    """

    def __init__(
        self,
        db_path: str,
        symbols: Tuple[str, ...] = EXNESS_STOCK_SYMBOLS,
        min_score: float = 66.0,
        max_open_stock_positions: int = 3,
        max_per_sector: int = 1,
        leverage: int = 10,
        sl_cooldown_hours: float = 6.0,
        models_dir: str = DEFAULT_MODELS_DIR,
        kill_switch_path: str = KILL_SWITCH_PATH,
        max_daily_loss_usd: float = 250.0,
    ):
        self.db_path = db_path
        self.symbols = symbols
        self.min_score = float(min_score)
        self.max_open_stock_positions = max(1, int(max_open_stock_positions))
        self.max_per_sector = max(1, int(max_per_sector))
        self.leverage = max(1, min(20, int(leverage)))
        self.sl_cooldown_hours = max(0.0, float(sl_cooldown_hours))
        self.models_dir = models_dir
        self.kill_switch_path = kill_switch_path
        self.max_daily_loss_usd = abs(float(max_daily_loss_usd))
        self.db = TradingDatabase(db_path=db_path)
        self.model_storage = ModelPersistence(models_dir=models_dir)
        self._ml_cache: Dict[Tuple[str, str], Tuple[int, Any, List[str]]] = {}
        self._ml_cache_lock = threading.Lock()
        self.store = forex_market.XTBDeskStore(db_path=db_path)
        self.copilot = xtb_copilot.XTBCopilotStore(db_path=db_path)
        self.last_scan_report: Dict[str, Any] = {
            "market_open": False,
            "status_message": "Aguardando primeiro ciclo de Ações Exness",
            "opportunities": [],
            "last_action": None,
        }

    def _get_symbol_ml_model(self, symbol: str, timeframe: str) -> Tuple[Optional[Any], Optional[List[str]]]:
        """Carrega (com cache + hot-reload por versão) o modelo ML treinado para a ação e timeframe."""
        return self._load_cached_ml_model(symbol, timeframe, cache_key=(symbol, timeframe))

    def run_cycle(
        self,
        macro_snapshot: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
        allow_after_hours_scan: bool = False,
    ) -> Dict[str, Any]:
        """
        Executa um ciclo de varredura nas Ações EUA (Exness).
        - Durante pregão regular (09:40–15:45 NY): analisa 1h + 1d, abre posição na mesa simulada e gera sinal Copiloto.
        - Fora do pregão: se `allow_after_hours_scan=True`, analisa Swing 1d (sem abrir ordem intraday) para planejamento.
        """
        if not _STOCK_CYCLE_LOCK.acquire(blocking=False):
            return dict(self.last_scan_report)
        try:
            return self._run_cycle_locked(
                macro_snapshot=macro_snapshot,
                now_utc=now_utc,
                allow_after_hours_scan=allow_after_hours_scan,
            )
        finally:
            _STOCK_CYCLE_LOCK.release()

    def _run_cycle_locked(
        self,
        macro_snapshot: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
        allow_after_hours_scan: bool = False,
    ) -> Dict[str, Any]:
        now_dt = now_utc or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        is_open, open_msg = is_us_stock_market_open(now_utc=now_dt)

        if not is_open and not allow_after_hours_scan:
            ks_active = bool(self.kill_switch_path and os.path.exists(self.kill_switch_path))
            status_msg = f"Kill-switch ativo ({self.kill_switch_path}) — {open_msg}" if ks_active else open_msg
            self.last_scan_report = {
                "market_open": False,
                "status_message": status_msg,
                "opportunities": [],
                "last_action": None,
            }
            logger.info(f"📈 [AÇÕES IA] {status_msg}")
            return self.last_scan_report

        snap = self.store.get_account_snapshot()
        open_stocks = [p for p in snap.get("open_positions", []) if p.get("category") == "stocks"]
        open_syms = {p["symbol"] for p in open_stocks}

        if self.kill_switch_path and os.path.exists(self.kill_switch_path):
            self.last_scan_report = {
                "market_open": is_open,
                "status_message": f"Kill-switch ativo ({self.kill_switch_path}) — novas entradas em Ações suspensas.",
                "open_stock_positions": len(open_stocks),
                "opportunities": [],
                "last_action": None,
            }
            return self.last_scan_report

        recent_trades = list(snap.get("recent_trades") or [])
        today_prefix = now_dt.strftime("%Y-%m-%d")
        realized_today = self.store.get_today_realized_pnl_usd(category="stocks", date_prefix=today_prefix)
        stocks_floating = sum(float(p.get("pnl_usd") or 0.0) for p in open_stocks)
        daily_pnl = realized_today + min(0.0, stocks_floating)

        if self.max_daily_loss_usd > 0 and daily_pnl <= -self.max_daily_loss_usd:
            self.last_scan_report = {
                "market_open": is_open,
                "status_message": f"Limite diário de perda em Ações atingido (${daily_pnl:.2f} / -${self.max_daily_loss_usd:.2f}).",
                "open_stock_positions": len(open_stocks),
                "opportunities": [],
                "last_action": None,
            }
            return self.last_scan_report

        now_epoch = int(now_dt.timestamp())
        bench_4h = load_intermarket_benchmarks(self.db, timeframe="4h", limit=500)
        bench_1d = load_intermarket_benchmarks(self.db, timeframe="1d", limit=500)
        cx_mdl_4h, cx_cols_4h = self._get_symbol_ml_model(CROSS_STOCKS_SYMBOL, "4h")
        cx_mdl_1d, cx_cols_1d = self._get_symbol_ml_model(CROSS_STOCKS_SYMBOL, "1d")
        posture_info: Dict[str, Any] = {"mode": "BALANCED", "score_delta": 0.0, "min_adx_floor": 0.0}
        if self.min_score >= 75.0:
            try:
                from core.intelligence.ai_goals import evaluate_goal_posture

                posture_info = evaluate_goal_posture(
                    db_path=self.db_path,
                    models_dir=self.models_dir,
                    regime_symbol="US500/USD",
                )
            except Exception:
                pass
        posture_delta = float(posture_info.get("score_delta", 0.0) or 0.0)
        posture_mode = str(posture_info.get("mode", "BALANCED"))
        eff_min_score = (
            max(72.0, min(95.0, self.min_score + posture_delta))
            if self.min_score >= 75.0
            else self.min_score
        )
        posture_adx_floor = float(posture_info.get("min_adx_floor", 0.0) or 0.0) if (self.min_score >= 75.0 and posture_mode in ("ANTI_CHOP", "RECOVERY")) else 0.0

        def _drop_if_open(raw_c: List[Dict[str, Any]], tf_sec: int) -> List[Dict[str, Any]]:
            if raw_c and (int(raw_c[-1].get("time", 0)) + tf_sec) > now_epoch:
                return raw_c[:-1]
            return raw_c

        # Varredura paralela Swing 4h + 1d das Ações Exness (horizonte 4h até 2d — sem 1h!)
        def _scan_one(sym: str) -> Optional[Dict[str, Any]]:
            try:
                c_4h = _drop_if_open(forex_market.fetch_forex_candles(sym, timeframe="4h", limit=300), 14400) if is_open else []
                c_1d = _drop_if_open(forex_market.fetch_forex_candles(sym, timeframe="1d", limit=300), 86400)
                df_4h = self._candles_to_df(c_4h)
                df_1d = self._candles_to_df(c_1d)

                # Persiste candles comprovadamente fechados (4h e 1d) no SQLite para treinos futuros
                if len(df_4h) >= 35:
                    try:
                        self.db.save_candles(sym, "4h", df_4h.copy(), drop_last_open=False)
                    except Exception:
                        pass
                if len(df_1d) >= 35:
                    try:
                        self.db.save_candles(sym, "1d", df_1d.copy(), drop_last_open=False)
                    except Exception:
                        pass

                mdl_4h, cols_4h = self._get_symbol_ml_model(sym, "4h")
                mdl_1d, cols_1d = self._get_symbol_ml_model(sym, "1d")
                mdl_4h_short, cols_4h_short = self._get_symbol_ml_model(sym, "4h_short")

                return evaluate_stock_opportunity(
                    symbol=sym,
                    df_1h=df_4h if len(df_4h) >= 35 else None,
                    df_1d=df_1d if len(df_1d) >= 35 else None,
                    macro_snapshot=macro_snapshot,
                    ml_model_1h=mdl_4h,
                    ml_feature_cols_1h=cols_4h,
                    ml_model_1d=mdl_1d,
                    ml_feature_cols_1d=cols_1d,
                    benchmark_dfs_1h=bench_4h if bench_4h else None,
                    benchmark_dfs_1d=bench_1d if bench_1d else None,
                    cross_model_1h=cx_mdl_4h,
                    cross_feature_cols_1h=cx_cols_4h,
                    cross_model_1d=cx_mdl_1d,
                    cross_feature_cols_1d=cx_cols_1d,
                    primary_tf_label="4h",
                    short_ml_model_1h=mdl_4h_short,
                    short_ml_feature_cols_1h=cols_4h_short,
                )
            except Exception as exc:
                logger.debug(f"[AÇÕES IA] Falha ao escanear {sym}: {exc}")
                return None

        opportunities: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_scan_one, sym) for sym in self.symbols]
            for fut in as_completed(futs):
                res = fut.result()
                if res:
                    opportunities.append(res)

        # Aplica memória adaptativa de ganhos/perdas e regimes globais a cada ação analisada
        try:
            from core.intelligence.adaptive_memory import AdaptiveExperienceEngine

            _exp_engine = AdaptiveExperienceEngine(self.db_path)
            for opp in opportunities:
                if opp.get("side") not in ("BUY", "SELL"):
                    continue
                edge = _exp_engine.evaluate_contextual_edge(
                    symbol=opp["symbol"],
                    side=opp["side"],
                    macro_snapshot=macro_snapshot,
                    category="stocks",
                )
                delta = float(edge.get("score_delta") or 0.0)
                if abs(delta) >= 0.1:
                    opp["score"] = round(max(0.0, min(100.0, float(opp.get("score", 0.0)) + delta)), 1)
                opp["world_regime"] = edge.get("world_regime")
                opp["adaptive_edge_delta"] = delta
                if edge.get("learned_reasons"):
                    opp["reason"] = f"{opp.get('reason', '')} | 🧠 {'; '.join(edge['learned_reasons'][:2])}".strip(" |")
        except Exception as exp_err:
            logger.debug(f"[AÇÕES IA MEMÓRIA] Ajuste adaptativo ignorado: {exp_err}")

        # Aplica Valorização/Desvalorização + Níveis-Chave (PDH/PDL/PWH/PWL) + Viés de Abertura (4h+)
        try:
            from core.intelligence.market_context import MarketContextStore

            _mc_store = MarketContextStore(self.db_path)
            for opp in opportunities:
                if opp.get("side") not in ("BUY", "SELL"):
                    continue
                mc_ctx = _mc_store.evaluate_entry_context(
                    symbol=opp["symbol"],
                    side=opp["side"],
                    timeframe="4h",
                    macro_snapshot=macro_snapshot,
                )
                mc_delta = float(mc_ctx.get("score_delta") or 0.0)
                if abs(mc_delta) >= 0.1:
                    opp["score"] = round(max(0.0, min(100.0, float(opp.get("score", 0.0)) + mc_delta)), 1)
                opp["expected_open"] = mc_ctx.get("expected_open")
                opp["level_zone"] = mc_ctx.get("level_zone")
                if mc_ctx.get("notes"):
                    opp["reason"] = f"{opp.get('reason', '')} | 📈 {'; '.join(mc_ctx['notes'][:2])}".strip(" |")
        except Exception as mc_err:
            logger.debug(f"[AÇÕES IA CONTEXTO] Ajuste de níveis/abertura ignorado: {mc_err}")

        opportunities.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        last_action: Optional[Dict[str, Any]] = None

        # Só executa ordens na mesa simulada quando o pregão regular está aberto
        if is_open and len(open_stocks) < self.max_open_stock_positions:
            sector_counts: Dict[str, int] = {}
            for p in open_stocks:
                sec = _get_stock_sector(p["symbol"])
                sector_counts[sec] = sector_counts.get(sec, 0) + 1

            for opp in opportunities:
                if opp.get("side") not in ("BUY", "SELL"):
                    continue
                if float(opp.get("score", 0.0)) < eff_min_score:
                    break
                if posture_adx_floor > 0.0 and float(opp.get("adx_14") or 0.0) < posture_adx_floor:
                    continue
                sym = opp["symbol"]
                if sym in open_syms:
                    continue
                if self._is_symbol_in_sl_cooldown(sym, recent_trades, now_dt):
                    continue
                try:
                    upcoming_ev = self.db.get_upcoming_events(
                        sym, now_utc=now_dt, hours_before=2.0, hours_after=0.5, min_impact="HIGH"
                    )
                    if upcoming_ev:
                        logger.info(
                            f"🛡️ [CALENDÁRIO AÇÕES] {sym} pausada: evento de alto impacto próximo ({upcoming_ev[0].get('title')})."
                        )
                        continue
                except Exception:
                    pass
                sec = opp.get("sector") or _get_stock_sector(sym)
                if sector_counts.get(sec, 0) >= self.max_per_sector:
                    continue

                inst = forex_market.MARKET_INSTRUMENTS.get(sym, {})
                decimals = int(inst.get("decimals", 2))
                lots = float(inst.get("default_lot", 0.05))
                lev = min(self.leverage, int(inst.get("max_leverage", 20)))
                try:
                    live_quote = forex_market.fetch_any_quote(sym)
                except Exception:
                    live_quote = None
                if live_quote and not live_quote.get("stale") and (live_quote.get("ask") or live_quote.get("price")):
                    price = float(
                        (live_quote.get("ask") if opp["side"] == "BUY" else live_quote.get("bid"))
                        or live_quote.get("price")
                    )
                else:
                    # M-12: Nunca abre posição com fechamento defasado (`opp["close"]`) ou cotação stale
                    logger.warning(f"🏛️ [AÇÕES IA] Cotação ao vivo fresca indisponível para {sym} — entrada abortada por segurança.")
                    continue
                atr_pct = float(opp["atr_pct"])

                ptf = str(opp.get("primary_tf") or "4h").lower()
                if ptf == "1d":
                    sl_dist = min(0.045, max(0.012, atr_pct * 1.4))
                    tp_dist = min(0.090, max(0.022, sl_dist * 1.85, atr_pct * 2.5))
                elif ptf == "4h":
                    sl_dist = min(0.030, max(0.008, atr_pct * 1.4))
                    tp_dist = min(0.060, max(0.015, sl_dist * 1.85, atr_pct * 2.5))
                else:
                    sl_dist = min(0.018, max(0.004, atr_pct * 1.35))
                    tp_dist = min(0.036, max(0.0075, sl_dist * 1.85, atr_pct * 2.4))

                if opp["side"] == "BUY":
                    sl_price = round(price * (1.0 - sl_dist), decimals)
                    tp_price = round(price * (1.0 + tp_dist), decimals)
                else:
                    sl_price = round(price * (1.0 + sl_dist), decimals)
                    tp_price = round(price * (1.0 - tp_dist), decimals)

                # Dimensionamento sempre ancorado no saldo REAL disponível na Exness MT5 (Demo)
                # + especificações reais do instrumento (`trade_contract_size`, `volume_min`) e moeda real (`USD` vs `USC`)
                eff_max_open_stocks = self.max_open_stock_positions
                eff_acc_type: Optional[str] = None
                try:
                    from core import mt5 as mt5_broker
                    from core.trading.broker_equity import fetch_exness_account_equity
                    from core.trading.micro_bankroll import MicroBankrollManager

                    exness_snap = fetch_exness_account_equity("demo", db_path=self.db_path, force_refresh=True)
                    mt5_spec = None
                    try:
                        route_demo_chk, _ = mt5_broker.should_route_to_mt5(account_mode="demo")
                        if route_demo_chk and hasattr(mt5_broker, "get_mt5_symbol_spec"):
                            mt5_spec = mt5_broker.get_mt5_symbol_spec(sym)
                    except Exception:
                        mt5_spec = None

                    mbm = MicroBankrollManager(db_path=self.db_path, account="demo")
                    mbm_cfg = mbm.get_config()
                    has_broker_snap = str(exness_snap.get("source") or "fallback_local") != "fallback_local"
                    broker_currency = str(exness_snap.get("currency") or "USD").strip().upper() if has_broker_snap else None
                    if has_broker_snap:
                        eff_acc_type = "cent" if exness_snap.get("is_cent_account") else "standard"
                        if mbm_cfg.get("account_type") != eff_acc_type:
                            mbm.update_config(account_type=eff_acc_type)
                            mbm_cfg = mbm.get_config()
                    else:
                        eff_acc_type = str(mbm_cfg.get("account_type") or "standard")

                    broker_eq = float(exness_snap.get("equity_usd") or 0.0) if has_broker_snap else 0.0
                    broker_bal = float(exness_snap.get("balance_usd") or broker_eq) if has_broker_snap else 0.0
                    broker_free = (
                        float(exness_snap["free_margin_usd"])
                        if (has_broker_snap and exness_snap.get("free_margin_usd") is not None)
                        else broker_eq
                    )
                    if has_broker_snap and broker_free < 1.0:
                        logger.info(
                            f"🛡️ [AÇÕES IA EXNESS] {sym} ignorado: margem livre insuficiente na Exness DEMO "
                            f"(Livre: ${broker_free:.2f} | Equity: ${broker_eq:.2f})."
                        )
                        continue

                    if mbm_cfg.get("enabled"):
                        use_full_bal = bool(mbm_cfg.get("use_full_broker_balance", False))
                        if has_broker_snap and broker_eq > 0:
                            eq_now = max(1.0, min(broker_eq, broker_bal) if use_full_bal else min(broker_eq, broker_free, broker_bal))
                            cycle_cap = max(
                                float(mbm_cfg["initial_usd"]),
                                float(mbm_cfg.get("high_water_usd", mbm_cfg["initial_usd"])),
                            )
                            if (not use_full_bal) and eq_now > cycle_cap:
                                eq_now = cycle_cap
                        else:
                            desk_snap = self.store.get_account_snapshot(read_only=True)
                            eq_now = max(1.0, float(desk_snap.get("equity_usd") or mbm_cfg["initial_usd"]))
                        today_pnl = float(self.store.get_today_realized_pnl_usd(category="stocks"))
                        sizing = mbm.compute_micro_order_sizing(
                            symbol=sym,
                            entry_price=price,
                            sl_pct=sl_dist,
                            tp_pct=tp_dist,
                            current_equity_usd=eq_now,
                            today_pnl_usd=today_pnl,
                            mt5_spec=mt5_spec,
                            broker_currency=broker_currency,
                            free_margin_usd=min(broker_free, eq_now) if has_broker_snap else eq_now,
                            leverage=int(exness_snap.get("leverage") or 0) or lev,
                            realized_balance_usd=(
                                broker_bal
                                if (has_broker_snap and int(exness_snap.get("open_positions_count") or 0) == 0)
                                else None
                            ),
                        )
                        if not sizing.get("bypass"):
                            if sizing.get("allowed") and float(sizing.get("lots") or 0.0) > 0:
                                lots = float(sizing["lots"])
                                eff_acc_type = str(sizing.get("account_type") or eff_acc_type)
                                st_max = int(((sizing.get("plan") or {}).get("stage") or {}).get("max_positions") or 1)
                                eff_max_open_stocks = min(eff_max_open_stocks, st_max)
                                if len(open_stocks) >= eff_max_open_stocks:
                                    logger.info(f"🛡️ [AÇÕES IA MICRO] Limite de {eff_max_open_stocks} posição(ões) na fase atual atingido.")
                                    break
                            else:
                                logger.info(f"🛡️ [AÇÕES IA MICRO] {sym} ignorado: {sizing.get('reason')}")
                                continue
                except Exception as mbm_err:
                    logger.warning(f"🛡️ [AÇÕES IA FAIL-CLOSED] Entrada em {sym} bloqueada por falha ao validar risco/saldo: {mbm_err}")
                    continue

                tradable_ok, tradable_reason = self._is_mt5_symbol_tradable_now(sym)
                if not tradable_ok:
                    logger.info(f"📈 [AÇÕES IA] {tradable_reason} — aguardando sessão ativa.")
                    continue

                try:
                    pos = self.store.open_position(
                        symbol=sym,
                        side=opp["side"],
                        lots=lots,
                        leverage=lev,
                        sl_price=sl_price,
                        tp_price=tp_price,
                        quote_override=live_quote,
                        route_mt5=True,
                        account="demo",
                        reject_if_symbol_open=True,
                        max_open_in_category=eff_max_open_stocks,
                        account_type=eff_acc_type,
                    )
                    open_stocks.append(pos)
                    try:
                        from core.error_learning import ErrorLearningStore

                        ErrorLearningStore(self.db_path).save_decision_snapshot(
                            symbol=sym,
                            timeframe="4h",
                            features_row=dict(opp.get("features_snapshot") or {}),
                            macro_snapshot=macro_snapshot,
                            prob_up=float(opp.get("ml_prob_up_1h") or opp.get("ml_prob_up_1d") or opp.get("cross_prob_up") or 0.0),
                            extra={
                                "side": opp["side"],
                                "score": opp["score"],
                                "horizon_mode": opp.get("horizon_mode", "SWING+INTRADAY"),
                                "entry_price": pos["entry_price"],
                            },
                        )
                    except Exception:
                        pass
                    last_action = {
                        "action": f"OPEN_{opp['side']}",
                        "symbol": sym,
                        "sector": sec,
                        "horizon_mode": opp.get("horizon_mode", "SWING+INTRADAY"),
                        "score": opp["score"],
                        "lots": lots,
                        "leverage": lev,
                        "entry_price": pos["entry_price"],
                        "sl_price": sl_price,
                        "tp_price": tp_price,
                        "reason": opp["reason"],
                    }
                    try:
                        self.copilot.record_signal(
                            symbol=sym,
                            side=opp["side"],
                            score=float(opp["score"]),
                            entry_price=float(pos["entry_price"]),
                            sl_price=sl_price,
                            tp_price=tp_price,
                            suggested_lots=lots,
                            leverage=lev,
                            reason=f"[Ações Exness {opp.get('horizon_mode', '1H+1D')}] {opp['reason']}",
                        )
                    except Exception:
                        pass
                    try:
                        alerts.send_alert(
                            f"🏛️🚀 Ações Exness IA — {opp['side']} {sym}\n"
                            f"Modo: {opp.get('horizon_mode')} | Score: {opp['score']:.0f}/100 | Cenário: {opp.get('world_regime') or 'GLOBAL'}\n"
                            f"Entrada: ${pos['entry_price']:.2f} | SL: ${sl_price:.2f} | TP: ${tp_price:.2f}\n"
                            f"Lote: {lots} | Margem: ${float(pos.get('margin_usd') or 0.0):.2f} | Motivo: {opp['reason']}",
                            level="TRADE_ENTRY",
                        )
                    except Exception:
                        pass
                    logger.info(
                        f"📈 [AÇÕES IA] Aberta {opp['side']} {sym} ({opp.get('horizon_mode')}) "
                        f"Score={opp['score']:.1f} @ {pos['entry_price']} | SL={sl_price} TP={tp_price}"
                    )
                    break
                except Exception as open_err:
                    logger.warning(f"⚠️ [AÇÕES IA] Não foi possível abrir {sym}: {open_err}")

        status_msg = open_msg if is_open else f"Análise Swing 1D concluída fora do pregão ({open_msg})"
        self.last_scan_report = {
            "market_open": is_open,
            "status_message": status_msg,
            "open_stock_positions": len(open_stocks),
            "opportunities": opportunities[:10],
            "last_action": last_action,
        }
        return self.last_scan_report
