"""
Operador Autônomo de Pares de Moedas (Forex) com Confluência Técnica + Macro (FyNex Quant AI)
=============================================================================================
- Verifica automaticamente o horário real de funcionamento do mercado Forex
  (Domingo 22:00 UTC até Sexta 22:00 UTC, evitando rollover de 30 min)
- Analisa múltiplos pares (EUR/USD, GBP/USD, USD/JPY, USD/BRL, AUD/USD, USD/CHF, XAU/USD)
  em velas de 1h combinando indicadores técnicos + influência do Dólar (DXY) + Juros EUA + Notícias
- Aplica travas conservadoras (anti-lateralização, anti-topo/fundo, anti-volatilidade extrema)
- Seleciona apenas as MELHORES oportunidades (score >= 72/100) e executa BUY/SELL na mesa XTB
  com SL/TP dinâmicos baseados no ATR e limite máximo de posições simultâneas.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import math
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from ta.trend import EMAIndicator

import alerts
from core import forex_market, xtb_copilot
from core._scanner_common import ScannerTraderMixin
from core.database import TradingDatabase
from core.intelligence.intermarket import evaluate_intermarket_and_policy
from core.logging_setup import DEFAULT_MODELS_DIR
from core.ml import (
    CROSS_MACRO_SYMBOL,
    ModelPersistence,
    build_features,
    load_intermarket_benchmarks,
    predict_prob_up,
)
from core.trading.risk import KILL_SWITCH_PATH

logger = logging.getLogger("QuantTradingBot")
_FOREX_CYCLE_LOCK = threading.Lock()

FOREX_AI_PAIRS: Tuple[str, ...] = (
    # Prioridade 1 — Metais Preciosos, Energia & Índices (maior potencial direcional)
    "XAU/USD",
    "XAG/USD",
    "OIL/USD",
    "COPPER/USD",
    "US500/USD",
    "US100/USD",
    # Prioridade 2 — Moedas (Forex — filtro sniper endurecido para evitar ruído lateral)
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "USD/BRL",
    "AUD/USD",
    "USD/CHF",
)

HIGH_POTENTIAL_MACRO_CATEGORIES: Tuple[str, ...] = ("commodities", "indices")
STRICT_FOREX_CATEGORY: str = "forex"


def _us_eastern_dt(dt_utc: datetime) -> datetime:
    """Converte um datetime UTC para horário de Nova York (EST UTC-5 / EDT UTC-4) sem depender de tzdata."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        dt_utc = dt_utc.astimezone(timezone.utc)

    year = dt_utc.year
    # 2º domingo de março às 07:00 UTC (02:00 EST -> 03:00 EDT)
    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    mar_first_sun = 1 + (6 - mar1.weekday()) % 7
    dst_start_utc = datetime(year, 3, mar_first_sun + 7, 7, 0, tzinfo=timezone.utc)

    # 1º domingo de novembro às 06:00 UTC (02:00 EDT -> 01:00 EST)
    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    nov_first_sun = 1 + (6 - nov1.weekday()) % 7
    dst_end_utc = datetime(year, 11, nov_first_sun, 6, 0, tzinfo=timezone.utc)

    offset_hours = -4 if (dst_start_utc <= dt_utc < dst_end_utc) else -5
    return dt_utc + timedelta(hours=offset_hours)


from core.infra.utils import finite_float as _safe_float


def is_forex_market_open(now_utc: Optional[datetime] = None) -> Tuple[bool, str]:
    """
    Verifica se o mercado global de Forex está aberto (horário de Nova York com DST automático):
    - Abre: Domingo 17:30 ET (30 min após abertura de 17:00 ET, evitando spread inicial)
    - Fecha: Sexta 16:30 ET (30 min antes do fechamento de 17:00 ET)
    - Rollover diário (Seg–Qui 16:55–17:30 ET): pausado por baixa liquidez
    - Sábado: sempre fechado.
    """
    dt_et = _us_eastern_dt(now_utc or datetime.now(timezone.utc))
    wd = dt_et.weekday()  # 0=Seg ... 4=Sex, 5=Sáb, 6=Dom
    mins = dt_et.hour * 60 + dt_et.minute

    if wd == 5:
        return False, "Mercado Forex fechado (Sábado — abre Domingo 17:30 NY)."
    if wd == 6 and mins < (17 * 60 + 30):
        return False, "Mercado Forex fechado (Domingo — abre às 17:30 horário de NY)."
    if wd == 4 and mins >= (16 * 60 + 30):
        return False, "Mercado Forex fechado (encerramento de Sexta-feira em NY)."
    if wd in (0, 1, 2, 3) and (16 * 60 + 55) <= mins < (17 * 60 + 30):
        return False, "Mercado Forex em janela de rollover diário (16:55–17:30 NY)."
    return True, "Mercado Forex ABERTO (liquidez ativa)."


_USD_INVERSE_BASES = {"EUR", "GBP", "AUD", "NZD", "XAU", "XAG"}


def _usd_exposure_direction(symbol: str, side: str) -> Optional[str]:
    """Classifica exposição líquida ao Dólar ('LONG_USD' | 'SHORT_USD') para evitar apostas duplicadas."""
    sym = (symbol or "").upper().strip()
    side_u = (side or "").upper().strip()
    if side_u not in ("BUY", "SELL"):
        return None
    base, _, quote = sym.partition("/")
    if base == "USD":
        return "LONG_USD" if side_u == "BUY" else "SHORT_USD"
    if quote == "USD" and base in _USD_INVERSE_BASES:
        return "SHORT_USD" if side_u == "BUY" else "LONG_USD"
    return None


def evaluate_forex_opportunity(
    symbol: str,
    df: pd.DataFrame,
    macro_snapshot: Optional[Dict[str, Any]] = None,
    ml_model: Optional[Any] = None,
    ml_feature_cols: Optional[List[str]] = None,
    benchmark_dfs: Optional[Dict[str, pd.DataFrame]] = None,
    cross_model: Optional[Any] = None,
    cross_feature_cols: Optional[List[str]] = None,
    short_ml_model: Optional[Any] = None,
    short_ml_feature_cols: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Avalia um par Forex/Commodity/Índice em velas fechadas de 1h combinando
    confluência técnica, EMA 50, Dólar (DXY), features intermercado causais e
    modelos ML (por ativo + Cross-Asset Ranker).
    """
    if df.empty or len(df) < 35:
        return None

    feat_df, default_fcols = build_features(df, benchmark_dfs=benchmark_dfs)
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
    close_price = _safe_float(row.get("close"), 0.0) or 0.0

    ema_50: Optional[float] = None
    if len(df) >= 50:
        try:
            ema50_val = EMAIndicator(close=df["close"], window=50).ema_indicator().iloc[-1]
            ema_50 = _safe_float(ema50_val)
        except Exception:
            ema_50 = None

    if close_price <= 0 or rsi is None or bb_pos is None or atr_pct is None or atr_pct <= 0:
        return None

    # Travas conservadoras: sem lateralização morta nem volatilidade extrema
    if adx < 0.18 and bb_width < 0.005:
        return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "reason": "Lateralizado (ADX/BB baixos)"}
    if atr_pct > 0.020:
        return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "reason": f"Volatilidade extrema (ATR {atr_pct*100:.2f}%)"}

    buy_pts = 0.0
    sell_pts = 0.0
    buy_reasons: List[str] = []
    sell_reasons: List[str] = []

    # 1. Tendência EMA 12/26 + SMA 9/21 (até 40 pts)
    if ema_ratio > 0.0005:
        buy_pts += 22.0
        buy_reasons.append("EMA alta")
    elif ema_ratio < -0.0005:
        sell_pts += 22.0
        sell_reasons.append("EMA baixa")

    if sma_ratio > 0.0003:
        buy_pts += 18.0
    elif sma_ratio < -0.0003:
        sell_pts += 18.0

    # 1b. Tendência Macro (EMA 50): favorece operações a favor da tendência principal e penaliza contra-tendência
    if ema_50 is not None and ema_50 > 0:
        if close_price > ema_50:
            buy_pts += 10.0
            sell_pts -= 18.0
            buy_reasons.append("Acima EMA50")
        elif close_price < ema_50:
            sell_pts += 10.0
            buy_pts -= 18.0
            sell_reasons.append("Abaixo EMA50")

    # 2. Momentum MACD + RSI simétrico (até 30 pts)
    if macd_diff > 0:
        buy_pts += 16.0
    elif macd_diff < 0:
        sell_pts += 16.0

    if 52.0 <= rsi <= 66.0:
        buy_pts += 14.0
    elif 34.0 <= rsi <= 48.0:
        sell_pts += 14.0
    elif 48.0 < rsi < 52.0:
        if ema_ratio > 0:
            buy_pts += 7.0
        elif ema_ratio < 0:
            sell_pts += 7.0

    # 3. Força de tendência ADX (até 15 pts — sem viés em empate)
    if adx >= 0.22:
        if buy_pts > sell_pts:
            buy_pts += 15.0
            buy_reasons.append(f"ADX {adx*100:.0f}")
        elif sell_pts > buy_pts:
            sell_pts += 15.0
            sell_reasons.append(f"ADX {adx*100:.0f}")

    # 4. Inteligência Intermercados (DXY, Juros 10Y, Bolsas Globais, Commodities, VIX)
    #    + Política (Fed, Fiscal, Tarifas/Comércio, Geopolítica/Guerras)
    im_info = evaluate_intermarket_and_policy(symbol, macro_snapshot)
    if macro_snapshot:
        buy_pts += float(im_info["buy_pts_delta"])
        sell_pts += float(im_info["sell_pts_delta"])
        if im_info["drivers"]:
            if im_info["combined_score"] >= 8.0:
                buy_reasons.extend(im_info["drivers"][:2])
            elif im_info["combined_score"] <= -8.0:
                sell_reasons.extend(im_info["drivers"][:2])

    # 5. Confluência com modelo Machine Learning treinado no histórico real do par (quando disponível)
    # Limiares calibrados para probabilidades naturais não-infladas (base-rate Triple Barrier ~25–35%):
    # >= 50% indica vantagem estatística forte de alta; <= 18% indica cenário fortemente desfavorável para compra.
    ml_prob_up: Optional[float] = None
    if ml_model is not None:
        try:
            use_cols = list(ml_feature_cols) if ml_feature_cols else list(default_fcols)
            X_last = feat_df.iloc[-1:][use_cols]
            if not X_last.empty and not X_last.isna().values.any():
                p_up = float(predict_prob_up(ml_model, X_last))
                if math.isfinite(p_up):
                    ml_prob_up = round(p_up, 4)
                    if p_up >= 0.50:
                        buy_pts += 12.0
                        sell_pts -= 12.0
                        buy_reasons.append(f"ML BUY {p_up*100:.0f}%")
                    elif p_up <= 0.18:
                        # Target=0 inclui timeout lateral; usar apenas como veto forte de compra (não gatilho artificial de SELL)
                        buy_pts -= 22.0
                        sell_reasons.append(f"ML Veto BUY ({p_up*100:.0f}%)")
        except Exception as ml_err:
            logger.debug(f"[FOREX IA ML] Inferência ignorada para {symbol}: {ml_err}")

    # 5a-short. Confluência com modelo SHORT dedicado (Triple Barrier invertido `<tf>_short`)
    ml_prob_short: Optional[float] = None
    if short_ml_model is not None:
        try:
            s_cols = list(short_ml_feature_cols) if short_ml_feature_cols else list(default_fcols)
            row_s = feat_df.iloc[-1:].copy()
            for sc in s_cols:
                if sc not in row_s.columns:
                    row_s[sc] = 0.0
            X_short = row_s[s_cols]
            if not X_short.empty and not X_short.isna().values.any():
                p_short = float(predict_prob_up(short_ml_model, X_short))
                if math.isfinite(p_short):
                    ml_prob_short = round(p_short, 4)
                    if p_short >= 0.44:
                        sell_pts += 14.0
                        buy_pts -= 12.0
                        sell_reasons.append(f"ML SHORT {p_short*100:.0f}%")
                    elif p_short <= 0.18:
                        sell_pts -= 10.0
        except Exception as short_err:
            logger.debug(f"[FOREX IA ML SHORT] Inferência ignorada para {symbol}: {short_err}")

    # 5b. Confluência com Cross-Asset Ranker (treinado em dezenas de milhares de velas macro)
    cross_prob_up: Optional[float] = None
    if cross_model is not None and cross_feature_cols:
        try:
            row_ext = feat_df.iloc[-1:].copy()
            if "cross_ret_5_rank" in cross_feature_cols and "cross_ret_5_rank" not in row_ext.columns:
                row_ext["cross_ret_5_rank"] = 0.5
            if all(c in row_ext.columns for c in cross_feature_cols):
                X_cross = row_ext[list(cross_feature_cols)]
                if not X_cross.isna().values.any():
                    cp = float(predict_prob_up(cross_model, X_cross))
                    if math.isfinite(cp):
                        cross_prob_up = round(cp, 4)
                        if cp >= 0.52:
                            buy_pts += 10.0
                            sell_pts -= 8.0
                            buy_reasons.append(f"Ranker {cp*100:.0f}%")
                        elif cp <= 0.20:
                            buy_pts -= 16.0
        except Exception as cx_err:
            logger.debug(f"[FOREX IA CROSS-ML] Inferência ignorada para {symbol}: {cx_err}")

    # Empate ou falta de direção clara -> NEUTRAL
    if buy_pts == sell_pts:
        return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "reason": "Sem direção dominante"}

    # Bloqueio anti-topo / anti-fundo / reversão brusca contra a entrada
    if buy_pts > sell_pts:
        if rsi > 68.0 or bb_pos > 0.92:
            return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "reason": "Sobrecomprado (anti-topo)"}
        if ret_3 <= -0.003:
            return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "reason": "Reversão curta contrária (evitando faca caindo)"}
        side = "BUY"
        score = round(max(0.0, min(100.0, buy_pts)), 1)
        reasons = buy_reasons
    else:
        if rsi < 32.0 or bb_pos < 0.08:
            return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "reason": "Sobrevendido (anti-fundo)"}
        if ret_3 >= 0.003:
            return {"symbol": symbol, "side": "NEUTRAL", "score": 0.0, "reason": "Repique brusco contrário (evitando venda em disparo)"}
        side = "SELL"
        score = round(max(0.0, min(100.0, sell_pts)), 1)
        reasons = sell_reasons

    inst_meta = forex_market.MARKET_INSTRUMENTS.get((symbol or "").upper(), {})
    asset_category = str(inst_meta.get("category", "forex") or "forex").lower()
    # Ranking de potencial ajustado por qualidade: prioriza ativos com tendência limpa (ADX),
    # confluência ML alinhada e melhor relação retorno/ruído (Commodities/Índices > Forex lateral).
    potential_score = float(score)
    if asset_category in HIGH_POTENTIAL_MACRO_CATEGORIES:
        potential_score += 5.0
    if adx >= 0.25:
        potential_score += 4.0
    if ml_prob_up is not None:
        if side == "BUY" and ml_prob_up >= 0.55:
            potential_score += 6.0
        elif side == "BUY" and ml_prob_up <= 0.30:
            potential_score -= 8.0
    if ml_prob_short is not None:
        if side == "SELL" and ml_prob_short >= 0.48:
            potential_score += 6.0
        elif side == "SELL" and ml_prob_short <= 0.25:
            potential_score -= 6.0
    if 0.0025 <= atr_pct <= 0.0120:
        potential_score += 3.0
    potential_score = round(max(0.0, min(115.0, potential_score)), 1)

    return {
        "symbol": symbol,
        "category": asset_category,
        "side": side,
        "score": score,
        "potential_score": potential_score,
        "close": close_price,
        "atr_pct": atr_pct,
        "rsi_14": round(rsi, 1),
        "adx_14": round(adx * 100.0, 1),
        "ml_prob_up": ml_prob_up,
        "ml_prob_short": ml_prob_short,
        "cross_prob_up": cross_prob_up,
        "ml_active": (ml_prob_up is not None) or (ml_prob_short is not None) or (cross_prob_up is not None),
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
        "reason": ", ".join(reasons) or "Confluência técnica",
    }


class ForexAITrader(ScannerTraderMixin):
    """
    Escaneia os principais pares de moedas quando o mercado Forex está aberto,
    escolhe a melhor oportunidade acima do limiar mínimo de convicção (`min_score=72`)
    e executa na mesa XTB (`XTBDeskStore`) com SL/TP dinâmicos pelo ATR.
    """

    def __init__(
        self,
        db_path: str,
        pairs: Tuple[str, ...] = FOREX_AI_PAIRS,
        min_score: float = 68.0,
        forex_min_score: Optional[float] = None,
        forex_min_adx: float = 18.0,
        max_open_forex_positions: int = 3,
        leverage: int = 20,
        sl_cooldown_hours: float = 8.0,
        timeframe: str = "4h",
        block_correlated_usd: bool = True,
        models_dir: str = DEFAULT_MODELS_DIR,
        kill_switch_path: str = KILL_SWITCH_PATH,
        max_daily_loss_usd: float = 200.0,
    ):
        self.db_path = db_path
        self.pairs = pairs
        self.timeframe = "4h" if (timeframe or "").strip().lower() not in ("4h", "1d") else timeframe.strip().lower()
        self.min_score = float(min_score)
        # Pares Forex (moedas) historicamente geram mais ruído lateral em 1h;
        # no perfil padrão (>= 75), exige convicção sniper (>= 90) e ADX >= 22,
        # liberando o foco de capital para Commodities e Índices de maior potencial.
        if forex_min_score is not None:
            self.forex_min_score = float(forex_min_score)
        elif self.min_score >= 68.0:
            self.forex_min_score = max(self.min_score + 6.0, 74.0)
        else:
            self.forex_min_score = self.min_score
        self.forex_min_adx = float(forex_min_adx) if self.min_score >= 68.0 else 0.0
        self.max_open_forex_positions = max_open_forex_positions
        self.leverage = leverage
        self.sl_cooldown_hours = max(0.0, float(sl_cooldown_hours))
        self.block_correlated_usd = bool(block_correlated_usd)
        self.models_dir = models_dir
        self.kill_switch_path = kill_switch_path
        self.max_daily_loss_usd = abs(float(max_daily_loss_usd))
        self.db = TradingDatabase(db_path=db_path)
        self.model_storage = ModelPersistence(models_dir=models_dir)
        self._ml_cache: Dict[str, Tuple[int, Any, List[str]]] = {}
        self._ml_cache_lock = threading.Lock()
        self.store = forex_market.XTBDeskStore(db_path=db_path)
        self.copilot = xtb_copilot.XTBCopilotStore(db_path=db_path)
        self.last_scan_report: Dict[str, Any] = {
            "market_open": False,
            "status_message": "Aguardando primeiro ciclo",
            "opportunities": [],
            "last_action": None,
        }

    def _get_symbol_ml_model(self, symbol: str) -> Tuple[Optional[Any], Optional[List[str]]]:
        """Carrega (com cache + hot-reload por versão) o modelo ML treinado para um par Forex/XTB (4h/1d)."""
        return self._load_cached_ml_model(symbol, getattr(self, "timeframe", "4h"), cache_key=symbol)

    def _get_symbol_short_ml_model(self, symbol: str) -> Tuple[Optional[Any], Optional[List[str]]]:
        """Carrega (com cache + hot-reload por versão) o modelo SHORT dedicado (`<tf>_short`) para o par."""
        tf_short = f"{getattr(self, 'timeframe', '4h')}_short"
        return self._load_cached_ml_model(symbol, tf_short, cache_key=(symbol, "short"))

    def run_cycle(
        self,
        macro_snapshot: Optional[Dict[str, Any]] = None,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        is_open, open_msg = is_forex_market_open(now_utc=now_utc)
        if not is_open:
            ks_active = bool(self.kill_switch_path and os.path.exists(self.kill_switch_path))
            status_msg = (
                f"Kill-switch ativo ({self.kill_switch_path}) — {open_msg}"
                if ks_active
                else open_msg
            )
            self.last_scan_report = {
                "market_open": False,
                "status_message": status_msg,
                "opportunities": [],
                "last_action": None,
            }
            logger.info(f"💱 [FOREX IA] {status_msg}")
            return self.last_scan_report

        # 1. Atualiza posições existentes (separa Forex/Metais/Índices de Ações Exness e Cripto)
        snap = self.store.get_account_snapshot()
        open_forex = [p for p in snap.get("open_positions", []) if p.get("category") not in ("crypto", "stocks")]
        open_syms = {p["symbol"] for p in open_forex}

        # Respeita o kill-switch global STOP e o limite diário de perda na mesa XTB
        if self.kill_switch_path and os.path.exists(self.kill_switch_path):
            self.last_scan_report = {
                "market_open": True,
                "status_message": f"Kill-switch ativo ({self.kill_switch_path}) — novas entradas Forex/XTB suspensas.",
                "open_forex_positions": len(open_forex),
                "opportunities": [],
                "last_action": None,
            }
            logger.warning(f"⛔ [FOREX IA] {self.last_scan_report['status_message']}")
            return self.last_scan_report

        now_dt_check = now_utc or datetime.now(timezone.utc)
        if now_dt_check.tzinfo is None:
            now_dt_check = now_dt_check.replace(tzinfo=timezone.utc)
        today_prefix = now_dt_check.strftime("%Y-%m-%d")
        today_xtb_pnl = self.store.get_today_realized_pnl_usd(
            exclude_categories=("crypto", "stocks"), date_prefix=today_prefix
        )
        forex_floating = sum(float(p.get("pnl_usd") or 0.0) for p in open_forex)
        effective_xtb_pnl = today_xtb_pnl + min(0.0, forex_floating)
        if self.max_daily_loss_usd > 0 and effective_xtb_pnl <= -self.max_daily_loss_usd:
            self.last_scan_report = {
                "market_open": True,
                "status_message": (
                    f"Limite diário de perda Forex/XTB atingido (${effective_xtb_pnl:+.2f} <= -${self.max_daily_loss_usd:.2f})."
                ),
                "open_forex_positions": len(open_forex),
                "opportunities": [],
                "last_action": None,
            }
            logger.warning(f"⛔ [FOREX IA] {self.last_scan_report['status_message']}")
            return self.last_scan_report

        opportunities: List[Dict[str, Any]] = []

        now_epoch = int(now_dt_check.timestamp())
        tf_op = getattr(self, "timeframe", "4h")
        tf_sec = 86400 if tf_op == "1d" else 14400
        benchmark_dfs = load_intermarket_benchmarks(self.db, timeframe=tf_op, limit=500)
        cross_model, cross_cols = self._get_symbol_ml_model(CROSS_MACRO_SYMBOL)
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
        posture_adx_floor = float(posture_info.get("min_adx_floor", 0.0) or 0.0) if posture_mode in ("ANTI_CHOP", "RECOVERY") else 0.0

        def _analyze_one(sym: str) -> Optional[Dict[str, Any]]:
            try:
                raw_candles = forex_market.fetch_forex_candles(sym, timeframe=tf_op, limit=150)
                if not raw_candles or len(raw_candles) < 35:
                    return None
                # Descarta sempre o último candle em formação (evita repainting e gravação de vela aberta)
                if (int(raw_candles[-1]["time"]) + tf_sec) > now_epoch:
                    raw_candles = raw_candles[:-1]
                if len(raw_candles) < 35:
                    return None
                df = pd.DataFrame(raw_candles)
                df["timestamp"] = pd.to_datetime(df["time"], unit="s")
                # Persiste velas fechadas 4h/1d no SQLite local para alimentar treinos ML futuros
                try:
                    self.db.save_candles(
                        sym,
                        tf_op,
                        df[["timestamp", "open", "high", "low", "close", "volume"]],
                        drop_last_open=False,
                    )
                except Exception as save_err:
                    logger.debug(f"[FOREX IA DB] Falha ao persistir velas de {sym}: {save_err}")
                ml_model, ml_fcols = self._get_symbol_ml_model(sym)
                short_model, short_fcols = self._get_symbol_short_ml_model(sym)
                try:
                    return evaluate_forex_opportunity(
                        sym,
                        df,
                        macro_snapshot=macro_snapshot,
                        ml_model=ml_model,
                        ml_feature_cols=ml_fcols,
                        benchmark_dfs=benchmark_dfs if benchmark_dfs else None,
                        cross_model=cross_model,
                        cross_feature_cols=cross_cols,
                        short_ml_model=short_model,
                        short_ml_feature_cols=short_fcols,
                    )
                except TypeError:
                    return evaluate_forex_opportunity(sym, df, macro_snapshot=macro_snapshot)
            except Exception as e:
                logger.debug(f"[FOREX IA] Falha ao analisar {sym}: {e}")
                return None

        max_workers = max(1, min(6, len(self.pairs)))
        if max_workers == 1:
            for sym in self.pairs:
                opp = _analyze_one(sym)
                if opp is not None:
                    opportunities.append(opp)
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_analyze_one, sym) for sym in self.pairs]
                for fut in as_completed(futures):
                    opp = fut.result()
                    if opp is not None:
                        opportunities.append(opp)

        # Aplica memória adaptativa de ganhos/perdas e regimes globais a cada oportunidade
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
                    category=opp.get("category"),
                )
                delta = float(edge.get("score_delta") or 0.0)
                if abs(delta) >= 0.1:
                    opp["score"] = round(max(0.0, min(100.0, float(opp.get("score", 0.0)) + delta)), 1)
                    if "potential_score" in opp:
                        opp["potential_score"] = round(
                            max(0.0, min(115.0, float(opp.get("potential_score", opp["score"])) + delta)), 1
                        )
                opp["world_regime"] = edge.get("world_regime")
                opp["adaptive_edge_delta"] = delta
                if edge.get("learned_reasons"):
                    opp["reason"] = f"{opp.get('reason', '')} | 🧠 {'; '.join(edge['learned_reasons'][:2])}".strip(" |")
        except Exception as exp_err:
            logger.debug(f"[FOREX IA MEMÓRIA] Ajuste adaptativo ignorado: {exp_err}")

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
                    if "potential_score" in opp:
                        opp["potential_score"] = round(
                            max(0.0, min(115.0, float(opp.get("potential_score", opp["score"])) + mc_delta)), 1
                        )
                opp["expected_open"] = mc_ctx.get("expected_open")
                opp["level_zone"] = mc_ctx.get("level_zone")
                if mc_ctx.get("notes"):
                    opp["reason"] = f"{opp.get('reason', '')} | 📈 {'; '.join(mc_ctx['notes'][:2])}".strip(" |")
        except Exception as mc_err:
            logger.debug(f"[FOREX IA CONTEXTO] Ajuste de níveis/abertura ignorado: {mc_err}")

        opportunities.sort(
            key=lambda x: (x.get("potential_score", x.get("score", 0.0)), x.get("score", 0.0)),
            reverse=True,
        )
        last_action = None
        open_forex_count = len(open_forex)

        # 2. Registra sinais fortes no Copiloto XTB (desacoplado da mesa simulada) e abre na mesa se houver vaga
        now_dt_utc = now_utc or datetime.now(timezone.utc)
        if now_dt_utc.tzinfo is None:
            now_dt_utc = now_dt_utc.replace(tzinfo=timezone.utc)
        with _FOREX_CYCLE_LOCK:
            snap_latest = self.store.get_account_snapshot(read_only=True)
            open_forex_latest = [
                p for p in snap_latest.get("open_positions", [])
                if p.get("category") not in ("crypto", "stocks")
            ]
            recent_xtb_trades = snap_latest.get("recent_trades", [])
            open_syms = {p["symbol"] for p in open_forex_latest}
            open_usd_biases = {
                b for b in (_usd_exposure_direction(p["symbol"], p["side"]) for p in open_forex_latest)
                if b is not None
            }
            open_forex_count = len(open_forex_latest)

            for best in opportunities:
                if best["side"] not in ("BUY", "SELL"):
                    continue
                sym = best["symbol"]
                inst = forex_market.MARKET_INSTRUMENTS.get(sym, {})
                cat = str(best.get("category") or inst.get("category") or "forex").lower()
                base_req = self.forex_min_score if cat == STRICT_FOREX_CATEGORY else self.min_score
                # Em Forex nunca relaxa o filtro sniper; nos demais ativos aplica postura adaptativa (Anti-Chop / Meta / Hunter)
                eff_delta = max(0.0, posture_delta) if cat == STRICT_FOREX_CATEGORY else posture_delta
                required_score = max(72.0 if self.min_score >= 75.0 else self.min_score, min(96.0, base_req + eff_delta))
                if float(best.get("score", 0.0)) < required_score:
                    continue
                eff_adx_floor = max(self.forex_min_adx if cat == STRICT_FOREX_CATEGORY else 0.0, posture_adx_floor)
                if eff_adx_floor > 0.0 and float(best.get("adx_14") or 0.0) < eff_adx_floor:
                    logger.info(
                        f"🛡️ [FOREX {posture_mode}] {sym} ignorado: ADX {best.get('adx_14', 0):.1f} < {eff_adx_floor:.0f} "
                        f"(proteção anti-lateralização / regime)."
                    )
                    continue
                if self._is_symbol_in_sl_cooldown(sym, recent_xtb_trades, now_dt_utc):
                    logger.info(f"🛡️ [FOREX IA COOLDOWN] {sym} em resfriamento pós-Stop Loss ({self.sl_cooldown_hours:.0f}h) — entrada ignorada.")
                    continue
                try:
                    upcoming_ev = self.db.get_upcoming_events(
                        sym, now_utc=now_dt_utc, hours_before=2.0, hours_after=0.5, min_impact="HIGH"
                    )
                    if upcoming_ev:
                        logger.info(
                            f"🛡️ [CALENDÁRIO EVENTOS] {sym} pausado: evento de alto impacto próximo ({upcoming_ev[0].get('title')})."
                        )
                        continue
                except Exception:
                    pass
                cand_usd_bias = _usd_exposure_direction(sym, best["side"])
                if self.block_correlated_usd and cand_usd_bias and cand_usd_bias in open_usd_biases:
                    logger.info(f"🛡️ [FOREX IA ANTI-CORRELAÇÃO] {sym} ({best['side']} -> {cand_usd_bias}) bloqueado: já há exposição ativa nessa direção do USD.")
                    continue

                decimals = int(inst.get("decimals", 5))
                atr_pct = _safe_float(best.get("atr_pct"), 0.003) or 0.003
                # TP/SL calibrados para Swing 4h–2d com R:R >= 1.85:1 (compatível com Fase 1 do Micro-Caixa)
                sl_pct = min(max(atr_pct * 1.3, 0.0055), 0.0220)
                tp_pct = min(max(atr_pct * 2.4, sl_pct * 1.85, 0.0102), 0.0450)

                try:
                    q = forex_market.fetch_forex_quote(sym)
                    ref_price = float((q.get("ask") if best["side"] == "BUY" else q.get("bid")) or q.get("price") or 0.0)
                    if not (ref_price > 0 and math.isfinite(ref_price)):
                        continue
                    if best["side"] == "BUY":
                        tp_price = round(ref_price * (1.0 + tp_pct), decimals)
                        sl_price = round(ref_price * (1.0 - sl_pct), decimals)
                    else:
                        tp_price = round(ref_price * (1.0 - tp_pct), decimals)
                        sl_price = round(ref_price * (1.0 + sl_pct), decimals)

                    base_lot = float(inst.get("default_lot", 0.05))
                    safe_lot = round(base_lot * (0.5 if atr_pct > 0.008 else 1.0), 3)
                    safe_lot = max(float(inst.get("min_lot", 0.01)), safe_lot)
                    eff_lev = min(self.leverage, int(inst.get("max_leverage", 30)))

                    # Dimensionamento sempre ancorado no saldo REAL disponível na Exness MT5 (Demo)
                    # + especificações reais do instrumento (`trade_contract_size`, `volume_min`) e moeda real (`USD` vs `USC`)
                    micro_blocked_reason: Optional[str] = None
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
                            micro_blocked_reason = (
                                f"Margem livre insuficiente na Exness DEMO "
                                f"(Livre: ${broker_free:.2f} | Equity: ${broker_eq:.2f})."
                            )
                        elif mbm_cfg.get("enabled"):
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
                            today_pnl = float(self.store.get_today_realized_pnl_usd(exclude_categories=("stocks",)))
                            sl_dist_pct = abs(ref_price - sl_price) / max(1e-9, ref_price)
                            tp_dist_pct = abs(tp_price - ref_price) / max(1e-9, ref_price)
                            sizing = mbm.compute_micro_order_sizing(
                                symbol=sym,
                                entry_price=ref_price,
                                sl_pct=sl_dist_pct,
                                tp_pct=tp_dist_pct,
                                current_equity_usd=eq_now,
                                today_pnl_usd=today_pnl,
                                mt5_spec=mt5_spec,
                                broker_currency=broker_currency,
                                free_margin_usd=min(broker_free, eq_now) if has_broker_snap else eq_now,
                                leverage=int(exness_snap.get("leverage") or 0) or eff_lev,
                                realized_balance_usd=(
                                    broker_bal
                                    if (has_broker_snap and int(exness_snap.get("open_positions_count") or 0) == 0)
                                    else None
                                ),
                            )
                            if not sizing.get("bypass"):
                                if sizing.get("allowed") and float(sizing.get("lots") or 0.0) > 0:
                                    safe_lot = float(sizing["lots"])
                                    eff_acc_type = str(sizing.get("account_type") or eff_acc_type)
                                    st_max = int(((sizing.get("plan") or {}).get("stage") or {}).get("max_positions") or 1)
                                    if use_full_bal and eq_now >= 100.0:
                                        st_max = max(st_max, min(self.max_open_forex_positions, 3))
                                    if open_forex_count >= st_max:
                                        micro_blocked_reason = f"Micro-Caixa limita a {st_max} posição(ões) simultânea(s) na fase atual."
                                else:
                                    micro_blocked_reason = str(sizing.get("reason") or "Bloqueado pela gestão de risco do Micro-Caixa.")
                    except Exception as mbm_err:
                        micro_blocked_reason = f"Falha ao validar risco/saldo na Exness para {sym}: {mbm_err}"
                        logger.warning(f"🛡️ [FOREX IA FAIL-CLOSED] {micro_blocked_reason}")

                    if micro_blocked_reason:
                        logger.info(f"🛡️ [FOREX IA MICRO] {sym} ignorado: {micro_blocked_reason}")
                        try:
                            from core.intelligence.counterfactual import CounterfactualLearningStore

                            CounterfactualLearningStore(self.db_path).record_blocked_signal(
                                symbol=sym,
                                timeframe=tf_op,
                                side=best["side"],
                                candle_ts_ms=int(now_dt_utc.timestamp() * 1000),
                                entry_price=ref_price,
                                sl_price=sl_price,
                                tp_price=tp_price,
                                block_source="FOREX_MICRO_GUARD",
                                block_reason=micro_blocked_reason,
                                score_or_prob=float(best.get("score") or 0.0) / 100.0,
                                macro_snapshot=macro_snapshot,
                            )
                        except Exception:
                            pass
                        continue

                    # Registra sinal pronto no Copiloto XTB SOMENTE após aprovado pelo risco/banca real
                    try:
                        self.copilot.record_signal(
                            symbol=sym,
                            side=best["side"],
                            score=best["score"],
                            entry_price=ref_price,
                            sl_price=sl_price,
                            tp_price=tp_price,
                            suggested_lots=safe_lot,
                            leverage=eff_lev,
                            reason=best.get("reason", "Confluência técnica + macro"),
                            notify_telegram=False,
                        )
                    except Exception as cop_err:
                        logger.debug(f"[COPILOTO XTB] Falha ao gravar sinal para {sym}: {cop_err}")

                    if open_forex_count < self.max_open_forex_positions and sym not in open_syms:
                        # A-14: Prefere cotação MT5 real quando roteando para Exness MT5 para SL/TP coerentes
                        exec_quote = q
                        try:
                            from core import mt5 as mt5_broker

                            route_demo, _ = mt5_broker.should_route_to_mt5(account_mode="demo")
                            if route_demo:
                                # Auditoria P1-5: verifica se o símbolo está aberto para negociação no MT5 (evita spam em domingo/feriado)
                                if hasattr(mt5_broker, "get_mt5_symbol_spec"):
                                    sym_spec = mt5_broker.get_mt5_symbol_spec(sym)
                                    if sym_spec and sym_spec.get("trade_mode") is not None and int(sym_spec["trade_mode"]) in (0, 3):
                                        logger.info(
                                            f"💱 [FOREX IA] {sym} com mercado fechado no MT5 (trade_mode={sym_spec['trade_mode']}) — aguardando sessão aberta."
                                        )
                                        continue
                                mt5_tick = mt5_broker.fetch_mt5_ticker(sym)
                                if mt5_tick and float(mt5_tick.get("price") or 0.0) > 0:
                                    exec_quote = mt5_tick
                                    mt5_ref = float((mt5_tick.get("ask") if best["side"] == "BUY" else mt5_tick.get("bid")) or mt5_tick.get("price") or 0.0)
                                    if mt5_ref > 0 and math.isfinite(mt5_ref):
                                        if best["side"] == "BUY":
                                            tp_price = round(mt5_ref * (1.0 + tp_pct), decimals)
                                            sl_price = round(mt5_ref * (1.0 - sl_pct), decimals)
                                        else:
                                            tp_price = round(mt5_ref * (1.0 - tp_pct), decimals)
                                            sl_price = round(mt5_ref * (1.0 + sl_pct), decimals)
                        except Exception:
                            pass
                        if bool(exec_quote.get("stale", False)):
                            logger.warning(f"💱 [FOREX IA] Cotação stale para {sym} — entrada abortada por segurança.")
                            continue
                        tradable_ok, tradable_reason = self._is_mt5_symbol_tradable_now(sym)
                        if not tradable_ok:
                            logger.info(f"💱 [FOREX IA] {tradable_reason} — aguardando sessão ativa.")
                            continue
                        try:
                            pos = self.store.open_position(
                                symbol=sym,
                                side=best["side"],
                                lots=safe_lot,
                                leverage=eff_lev,
                                sl_price=sl_price,
                                tp_price=tp_price,
                                quote_override=exec_quote,
                                route_mt5=True,
                                account="demo",
                                reject_if_symbol_open=True,
                                account_type=eff_acc_type,
                            )
                        except Exception as open_err:
                            logger.warning(f"💱 [FOREX IA] Falha ao abrir posição {sym}: {open_err}")
                            alerts.send_alert(
                                f"❌ Falha ao abrir operação Forex/XTB em {sym}: {open_err}",
                                level="TRADE_FAIL",
                            )
                            continue
                        open_forex_count += 1
                        open_syms.add(sym)
                        if cand_usd_bias:
                            open_usd_biases.add(cand_usd_bias)
                        try:
                            from core.error_learning import ErrorLearningStore

                            ErrorLearningStore(self.db_path).save_decision_snapshot(
                                symbol=sym,
                                timeframe=tf_op,
                                features_row=dict(best.get("features_snapshot") or {}),
                                macro_snapshot=macro_snapshot,
                                prob_up=float(best.get("ml_prob_up") or best.get("cross_prob_up") or 0.0),
                                extra={
                                    "side": pos["side"],
                                    "score": best.get("score"),
                                    "potential_score": best.get("potential_score"),
                                    "entry_price": pos["entry_price"],
                                },
                            )
                        except Exception:
                            pass
                        mt5_tag = f" | 🌐 MT5 #{pos['mt5_ticket']}" if int(pos.get("mt5_ticket") or 0) > 0 else ""
                        last_action = (
                            f"Ordem {pos['side']} {pos['lots']} lote(s) em {sym} @ {pos['entry_price']} "
                            f"(Score {best['score']:.0f}/100 | TP {pos.get('tp_price', tp_price)} | SL {pos.get('sl_price', sl_price)}){mt5_tag}"
                        )
                        logger.info(f"💱🚀 [FOREX IA ENTRADA] {last_action} | Motivos: {best['reason']}")
                        try:
                            alerts.send_alert(
                                (
                                    f"🚀 NOVA ENTRADA [{sym} • {pos['side']}]\n"
                                    f"Lotes: {pos['lots']} | Entrada: {pos['entry_price']} | Margem: ${float(pos.get('margin_usd') or 0.0):.2f}\n"
                                    f"SL: {pos.get('sl_price', sl_price)} | TP: {pos.get('tp_price', tp_price)}{mt5_tag}\n"
                                    f"Score IA: {best['score']:.0f}/100 | Cenário: {best.get('world_regime') or 'GLOBAL'}\n"
                                    f"Motivo: {best['reason']}"
                                ),
                                level="TRADE_ENTRY",
                            )
                        except Exception:
                            pass
                        break
                    else:
                        if last_action is None:
                            last_action = (
                                f"Oportunidade registrada {best['side']} em {sym} @ {ref_price} "
                                f"(Score {best['score']:.0f}/100 | TP {tp_price} | SL {sl_price})"
                            )
                    if open_forex_count >= self.max_open_forex_positions:
                        break
                except Exception as e:
                    logger.warning(f"💱 [FOREX IA] Não foi possível processar {sym}: {e}")

        self.last_scan_report = {
            "market_open": True,
            "status_message": open_msg,
            "open_forex_positions": open_forex_count,
            "posture": posture_info.get("mode", "BALANCED"),
            "posture_label": posture_info.get("label", ""),
            "regime": posture_info.get("regime"),
            "opportunities": opportunities[:7],
            "last_action": last_action,
        }
        return self.last_scan_report
