"""
Motor de Aprendizado Experiencial Contínuo (FyNex Quant AI)
===========================================================
Fecha o ciclo real de aprendizado a cada operação encerrada (**GANHO** ou **PERDA**)
e a cada mudança no cenário global (**juros US10Y, bolsas globais, dólar DXY, VIX,
política monetária/fiscal/tarifária/regulatória, geopolítica e notícias**):

1. Registra cada episódio (`ai_experience_episodes`) com o snapshot completo do mundo.
2. Evolui continuamente os pesos dos 6 drivers globais (`ai_factor_weights`, EWMA
   limitado a `[0.50 .. 1.60]`) por categoria de ativo (`crypto`, `forex`, `commodities`,
   `indices`, `stocks`) conforme o acerto/erro real de cada driver.
3. Mantém memória Bayesiana por regime mundial (`ai_regime_memory`, prior Beta(2,2))
   ajustando `score_delta`, `confidence_adj` e `size_multiplier` nas próximas decisões.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

from core.infra.sqlite import SQLiteStoreBase, ensure_wal_mode
from core.infra.utils import finite_float as _sf
from core.infra.utils import utc_now_str
from core.logging_setup import DEFAULT_DB_PATH, logger
from core.markets.catalog import MARKET_INSTRUMENTS

GLOBAL_DRIVERS = (
    "rates_us10y",
    "equities_global",
    "dollar_dxy",
    "volatility_vix",
    "policy_geopolitics",
    "news_commodities",
)

DRIVER_LABELS: Dict[str, str] = {
    "rates_us10y": "Juros EUA (US10Y) & Fed",
    "equities_global": "Bolsas Globais (S&P/Nasdaq/DAX/Ibov)",
    "dollar_dxy": "Força do Dólar (DXY)",
    "volatility_vix": "Volatilidade & Medo (VIX)",
    "policy_geopolitics": "Política, Tarifas & Geopolítica",
    "news_commodities": "Notícias, Sentimento & Commodities",
}

MIN_FACTOR_WEIGHT = 0.50
MAX_FACTOR_WEIGHT = 1.60
LEARNING_RATE = 0.06


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _infer_category(symbol: str) -> str:
    sym = (symbol or "BTC/USDT").strip().upper()
    inst = MARKET_INSTRUMENTS.get(sym, {})
    cat = str(inst.get("category") or "").strip().lower()
    if cat:
        return cat
    return "crypto" if sym.endswith("/USDT") else "forex"


def classify_world_regime(macro_snapshot: Optional[Dict[str, Any]]) -> str:
    """Classifica o cenário mundial atual a partir de juros, bolsas, dólar, VIX e política/geopolítica."""
    if not macro_snapshot or not isinstance(macro_snapshot, dict):
        return "NEUTRAL_ROTATION"

    vix = _sf(macro_snapshot.get("vix_price"), 0.0) or 0.0
    us10y = _sf(macro_snapshot.get("us10y_change_pct"), 0.0) or 0.0
    dxy = _sf(macro_snapshot.get("dxy_change_pct"), 0.0) or 0.0
    sp500 = _sf(macro_snapshot.get("sp500_change_pct"), 0.0) or 0.0
    nasdaq = _sf(macro_snapshot.get("nasdaq_change_pct"), 0.0) or 0.0
    fed_bias = _sf(macro_snapshot.get("inflation_fed_bias"), 0.0) or 0.0
    fed_m = int(macro_snapshot.get("inflation_fed_mentions") or 0)
    trade_bias = _sf(macro_snapshot.get("trade_policy_bias"), 0.0) or 0.0
    trade_m = int(macro_snapshot.get("trade_policy_mentions") or 0)
    war_m = int(macro_snapshot.get("war_geopolitics_mentions") or 0)

    if vix >= 28.0:
        return "HIGH_VOL_PANIC"
    if war_m >= 3:
        return "GEOPOLITICAL_STRESS"
    if trade_m >= 2 and abs(trade_bias) >= 0.35:
        return "TRADE_POLICY_SHOCK"
    if us10y >= 1.5 or (fed_m >= 2 and fed_bias <= -0.35):
        return "RATES_SHOCK_HAWKISH"
    if dxy >= 0.65:
        return "DOLLAR_SQUEEZE"
    if (sp500 >= 0.50 or nasdaq >= 0.70) and (vix <= 20.0 or vix == 0.0):
        return "RISK_ON_EXPANSION"
    if sp500 <= -0.80 or nasdaq <= -1.00:
        return "RISK_OFF_SELLOFF"
    return "NEUTRAL_ROTATION"


def extract_driver_signals(
    symbol: str,
    macro_snapshot: Optional[Dict[str, Any]],
) -> Dict[str, float]:
    """
    Extrai o sinal direcional normalizado (`-1.0 .. +1.0`, onde positivo favorece COMPRA
    do ativo e negativo favorece VENDA) para cada um dos 6 drivers globais.
    """
    if not macro_snapshot or not isinstance(macro_snapshot, dict):
        return {k: 0.0 for k in GLOBAL_DRIVERS}

    sym = (symbol or "BTC/USDT").strip().upper()
    cat = _infer_category(sym)
    base, _, quote = sym.partition("/")

    dxy = _sf(macro_snapshot.get("dxy_change_pct"), 0.0) or 0.0
    us10y = _sf(macro_snapshot.get("us10y_change_pct"), 0.0) or 0.0
    sp500 = _sf(macro_snapshot.get("sp500_change_pct"), 0.0) or 0.0
    nasdaq = _sf(macro_snapshot.get("nasdaq_change_pct"), 0.0) or 0.0
    dax = _sf(macro_snapshot.get("dax_change_pct"), 0.0) or 0.0
    nikkei = _sf(macro_snapshot.get("nikkei_change_pct"), 0.0) or 0.0
    ibov = _sf(macro_snapshot.get("ibovespa_change_pct"), 0.0) or 0.0
    vix = _sf(macro_snapshot.get("vix_price"), 0.0) or 0.0
    gold = _sf(macro_snapshot.get("gold_change_pct"), 0.0) or 0.0
    oil = _sf(macro_snapshot.get("oil_change_pct"), 0.0) or 0.0
    copper = _sf(macro_snapshot.get("copper_change_pct"), 0.0) or 0.0
    news_score = _sf(macro_snapshot.get("news_sentiment_score"), 0.0) or 0.0

    fed_bias = _sf(macro_snapshot.get("inflation_fed_bias"), 0.0) or 0.0
    trade_bias = _sf(macro_snapshot.get("trade_policy_bias"), 0.0) or 0.0
    fiscal_bias = _sf(macro_snapshot.get("fiscal_politics_bias"), 0.0) or 0.0
    reg_bias = _sf(macro_snapshot.get("regulatory_policy_bias"), 0.0) or 0.0
    war_m = int(macro_snapshot.get("war_geopolitics_mentions") or 0)

    # Direção dos juros e dólar depende da natureza do par/ativo
    usd_is_base = (cat == "forex" and base == "USD")
    is_safe_haven = base in ("XAU", "XAG", "VIX")

    # 1. Juros US10Y
    if usd_is_base:
        sig_rates = _clamp(us10y / 2.5 - fed_bias * 0.4, -1.0, 1.0)
    else:
        sig_rates = _clamp(-us10y / 2.5 + fed_bias * 0.4, -1.0, 1.0)

    # 2. Bolsas Globais
    eq_avg = 0.45 * sp500 + 0.35 * nasdaq + 0.10 * dax + 0.05 * nikkei + 0.05 * ibov
    if base == "VIX":
        sig_eq = _clamp(-eq_avg / 1.5, -1.0, 1.0)
    elif usd_is_base:
        sig_eq = _clamp(-eq_avg / 2.0, -1.0, 1.0)
    else:
        sig_eq = _clamp(eq_avg / 1.5, -1.0, 1.0)

    # 3. Força do Dólar DXY
    if usd_is_base:
        sig_dxy = _clamp(dxy / 0.8, -1.0, 1.0)
    else:
        sig_dxy = _clamp(-dxy / 0.8, -1.0, 1.0)

    # 4. VIX / Volatilidade
    if vix <= 0.0:
        sig_vix = 0.0
    else:
        vix_stress = _clamp((20.0 - vix) / 12.0, -1.0, 0.5)
        sig_vix = -vix_stress if (is_safe_haven or usd_is_base) else vix_stress

    # 5. Política (Fed, Tarifas, Fiscal, Regulação) & Geopolítica
    war_pen = -min(1.0, war_m * 0.25)
    if is_safe_haven or base in ("OIL", "BRENT"):
        war_pen = min(1.0, war_m * 0.25)
    raw_pol = 0.35 * fed_bias + 0.30 * trade_bias + 0.20 * fiscal_bias + 0.15 * reg_bias + 0.40 * war_pen
    sig_pol = _clamp(-raw_pol if usd_is_base else raw_pol, -1.0, 1.0)

    # 6. Notícias & Commodities
    comm_pulse = 0.4 * copper + 0.3 * gold + 0.3 * oil
    sig_news = _clamp(0.65 * news_score + 0.35 * _clamp(comm_pulse / 2.5, -1.0, 1.0), -1.0, 1.0)

    return {
        "rates_us10y": round(sig_rates, 4),
        "equities_global": round(sig_eq, 4),
        "dollar_dxy": round(sig_dxy, 4),
        "volatility_vix": round(sig_vix, 4),
        "policy_geopolitics": round(sig_pol, 4),
        "news_commodities": round(sig_news, 4),
    }


class AdaptiveExperienceEngine(SQLiteStoreBase):
    """
    Memória adaptativa em circuito fechado: aprende com CADA ganho e CADA perda
    contextualizados pelo estado do mundo (juros, bolsas, dólar, VIX, política e notícias).
    """

    _schema_name = "adaptive_experience"
    _configure_pragmas = True

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        super().__init__(db_path=db_path)

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_experience_episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    category TEXT NOT NULL,
                    side TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    pnl_usd REAL NOT NULL,
                    pnl_pct REAL NOT NULL,
                    world_regime TEXT NOT NULL,
                    driver_signals_json TEXT NOT NULL,
                    macro_summary_json TEXT NOT NULL,
                    lesson_summary TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ai_exp_cat_regime
                ON ai_experience_episodes(category, world_regime, id DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_factor_weights (
                    category TEXT NOT NULL,
                    driver TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    aligned_wins INTEGER NOT NULL DEFAULT 0,
                    aligned_losses INTEGER NOT NULL DEFAULT 0,
                    against_wins INTEGER NOT NULL DEFAULT 0,
                    against_losses INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (category, driver)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_regime_memory (
                    category TEXT NOT NULL,
                    side TEXT NOT NULL,
                    world_regime TEXT NOT NULL,
                    wins INTEGER NOT NULL DEFAULT 0,
                    losses INTEGER NOT NULL DEFAULT 0,
                    total_pnl_usd REAL NOT NULL DEFAULT 0.0,
                    ewma_pnl_pct REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (category, side, world_regime)
                )
                """
            )

    def get_learned_weights(self, category: str) -> Dict[str, float]:
        """Retorna os pesos evoluídos dos 6 drivers globais para `category` (default 1.0)."""
        cat = (category or "crypto").strip().lower()
        weights = {d: 1.0 for d in GLOBAL_DRIVERS}
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT driver, weight FROM ai_factor_weights WHERE category = ?",
                    (cat,),
                ).fetchall()
            for r in rows:
                drv = str(r["driver"])
                if drv in weights:
                    w = float(r["weight"])
                    if math.isfinite(w):
                        weights[drv] = round(_clamp(w, MIN_FACTOR_WEIGHT, MAX_FACTOR_WEIGHT), 4)
        except Exception:
            pass
        return weights

    def record_trade_outcome(
        self,
        *,
        symbol: str,
        side: str,
        pnl_usd: float,
        pnl_pct: float,
        macro_snapshot: Optional[Dict[str, Any]] = None,
        reason: str = "",
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Processa o resultado de UMA operação encerrada (**GANHO** ou **PERDA**),
        atualiza pesos dos 6 drivers globais e a memória Bayesiana do regime mundial.
        """
        sym = (symbol or "BTC/USDT").strip().upper()
        cat = (category or _infer_category(sym)).strip().lower()
        side_u = "SELL" if str(side or "BUY").strip().upper() == "SELL" else "BUY"
        pnl_u = float(pnl_usd or 0.0)
        pnl_p = float(pnl_pct or 0.0)
        if not math.isfinite(pnl_u):
            pnl_u = 0.0
        if not math.isfinite(pnl_p):
            pnl_p = 0.0

        if pnl_u > 0.005:
            outcome = "WIN"
        elif pnl_u < -0.005:
            outcome = "LOSS"
        else:
            outcome = "BREAKEVEN"

        regime = classify_world_regime(macro_snapshot)
        signals = extract_driver_signals(sym, macro_snapshot)
        now_str = utc_now_str()

        # Magnitude limitada para 1 outlier não distorcer os pesos
        reward_mag = _clamp(abs(pnl_p) / 2.0, 0.35, 1.5)
        weight_updates: Dict[str, float] = {}
        active_driver_notes: List[str] = []

        with self._connect(write_immediate=True) as conn:
            # 1. Atualiza memória Bayesiana do regime global (WIN e LOSS)
            reg_row = conn.execute(
                "SELECT wins, losses, total_pnl_usd, ewma_pnl_pct FROM ai_regime_memory "
                "WHERE category = ? AND side = ? AND world_regime = ?",
                (cat, side_u, regime),
            ).fetchone()
            prev_w = int(reg_row["wins"]) if reg_row else 0
            prev_l = int(reg_row["losses"]) if reg_row else 0
            prev_tot = float(reg_row["total_pnl_usd"]) if reg_row else 0.0
            prev_ewma = float(reg_row["ewma_pnl_pct"]) if reg_row else 0.0
            new_w = prev_w + (1 if outcome == "WIN" else 0)
            new_l = prev_l + (1 if outcome == "LOSS" else 0)
            new_tot = round(prev_tot + pnl_u, 4)
            new_ewma = round((0.75 * prev_ewma + 0.25 * pnl_p) if reg_row else pnl_p, 4)

            conn.execute(
                """
                INSERT INTO ai_regime_memory
                    (category, side, world_regime, wins, losses, total_pnl_usd, ewma_pnl_pct, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(category, side, world_regime) DO UPDATE SET
                    wins = excluded.wins,
                    losses = excluded.losses,
                    total_pnl_usd = excluded.total_pnl_usd,
                    ewma_pnl_pct = excluded.ewma_pnl_pct,
                    updated_at = excluded.updated_at
                """,
                (cat, side_u, regime, new_w, new_l, new_tot, new_ewma, now_str),
            )

            # 2. Atualiza pesos adaptativos dos 6 drivers globais (Juros, Bolsas, DXY, VIX, Política, Notícias)
            for drv in GLOBAL_DRIVERS:
                sig = float(signals.get(drv, 0.0))
                if abs(sig) < 0.15 or outcome == "BREAKEVEN":
                    continue
                aligned = (sig > 0 and side_u == "BUY") or (sig < 0 and side_u == "SELL")
                frow = conn.execute(
                    "SELECT weight, aligned_wins, aligned_losses, against_wins, against_losses "
                    "FROM ai_factor_weights WHERE category = ? AND driver = ?",
                    (cat, drv),
                ).fetchone()
                cur_w = float(frow["weight"]) if frow else 1.0
                aw = int(frow["aligned_wins"]) if frow else 0
                al = int(frow["aligned_losses"]) if frow else 0
                gw = int(frow["against_wins"]) if frow else 0
                gl = int(frow["against_losses"]) if frow else 0

                step = LEARNING_RATE * reward_mag * min(1.0, abs(sig))
                if aligned and outcome == "WIN":
                    new_weight = cur_w + step
                    aw += 1
                    active_driver_notes.append(f"+{DRIVER_LABELS[drv]} confirmou ganho")
                elif aligned and outcome == "LOSS":
                    new_weight = cur_w - step
                    al += 1
                    active_driver_notes.append(f"-{DRIVER_LABELS[drv]} falhou na entrada")
                elif (not aligned) and outcome == "LOSS":
                    # Entrou contra o driver e perdeu -> fortalece o alerta desse driver!
                    new_weight = cur_w + (step * 0.85)
                    gl += 1
                    active_driver_notes.append(f"!Reforçado alerta de {DRIVER_LABELS[drv]}")
                else:
                    # Entrou contra o driver e ganhou -> reduz levemente rigidez excessiva
                    new_weight = cur_w - (step * 0.50)
                    gw += 1

                # Suave regularização em direção a 1.0 para evitar saturação eterna
                new_weight = 0.99 * new_weight + 0.01 * 1.0
                new_weight = round(_clamp(new_weight, MIN_FACTOR_WEIGHT, MAX_FACTOR_WEIGHT), 4)
                weight_updates[drv] = new_weight

                conn.execute(
                    """
                    INSERT INTO ai_factor_weights
                        (category, driver, weight, aligned_wins, aligned_losses, against_wins, against_losses, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(category, driver) DO UPDATE SET
                        weight = excluded.weight,
                        aligned_wins = excluded.aligned_wins,
                        aligned_losses = excluded.aligned_losses,
                        against_wins = excluded.against_wins,
                        against_losses = excluded.against_losses,
                        updated_at = excluded.updated_at
                    """,
                    (cat, drv, new_weight, aw, al, gw, gl, now_str),
                )

            # 3. Persiste o episódio completo com resumo explicável
            macro_compact = {}
            if isinstance(macro_snapshot, dict):
                for mk in (
                    "dxy_change_pct", "us10y_change_pct", "sp500_change_pct", "nasdaq_change_pct",
                    "vix_price", "gold_change_pct", "oil_change_pct", "macro_score",
                    "inflation_fed_bias", "trade_policy_bias", "fiscal_politics_bias",
                    "regulatory_policy_bias", "war_geopolitics_mentions", "news_sentiment_score",
                ):
                    if mk in macro_snapshot and macro_snapshot[mk] is not None:
                        macro_compact[mk] = macro_snapshot[mk]

            verb = "GANHO" if outcome == "WIN" else ("PERDA" if outcome == "LOSS" else "EMPATE")
            notes_txt = "; ".join(active_driver_notes[:3]) or f"Regime {regime} calibrado"
            lesson_summary = (
                f"[{verb}] {sym} {side_u} (${pnl_u:+.2f} / {pnl_p:+.2f}%) em {regime}"
                f"{f' ({reason})' if reason else ''} — {notes_txt}."
            )

            conn.execute(
                """
                INSERT INTO ai_experience_episodes
                    (created_at, symbol, category, side, outcome, pnl_usd, pnl_pct,
                     world_regime, driver_signals_json, macro_summary_json, lesson_summary)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_str, sym, cat, side_u, outcome, round(pnl_u, 2), round(pnl_p, 2),
                    regime, json.dumps(signals), json.dumps(macro_compact), lesson_summary,
                ),
            )
            # Retenção limpa de 2.000 episódios mais recentes
            conn.execute(
                """
                DELETE FROM ai_experience_episodes
                WHERE id NOT IN (SELECT id FROM ai_experience_episodes ORDER BY id DESC LIMIT 2000)
                """
            )

        logger.info(f"🧠 [APRENDIZADO CONTÍNUO] {lesson_summary}")
        return {
            "symbol": sym,
            "category": cat,
            "side": side_u,
            "outcome": outcome,
            "world_regime": regime,
            "weight_updates": weight_updates,
            "lesson_summary": lesson_summary,
        }

    def evaluate_contextual_edge(
        self,
        *,
        symbol: str,
        side: str,
        macro_snapshot: Optional[Dict[str, Any]] = None,
        category: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Consulta a memória adaptativa ANTES de abrir uma operação:
        - Retorna pesos aprendidos dos 6 drivers globais
        - Calcula vantagem Bayesiana do `(categoria, lado, regime_mundial)`
        - Produz ajustes prontos (`score_delta`, `confidence_adj`, `size_multiplier`)
          e explicações transparentes em português.
        """
        sym = (symbol or "BTC/USDT").strip().upper()
        cat = (category or _infer_category(sym)).strip().lower()
        side_u = "SELL" if str(side or "BUY").strip().upper() == "SELL" else "BUY"
        regime = classify_world_regime(macro_snapshot)
        weights = self.get_learned_weights(cat)
        signals = extract_driver_signals(sym, macro_snapshot)

        wins, losses, ewma_pnl_pct = 0, 0, 0.0
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT wins, losses, ewma_pnl_pct FROM ai_regime_memory "
                    "WHERE category = ? AND side = ? AND world_regime = ?",
                    (cat, side_u, regime),
                ).fetchone()
                if row:
                    wins = int(row["wins"] or 0)
                    losses = int(row["losses"] or 0)
                    ewma_pnl_pct = float(row["ewma_pnl_pct"] or 0.0)
        except Exception:
            pass

        n_trades = wins + losses
        # Prior Beta(2, 2) conservador: 1 único trade não distorce; vantagem emerge com amostra real
        bayes_wr = (wins + 2.0) / (n_trades + 4.0)
        reasons: List[str] = []

        # 1. Ajuste por histórico real no regime mundial atual
        regime_score_delta = 0.0
        conf_adj = 0.0
        size_mult = 1.0
        if n_trades >= 2:
            wr_edge = bayes_wr - 0.50  # [-0.50 .. +0.50]
            regime_score_delta = _clamp(wr_edge * 28.0 + _clamp(ewma_pnl_pct, -3.0, 3.0) * 1.2, -10.0, 8.0)
            if bayes_wr <= 0.36:
                conf_adj = 0.05
                size_mult = 0.70
                reasons.append(
                    f"Memória {regime}: {wins}W/{losses}L ({bayes_wr*100:.0f}% Bayes) — filtro mais rígido"
                )
            elif bayes_wr <= 0.44:
                conf_adj = 0.025
                size_mult = 0.85
                reasons.append(
                    f"Memória {regime}: cautela ({wins}W/{losses}L)"
                )
            elif bayes_wr >= 0.62 and ewma_pnl_pct > 0:
                conf_adj = -0.02
                size_mult = 1.12
                reasons.append(
                    f"Memória {regime}: edge comprovado ({wins}W/{losses}L, média {ewma_pnl_pct:+.2f}%)"
                )

        # 2. Ajuste incremental pelos pesos evoluídos dos drivers globais em relação ao baseline 1.0
        driver_delta = 0.0
        for drv in GLOBAL_DRIVERS:
            sig = float(signals.get(drv, 0.0))
            w = float(weights.get(drv, 1.0))
            if abs(sig) < 0.20 or abs(w - 1.0) < 0.04:
                continue
            dir_sign = 1.0 if side_u == "BUY" else -1.0
            aligned_sig = sig * dir_sign
            contrib = aligned_sig * (w - 1.0) * 6.0
            driver_delta += contrib
            if abs(contrib) >= 0.8:
                reasons.append(f"{DRIVER_LABELS[drv]} (peso {w:.2f}×)")

        total_score_delta = round(_clamp(regime_score_delta + driver_delta, -12.0, 10.0), 1)
        return {
            "symbol": sym,
            "category": cat,
            "side": side_u,
            "world_regime": regime,
            "regime_trades": n_trades,
            "regime_wins": wins,
            "regime_losses": losses,
            "bayesian_win_rate": round(bayes_wr, 4),
            "ewma_pnl_pct": round(ewma_pnl_pct, 3),
            "factor_weights": weights,
            "driver_signals": signals,
            "score_delta": total_score_delta,
            "confidence_adj": round(_clamp(conf_adj, -0.025, 0.06), 4),
            "size_multiplier": round(_clamp(size_mult, 0.65, 1.15), 3),
            "learned_reasons": reasons[:4],
        }

    def get_evolution_summary(self, limit_lessons: int = 12) -> Dict[str, Any]:
        """Resumo completo para o Dashboard / Auditoria da evolução experiencial da IA."""
        with self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN outcome = 'WIN' THEN 1 ELSE 0 END) AS wins,
                    SUM(CASE WHEN outcome = 'LOSS' THEN 1 ELSE 0 END) AS losses,
                    COALESCE(SUM(pnl_usd), 0.0) AS total_pnl_usd
                FROM ai_experience_episodes
                """
            ).fetchone()
            w_rows = conn.execute(
                "SELECT category, driver, weight, aligned_wins, aligned_losses, against_wins, against_losses, updated_at "
                "FROM ai_factor_weights ORDER BY category, weight DESC"
            ).fetchall()
            r_rows = conn.execute(
                "SELECT category, side, world_regime, wins, losses, total_pnl_usd, ewma_pnl_pct, updated_at "
                "FROM ai_regime_memory ORDER BY (wins + losses) DESC, total_pnl_usd DESC LIMIT 20"
            ).fetchall()
            ep_rows = conn.execute(
                "SELECT id, created_at, symbol, category, side, outcome, pnl_usd, pnl_pct, world_regime, lesson_summary "
                "FROM ai_experience_episodes ORDER BY id DESC LIMIT ?",
                (max(1, min(50, int(limit_lessons))),),
            ).fetchall()

        total = int(totals["total"] or 0) if totals else 0
        wins = int(totals["wins"] or 0) if totals else 0
        losses = int(totals["losses"] or 0) if totals else 0
        win_rate = round((wins / (wins + losses)) * 100.0, 1) if (wins + losses) > 0 else 0.0

        weights_by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for r in w_rows:
            cat = str(r["category"])
            weights_by_cat.setdefault(cat, []).append({
                "driver": str(r["driver"]),
                "label": DRIVER_LABELS.get(str(r["driver"]), str(r["driver"])),
                "weight": round(float(r["weight"]), 3),
                "aligned_wins": int(r["aligned_wins"]),
                "aligned_losses": int(r["aligned_losses"]),
                "against_wins": int(r["against_wins"]),
                "against_losses": int(r["against_losses"]),
                "updated_at": str(r["updated_at"]),
            })

        regimes = []
        for r in r_rows:
            rw, rl = int(r["wins"]), int(r["losses"])
            regimes.append({
                "category": str(r["category"]),
                "side": str(r["side"]),
                "world_regime": str(r["world_regime"]),
                "wins": rw,
                "losses": rl,
                "bayesian_win_rate_pct": round(((rw + 2.0) / (rw + rl + 4.0)) * 100.0, 1),
                "total_pnl_usd": round(float(r["total_pnl_usd"]), 2),
                "ewma_pnl_pct": round(float(r["ewma_pnl_pct"]), 2),
            })

        return {
            "total_episodes": total,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": win_rate,
            "total_pnl_usd": round(float(totals["total_pnl_usd"] or 0.0), 2) if totals else 0.0,
            "weights_by_category": weights_by_cat,
            "regime_memory": regimes,
            "recent_lessons": [dict(r) for r in ep_rows],
        }
