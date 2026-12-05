"""
Motor de Metas, Objetivos, Adaptação de Regime & Evolução Infinita (FyNex Quant AI)
===================================================================================
Mantém a IA em evolução contínua (sem teto fixo):
1. Metas quantitativas progressivas (`ai_goals`) que sobem automaticamente de nível
   ao serem batidas (Lucro Diário, Lucro Semanal, Profit Factor ML, Consistência e Ciclos).
2. Detecção de regime de mercado em tempo real (`TRENDING_BULL`, `TRENDING_BEAR`,
   `SIDEWAYS_CHOP` / lateralização, `HIGH_VOLATILITY`, `TRANSITION`).
3. Detecção de Concept Drift (sequência de perdas / queda de assertividade) que dispara
   retreinamento adaptativo automático.
4. Postura motivacional disciplinada (`PROTECT_GAINS`, `HUNTER`, `ANTI_CHOP`, `RECOVERY`)
   que ajusta a seletividade sem jamais violar a gestão de risco.
"""

from __future__ import annotations

import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple

from core.infra.sqlite import SCHEMA_REGISTRY, ensure_wal_mode, sqlite_connection
from core.infra.utils import utc_now_str
from core.logging_setup import DEFAULT_DB_PATH, DEFAULT_MODELS_DIR

EVOLUTION_RANKS: Tuple[Tuple[int, str], ...] = (
    (0, "Observador Quant"),
    (300, "Analista de Fluxo"),
    (800, "Estrategista Multi-Fator"),
    (1600, "Caçador Multi-Ativos"),
    (3000, "Gestor Adaptativo"),
    (5000, "Mesa Quantitativa"),
    (8000, "Especialista Institucional"),
    (12000, "Mestre Evolutivo"),
)

DEFAULT_GOALS_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "code": "daily_profit_usd",
        "title": "Meta Diária de Lucro Realizado",
        "unit": "USD",
        "target_value": 25.0,
        "step_mult": 1.5,
        "xp_reward": 200,
        "description": "Bater a meta diária e escalar imediatamente para o próximo degrau sem estagnar.",
    },
    {
        "code": "weekly_profit_usd",
        "title": "Meta Semanal de Consistência",
        "unit": "USD",
        "target_value": 100.0,
        "step_mult": 1.6,
        "xp_reward": 400,
        "description": "Acumular lucro semanal crescente na mesa multi-ativos (últimos 7 dias).",
    },
    {
        "code": "monthly_profit_usd",
        "title": "Meta Mensal de Expansão (30d)",
        "unit": "USD",
        "target_value": 300.0,
        "step_mult": 1.6,
        "xp_reward": 600,
        "description": "Expandir o lucro líquido acumulado em 30 dias, sempre subindo o alvo ao bater.",
    },
    {
        "code": "equity_ath_growth_usd",
        "title": "Recorde Histórico de Lucro (ATH)",
        "unit": "USD",
        "target_value": 150.0,
        "step_mult": 1.4,
        "xp_reward": 500,
        "description": "Quebrar continuamente o recorde histórico de lucro acumulado (anti-platô).",
    },
    {
        "code": "compounding_cycles_done",
        "title": "Ciclos de Dobra Concluídos (2×→4×→8×)",
        "unit": "ciclos",
        "target_value": 1.0,
        "step_mult": 1.0,
        "xp_reward": 800,
        "description": "Completar ciclos sucessivos de dobra no Micro-Caixa com auto-rollover infinito.",
    },
    {
        "code": "model_pf_target",
        "title": "Qualidade dos Rankers Cross-Asset (PF)",
        "unit": "PF",
        "target_value": 1.50,
        "step_mult": 1.25,
        "xp_reward": 300,
        "description": "Elevar o Profit Factor fora da amostra dos modelos Cross-Asset 4h/1d.",
    },
    {
        "code": "win_rate_consistency",
        "title": "Assertividade Multi-Ativos (20 trades)",
        "unit": "%",
        "target_value": 45.0,
        "step_mult": 1.12,
        "xp_reward": 250,
        "description": "Elevar a taxa de acerto real nas últimas 20 operações fechadas.",
    },
    {
        "code": "evolution_cycles",
        "title": "Ciclos de Evolução Multi-Fase",
        "unit": "ciclos",
        "target_value": 10.0,
        "step_mult": 1.8,
        "xp_reward": 180,
        "description": "Executar ciclos contínuos de treino, descoberta de ativos e adaptação de regime.",
    },
)

TRAINING_CURRICULUM_PHASES: Tuple[Dict[str, str], ...] = (
    {
        "code": "MACRO_SYNC",
        "label": "Fase 1 — Coleta MT5 & Drivers Macro (US500, DXY, VIX, US10Y)",
        "focus": "Atualiza velas com spread real da Exness e drivers intermercado causais.",
    },
    {
        "code": "CROSS_MACRO_EVOLVE",
        "label": "Fase 2 — Evolução Cross-Asset Macro 4h (Ouro, Energia & Índices)",
        "focus": "Retreina CROSS/MACRO [4h] (Swing 4h–2d) em painel consolidado para tendências limpas.",
    },
    {
        "code": "CROSS_STOCKS_EVOLVE",
        "label": "Fase 3 — Evolução Cross-Asset Ações EUA 4h (16 papéis Exness)",
        "focus": "Retreina CROSS/STOCKS [4h] (Swing 4h–2d) em 46k+ velas com força relativa seccional.",
    },
    {
        "code": "LEADER_SPECIALIZATION",
        "label": "Fase 4 — Especialização de Líderes & Auditoria de Regime/Metas",
        "focus": "Retreina o próximo ativo líder em rotação e avalia metas, XP e concept drift.",
    },
    {
        "code": "OPPORTUNITY_DISCOVERY",
        "label": "Fase 5 — Descoberta Anti-Estagnação (Novos Líderes 4h/1d)",
        "focus": "Explora novos ativos fora do topo atual para quebrar platôs e descobrir novas fontes de lucro.",
    },
)

ROTATING_LEADER_SYMBOLS: Tuple[str, ...] = (
    "GOOGL/USD",
    "MA/USD",
    "TSLA/USD",
    "XAU/USD",
    "US100/USD",
    "OIL/USD",
    "NVDA/USD",
    "AAPL/USD",
    "US500/USD",
    "BTC/USDT",
)

EXPANSION_DISCOVERY_SYMBOLS: Tuple[str, ...] = (
    "MSFT/USD",
    "AMZN/USD",
    "META/USD",
    "V/USD",
    "JPM/USD",
    "NFLX/USD",
    "AMD/USD",
    "DIS/USD",
    "KO/USD",
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "ETH/USDT",
    "SOL/USDT",
)


def _rank_for_xp(xp: int) -> Tuple[int, str, int]:
    """Retorna `(infinite_level, rank_title, xp_next_level)` sem teto máximo."""
    xp_i = max(0, int(xp))
    # Nível progressivo infinito: cada nível exige 250 + 50*(lvl-1) XP
    level = 1
    acc = 0
    while True:
        need = 250 + (level - 1) * 75
        if xp_i < acc + need:
            xp_next = acc + need
            break
        acc += need
        level += 1
    title = EVOLUTION_RANKS[0][1]
    for threshold, name in EVOLUTION_RANKS:
        if xp_i >= threshold:
            title = name
    return level, title, xp_next


class AIGoalsStore:
    """Persistência e avaliação de metas progressivas, XP infinito e marcos da IA."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH, models_dir: str = DEFAULT_MODELS_DIR):
        self.db_path = db_path
        self.models_dir = models_dir
        SCHEMA_REGISTRY.ensure_initialized("ai_goals", self.db_path, self._init_tables)

    @contextmanager
    def _connect(self, *, write_immediate: bool = False) -> Iterator[sqlite3.Connection]:
        with sqlite_connection(
            self.db_path,
            timeout=15.0,
            configure_pragmas=False,
            write_immediate=write_immediate,
        ) as conn:
            yield conn

    def _init_tables(self) -> None:
        ensure_wal_mode(self.db_path)
        now_s = utc_now_str()
        with self._connect(write_immediate=True) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ai_goals (
                    code TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    unit TEXT NOT NULL DEFAULT 'USD',
                    tier INTEGER NOT NULL DEFAULT 1,
                    target_value REAL NOT NULL,
                    current_value REAL NOT NULL DEFAULT 0.0,
                    step_mult REAL NOT NULL DEFAULT 1.5,
                    xp_reward INTEGER NOT NULL DEFAULT 200,
                    completions INTEGER NOT NULL DEFAULT 0,
                    last_completed_at TEXT,
                    updated_at TEXT NOT NULL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ai_evolution_milestones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    goal_code TEXT NOT NULL,
                    tier_completed INTEGER NOT NULL,
                    achieved_value REAL NOT NULL,
                    target_value REAL NOT NULL,
                    xp_earned INTEGER NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ai_xp_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    total_xp INTEGER NOT NULL DEFAULT 0,
                    streak_days INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
            """)
            conn.execute(
                "INSERT OR IGNORE INTO ai_xp_state (id, total_xp, streak_days, updated_at) VALUES (1, 0, 0, ?)",
                (now_s,),
            )
            for g in DEFAULT_GOALS_CATALOG:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO ai_goals
                    (code, title, description, unit, tier, target_value, current_value, step_mult, xp_reward, completions, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?, 0.0, ?, ?, 0, ?)
                    """,
                    (
                        g["code"],
                        g["title"],
                        g["description"],
                        g["unit"],
                        float(g["target_value"]),
                        float(g["step_mult"]),
                        int(g["xp_reward"]),
                        now_s,
                    ),
                )
            conn.commit()

    def award_xp(self, amount: int, *, goal_code: str = "evolution_bonus", note: str = "") -> int:
        pts = max(0, int(amount))
        if pts <= 0:
            return self.get_total_xp()
        now_s = utc_now_str()
        with self._connect(write_immediate=True) as conn:
            conn.execute(
                "UPDATE ai_xp_state SET total_xp = total_xp + ?, updated_at = ? WHERE id = 1",
                (pts, now_s),
            )
            if note:
                conn.execute(
                    """
                    INSERT INTO ai_evolution_milestones
                    (goal_code, tier_completed, achieved_value, target_value, xp_earned, note, created_at)
                    VALUES (?, 0, ?, ?, ?, ?, ?)
                    """,
                    (goal_code, float(pts), float(pts), pts, note[:200], now_s),
                )
            row = conn.execute("SELECT total_xp FROM ai_xp_state WHERE id = 1").fetchone()
            conn.commit()
            return int(row["total_xp"]) if row else pts

    def get_total_xp(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT total_xp FROM ai_xp_state WHERE id = 1").fetchone()
            return int(row["total_xp"]) if row else 0

    def update_goal_target(self, code: str, target_value: float) -> Dict[str, Any]:
        val = float(target_value)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("Valor da meta deve ser positivo.")
        now_s = utc_now_str()
        with self._connect(write_immediate=True) as conn:
            cur = conn.execute(
                "UPDATE ai_goals SET target_value = ?, updated_at = ? WHERE code = ?",
                (round(val, 2), now_s, code.strip()),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Meta desconhecida: {code}")
            conn.commit()
        return self.evaluate_all_goals(auto_escalate=False)

    def add_custom_goal(
        self,
        *,
        code: str,
        title: str,
        target_value: float,
        unit: str = "USD",
        step_mult: float = 1.5,
        xp_reward: int = 300,
        description: str = "",
    ) -> Dict[str, Any]:
        """Cria ou atualiza uma nova meta progressiva personalizada que também sobe de nível automaticamente."""
        clean_code = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(code or "").strip().lower())
        clean_code = clean_code.strip("_")[:48]
        if len(clean_code) < 3:
            raise ValueError("Código da meta deve ter pelo menos 3 caracteres.")
        val = float(target_value)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("Valor-alvo da meta deve ser positivo.")
        mult = max(1.05, min(5.0, float(step_mult)))
        now_s = utc_now_str()
        with self._connect(write_immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO ai_goals
                (code, title, description, unit, tier, target_value, current_value, step_mult, xp_reward, completions, updated_at)
                VALUES (?, ?, ?, ?, 1, ?, 0.0, ?, ?, 0, ?)
                ON CONFLICT(code) DO UPDATE SET
                    title = excluded.title,
                    description = excluded.description,
                    unit = excluded.unit,
                    target_value = excluded.target_value,
                    step_mult = excluded.step_mult,
                    xp_reward = excluded.xp_reward,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_code,
                    str(title or clean_code).strip()[:80],
                    str(description or "Meta personalizada de crescimento contínuo.").strip()[:220],
                    str(unit or "USD").strip()[:16],
                    round(val, 2),
                    round(mult, 2),
                    max(50, min(5000, int(xp_reward))),
                    now_s,
                ),
            )
            conn.commit()
        return self.evaluate_all_goals(auto_escalate=False)

    def _collect_live_metrics(self, now_utc: Optional[datetime] = None) -> Dict[str, float]:
        dt_now = now_utc or datetime.now(timezone.utc)
        if dt_now.tzinfo is None:
            dt_now = dt_now.replace(tzinfo=timezone.utc)
        today_prefix = dt_now.strftime("%Y-%m-%d")
        week_cutoff = (dt_now - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
        month_cutoff = (dt_now - timedelta(days=30)).strftime("%Y-%m-%d %H:%M:%S")

        daily_pnl = 0.0
        weekly_pnl = 0.0
        monthly_pnl = 0.0
        cum_pnl_total = 0.0
        win_rate_20 = 0.0
        learning_cycles = 0.0
        best_cross_pf = 0.0
        compounding_cycles = 0.0

        with self._connect() as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "xtb_trades" in tables:
                r_day = conn.execute(
                    "SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM xtb_trades WHERE closed_at LIKE ?",
                    (f"{today_prefix}%",),
                ).fetchone()
                daily_pnl += float(r_day["s"] or 0.0) if r_day else 0.0

                r_wk = conn.execute(
                    "SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM xtb_trades WHERE closed_at >= ?",
                    (week_cutoff,),
                ).fetchone()
                weekly_pnl += float(r_wk["s"] or 0.0) if r_wk else 0.0

                r_mo = conn.execute(
                    "SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM xtb_trades WHERE closed_at >= ?",
                    (month_cutoff,),
                ).fetchone()
                monthly_pnl += float(r_mo["s"] or 0.0) if r_mo else 0.0

                r_all = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM xtb_trades").fetchone()
                cum_pnl_total += float(r_all["s"] or 0.0) if r_all else 0.0

                r20 = conn.execute(
                    "SELECT pnl_usd FROM xtb_trades ORDER BY id DESC LIMIT 20"
                ).fetchall()
                if r20:
                    wins = sum(1 for row in r20 if float(row["pnl_usd"] or 0.0) > 0.0)
                    win_rate_20 = (wins / len(r20)) * 100.0

            if "simulated_trades" in tables:
                r_sday = conn.execute(
                    "SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM simulated_trades WHERE exit_time LIKE ?",
                    (f"{today_prefix}%",),
                ).fetchone()
                daily_pnl += float(r_sday["s"] or 0.0) if r_sday else 0.0

                r_swk = conn.execute(
                    "SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM simulated_trades WHERE exit_time >= ?",
                    (week_cutoff,),
                ).fetchone()
                weekly_pnl += float(r_swk["s"] or 0.0) if r_swk else 0.0

                r_smo = conn.execute(
                    "SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM simulated_trades WHERE exit_time >= ?",
                    (month_cutoff,),
                ).fetchone()
                monthly_pnl += float(r_smo["s"] or 0.0) if r_smo else 0.0

                r_sall = conn.execute("SELECT COALESCE(SUM(pnl_usd), 0.0) AS s FROM simulated_trades").fetchone()
                cum_pnl_total += float(r_sall["s"] or 0.0) if r_sall else 0.0

            if "learning_history" in tables:
                r_lh = conn.execute("SELECT COUNT(*) AS n FROM learning_history").fetchone()
                learning_cycles = float(r_lh["n"] or 0) if r_lh else 0.0

            if "account_settings" in tables:
                r_mc = conn.execute(
                    "SELECT value FROM account_settings WHERE key = 'micro_cycles_completed'"
                ).fetchone()
                if r_mc and r_mc["value"] is not None:
                    try:
                        compounding_cycles = float(max(0, int(float(r_mc["value"]))))
                    except (TypeError, ValueError):
                        compounding_cycles = 0.0

            # Garante que o Recorde Histórico (ATH) nunca regride abaixo do maior valor já alcançado
            r_ath_prev = conn.execute(
                "SELECT current_value FROM ai_goals WHERE code = 'equity_ath_growth_usd'"
            ).fetchone()
            prev_ath = float(r_ath_prev["current_value"] or 0.0) if r_ath_prev else 0.0
            equity_ath = max(prev_ath, max(0.0, cum_pnl_total))

        try:
            from core.ml import CROSS_MACRO_SYMBOL, CROSS_STOCKS_SYMBOL, ModelPersistence

            storage = ModelPersistence(models_dir=self.models_dir)
            for sym in (CROSS_MACRO_SYMBOL, CROSS_STOCKS_SYMBOL):
                for tf in ("4h", "1d", "1h"):
                    meta = storage.load_metadata(sym, tf)
                    if meta and isinstance(meta.get("validation"), dict):
                        v = meta["validation"]
                        if int(v.get("buy_signals", 0) or 0) >= 3 and float(v.get("sim_pnl_pct", 0.0) or 0.0) > 0:
                            best_cross_pf = max(best_cross_pf, float(v.get("profit_factor", 0.0) or 0.0))
        except Exception:
            pass

        return {
            "daily_profit_usd": round(daily_pnl, 2),
            "weekly_profit_usd": round(weekly_pnl, 2),
            "monthly_profit_usd": round(monthly_pnl, 2),
            "equity_ath_growth_usd": round(equity_ath, 2),
            "compounding_cycles_done": round(compounding_cycles, 0),
            "model_pf_target": round(best_cross_pf, 2),
            "win_rate_consistency": round(win_rate_20, 1),
            "evolution_cycles": round(learning_cycles, 0),
        }

    def evaluate_all_goals(
        self,
        *,
        auto_escalate: bool = True,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Atualiza o progresso real de todas as metas; quando uma meta é batida e
        `auto_escalate=True`, concede XP, grava marco e eleva IMEDIATAMENTE a meta
        para o próximo nível (escada infinita anti-estagnação, sem travar no platô)!
        """
        metrics = self._collect_live_metrics(now_utc=now_utc)
        now_s = utc_now_str()
        newly_completed: List[Dict[str, Any]] = []

        with self._connect(write_immediate=True) as conn:
            # Garante que bancos pré-existentes recebam novas metas adicionadas ao catálogo
            for g_def in DEFAULT_GOALS_CATALOG:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO ai_goals
                    (code, title, description, unit, tier, target_value, current_value, step_mult, xp_reward, completions, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?, 0.0, ?, ?, 0, ?)
                    """,
                    (
                        g_def["code"],
                        g_def["title"],
                        g_def["description"],
                        g_def["unit"],
                        float(g_def["target_value"]),
                        float(g_def["step_mult"]),
                        int(g_def["xp_reward"]),
                        now_s,
                    ),
                )
            rows = [dict(r) for r in conn.execute("SELECT * FROM ai_goals ORDER BY code ASC").fetchall()]
            for g in rows:
                code = g["code"]
                cur_val = float(metrics.get(code, g["current_value"]))
                target_val = float(g["target_value"])
                tier = int(g["tier"])
                completions = int(g["completions"])
                xp_reward = int(g["xp_reward"])
                step_mult = max(1.05, float(g["step_mult"]))

                steps_escalated = 0
                max_steps_per_eval = 5
                while auto_escalate and cur_val >= target_val and target_val > 0.0 and steps_escalated < max_steps_per_eval:
                    earned = xp_reward + (tier - 1) * 50
                    old_target = target_val
                    new_tier = tier + 1
                    if code == "win_rate_consistency":
                        if target_val >= 85.0:
                            break
                        new_target = min(85.0, round(target_val + 4.0, 1))
                    elif code == "model_pf_target":
                        new_target = round(max(target_val + 0.45, target_val * 1.15), 2)
                    elif code == "compounding_cycles_done":
                        new_target = float(int(target_val) + 1)
                    elif code == "evolution_cycles":
                        new_target = float(int(round(max(cur_val + 10.0, target_val * step_mult))))
                    else:
                        new_target = round(target_val * step_mult, 2)

                    if new_target <= old_target:
                        break

                    tier = new_tier
                    target_val = new_target
                    completions += 1
                    steps_escalated += 1

                    conn.execute(
                        """
                        UPDATE ai_goals
                        SET current_value = ?, tier = ?, target_value = ?, completions = ?,
                            last_completed_at = ?, updated_at = ?
                        WHERE code = ?
                        """,
                        (cur_val, tier, target_val, completions, now_s, now_s, code),
                    )
                    conn.execute(
                        "UPDATE ai_xp_state SET total_xp = total_xp + ?, updated_at = ? WHERE id = 1",
                        (earned, now_s),
                    )
                    conn.execute(
                        """
                        INSERT INTO ai_evolution_milestones
                        (goal_code, tier_completed, achieved_value, target_value, xp_earned, note, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            code,
                            tier - 1,
                            cur_val,
                            old_target,
                            earned,
                            f"Meta '{g['title']}' (Nível {tier - 1}) batida ({cur_val} >= {old_target})! Novo alvo imediato: {target_val}",
                            now_s,
                        ),
                    )
                    newly_completed.append({
                        "code": code,
                        "title": g["title"],
                        "tier_completed": tier - 1,
                        "achieved_value": cur_val,
                        "old_target": old_target,
                        "new_target": target_val,
                        "xp_earned": earned,
                    })

                if steps_escalated == 0:
                    conn.execute(
                        "UPDATE ai_goals SET current_value = ?, updated_at = ? WHERE code = ?",
                        (cur_val, now_s, code),
                    )

            updated_goals = [dict(r) for r in conn.execute("SELECT * FROM ai_goals ORDER BY code ASC").fetchall()]
            xp_row = conn.execute("SELECT total_xp FROM ai_xp_state WHERE id = 1").fetchone()
            milestones = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM ai_evolution_milestones ORDER BY id DESC LIMIT 10"
                ).fetchall()
            ]
            conn.commit()

        total_xp = int(xp_row["total_xp"]) if xp_row else 0
        inf_level, rank_title, xp_next = _rank_for_xp(total_xp)

        enriched_goals: List[Dict[str, Any]] = []
        for g in updated_goals:
            tgt = float(g["target_value"]) or 1.0
            cur = float(g["current_value"])
            pct = round(max(0.0, min(100.0, (cur / tgt) * 100.0)), 1)
            enriched_goals.append({
                **g,
                "progress_pct": pct,
                "achieved": cur >= tgt,
            })

        return {
            "total_xp": total_xp,
            "infinite_level": inf_level,
            "rank_title": rank_title,
            "xp_next_level": xp_next,
            "goals": enriched_goals,
            "newly_completed": newly_completed,
            "recent_milestones": milestones,
            "live_metrics": metrics,
        }


def detect_market_regime(
    db_path: str = DEFAULT_DB_PATH,
    symbol: str = "US500/USD",
    timeframe: str = "4h",
) -> Dict[str, Any]:
    """
    Detecta o regime de mercado atual (`TRENDING_BULL`, `TRENDING_BEAR`,
    `SIDEWAYS_CHOP`, `HIGH_VOLATILITY`, `TRANSITION`) usando candles reais do SQLite.
    """
    from core.database import TradingDatabase
    from core.ml.features import build_features

    db = TradingDatabase(db_path=db_path)
    df = db.get_recent_candles(symbol, timeframe, limit=120)
    used_sym = symbol
    if df.empty or len(df) < 40:
        for fallback in ("XAU/USD", "BTC/USDT"):
            df = db.get_recent_candles(fallback, timeframe, limit=120)
            if not df.empty and len(df) >= 40:
                used_sym = fallback
                break
    if df.empty or len(df) < 40:
        return {
            "regime": "TRANSITION",
            "label": "⏳ Regime em Observação",
            "symbol": used_sym,
            "adx_14": 0.0,
            "bb_width": 0.0,
            "atr_pct": 0.0,
            "ema_trend_ratio": 0.0,
            "is_sideways": False,
        }

    feat_df, _ = build_features(df)
    if feat_df.empty:
        return {
            "regime": "TRANSITION",
            "label": "⏳ Regime em Observação",
            "symbol": used_sym,
            "adx_14": 0.0,
            "bb_width": 0.0,
            "atr_pct": 0.0,
            "ema_trend_ratio": 0.0,
            "is_sideways": False,
        }

    row = feat_df.iloc[-1]
    adx_pct = float(row.get("adx_14", 0.0) or 0.0) * 100.0
    bb_width = float(row.get("bb_width", 0.0) or 0.0)
    atr_pct = float(row.get("atr_pct", 0.0) or 0.0)
    ema_ratio = float(row.get("ema_trend_ratio", 0.0) or 0.0)

    if atr_pct >= 0.018:
        regime = "HIGH_VOLATILITY"
        label = "⚡ Alta Volatilidade / Choque"
    elif adx_pct < 19.0 and bb_width < 0.016:
        regime = "SIDEWAYS_CHOP"
        label = "🧱 Mercado Lateralizado (Chop)"
    elif adx_pct >= 24.0 and ema_ratio > 0.0005:
        regime = "TRENDING_BULL"
        label = "🚀 Tendência de Alta Limpa"
    elif adx_pct >= 24.0 and ema_ratio < -0.0005:
        regime = "TRENDING_BEAR"
        label = "📉 Tendência de Baixa Limpa"
    else:
        regime = "TRANSITION"
        label = "🔄 Transição de Regime"

    return {
        "regime": regime,
        "label": label,
        "symbol": used_sym,
        "adx_14": round(adx_pct, 1),
        "bb_width": round(bb_width, 5),
        "atr_pct": round(atr_pct, 5),
        "ema_trend_ratio": round(ema_ratio, 5),
        "is_sideways": regime == "SIDEWAYS_CHOP",
    }


def detect_concept_drift(db_path: str = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """
    Detecta Concept Drift (mudança de comportamento do mercado quebrando a estratégia recente)
    com base na sequência de perdas e taxa de acerto recente da mesa multi-ativo.
    """
    consec_losses = 0
    recent_total = 0
    recent_wins = 0
    recent_pnl = 0.0

    try:
        if os.path.exists(db_path):
            with sqlite_connection(db_path, timeout=10.0, configure_pragmas=False) as conn:
                has_xtb = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='xtb_trades'"
                ).fetchone()
                if has_xtb:
                    rows = conn.execute(
                        "SELECT pnl_usd FROM xtb_trades ORDER BY id DESC LIMIT 6"
                    ).fetchall()
                    recent_total = len(rows)
                    for idx, r in enumerate(rows):
                        p = float(r["pnl_usd"] or 0.0)
                        recent_pnl += p
                        if p > 0:
                            recent_wins += 1
                        if idx == consec_losses and p < 0:
                            consec_losses += 1
    except Exception:
        pass

    recent_wr = (recent_wins / recent_total * 100.0) if recent_total > 0 else 50.0
    reasons: List[str] = []
    if consec_losses >= 3:
        reasons.append(f"{consec_losses} perdas consecutivas")
    if recent_total >= 4 and recent_wr < 25.0 and recent_pnl < -40.0:
        reasons.append(f"acerto recente baixo ({recent_wr:.0f}% em {recent_total} trades)")
    if recent_pnl <= -120.0:
        reasons.append(f"drawdown recente (${recent_pnl:+.2f})")

    return {
        "drift_detected": bool(reasons),
        "consecutive_losses": consec_losses,
        "recent_trades": recent_total,
        "recent_win_rate_pct": round(recent_wr, 1),
        "recent_pnl_usd": round(recent_pnl, 2),
        "reasons": reasons,
    }


def detect_gain_stagnation(
    db_path: str = DEFAULT_DB_PATH,
    *,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Detecta estagnação / platô de ganhos (quando a IA não está em drawdown severo,
    mas ficou parada sem expandir lucros ou sem bater novas metas por vários ciclos/dias).
    """
    dt_now = now_utc or datetime.now(timezone.utc)
    if dt_now.tzinfo is None:
        dt_now = dt_now.replace(tzinfo=timezone.utc)

    recent_trades = 0
    recent_net_pnl = 0.0
    days_without_goal = 0.0
    total_completions = 0
    reasons: List[str] = []

    try:
        if os.path.exists(db_path):
            with sqlite_connection(db_path, timeout=10.0, configure_pragmas=False) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                if "xtb_trades" in tables:
                    rows = conn.execute(
                        "SELECT pnl_usd FROM xtb_trades ORDER BY id DESC LIMIT 8"
                    ).fetchall()
                    recent_trades = len(rows)
                    recent_net_pnl = sum(float(r["pnl_usd"] or 0.0) for r in rows)

                if "ai_goals" in tables:
                    r_sum = conn.execute(
                        "SELECT COALESCE(SUM(completions), 0) AS c, MAX(last_completed_at) AS last_c FROM ai_goals"
                    ).fetchone()
                    if r_sum:
                        total_completions = int(r_sum["c"] or 0)
                        last_c = str(r_sum["last_c"] or "").strip()
                        if last_c:
                            try:
                                dt_last = datetime.strptime(last_c[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                                days_without_goal = max(0.0, (dt_now - dt_last).total_seconds() / 86400.0)
                            except ValueError:
                                days_without_goal = 0.0
    except Exception:
        pass

    score = 0
    if recent_trades >= 6 and -25.0 <= recent_net_pnl <= 15.0:
        score += 55
        reasons.append(f"platô nos últimos {recent_trades} trades (${recent_net_pnl:+.2f})")
    if total_completions > 0 and days_without_goal >= 3.0:
        score += 45
        reasons.append(f"{days_without_goal:.1f} dias sem bater nova meta")
    elif total_completions == 0 and recent_trades >= 6 and recent_net_pnl <= 15.0:
        score += 35
        reasons.append("nenhuma meta escalada ainda após 6+ trades")

    stagnation_detected = score >= 50
    suggested_action = (
        "Acionar Fase 5 (Descoberta de Novos Líderes 4h/1d) e postura EXPANSION_PUSH em tendências limpas."
        if stagnation_detected
        else "Crescimento saudável — metas e evolução em ritmo ativo."
    )
    return {
        "stagnation_detected": stagnation_detected,
        "stagnation_score": min(100, score),
        "recent_trades": recent_trades,
        "recent_net_pnl_usd": round(recent_net_pnl, 2),
        "days_without_goal": round(days_without_goal, 1),
        "trigger_discovery_phase": stagnation_detected,
        "reasons": reasons,
        "suggested_action": suggested_action,
    }


def evaluate_goal_posture(
    db_path: str = DEFAULT_DB_PATH,
    *,
    models_dir: str = DEFAULT_MODELS_DIR,
    regime_symbol: str = "US500/USD",
    auto_escalate: bool = True,
) -> Dict[str, Any]:
    """
    Combina Metas Infinitas + Regime de Mercado + Concept Drift + Anti-Estagnação
    em uma postura operacional disciplinada (sempre buscando o próximo degrau com proteção).
    """
    store = AIGoalsStore(db_path=db_path, models_dir=models_dir)
    goals_state = store.evaluate_all_goals(auto_escalate=auto_escalate)
    regime = detect_market_regime(db_path=db_path, symbol=regime_symbol, timeframe="4h")
    drift = detect_concept_drift(db_path=db_path)
    stagnation = detect_gain_stagnation(db_path=db_path)

    daily_goal = next((g for g in goals_state["goals"] if g["code"] == "daily_profit_usd"), None)
    today_prefix = utc_now_str()[:10]
    daily_completed_today = bool(
        daily_goal and str(daily_goal.get("last_completed_at") or "").startswith(today_prefix)
    )
    daily_achieved = bool((daily_goal and daily_goal.get("achieved")) or daily_completed_today)
    in_clean_trend = regime["regime"] in ("TRENDING_BULL", "TRENDING_BEAR")

    if drift["drift_detected"]:
        mode = "RECOVERY"
        score_delta = 8.0
        min_adx_floor = 24.0
        label = "🔄 Recuperação & Readaptação — Exigindo Setup A+"
        reason = "; ".join(drift["reasons"])
    elif regime["regime"] == "SIDEWAYS_CHOP":
        mode = "ANTI_CHOP"
        score_delta = 6.0
        min_adx_floor = 24.0
        label = "🧱 Lateralização Detectada — Proteção Anti-Chop"
        reason = f"ADX={regime['adx_14']} e BB={regime['bb_width']*100:.2f}% em {regime['symbol']}"
    elif stagnation["stagnation_detected"] and in_clean_trend:
        mode = "EXPANSION_PUSH"
        score_delta = -2.5
        min_adx_floor = 21.0
        label = "🔥 Quebra de Platô — Buscando Novas Metas & Líderes"
        reason = "; ".join(stagnation["reasons"]) or f"Tendência limpa em {regime['symbol']}"
    elif daily_achieved and in_clean_trend:
        mode = "COMPOUND_MOMENTUM"
        score_delta = 1.0
        min_adx_floor = 21.0
        label = "🚀 Meta Batida — Buscando Próximo Nível (Lucro Blindado)"
        reason = (
            f"Lucro hoje ${goals_state['live_metrics']['daily_profit_usd']:+.2f} • "
            f"Novo alvo ativo: ${float(daily_goal['target_value']) if daily_goal else 37.5:.2f}"
        )
    elif daily_achieved:
        mode = "PROTECT_GAINS"
        score_delta = 4.0
        min_adx_floor = 22.0
        label = "🏆 Meta Diária Batida — Protegendo Lucro"
        reason = f"Lucro diário ${goals_state['live_metrics']['daily_profit_usd']:+.2f} atingiu a meta"
    elif in_clean_trend:
        mode = "HUNTER"
        score_delta = -2.0
        min_adx_floor = 20.0
        label = "🎯 Caçador Ativo — Buscando Meta em Tendência"
        reason = f"{regime['label']} ({regime['symbol']}) com meta diária em aberto"
    else:
        mode = "BALANCED"
        score_delta = 0.0
        min_adx_floor = 20.0
        label = "⚖️ Operação Equilibrada — Evolução Contínua"
        reason = regime["label"]

    return {
        "mode": mode,
        "label": label,
        "reason": reason,
        "score_delta": score_delta,
        "min_adx_floor": min_adx_floor,
        "trigger_drift_retrain": bool(drift["drift_detected"]),
        "trigger_discovery_phase": bool(stagnation["trigger_discovery_phase"]),
        "regime": regime,
        "drift": drift,
        "stagnation": stagnation,
        "goals_summary": {
            "total_xp": goals_state["total_xp"],
            "infinite_level": goals_state["infinite_level"],
            "rank_title": goals_state["rank_title"],
            "daily_profit_usd": goals_state["live_metrics"]["daily_profit_usd"],
            "daily_target_usd": float(daily_goal["target_value"]) if daily_goal else 25.0,
            "daily_achieved": daily_achieved,
        },
    }
