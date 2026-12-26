"""
Motor de Gestão de Micro-Caixa — Projeto Dobra (R$ 200 → R$ 400 • 2×)
=====================================================================
Protege bancas pequenas contra liquidação prematura e aplica juros compostos
em 4 fases progressivas até dobrar o capital (2×), com:
- Dimensionamento real por Risco até o Stop Loss (nunca arrisca a banca inteira em 1 trade)
- Escada de 4 Fases (Sobrevivência → Tração → Aceleração → Blindagem Final)
- Piso de Lucro Protegido (High-Water Floor) e Circuit Breaker Diário (-5%/-6%)
- Verificação de compatibilidade do lote mínimo (`volume_min`) por ativo
  (diferenciando conta Exness Standard USD vs Exness Standard Cent USC)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from core.database import TradingDatabase
from core.infra.utils import to_float as _safe_float
from core.logging_setup import DEFAULT_DB_PATH
from core.markets.catalog import MARKET_INSTRUMENTS

DEFAULT_USD_BRL_RATE = 5.70
DEFAULT_MICRO_INITIAL_BRL = 300.0  # Capital oficial padronizado (Demo e Real: R$ 300 → R$ 600)
DEFAULT_MICRO_CAPITAL_USD = round(DEFAULT_MICRO_INITIAL_BRL / DEFAULT_USD_BRL_RATE, 2)
DEFAULT_MICRO_TARGET_MULT = 2.0
DEFAULT_MICRO_ACCOUNT_TYPE = "cent"

# Escada progressiva de 4 fases para dobrar o capital com sobrevivência máxima
MICRO_STAGES: Tuple[Dict[str, Any], ...] = (
    {
        "stage": 1,
        "code": "SURVIVAL_BUILD",
        "name": "Fase 1 — Sobrevivência & Base",
        "min_progress": 0.0,
        "max_progress": 25.0,
        "risk_per_trade_pct": 2.5,
        "max_daily_loss_pct": 5.0,
        "max_positions": 1,
        "min_rr": 1.8,
        "min_score_bonus": 2.0,
        "floor_mult": 0.80,  # alerta crítico se cair -20%
        "summary": "Foco absoluto em sobrevivência: 1 posição por vez, risco 2,5%/trade e R:R >= 1.8:1.",
    },
    {
        "stage": 2,
        "code": "COMPOUND_TRACTION",
        "name": "Fase 2 — Tração & Juros Compostos",
        "min_progress": 25.0,
        "max_progress": 60.0,
        "risk_per_trade_pct": 3.0,
        "max_daily_loss_pct": 6.0,
        "max_positions": 1,
        "min_rr": 1.6,
        "min_score_bonus": 0.0,
        "floor_mult": 1.05,  # protege o capital inicial (+5% acima da base!)
        "summary": "Juros compostos ativos sobre o lucro acumulado, com piso de proteção acima do capital inicial.",
    },
    {
        "stage": 3,
        "code": "CONTROLLED_SCALE",
        "name": "Fase 3 — Aceleração Controlada",
        "min_progress": 60.0,
        "max_progress": 90.0,
        "risk_per_trade_pct": 2.5,
        "max_daily_loss_pct": 5.0,
        "max_positions": 2,
        "min_rr": 1.6,
        "min_score_bonus": 1.0,
        "floor_mult": 1.30,  # protege pelo menos +30% de lucro já conquistado
        "summary": "Até 2 ativos descorrelacionados mantendo risco controlado e piso elevado (+30%).",
    },
    {
        "stage": 4,
        "code": "FINAL_SHIELD",
        "name": "Fase 4 — Reta Final & Blindagem",
        "min_progress": 90.0,
        "max_progress": 100.0,
        "risk_per_trade_pct": 1.5,
        "max_daily_loss_pct": 3.5,
        "max_positions": 1,
        "min_rr": 1.7,
        "min_score_bonus": 4.0,
        "floor_mult": 1.65,  # blinda +65% enquanto fecha os últimos 10% para dobrar!
        "summary": "Blindagem de reta final: risco reduzido para 1,5% para cruzar os 2× sem tropeços.",
    },
)


def _safe_bool(val: Any, default: bool) -> bool:
    s = str(val if val is not None else "").strip().lower()
    if not s:
        return default
    return s in ("1", "true", "yes", "sim", "on")


def _live_usd_brl_rate(fallback: float = DEFAULT_USD_BRL_RATE) -> float:
    """Obtém cotação recente de USD/BRL do cache local (sem bloquear em rede)."""
    try:
        from core.markets.yahoo_feed import FOREX_QUOTE_CACHE

        hit, q = FOREX_QUOTE_CACHE.peek("USD/BRL")
        if hit and isinstance(q, dict):
            px = _safe_float(q.get("price"), 0.0)
            if 3.0 <= px <= 10.0:
                return round(px, 4)
    except Exception:
        pass
    return round(max(3.0, min(10.0, _safe_float(fallback, DEFAULT_USD_BRL_RATE))), 4)


class MicroBankrollManager:
    """
    Gerencia configuração persistente, estágio de dobra (2×), pisos de proteção,
    dimensionamento de risco e compatibilidade de ativos para Micro-Caixa (ex.: R$ 200 → R$ 400).
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH, account: str = "live"):
        self.db_path = db_path
        self.account = "demo" if str(account or "live").strip().lower() in ("demo", "paper", "testnet") else "live"
        self._prefix = "micro_demo_" if self.account == "demo" else "micro_"
        self.db = TradingDatabase(db_path=db_path)

    def _k(self, suffix: str) -> str:
        return f"{self._prefix}{suffix}"

    def has_persisted_config(self) -> bool:
        try:
            return self.db.get_account_setting(self._k("initial_brl"), "") != ""
        except Exception:
            return False

    def get_config(self) -> Dict[str, Any]:
        enabled = _safe_bool(self.db.get_account_setting(self._k("bankroll_enabled"), "1"), True)
        initial_brl = max(50.0, _safe_float(self.db.get_account_setting(self._k("initial_brl"), str(DEFAULT_MICRO_INITIAL_BRL)), DEFAULT_MICRO_INITIAL_BRL))
        origin_brl = max(50.0, _safe_float(self.db.get_account_setting(self._k("origin_brl"), str(initial_brl)), initial_brl))
        target_mult = max(1.2, min(10.0, _safe_float(self.db.get_account_setting(self._k("target_mult"), str(DEFAULT_MICRO_TARGET_MULT)), DEFAULT_MICRO_TARGET_MULT)))
        saved_rate = _safe_float(self.db.get_account_setting(self._k("usd_brl"), str(DEFAULT_USD_BRL_RATE)), DEFAULT_USD_BRL_RATE)
        usd_brl = _live_usd_brl_rate(fallback=saved_rate)
        acc_type = (self.db.get_account_setting(self._k("account_type"), DEFAULT_MICRO_ACCOUNT_TYPE) or DEFAULT_MICRO_ACCOUNT_TYPE).strip().lower()
        if acc_type not in ("standard", "cent"):
            acc_type = DEFAULT_MICRO_ACCOUNT_TYPE
        auto_advance = _safe_bool(self.db.get_account_setting(self._k("auto_advance_cycle"), "1"), True)
        lock_on_target = _safe_bool(self.db.get_account_setting(self._k("lock_on_target"), "0"), False)
        use_full_broker_balance = _safe_bool(self.db.get_account_setting(self._k("use_full_broker_balance"), "0"), False)
        max_single_risk_cap = max(2.0, min(10.0, _safe_float(self.db.get_account_setting(self._k("max_single_risk_pct"), "5.5"), 5.5)))
        cycles_done = max(0, int(_safe_float(self.db.get_account_setting(self._k("cycles_completed"), "0"), 0)))
        initial_usd = round(initial_brl / usd_brl, 2)
        target_brl = round(initial_brl * target_mult, 2)
        target_usd = round(initial_usd * target_mult, 2)
        high_water_usd = max(
            initial_usd,
            _safe_float(self.db.get_account_setting(self._k("high_water_usd"), str(initial_usd)), initial_usd),
        )
        ratchet_floor_usd = max(
            0.0,
            _safe_float(self.db.get_account_setting(self._k("ratchet_floor_usd"), "0.0"), 0.0),
        )
        return {
            "account": self.account,
            "enabled": enabled,
            "origin_brl": round(origin_brl, 2),
            "initial_brl": round(initial_brl, 2),
            "target_brl": target_brl,
            "target_multiplier": round(target_mult, 2),
            "usd_brl_rate": usd_brl,
            "initial_usd": initial_usd,
            "target_usd": target_usd,
            "account_type": acc_type,
            "auto_advance_cycle": auto_advance,
            "lock_on_target": lock_on_target,
            "use_full_broker_balance": use_full_broker_balance,
            "max_single_risk_cap_pct": round(max_single_risk_cap, 2),
            "high_water_usd": round(high_water_usd, 2),
            "ratchet_floor_usd": round(ratchet_floor_usd, 2),
            "cycles_completed": cycles_done,
        }

    def update_config(
        self,
        *,
        enabled: Optional[bool] = None,
        initial_brl: Optional[float] = None,
        target_multiplier: Optional[float] = None,
        account_type: Optional[str] = None,
        usd_brl_rate: Optional[float] = None,
        lock_on_target: Optional[bool] = None,
        auto_advance_cycle: Optional[bool] = None,
        use_full_broker_balance: Optional[bool] = None,
        reset_cycle: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.get_config()
        new_en = cfg["enabled"] if enabled is None else bool(enabled)
        new_brl = cfg["initial_brl"] if initial_brl is None else max(50.0, min(100_000.0, float(initial_brl)))
        new_mult = cfg["target_multiplier"] if target_multiplier is None else max(1.2, min(10.0, float(target_multiplier)))
        new_rate = cfg["usd_brl_rate"] if usd_brl_rate is None else max(3.0, min(10.0, float(usd_brl_rate)))
        new_type = cfg["account_type"] if account_type is None else str(account_type).strip().lower()
        if new_type not in ("standard", "cent"):
            new_type = "standard"
        new_lock = cfg["lock_on_target"] if lock_on_target is None else bool(lock_on_target)
        new_auto = cfg["auto_advance_cycle"] if auto_advance_cycle is None else bool(auto_advance_cycle)
        new_full = cfg["use_full_broker_balance"] if use_full_broker_balance is None else bool(use_full_broker_balance)
        if lock_on_target is True and auto_advance_cycle is None:
            new_auto = False

        self.db.set_account_setting(self._k("bankroll_enabled"), "1" if new_en else "0")
        self.db.set_account_setting(self._k("initial_brl"), f"{new_brl:.2f}")
        if initial_brl is not None and cfg["cycles_completed"] == 0:
            self.db.set_account_setting(self._k("origin_brl"), f"{new_brl:.2f}")
        self.db.set_account_setting(self._k("target_mult"), f"{new_mult:.2f}")
        self.db.set_account_setting(self._k("usd_brl"), f"{new_rate:.4f}")
        self.db.set_account_setting(self._k("account_type"), new_type)
        self.db.set_account_setting(self._k("lock_on_target"), "1" if new_lock else "0")
        self.db.set_account_setting(self._k("auto_advance_cycle"), "1" if new_auto else "0")
        self.db.set_account_setting(self._k("use_full_broker_balance"), "1" if new_full else "0")
        if reset_cycle:
            self.db.set_account_setting(self._k("origin_brl"), f"{new_brl:.2f}")
            self.db.set_account_setting(self._k("cycles_completed"), "0")
            self.db.set_account_setting(self._k("ratchet_floor_usd"), "0.00")
            self.db.set_account_setting(self._k("high_water_usd"), f"{round(new_brl / new_rate, 2):.2f}")
        return self.get_config()

    def _advance_to_next_cycle(self, cfg: Dict[str, Any], eq_usd: float) -> Dict[str, Any]:
        """
        Escada Infinita de Dobra (Anti-Estagnação): ao bater a meta (ex.: R$ 200 → R$ 400),
        sobe automaticamente para o próximo ciclo (R$ 400 → R$ 800 → R$ 1.600 ...),
        blinda 90% do patamar conquistado (Profit Ratchet) e concede XP na `AIGoalsStore`.
        """
        rate = float(cfg["usd_brl_rate"])
        mult = float(cfg["target_multiplier"])
        new_cycles = int(cfg["cycles_completed"]) + 1
        new_base_brl = round(eq_usd * rate, 2)
        new_target_brl = round(new_base_brl * mult, 2)
        new_ratchet_usd = max(float(cfg.get("ratchet_floor_usd", 0.0)), round(eq_usd * 0.90, 2))

        self.db.set_account_setting(self._k("cycles_completed"), str(new_cycles))
        self.db.set_account_setting(self._k("initial_brl"), f"{new_base_brl:.2f}")
        self.db.set_account_setting(self._k("ratchet_floor_usd"), f"{new_ratchet_usd:.2f}")
        self.db.set_account_setting(self._k("high_water_usd"), f"{eq_usd:.2f}")

        try:
            from core.intelligence.ai_goals import AIGoalsStore

            g_store = AIGoalsStore(db_path=self.db_path)
            g_store.award_xp(
                800,
                goal_code="compounding_cycles_done",
                note=(
                    f"Ciclo #{new_cycles} de dobra concluído (R$ {new_base_brl:.2f})! "
                    f"Nova meta imediata: R$ {new_target_brl:.2f} (Piso blindado: R$ {new_ratchet_usd * rate:.2f})"
                ),
            )
            g_store.evaluate_all_goals(auto_escalate=True)
        except Exception:
            pass

        try:
            import alerts

            alerts.send_alert(
                (
                    f"🚀 CICLO #{new_cycles} DE DOBRA CONCLUÍDO NO MICRO-CAIXA!\n"
                    f"• Capital conquistado: R$ {new_base_brl:.2f}\n"
                    f"• Nova meta automática (Ciclo #{new_cycles + 1}): R$ {new_target_brl:.2f}\n"
                    f"• Piso blindado (Ratchet 90%): R$ {new_ratchet_usd * rate:.2f}"
                ),
                level="GOAL_MILESTONE",
            )
        except Exception:
            pass

        return self.get_config()

    def _resolve_stage(self, progress_pct: float) -> Dict[str, Any]:
        if progress_pct >= 100.0:
            return {
                "stage": 5,
                "code": "TARGET_REACHED",
                "name": "🏆 Meta 2× Alcançada — Capital Dobrado!",
                "min_progress": 100.0,
                "max_progress": 100.0,
                "risk_per_trade_pct": 1.0,
                "max_daily_loss_pct": 2.0,
                "max_positions": 1,
                "min_rr": 2.0,
                "min_score_bonus": 6.0,
                "floor_mult": 1.90,
                "summary": "Capital dobrado! Saque o lucro ou inicie um novo ciclo de dobra com segurança.",
            }
        for st in MICRO_STAGES:
            if progress_pct < float(st["max_progress"]):
                return dict(st)
        return dict(MICRO_STAGES[-1])

    def evaluate_symbol_compatibility(
        self,
        symbol: str,
        *,
        entry_price: float,
        sl_pct: float,
        equity_usd: float,
        account_type: str = "standard",
        max_single_risk_cap_pct: float = 5.5,
        mt5_spec: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Verifica se o lote mínimo da corretora (`volume_min`) para `symbol` cabe no risco
        máximo permitido pela banca de Micro-Caixa (evita que 1 único Stop Loss quebre R$ 200!).
        Em conta `Exness Standard Cent`, 1 cent-lote equivale a 0,01 lote padrão (100× menor).
        """
        sym = (symbol or "").upper()
        inst = MARKET_INSTRUMENTS.get(sym, {})
        cs = float((mt5_spec or {}).get("trade_contract_size") or inst.get("contract_size") or 1.0)
        vol_min = float((mt5_spec or {}).get("volume_min") or inst.get("min_lot") or 0.01)
        vol_step = float((mt5_spec or {}).get("volume_step") or vol_min or 0.01)

        # Em conta Exness Standard Cent (USC), o valor real por lote é 1/100 do Standard USD
        cent_divisor = 100.0 if account_type == "cent" else 1.0
        base, _, quote = sym.partition("/")
        if quote in ("USD", "USDT"):
            notional_1_lot_usd = (cs * float(entry_price)) / cent_divisor
        elif base == "USD":
            notional_1_lot_usd = cs / cent_divisor
        else:
            notional_1_lot_usd = (cs * float(entry_price)) / cent_divisor

        min_lot_notional_usd = notional_1_lot_usd * vol_min
        min_lot_sl_loss_usd = min_lot_notional_usd * max(0.0005, float(sl_pct))
        min_lot_risk_pct = (min_lot_sl_loss_usd / max(0.01, float(equity_usd))) * 100.0
        compatible = min_lot_risk_pct <= float(max_single_risk_cap_pct)
        return {
            "symbol": sym,
            "compatible": compatible,
            "account_type": account_type,
            "volume_min": vol_min,
            "volume_step": vol_step,
            "notional_1_lot_usd": round(notional_1_lot_usd, 4),
            "min_lot_sl_loss_usd": round(min_lot_sl_loss_usd, 4),
            "min_lot_risk_pct": round(min_lot_risk_pct, 2),
            "max_allowed_risk_pct": round(float(max_single_risk_cap_pct), 2),
        }

    def get_plan_status(
        self,
        *,
        current_equity_usd: Optional[float] = None,
        today_pnl_usd: float = 0.0,
        consecutive_losses: int = 0,
        realized_balance_usd: Optional[float] = None,
        allow_cycle_advance: bool = True,
    ) -> Dict[str, Any]:
        """Retorna painel completo da Escada Infinita de Micro-Caixa (R$ 300 → R$ 600 → R$ 1.200 → ...)."""
        cfg = self.get_config()
        rate = cfg["usd_brl_rate"]
        using_initial = current_equity_usd is None or current_equity_usd <= 0
        eq_usd = cfg["initial_usd"] if using_initial else float(current_equity_usd)

        # Auto-Rollover Infinito: SÓ avança ciclo quando o SALDO REALIZADO (sem lucro flutuante de posições abertas)
        # atingir a meta do ciclo (2×). Nunca infla a base `initial_brl` por lucro flutuante!
        cycle_check_usd = (
            float(realized_balance_usd)
            if (realized_balance_usd is not None and float(realized_balance_usd) > 0)
            else eq_usd
        )
        cycle_advanced_now = False
        if allow_cycle_advance and not using_initial and cfg["auto_advance_cycle"]:
            rollover_guard = 0
            while cycle_check_usd >= cfg["target_usd"] and rollover_guard < 5:
                cfg = self._advance_to_next_cycle(cfg, cycle_check_usd)
                cycle_advanced_now = True
                rollover_guard += 1

        rate = cfg["usd_brl_rate"]
        init_usd = cfg["initial_usd"]
        target_usd = cfg["target_usd"]
        eq_brl = cfg["initial_brl"] if using_initial else round(eq_usd * rate, 2)

        hwm_ref_usd = cycle_check_usd if realized_balance_usd is not None else eq_usd
        hwm_usd = max(cfg["high_water_usd"], hwm_ref_usd)
        if allow_cycle_advance and hwm_usd > cfg["high_water_usd"] + 0.01:
            try:
                self.db.set_account_setting(self._k("high_water_usd"), f"{hwm_usd:.2f}")
            except Exception:
                pass

        gain_needed = max(0.01, target_usd - init_usd)
        progress_pct = round(max(0.0, min(100.0, ((eq_usd - init_usd) / gain_needed) * 100.0)), 1)
        stage_info = self._resolve_stage(progress_pct)

        # Drawdown Breaker: reduz risco pela metade se cair >12% do pico ou 2+ perdas seguidas
        dd_from_peak_pct = round(max(0.0, ((hwm_usd - eq_usd) / max(0.01, hwm_usd)) * 100.0), 2)
        stage_floor_usd = round(init_usd * float(stage_info["floor_mult"]), 2)
        ratchet_floor_usd = round(float(cfg.get("ratchet_floor_usd", 0.0)), 2)
        protected_floor_usd = round(max(stage_floor_usd, ratchet_floor_usd), 2)
        protected_floor_brl = round(protected_floor_usd * rate, 2)
        ratchet_floor_brl = round(ratchet_floor_usd * rate, 2)

        # Modo Recuperação de Piso (evita deadlock eterno por quedas leves/spread abaixo do piso):
        # queda leve abaixo do piso ativa escudo de 50% de risco em vez de congelar 100% das entradas;
        # bloqueio total só dispara em queda severa (>15% abaixo do piso na Demo, >8% na Conta Real).
        hard_floor_mult = 0.92 if self.account == "live" else 0.85
        hard_floor_usd = round(protected_floor_usd * hard_floor_mult, 2)
        below_soft_floor = bool(
            (stage_info["stage"] >= 2 or cfg["cycles_completed"] >= 1)
            and eq_usd <= protected_floor_usd
            and not using_initial
        )
        floor_recovery_mode = bool(below_soft_floor and eq_usd > hard_floor_usd)
        floor_breached = bool(below_soft_floor and eq_usd <= hard_floor_usd)

        drawdown_shield_active = (dd_from_peak_pct >= 12.0) or (consecutive_losses >= 2) or floor_recovery_mode
        eff_risk_pct = stage_info["risk_per_trade_pct"] * (0.5 if drawdown_shield_active else 1.0)
        eff_risk_pct = round(max(1.0, eff_risk_pct), 2)

        risk_usd = round(eq_usd * (eff_risk_pct / 100.0), 2)
        risk_brl = round(risk_usd * rate, 2)
        daily_loss_limit_usd = round(eq_usd * (stage_info["max_daily_loss_pct"] / 100.0), 2)
        daily_loss_limit_brl = round(daily_loss_limit_usd * rate, 2)

        daily_limit_hit = float(today_pnl_usd) <= -daily_loss_limit_usd
        target_reached = eq_usd >= target_usd
        locked_for_new_entries = bool(
            (target_reached and cfg["lock_on_target"] and not cfg["auto_advance_cycle"])
            or daily_limit_hit
            or floor_breached
        )

        # Escada dos próximos 4 ciclos de multiplicação (sem teto!)
        cycle_number = int(cfg["cycles_completed"]) + 1
        mult = float(cfg["target_multiplier"])
        milestones_ladder: List[Dict[str, Any]] = []
        step_base_brl = float(cfg["initial_brl"])
        for offset in range(4):
            step_target_brl = round(step_base_brl * mult, 2)
            milestones_ladder.append({
                "cycle": cycle_number + offset,
                "from_brl": round(step_base_brl, 2),
                "to_brl": step_target_brl,
                "active": offset == 0,
            })
            step_base_brl = step_target_brl

        next_cycle_target_brl = round(cfg["target_brl"] * mult, 2)
        cumulative_multiplier = round(eq_brl / max(1.0, float(cfg.get("origin_brl", cfg["initial_brl"]))), 2)

        # Estimativa realista de trades vencedores líquidos (com R:R da fase) até dobrar
        rem_usd = max(0.0, target_usd - eq_usd)
        expected_win_usd = max(0.10, risk_usd * float(stage_info["min_rr"]))
        est_net_wins = int(math.ceil(rem_usd / expected_win_usd)) if rem_usd > 0 else 0

        # Avalia compatibilidade dos principais ativos para a banca atual (Standard vs Cent)
        sample_prices = {
            "AAPL/USD": (230.0, 0.012),
            "GOOGL/USD": (185.0, 0.012),
            "TSLA/USD": (350.0, 0.018),
            "NVDA/USD": (140.0, 0.016),
            "PYPL/USD": (60.0, 0.014),
            "KO/USD": (63.0, 0.010),
            "INTC/USD": (24.0, 0.015),
            "DIS/USD": (110.0, 0.012),
            "XAU/USD": (2650.0, 0.008),
            "OIL/USD": (70.0, 0.012),
            "US500/USD": (6000.0, 0.008),
            "BTC/USDT": (90000.0, 0.012),
            "EUR/USD": (1.06, 0.004),
        }
        compatible_syms: List[str] = []
        blocked_syms: List[Dict[str, Any]] = []
        for sym, (px, sl_p) in sample_prices.items():
            chk = self.evaluate_symbol_compatibility(
                sym,
                entry_price=px,
                sl_pct=sl_p,
                equity_usd=eq_usd,
                account_type=cfg["account_type"],
                max_single_risk_cap_pct=cfg["max_single_risk_cap_pct"],
            )
            if chk["compatible"]:
                compatible_syms.append(sym)
            else:
                blocked_syms.append({
                    "symbol": sym,
                    "min_lot_risk_pct": chk["min_lot_risk_pct"],
                    "min_lot_sl_loss_usd": chk["min_lot_sl_loss_usd"],
                })

        if cfg["account_type"] == "standard" and eq_brl <= 500.0:
            broker_tip = (
                f"Dica Crítica para R$ {eq_brl:.0f}: use conta Exness Standard Cent (USC) — "
                f"seus R$ {eq_brl:.0f} viram ~{int(round(eq_usd * 100))} USC e liberam 100% dos ativos em micro-lotes com risco exato de 2,5%."
            )
        elif cfg["auto_advance_cycle"]:
            broker_tip = (
                f"Escada Infinita ativa (Ciclo #{cycle_number}): ao bater R$ {cfg['target_brl']:.2f}, "
                f"sobe automaticamente para R$ {next_cycle_target_brl:.2f} blindando 90% do lucro."
            )
        else:
            broker_tip = "Conta Cent ativa: granularidade 100× mais fina permite juros compostos exatos em todos os ativos."

        return {
            "config": cfg,
            "cycle_number": cycle_number,
            "cycles_completed": cfg["cycles_completed"],
            "cycle_advanced_now": cycle_advanced_now,
            "cumulative_multiplier": cumulative_multiplier,
            "current_equity_usd": round(eq_usd, 2),
            "current_equity_brl": eq_brl,
            "target_equity_usd": target_usd,
            "target_equity_brl": cfg["target_brl"],
            "next_cycle_target_brl": next_cycle_target_brl,
            "remaining_usd": round(rem_usd, 2),
            "remaining_brl": round(rem_usd * rate, 2),
            "progress_pct": progress_pct,
            "target_reached": target_reached,
            "stage": stage_info,
            "risk_per_trade_pct": eff_risk_pct,
            "risk_per_trade_usd": risk_usd,
            "risk_per_trade_brl": risk_brl,
            "daily_loss_limit_usd": daily_loss_limit_usd,
            "daily_loss_limit_brl": daily_loss_limit_brl,
            "daily_limit_hit": daily_limit_hit,
            "protected_floor_usd": protected_floor_usd,
            "protected_floor_brl": protected_floor_brl,
            "ratchet_floor_brl": ratchet_floor_brl,
            "floor_breached": floor_breached,
            "floor_recovery_mode": floor_recovery_mode,
            "drawdown_from_peak_pct": dd_from_peak_pct,
            "drawdown_shield_active": drawdown_shield_active,
            "locked_for_new_entries": locked_for_new_entries,
            "estimated_net_wins_to_double": est_net_wins,
            "milestones_ladder": milestones_ladder,
            "compatible_symbols": compatible_syms,
            "blocked_symbols_too_large": blocked_syms,
            "broker_tip": broker_tip,
        }

    def compute_micro_order_sizing(
        self,
        *,
        symbol: str,
        entry_price: float,
        sl_pct: float,
        tp_pct: float,
        current_equity_usd: float,
        today_pnl_usd: float = 0.0,
        consecutive_losses: int = 0,
        mt5_spec: Optional[Dict[str, Any]] = None,
        broker_currency: Optional[str] = None,
        free_margin_usd: Optional[float] = None,
        leverage: Optional[int] = None,
        max_margin_utilization: float = 0.35,
        realized_balance_usd: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Calcula o tamanho seguro da ordem para Micro-Caixa com validação rigorosa:
        1. Bloqueia se meta 2× já foi atingida (quando `lock_on_target=True`) ou stop diário atingido.
        2. Exige R:R mínimo da fase atual (ex.: 1.8:1 na Fase 1).
        3. Calcula lotes exatos pelo risco em USD até o SL e BLOQUEIA se o `volume_min`
           exceder o teto de risco ou 35% da margem livre disponível na conta.
        """
        plan = self.get_plan_status(
            current_equity_usd=current_equity_usd,
            today_pnl_usd=today_pnl_usd,
            consecutive_losses=consecutive_losses,
            realized_balance_usd=realized_balance_usd,
            allow_cycle_advance=realized_balance_usd is not None,
        )
        cfg = plan["config"]
        st = plan["stage"]

        if not cfg["enabled"]:
            return {"allowed": True, "bypass": True, "reason": "Micro-Caixa desativado"}

        if plan["target_reached"] and cfg["lock_on_target"] and not cfg["auto_advance_cycle"]:
            return {
                "allowed": False,
                "reason": (
                    f"🏆 Meta {cfg['target_multiplier']:.1f}× atingida (R$ {plan['current_equity_brl']:.2f} >= R$ {plan['target_equity_brl']:.2f})! "
                    f"Lucro blindado — saque ou ative o Auto-Rollover para o Ciclo #{plan['cycle_number'] + 1}."
                ),
                "plan": plan,
            }
        if plan["daily_limit_hit"]:
            return {
                "allowed": False,
                "reason": (
                    f"🛑 Limite diário do Micro-Caixa atingido "
                    f"(${today_pnl_usd:+.2f} <= -${plan['daily_loss_limit_usd']:.2f} / -R$ {plan['daily_loss_limit_brl']:.2f})."
                ),
                "plan": plan,
            }
        if plan["floor_breached"]:
            return {
                "allowed": False,
                "reason": (
                    f"🛡️ Piso blindado (Ciclo #{plan['cycle_number']} • {st['name']}) acionado "
                    f"(R$ {plan['current_equity_brl']:.2f} <= R$ {plan['protected_floor_brl']:.2f})."
                ),
                "plan": plan,
            }

        sl_f = max(0.0005, float(sl_pct))
        tp_f = max(0.0, float(tp_pct))
        rr = tp_f / sl_f
        min_rr = float(st["min_rr"])
        if rr + 1e-6 < min_rr:
            return {
                "allowed": False,
                "reason": f"R:R {rr:.2f}:1 abaixo do mínimo exigido na {st['name']} ({min_rr:.1f}:1).",
                "plan": plan,
            }

        # Moeda real informada pela corretora prevalece SEMPRE sobre a config local:
        # em conta USD Standard nunca pode aplicar divisor ÷100 de conta Cent!
        eff_account_type = cfg["account_type"]
        if broker_currency is not None and str(broker_currency).strip():
            cur_u = str(broker_currency).strip().upper()
            eff_account_type = "cent" if cur_u in ("USC", "USX", "CENT", "USCENT") else "standard"

        usable_free_usd = (
            float(free_margin_usd)
            if (free_margin_usd is not None and math.isfinite(float(free_margin_usd)))
            else float(current_equity_usd)
        )
        if usable_free_usd < 1.0:
            return {
                "allowed": False,
                "reason": (
                    f"🛡️ Margem livre insuficiente na conta (${usable_free_usd:.2f} < $1.00) "
                    f"para abrir nova posição em {symbol}."
                ),
                "plan": plan,
            }

        compat = self.evaluate_symbol_compatibility(
            symbol,
            entry_price=entry_price,
            sl_pct=sl_f,
            equity_usd=current_equity_usd,
            account_type=eff_account_type,
            max_single_risk_cap_pct=cfg["max_single_risk_cap_pct"],
            mt5_spec=mt5_spec,
        )
        if not compat["compatible"]:
            return {
                "allowed": False,
                "reason": (
                    f"🛡️ Ativo {symbol} bloqueado p/ Micro-Caixa ({eff_account_type.upper()}): "
                    f"lote mínimo ({compat['volume_min']}) arriscaria {compat['min_lot_risk_pct']:.1f}% da banca "
                    f"(${compat['min_lot_sl_loss_usd']:.2f} > teto {cfg['max_single_risk_cap_pct']:.1f}%). "
                    f"Use conta Exness Standard Cent ou ativo de menor nocional."
                ),
                "compatibility": compat,
                "plan": plan,
            }

        risk_usd = float(plan["risk_per_trade_usd"])
        notional_1_lot = float(compat["notional_1_lot_usd"])
        loss_per_lot = max(1e-6, notional_1_lot * sl_f)
        raw_lots = risk_usd / loss_per_lot
        step = float(compat["volume_step"])
        vol_min = float(compat["volume_min"])
        lots = math.floor((raw_lots + 1e-12) / step) * step
        lots = round(max(vol_min, lots), 4)

        # Trava dura de margem real frente ao saldo livre disponível na conta
        inst_meta = MARKET_INSTRUMENTS.get((symbol or "").upper(), {})
        eff_lev = max(1.0, float(leverage or inst_meta.get("max_leverage") or 20.0))
        max_margin_usd = max(0.50, usable_free_usd * max(0.10, min(0.85, float(max_margin_utilization))))
        margin_per_lot = notional_1_lot / eff_lev
        if margin_per_lot > 0 and (lots * margin_per_lot) > max_margin_usd:
            max_lots_by_margin = math.floor(((max_margin_usd / margin_per_lot) + 1e-12) / step) * step
            if max_lots_by_margin + 1e-12 < vol_min:
                min_lot_margin = round(vol_min * margin_per_lot, 2)
                return {
                    "allowed": False,
                    "reason": (
                        f"🛡️ Ativo {symbol} bloqueado p/ Micro-Caixa ({eff_account_type.upper()}): "
                        f"lote mínimo ({vol_min}) exigiria ${min_lot_margin:.2f} de margem "
                        f"(> teto ${max_margin_usd:.2f} / {int(max_margin_utilization * 100)}% do livre ${usable_free_usd:.2f})."
                    ),
                    "compatibility": compat,
                    "plan": plan,
                }
            lots = round(max(vol_min, max_lots_by_margin), 4)

        actual_risk_usd = round(lots * loss_per_lot, 2)
        actual_risk_pct = round((actual_risk_usd / max(0.01, current_equity_usd)) * 100.0, 2)
        if actual_risk_pct > float(cfg["max_single_risk_cap_pct"]) + 0.05:
            return {
                "allowed": False,
                "reason": (
                    f"🛡️ Risco calculado em {symbol} ({actual_risk_pct:.1f}% / ${actual_risk_usd:.2f}) "
                    f"excede o teto de {cfg['max_single_risk_cap_pct']:.1f}% da conta."
                ),
                "compatibility": compat,
                "plan": plan,
            }
        est_margin_usd = round(max(0.01, lots * margin_per_lot), 2)

        # Alocação equivalente em USD (para compatibilidade com `amount_usdt` do pipeline Live)
        alloc_usd = round(max(1.0, min(current_equity_usd * 0.45, lots * notional_1_lot)), 2)
        note = (
            f"Micro-Caixa {st['name']} ({plan['progress_pct']:.0f}% p/ 2× • {eff_account_type.upper()}) • "
            f"Risco ${actual_risk_usd:.2f} / R$ {actual_risk_usd * cfg['usd_brl_rate']:.2f} ({actual_risk_pct:.1f}%) • "
            f"Margem ~${est_margin_usd:.2f} • Lote {lots}"
        )
        return {
            "allowed": True,
            "lots": lots,
            "alloc_usd": alloc_usd,
            "risk_usd": actual_risk_usd,
            "risk_pct": actual_risk_pct,
            "estimated_margin_usd": est_margin_usd,
            "account_type": eff_account_type,
            "rr": round(rr, 2),
            "note": note,
            "compatibility": compat,
            "plan": plan,
        }
