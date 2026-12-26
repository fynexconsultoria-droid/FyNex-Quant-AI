"""
Sincronização Unificada de Saldo Disponível na Exness MT5 (Demo & Real)
=======================================================================
Garante que tanto a Conta Demo quanto a Conta Real consultem continuamente
o saldo real disponível (`equity_usd`, `balance_usd`, `free_margin_usd`)
na corretora Exness MetaTrader 5, convertendo automaticamente moedas
(`USD`, `USC` Standard Cent ÷ 100, `BRL`, `EUR`, `GBP`) e calculando
todo o gerenciamento de risco e tamanho de ordem em cima do saldo real.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from core import mt5 as mt5_broker
from core.database import TradingDatabase
from core.infra.cache import TTLCache
from core.infra.utils import to_float as _safe_float
from core.logging_setup import DEFAULT_DB_PATH, logger

_EQUITY_CACHE: TTLCache[str, Dict[str, Any]] = TTLCache(max_size=8, default_ttl=15.0)
_CASHFLOW_SYNC_LAST_TS: Dict[str, float] = {}

_CENT_CURRENCIES = {"USC", "USX", "CENT", "USCENT"}


def normalize_account_kind(account: Optional[str]) -> str:
    acc = str(account or "demo").strip().lower()
    return "live" if acc in ("live", "real", "mt5_live") else "demo"


def _persist_exness_snapshot(db: TradingDatabase, acc: str, snap: Dict[str, Any]) -> None:
    try:
        prev_login = str(db.get_account_setting(f"exness_{acc}_login", "") or "").strip()
        new_login = str(snap.get("login") or "").strip()
        db.set_account_setting(f"exness_{acc}_equity_usd", f"{float(snap['equity_usd']):.4f}")
        db.set_account_setting(f"exness_{acc}_balance_usd", f"{float(snap['balance_usd']):.4f}")
        db.set_account_setting(f"exness_{acc}_free_margin_usd", f"{float(snap['free_margin_usd']):.4f}")
        db.set_account_setting(f"exness_{acc}_currency", str(snap.get("currency") or "USD"))
        db.set_account_setting(f"exness_{acc}_synced_at", str(snap.get("synced_at") or ""))
        if new_login:
            db.set_account_setting(f"exness_{acc}_login", new_login)
        if new_login and prev_login and new_login != prev_login:
            logger.info(
                f"🔄 [EXNESS ACCOUNT SWITCH] Conta {acc.upper()} trocada no MT5: "
                f"login {prev_login} → {new_login} (moeda={snap.get('currency', 'USD')}, "
                f"saldo=${float(snap['balance_usd']):.2f}). Sincronizando Mini-Caixa..."
            )
            try:
                from core.trading.micro_bankroll import MicroBankrollManager

                mbm = MicroBankrollManager(db_path=db.db_path, account=acc)
                detected_type = "cent" if snap.get("is_cent_account") else "standard"
                mbm.update_config(account_type=detected_type)
            except Exception:
                detected_type = "cent" if snap.get("is_cent_account") else "standard"
            try:
                import alerts

                alerts.send_alert(
                    (
                        f"🔄 NOVA CONTA EXNESS {acc.upper()} DETECTADA NO MT5\n"
                        f"Login: {prev_login} → {new_login}\n"
                        f"Moeda: {snap.get('currency', 'USD')} ({detected_type.upper()})\n"
                        f"Saldo Disponível: ${float(snap['balance_usd']):.2f} | Livre: ${float(snap['free_margin_usd']):.2f}\n"
                        f"Mini-Caixa sincronizado automaticamente."
                    ),
                    level="ACCOUNT_SWITCH",
                )
            except Exception:
                pass
    except Exception:
        pass


def _load_persisted_exness_snapshot(db: TradingDatabase, acc: str) -> Optional[Dict[str, Any]]:
    try:
        eq = _safe_float(db.get_account_setting(f"exness_{acc}_equity_usd", "0"), 0.0)
        bal = _safe_float(db.get_account_setting(f"exness_{acc}_balance_usd", "0"), 0.0)
        fm = _safe_float(db.get_account_setting(f"exness_{acc}_free_margin_usd", "0"), 0.0)
        cur = str(db.get_account_setting(f"exness_{acc}_currency", "USD") or "USD").strip().upper()
        synced_at = str(db.get_account_setting(f"exness_{acc}_synced_at", "") or "")
        if eq > 0 or bal > 0 or fm > 0:
            return {
                "account": acc,
                "connected": False,
                "live_synced": False,
                "source": "exness_cached_db",
                "currency": cur,
                "is_cent_account": cur in _CENT_CURRENCIES,
                "equity_usd": round(eq if eq > 0 else max(bal, fm), 2),
                "balance_usd": round(bal if bal > 0 else eq, 2),
                "free_margin_usd": round(fm if fm > 0 else (eq if eq > 0 else bal), 2),
                "synced_at": synced_at,
            }
    except Exception:
        pass
    return None


def is_cent_currency(currency: Optional[str]) -> bool:
    return str(currency or "").strip().upper() in _CENT_CURRENCIES


def resolve_broker_account_type(
    account: str = "demo",
    *,
    db_path: str = DEFAULT_DB_PATH,
    configured_type: str = "standard",
    equity_snapshot: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Determina o tipo real da conta na corretora (`cent` vs `standard`) a partir da moeda
    real informada pelo MT5 (`USC`/`USX`/`CENT` => `cent`; `USD`/`BRL`/`EUR` => `standard`).
    Nunca permite aplicar divisor de conta Cent (÷100) quando a corretora informa moeda `USD`.
    """
    snap = equity_snapshot if equity_snapshot is not None else fetch_exness_account_equity(account, db_path=db_path)
    source = str(snap.get("source") or "fallback_local")
    if source != "fallback_local" and snap.get("currency"):
        return "cent" if is_cent_currency(snap.get("currency")) else "standard"
    cfg = str(configured_type or "standard").strip().lower()
    return "cent" if cfg == "cent" else "standard"


def clear_exness_equity_cache() -> None:
    _EQUITY_CACHE.clear()


def invalidate_exness_account_cache(
    account: Optional[str] = None,
    *,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Limpa cache em memória e snapshot persistido no SQLite ao trocar de conta Exness."""
    _EQUITY_CACHE.clear()
    try:
        db = TradingDatabase(db_path=db_path)
        targets = (normalize_account_kind(account),) if account else ("demo", "live")
        with db._get_connection() as conn:
            for acc in targets:
                conn.execute("DELETE FROM account_settings WHERE key LIKE ?", (f"exness_{acc}_%",))
            conn.commit()
    except Exception:
        pass


def fetch_exness_account_equity(
    account: str = "demo",
    *,
    db_path: str = DEFAULT_DB_PATH,
    force_refresh: bool = False,
    ttl_seconds: float = 15.0,
    allow_live_mt5_in_pytest: bool = False,
) -> Dict[str, Any]:
    """
    Retorna o saldo disponível real na Exness MT5 para a conta especificada (`demo` ou `live`),
    sempre convertido para USD (`USC` ÷ 100). Nunca mistura saldo Demo na Real nem Real na Demo.
    """
    acc = normalize_account_kind(account)
    cache_key = f"{db_path}::{acc}"
    if not force_refresh:
        hit, cached = _EQUITY_CACHE.get(cache_key, ttl_seconds=ttl_seconds)
        if hit and cached is not None:
            return dict(cached)

    db = TradingDatabase(db_path=db_path)
    skip_mt5_ipc = bool(os.environ.get("PYTEST_CURRENT_TEST")) and not allow_live_mt5_in_pytest

    if not skip_mt5_ipc:
        try:
            cfg = mt5_broker.load_mt5_config()
            cfg_is_demo = bool(cfg.get("is_demo", True))
            cfg_matches = (acc == "demo" and cfg_is_demo) or (acc == "live" and not cfg_is_demo)
            if cfg.get("has_credentials") and cfg_matches:
                acct = mt5_broker.get_mt5_account_summary()
                if acct and acct.get("connected"):
                    term_type = str(acct.get("account_type") or ("DEMO" if cfg_is_demo else "REAL")).strip().upper()
                    term_matches = (acc == "demo" and term_type == "DEMO") or (acc == "live" and term_type == "REAL")
                    if term_matches:
                        cur = str(acct.get("currency") or "USD").strip().upper()
                        factor = mt5_broker.currency_to_usd_factor(cur)
                        if factor is not None and factor > 0:
                            eq_usd = acct.get("equity_usd")
                            bal_usd = acct.get("balance_usd")
                            fm_usd = acct.get("free_margin_usd")
                            if eq_usd is None:
                                eq_usd = _safe_float(acct.get("equity"), 0.0) * factor
                            if bal_usd is None:
                                bal_usd = _safe_float(acct.get("balance"), 0.0) * factor
                            if fm_usd is None:
                                fm_usd = _safe_float(acct.get("free_margin"), 0.0) * factor
                            eq_f = round(max(0.0, float(eq_usd)), 2)
                            bal_f = round(max(0.0, float(bal_usd)), 2)
                            fm_f = round(max(0.0, float(fm_usd)), 2)
                            if eq_f > 0 or bal_f > 0 or fm_f > 0:
                                snap = {
                                    "account": acc,
                                    "connected": True,
                                    "live_synced": True,
                                    "source": f"exness_mt5_{acc}",
                                    "currency": cur,
                                    "is_cent_account": cur in _CENT_CURRENCIES,
                                    "login": acct.get("login"),
                                    "server": acct.get("server") or cfg.get("server"),
                                    "leverage": acct.get("leverage"),
                                    "equity_raw": round(_safe_float(acct.get("equity"), 0.0), 2),
                                    "balance_raw": round(_safe_float(acct.get("balance"), 0.0), 2),
                                    "free_margin_raw": round(_safe_float(acct.get("free_margin"), 0.0), 2),
                                    "equity_usd": eq_f if eq_f > 0 else max(bal_f, fm_f),
                                    "balance_usd": bal_f if bal_f > 0 else eq_f,
                                    "free_margin_usd": fm_f,
                                    "open_positions_count": int(acct.get("open_positions_count") or 0),
                                    "synced_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                                    "checked_ts": time.time(),
                                }
                                _persist_exness_snapshot(db, acc, snap)
                                _EQUITY_CACHE.set(cache_key, snap)
                                # Sincroniza depósitos/saques da Exness MT5 (throttled a cada 120s)
                                now_sync_ts = time.time()
                                if (now_sync_ts - _CASHFLOW_SYNC_LAST_TS.get(cache_key, 0.0)) >= 120.0:
                                    _CASHFLOW_SYNC_LAST_TS[cache_key] = now_sync_ts
                                    try:
                                        from core.trading.cashflow_tracker import AccountCashflowTracker

                                        AccountCashflowTracker(db_path=db_path).sync_from_mt5(
                                            acc,
                                            current_equity_usd=snap["equity_usd"],
                                            login=str(snap.get("login") or ""),
                                        )
                                    except Exception as cf_err:
                                        logger.debug(f"[EXNESS CASHFLOW] Sync ignorado ({acc}): {cf_err}")
                                return dict(snap)
        except Exception as exc:
            logger.debug(f"[EXNESS EQUITY] Falha ao consultar saldo ao vivo ({acc}): {exc}")

    # Fallback seguro: último saldo sincronizado daquela conta salvo no SQLite
    cached_db = _load_persisted_exness_snapshot(db, acc)
    if cached_db is not None:
        _EQUITY_CACHE.set(cache_key, cached_db)
        return dict(cached_db)

    # Sem conexão MT5 e sem snapshot anterior da corretora
    empty_snap = {
        "account": acc,
        "connected": False,
        "live_synced": False,
        "source": "fallback_local",
        "currency": "USD",
        "is_cent_account": False,
        "equity_usd": None,
        "balance_usd": None,
        "free_margin_usd": None,
        "synced_at": "",
    }
    _EQUITY_CACHE.set(cache_key, empty_snap)
    return dict(empty_snap)


def compute_exness_dynamic_order_amount(
    *,
    account: str,
    symbol: str,
    entry_price: float,
    sl_pct: float,
    tp_pct: float,
    fallback_amount_usdt: float,
    db_path: str = DEFAULT_DB_PATH,
    today_pnl_usd: float = 0.0,
    consecutive_losses: int = 0,
    max_trade_amount_usdt: Optional[float] = None,
    max_margin_utilization: float = 0.85,
    risk_pct_default: float = 2.0,
    equity_snapshot: Optional[Dict[str, Any]] = None,
    mt5_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Calcula o valor dinâmico de entrada (`amount_usdt`) sempre baseado no saldo real
    disponível na Exness MT5 para a conta (`demo` ou `live`):
    - Se a conta estiver no regime Micro-Caixa (ex.: R$ 150–R$ 600), aplica o dimensionamento
      de risco preciso do `MicroBankrollManager` (2,5% risco até SL, piso blindado, R:R).
    - Se a banca na Exness for maior (ex.: Demo $10.000 ou Real escalada), calcula
      proporcionalmente ao saldo real (`risk_pct_default`% até o SL), sempre respeitando
      o teto de margem livre (`free_margin_usd * max_margin_utilization`).
    - Bloqueia novas entradas se a margem livre na Exness estiver esgotada (< $1.00).
    """
    acc = normalize_account_kind(account)
    snap = equity_snapshot if equity_snapshot is not None else fetch_exness_account_equity(acc, db_path=db_path)

    eq_usd = snap.get("equity_usd")
    fm_usd = snap.get("free_margin_usd")
    source = str(snap.get("source") or "fallback_local")

    # Sem saldo real sincronizado da Exness: usa fallback local seguro
    if eq_usd is None or float(eq_usd) <= 0:
        amt = max(1.0, float(fallback_amount_usdt))
        if max_trade_amount_usdt is not None:
            amt = min(amt, float(max_trade_amount_usdt))
        return {
            "allowed": True,
            "amount_usdt": round(amt, 2),
            "equity_usd": None,
            "free_margin_usd": None,
            "currency": "USD",
            "source": source,
            "note": f"Sem saldo MT5 ({acc.upper()}) sincronizado — usando caixa padrão ${amt:.2f}",
            "micro_plan_meta": None,
        }

    eq_val = float(eq_usd)
    free_val = float(fm_usd) if (fm_usd is not None and float(fm_usd) >= 0) else eq_val
    max_usable_margin = round(free_val * max(0.10, min(0.95, float(max_margin_utilization))), 2)

    if free_val < 1.0 or max_usable_margin < 1.0:
        return {
            "allowed": False,
            "reason": (
                f"Margem livre insuficiente na Exness {acc.upper()} "
                f"(Livre: ${free_val:.2f} | Equity: ${eq_val:.2f})."
            ),
            "amount_usdt": 0.0,
            "equity_usd": eq_val,
            "free_margin_usd": free_val,
            "currency": snap.get("currency", "USD"),
            "source": source,
            "note": "Bloqueado por margem livre insuficiente na Exness",
            "micro_plan_meta": None,
        }

    # 1. Tenta aplicar gestão de Micro-Caixa quando habilitada e compatível com a faixa de banca
    try:
        from core.trading.micro_bankroll import MicroBankrollManager

        mbm = MicroBankrollManager(db_path=db_path, account=acc)
        mb_cfg = mbm.get_config()
        # Sincronização bidirecional obrigatória com a moeda real da conta Exness (USC => cent, USD => standard)
        broker_currency = str(snap.get("currency") or "USD").strip().upper()
        if str(snap.get("source") or "fallback_local") != "fallback_local":
            detected_type = "cent" if snap.get("is_cent_account") else "standard"
            if mb_cfg.get("account_type") != detected_type:
                mbm.update_config(account_type=detected_type)
                mb_cfg = mbm.get_config()

        # Banca de trabalho do Micro-Caixa:
        # - Quando `use_full_broker_balance=True`, utiliza 100% do saldo real disponível na Exness
        #   (sem teto artificial de R$ 300 / $50), mantendo toda a gestão de risco por trade e limite diário.
        # - Quando `use_full_broker_balance=False`, mantém o teto do ciclo configurado (`cycle_cap_usd`).
        bal_val = float(snap.get("balance_usd") or eq_val)
        use_full_bal = bool(mb_cfg.get("use_full_broker_balance", False))
        effective_micro_eq = min(eq_val, bal_val) if use_full_bal else min(eq_val, free_val, bal_val)
        cycle_cap_usd = max(float(mb_cfg.get("initial_usd", 52.63)), float(mb_cfg.get("high_water_usd", mb_cfg.get("initial_usd", 52.63))))
        if mb_cfg.get("enabled") and (not use_full_bal) and effective_micro_eq > cycle_cap_usd:
            effective_micro_eq = cycle_cap_usd

        if mb_cfg.get("enabled") and effective_micro_eq <= max(150.0, float(mb_cfg.get("target_usd", 105.0)) * 1.5):
            mb_res = mbm.compute_micro_order_sizing(
                symbol=symbol,
                entry_price=entry_price,
                sl_pct=sl_pct,
                tp_pct=tp_pct,
                current_equity_usd=effective_micro_eq,
                today_pnl_usd=today_pnl_usd,
                consecutive_losses=consecutive_losses,
                mt5_spec=mt5_spec,
                broker_currency=broker_currency if str(snap.get("source") or "fallback_local") != "fallback_local" else None,
                free_margin_usd=min(free_val, effective_micro_eq),
                leverage=int(snap.get("leverage") or 0) or None,
                realized_balance_usd=bal_val if int(snap.get("open_positions_count") or 0) == 0 else None,
            )
            if not mb_res.get("allowed", False):
                return {
                    "allowed": False,
                    "reason": str(mb_res.get("reason") or "Bloqueado pelo Micro-Caixa"),
                    "amount_usdt": 0.0,
                    "equity_usd": eq_val,
                    "free_margin_usd": free_val,
                    "currency": snap.get("currency", "USD"),
                    "source": source,
                    "note": str(mb_res.get("reason") or ""),
                    "micro_plan_meta": None,
                }
            if not mb_res.get("bypass"):
                amt = min(float(mb_res["alloc_usd"]), max_usable_margin)
                if max_trade_amount_usdt is not None:
                    amt = min(amt, float(max_trade_amount_usdt))
                amt = round(max(1.0, amt), 2)
                plan = mb_res.get("plan") or {}
                return {
                    "allowed": True,
                    "amount_usdt": amt,
                    "equity_usd": eq_val,
                    "free_margin_usd": free_val,
                    "currency": snap.get("currency", "USD"),
                    "source": source,
                    "note": (
                        f"Exness {acc.upper()} ${eq_val:.2f} (Livre ${free_val:.2f}) • "
                        f"{mb_res.get('note') or f'Micro-Caixa ${amt:.2f}'}"
                    ),
                    "micro_plan_meta": {
                        "micro_lots": mb_res.get("lots"),
                        "micro_risk_usd": mb_res.get("risk_usd"),
                        "micro_risk_pct": mb_res.get("risk_pct"),
                        "micro_max_positions": int((plan.get("stage") or {}).get("max_positions") or 1),
                        "micro_stage": (plan.get("stage") or {}).get("name"),
                        "micro_progress_pct": plan.get("progress_pct"),
                    },
                }
    except Exception as exc:
        logger.debug(f"[EXNESS EQUITY] Fallback fora do Micro-Caixa: {exc}")

    # 2. Bancas maiores na Exness (Demo com saldo total ou Real escalada): risco proporcional ao saldo real disponível
    daily_loss_cap_usd = round(eq_val * 0.05, 2)
    if float(today_pnl_usd) <= -daily_loss_cap_usd and daily_loss_cap_usd > 0:
        return {
            "allowed": False,
            "reason": (
                f"Limite diário de perda atingido na Exness {acc.upper()} "
                f"(Hoje: ${today_pnl_usd:.2f} <= -${daily_loss_cap_usd:.2f}, 5% de ${eq_val:.2f})."
            ),
            "amount_usdt": 0.0,
            "equity_usd": eq_val,
            "free_margin_usd": free_val,
            "currency": snap.get("currency", "USD"),
            "source": source,
            "note": "Bloqueado por limite diário de perda (5%)",
            "micro_plan_meta": None,
        }
    eff_risk_pct = max(0.5, min(5.0, float(risk_pct_default)))
    if consecutive_losses >= 2:
        eff_risk_pct *= 0.5
    risk_usd = eq_val * (eff_risk_pct / 100.0)
    sl_eff = max(0.005, min(0.15, float(sl_pct or 0.015)))
    notional_from_risk = risk_usd / sl_eff
    # Cap conservador por operação (máximo 25% do equity por posição, respeitando margem livre)
    per_trade_cap = min(eq_val * 0.25, max_usable_margin)
    amt = min(notional_from_risk, per_trade_cap)
    if max_trade_amount_usdt is not None:
        amt = min(amt, float(max_trade_amount_usdt))
    amt = round(max(1.0, amt), 2)

    return {
        "allowed": True,
        "amount_usdt": amt,
        "equity_usd": eq_val,
        "free_margin_usd": free_val,
        "currency": snap.get("currency", "USD"),
        "source": source,
        "note": (
            f"Exness {acc.upper()} ${eq_val:.2f} (Livre ${free_val:.2f}) • "
            f"Risco {eff_risk_pct:.1f}% (${risk_usd:.2f}) → Ordem ${amt:.2f}"
        ),
        "micro_plan_meta": None,
    }
