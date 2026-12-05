"""
Configuração de Credenciais e Mapeamento de Ativos MetaTrader 5 (FyNex Quant AI)
================================================================================
Gerencia credenciais MT5 no `.env` (Login, Senha, Servidor, Terminal opcional,
Demo/Real, Lote padrão) e traduz símbolos internos (`BTC/USDT`, `EUR/USD`,
`XAU/USD`, `US500/USD`) para o código exato da corretora conectada.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from core.infra.env_store import get_env_value, mask_secret, read_env_file, update_env_keys
from core.infra.utils import to_float
from core.logging_setup import BASE_DIR

ENV_PATH = os.path.join(BASE_DIR, ".env")
VALID_MT5_MODES = ("paper", "demo", "live")

_LOGIN_RE = re.compile(r"^[0-9]{4,20}$")
_SERVER_RE = re.compile(r"^[A-Za-z0-9._\-\s]{2,80}$")
_SUFFIX_RE = re.compile(r"^[A-Za-z0-9._\-]{0,16}$")

MT5_POPULAR_BROKERS: Tuple[Dict[str, str], ...] = (
    {"name": "Exness (Demo Grátis)", "server_hint": "Exness-MT5Trial", "note": "Ações EUA + Forex + Cripto 24/7 + Ouro + Índices"},
    {"name": "IC Markets (Demo Grátis)", "server_hint": "ICMarketsSC-Demo", "note": "Spreads raw + Forex + Cripto + Índices"},
    {"name": "Pepperstone (Demo Grátis)", "server_hint": "Pepperstone-Demo", "note": "Forex + Cripto + Commodities + Índices"},
    {"name": "XM Global (Demo Grátis)", "server_hint": "XMGlobal-MT5", "note": "Conta Demo ilimitada multi-ativos"},
    {"name": "Deriv (Demo Grátis)", "server_hint": "Deriv-Demo", "note": "Forex + Cripto + Commodities + Sintéticos"},
    {"name": "RoboForex (Demo Grátis)", "server_hint": "RoboForex-Demo", "note": "Forex + Cripto + Ações + Metais"},
)

# Candidatos de ticker em ordem de prioridade para as principais corretoras MT5 internacionais
MT5_SYMBOL_ALIASES: Dict[str, Tuple[str, ...]] = {
    # Criptomoedas (24/7 nas corretoras MT5)
    "BTC/USDT": ("BTCUSD", "BTCUSDT", "BTCUSDm", "BTCUSD.a", "BTC/USD"),
    "ETH/USDT": ("ETHUSD", "ETHUSDT", "ETHUSDm", "ETHUSD.a", "ETH/USD"),
    "SOL/USDT": ("SOLUSD", "SOLUSDT", "SOLUSDm", "SOL/USD"),
    "BNB/USDT": ("BNBUSD", "BNBUSDT", "BNBUSDm", "BNB/USD"),
    "XRP/USDT": ("XRPUSD", "XRPUSDT", "XRPUSDm", "XRP/USD"),
    # Forex (Pares de Moedas)
    "EUR/USD": ("EURUSD", "EURUSDm", "EURUSD.r", "EURUSD.a", "EURUSDpro"),
    "GBP/USD": ("GBPUSD", "GBPUSDm", "GBPUSD.r", "GBPUSD.a"),
    "USD/JPY": ("USDJPY", "USDJPYm", "USDJPY.r", "USDJPY.a"),
    "USD/BRL": ("USDBRL", "USDBRLm", "USDBRL.r"),
    "EUR/BRL": ("EURBRL", "EURBRLm"),
    "AUD/USD": ("AUDUSD", "AUDUSDm", "AUDUSD.r"),
    "USD/CHF": ("USDCHF", "USDCHFm", "USDCHF.r"),
    # Metais & Energia
    "XAU/USD": ("XAUUSD", "GOLD", "XAUUSDm", "XAUUSD.r", "GOLDm"),
    "XAG/USD": ("XAGUSD", "SILVER", "XAGUSDm", "XAGUSD.r"),
    "XPT/USD": ("XPTUSD", "PLATINUM", "XPTUSDm"),
    "COPPER/USD": ("COPPER", "XCUUSD", "COPPERm"),
    "OIL/USD": ("USOIL", "WTI", "XTIUSD", "USOILm", "CL"),
    "BRENT/USD": ("UKOIL", "BRENT", "XBRUSD", "UKOILm"),
    "NATGAS/USD": ("NATGAS", "XNGUSD", "NGAS"),
    # Índices Globais
    "US500/USD": ("US500", "SP500", "SPX500", "US500m", "US500.cash"),
    "US100/USD": ("US100", "USTEC", "NAS100", "NDX100", "USTECm", "US100.cash"),
    "US30/USD": ("US30", "DJ30", "WS30", "US30m", "US30.cash"),
    "DE40/USD": ("DE40", "GER40", "DAX40", "DE30", "DE40m"),
    "JP225/USD": ("JP225", "JPN225", "NIKKEI225", "JP225m"),
    # Ações EUA (CFDs Exness MT5)
    "AAPL/USD": ("AAPL", "AAPLm", "AAPL.a", "AAPL.US"),
    "NVDA/USD": ("NVDA", "NVDAm", "NVDA.a", "NVDA.US"),
    "MSFT/USD": ("MSFT", "MSFTm", "MSFT.a", "MSFT.US"),
    "AMZN/USD": ("AMZN", "AMZNm", "AMZN.a", "AMZN.US"),
    "GOOGL/USD": ("GOOGL", "GOOGLm", "GOOGL.a", "GOOGL.US"),
    "META/USD": ("META", "METAm", "META.a", "META.US"),
    "TSLA/USD": ("TSLA", "TSLAm", "TSLA.a", "TSLA.US"),
    "NFLX/USD": ("NFLX", "NFLXm", "NFLX.a", "NFLX.US"),
    "AMD/USD": ("AMD", "AMDm", "AMD.a", "AMD.US"),
    "JPM/USD": ("JPM", "JPMm", "JPM.a", "JPM.US"),
    "MA/USD": ("MA", "MAm", "MA.a", "MA.US"),
    "DIS/USD": ("DIS", "DISm", "DIS.a", "DIS.US"),
    "KO/USD": ("KO", "KOm", "KO.a", "KO.US"),
    "BA/USD": ("BA", "BAm", "BA.a", "BA.US"),
    "PYPL/USD": ("PYPL", "PYPLm", "PYPL.a", "PYPL.US"),
    "INTC/USD": ("INTC", "INTCm", "INTC.a", "INTC.US"),
}


def resolve_mt5_symbol(
    internal_symbol: str,
    available_symbols: Optional[Iterable[str]] = None,
    suffix: str = "",
) -> str:
    """
    Traduz um símbolo interno (`BTC/USDT`, `EUR/USD`, `XAU/USD`) para o ticker exato
    disponível na corretora MT5 conectada (incluindo detecção automática de sufixos).
    """
    key = (internal_symbol or "BTC/USDT").strip().upper()
    clean_suffix = (suffix or "").strip()
    candidates: List[str] = []
    aliases = MT5_SYMBOL_ALIASES.get(key, ())

    if clean_suffix:
        for base in aliases:
            if not base.endswith(clean_suffix):
                candidates.append(f"{base}{clean_suffix}")
    candidates.extend(aliases)

    compact = key.replace("/", "")
    if compact not in candidates:
        candidates.append(compact)
    if key.endswith("/USDT"):
        usd_ver = compact[:-1]  # BTCUSDT -> BTCUSD
        if usd_ver not in candidates:
            candidates.append(usd_ver)

    if available_symbols is None:
        return candidates[0] if candidates else compact

    avail_list = [str(s) for s in available_symbols if s]
    avail_upper = {s.upper(): s for s in avail_list}

    # 1. Match exato (case-insensitive)
    for cand in candidates:
        found = avail_upper.get(cand.upper())
        if found:
            return found

    # 2. Match por prefixo + sufixo estrito de corretora (ex.: EURUSDm, AAPL.a, US500.cash)
    # Usa aliases base (não pré-sufixados) para evitar falha quando symbol_suffix está preenchido.
    # Bloqueia colisões perigosas em tickers curtos de ações (ex.: MA -> MARA, BA -> BABA, KO -> KODK)
    base_prefix_cands = list(aliases[:4]) if aliases else candidates[:4]
    for cand in base_prefix_cands:
        cu = cand.upper()
        suf_pat = re.compile(rf"^{re.escape(cu)}(?:[._#-][A-Za-z0-9]{{1,5}}|[mcMC]|pro|PRO|raw|RAW|std|STD|cash|CASH)$")
        for sym in avail_list:
            if suf_pat.match(sym):
                return sym

    return candidates[0] if candidates else compact


_ALLOWED_MT5_EXES = frozenset({"terminal64.exe", "terminal.exe"})


def validate_mt5_terminal_path(path: str) -> str:
    """
    Valida o caminho opcional do executável MetaTrader 5 contra execução arbitrária de binários:
    - Rejeita caminhos UNC (\\host\\share), path traversal (..) e symlinks
    - Exige caminho absoluto local cujo arquivo final seja `terminal64.exe` ou `terminal.exe`.
    """
    clean = _validate_no_newlines((path or "").strip(), "Caminho do Terminal MT5")
    if not clean:
        return ""
    if clean.startswith("\\\\") or clean.startswith("//") or ".." in clean:
        raise ValueError("Caminho do Terminal MT5 inválido: caminhos de rede (UNC) ou '..' não são permitidos.")
    if not os.path.isabs(clean):
        raise ValueError("Caminho do Terminal MT5 deve ser um caminho absoluto local (ex.: C:\\Program Files\\MetaTrader 5\\terminal64.exe).")
    base = os.path.basename(clean).lower()
    if base not in _ALLOWED_MT5_EXES:
        raise ValueError("Caminho do Terminal MT5 inválido: o executável deve ser 'terminal64.exe' ou 'terminal.exe'.")
    if os.path.islink(clean):
        raise ValueError("Caminho do Terminal MT5 inválido: symlinks não são permitidos.")
    resolved = os.path.realpath(clean)
    if os.path.basename(resolved).lower() not in _ALLOWED_MT5_EXES:
        raise ValueError("Caminho real do Terminal MT5 inválido (possível symlink/junction).")
    return clean


_CTRL_OR_LINE_SEP_RE = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]")


def _validate_no_newlines(val: str, label: str) -> str:
    if _CTRL_OR_LINE_SEP_RE.search(val):
        raise ValueError(f"{label} inválido: quebras de linha ou caracteres de controle não são permitidos.")
    return val


def load_mt5_config(env_path: Optional[str] = None) -> Dict[str, Any]:
    """Carrega a configuração da corretora MetaTrader 5 do `.env`."""
    path = env_path or ENV_PATH
    env_data = read_env_file(path)

    broker_provider = get_env_value(env_data, "BROKER_PROVIDER", "mt5").lower()
    if broker_provider != "mt5":
        broker_provider = "mt5"

    login_raw = get_env_value(env_data, "MT5_LOGIN", "").strip()
    password = get_env_value(env_data, "MT5_PASSWORD", "")
    server = get_env_value(env_data, "MT5_SERVER", "").strip()
    terminal_path = get_env_value(env_data, "MT5_TERMINAL_PATH", "").strip()
    symbol_suffix = get_env_value(env_data, "MT5_SYMBOL_SUFFIX", "").strip()
    is_demo = get_env_value(env_data, "MT5_DEMO", "true").lower() in ("true", "1", "yes", "sim")

    raw_mode = get_env_value(env_data, "MT5_TRADING_MODE", get_env_value(env_data, "TRADING_MODE", "paper")).lower()
    if raw_mode == "testnet":
        raw_mode = "demo"
    if raw_mode not in VALID_MT5_MODES:
        raw_mode = "paper"

    default_lot = max(0.001, min(50.0, to_float(get_env_value(env_data, "MT5_DEFAULT_LOT", "0.01"), 0.01)))
    trade_amount_usd = to_float(get_env_value(env_data, "TRADE_AMOUNT_USDT", "50"), 50.0)
    max_trade_amount_raw = get_env_value(env_data, "MAX_TRADE_AMOUNT_USDT", "").strip()
    max_trade_amount_usd = (
        to_float(max_trade_amount_raw, trade_amount_usd * 2.0)
        if max_trade_amount_raw
        else max(trade_amount_usd * 2.0, 20.0)
    )
    max_daily_loss = to_float(get_env_value(env_data, "MAX_DAILY_LOSS_USDT", "20"), 20.0)
    max_trades_day = int(to_float(get_env_value(env_data, "MAX_TRADES_PER_DAY", "10"), 10.0))

    login_int = int(login_raw) if login_raw.isdigit() else 0
    has_credentials = bool(login_int > 0 and password and server)

    return {
        "broker_provider": broker_provider,
        "login": login_int,
        "login_str": str(login_int) if login_int > 0 else "",
        "password": password,
        "password_masked": mask_secret(password) if password else "",
        "server": server,
        "terminal_path": terminal_path,
        "symbol_suffix": symbol_suffix,
        "is_demo": is_demo,
        "trading_mode": raw_mode,
        "default_lot": round(default_lot, 4),
        "trade_amount_usd": trade_amount_usd,
        "max_trade_amount_usd": max_trade_amount_usd,
        "max_daily_loss_usd": max_daily_loss,
        "max_trades_per_day": max_trades_day,
        "has_credentials": has_credentials,
        "env_path": path,
    }


def save_mt5_config(
    *,
    login: str,
    password: str,
    server: str,
    is_demo: bool = True,
    trading_mode: str = "demo",
    default_lot: float = 0.01,
    terminal_path: str = "",
    symbol_suffix: str = "",
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Valida e salva credenciais da corretora MetaTrader 5 no `.env` atomicamente."""
    path = env_path or ENV_PATH
    current = load_mt5_config(env_path=path)

    login_clean = _validate_no_newlines((login or "").strip(), "Login MT5")
    if login_clean:
        if not _LOGIN_RE.match(login_clean):
            raise ValueError("Login MT5 inválido: informe apenas o número da conta (4 a 20 dígitos).")
        final_login = login_clean
    else:
        final_login = current["login_str"]

    pwd_clean = _validate_no_newlines((password or "").strip(), "Senha MT5")
    masked_current = current.get("password_masked") or ""
    is_masked_placeholder = bool(
        (masked_current and pwd_clean == masked_current)
        or (len(pwd_clean) >= 4 and set(pwd_clean) <= {"*", "•"})
    )
    if pwd_clean and not is_masked_placeholder:
        final_password = pwd_clean
    else:
        final_password = current["password"]

    srv_clean = _validate_no_newlines((server or "").strip(), "Servidor MT5")
    if srv_clean:
        if not _SERVER_RE.match(srv_clean):
            raise ValueError("Servidor MT5 inválido: use apenas letras, números, pontos, traços ou espaços.")
        final_server = srv_clean
    else:
        final_server = current["server"]

    term_clean = validate_mt5_terminal_path(terminal_path or "")
    suf_clean = _validate_no_newlines((symbol_suffix or "").strip(), "Sufixo de símbolo")
    if not _SUFFIX_RE.match(suf_clean):
        raise ValueError("Sufixo de símbolo inválido.")

    mode_clean = (trading_mode or "demo").strip().lower()
    if mode_clean == "testnet":
        mode_clean = "demo"
    if mode_clean not in VALID_MT5_MODES:
        mode_clean = "paper"

    final_demo = True if mode_clean == "demo" else (False if mode_clean == "live" else bool(is_demo))
    final_lot = max(0.001, min(50.0, round(to_float(default_lot, 0.01), 4)))
    lot_str = f"{final_lot:.2f}" if abs(final_lot * 100 - round(final_lot * 100)) < 1e-6 else f"{final_lot:.4f}".rstrip("0").rstrip(".")

    managed = {
        "BROKER_PROVIDER": "mt5",
        "MT5_LOGIN": final_login,
        "MT5_PASSWORD": final_password,
        "MT5_SERVER": final_server,
        "MT5_DEMO": "true" if final_demo else "false",
        "MT5_TRADING_MODE": mode_clean,
        "MT5_DEFAULT_LOT": lot_str,
        "MT5_TERMINAL_PATH": term_clean,
        "MT5_SYMBOL_SUFFIX": suf_clean,
    }
    update_env_keys(managed, path, sync_environ=(env_path is None))
    return load_mt5_config(env_path=path)
