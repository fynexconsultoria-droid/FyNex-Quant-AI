"""
Formatação Profissional de Mensagens Telegram (FyNex Quant AI)
==============================================================
Camada única de apresentação para TODAS as mensagens enviadas ao Telegram:
- `HtmlMessage`: marca uma string como HTML pronto (`parse_mode=HTML`).
- `legacy_to_html`: converte relatórios em texto simples para um "card" HTML
  elegante (cabeçalho em negrito, rótulos destacados, divisores e rodapé com horário).
- `render_alert`: card padronizado para alertas operacionais (entradas, saídas, riscos...).
- Helpers de apresentação: barras de progresso, status, dinheiro, percentuais e durações.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, List, Optional, Sequence, Tuple

BRAND = "FyNex Quant AI"
DIVIDER = "━━━━━━━━━━━━━━━━━━━━"
THIN_DIVIDER = "┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈"
TELEGRAM_MAX_LEN = 4096

LEVEL_ICONS = {
    "INFO": "ℹ️",
    "TRADE_ENTRY": "🚀",
    "TRADE_EXIT": "🏁",
    "TRADE_FAIL": "❌",
    "LIVE_APPROVAL": "🔐",
    "LIVE_EXECUTED": "💎",
    "DAILY_SUMMARY": "📊",
    "RISK_LIMIT": "🛑",
    "RISK_GUARD": "🛡️",
    "WORLD_REGIME": "🌍",
    "HIGH_IMPACT_EVENT": "⏰",
    "AI_LEARNING": "🧠",
    "ACCOUNT_SWITCH": "🔁",
    "CRITICAL": "🚨",
}


class HtmlMessage(str):
    """String já formatada em HTML do Telegram (enviada com `parse_mode=HTML`)."""

    __slots__ = ()


def esc(value: Any) -> str:
    """Escapa texto para HTML do Telegram (apenas `&`, `<`, `>`)."""
    return html.escape(str(value if value is not None else ""), quote=False)


_TAG_RE = re.compile(r"<[^>]+>")


def html_to_plain(text: Any) -> str:
    """Remove tags HTML e desfaz escapes (fallback para texto simples)."""
    return html.unescape(_TAG_RE.sub("", str(text or "")))


def brt_now() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("America/Sao_Paulo"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=-3)))


def brt_stamp(fmt: str = "%d/%m %H:%M") -> str:
    return brt_now().strftime(fmt)


def to_brt(dt_utc: Optional[datetime]) -> Optional[datetime]:
    if dt_utc is None:
        return None
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    return dt_utc.astimezone(brt_now().tzinfo)


def parse_utc(raw: Any) -> Optional[datetime]:
    """Converte `YYYY-MM-DD HH:MM:SS` (UTC, padrão do SQLite FyNex) em datetime aware."""
    s = str(raw or "").strip().replace("T", " ").replace(" UTC", "")
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s[:26], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def footer(extra: str = "") -> str:
    tail = f" · {esc(extra)}" if extra else ""
    return f"<i>🕒 {brt_stamp()} BRT · {BRAND}{tail}</i>"


def status_dot(ok: Optional[bool], warn: bool = False) -> str:
    if ok is None:
        return "⚪"
    if warn:
        return "🟡"
    return "🟢" if ok else "🔴"


def progress_bar(pct: float, width: int = 10, full: str = "█", empty: str = "░") -> str:
    try:
        p = max(0.0, min(100.0, float(pct)))
    except (TypeError, ValueError):
        p = 0.0
    filled = int(round(p / 100.0 * width))
    return full * filled + empty * (width - filled)


def mini_bar(pct: float, width: int = 6) -> str:
    return progress_bar(pct, width=width, full="▰", empty="▱")


def money(value: Any, *, signed: bool = False, decimals: int = 2, symbol: str = "$") -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    body = f"{symbol}{abs(v):,.{decimals}f}"
    if signed:
        return f"+{body}" if v > 0 else (f"-{body}" if v < 0 else body)
    return f"-{body}" if v < 0 else body


def pct(value: Any, *, signed: bool = True, decimals: int = 2) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{v:+.{decimals}f}%" if signed else f"{v:.{decimals}f}%"


def duration(seconds: Any) -> str:
    try:
        s = int(max(0, float(seconds)))
    except (TypeError, ValueError):
        return "—"
    d, rem = divmod(s, 86400)
    h, rem = divmod(rem, 3600)
    m, sec = divmod(rem, 60)
    if d:
        return f"{d}d {h}h"
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{sec:02d}s" if m < 10 else f"{m}m"
    return f"{sec}s"


def pnl_icon(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "⚪"
    return "🟢" if v > 0 else ("🔴" if v < 0 else "⚪")


def table(rows: Sequence[Tuple[str, str]], *, label_width: Optional[int] = None) -> str:
    """Bloco monoespaçado alinhado (`<pre>`) para tabelas chave/valor."""
    clean = [(str(k), str(v)) for k, v in rows if k is not None]
    if not clean:
        return ""
    lw = label_width or max(len(k) for k, _ in clean)
    lines = [f"{k.ljust(lw)}  {v}" for k, v in clean]
    return "<pre>" + esc("\n".join(lines)) + "</pre>"


def section(title: str, body_lines: Iterable[str]) -> str:
    body = "\n".join(line for line in body_lines if line is not None and line != "")
    return f"<b>{title}</b>\n{body}" if body else f"<b>{title}</b>"


def card(title: str, sections: Sequence[str], *, subtitle: str = "", footer_extra: str = "") -> HtmlMessage:
    parts: List[str] = [f"<b>{title}</b>"]
    if subtitle:
        parts.append(f"<i>{subtitle}</i>")
    parts.append(DIVIDER)
    body = "\n\n".join(s for s in sections if s)
    if body:
        parts.append(body)
    parts.append("")
    parts.append(footer(footer_extra))
    return HtmlMessage(fit_telegram("\n".join(parts)))


def fit_telegram(text: str, limit: int = TELEGRAM_MAX_LEN - 96) -> str:
    """Garante limite do Telegram sem quebrar tags HTML abertas (corta em quebra de linha)."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    nl = cut.rfind("\n")
    if nl > limit * 0.6:
        cut = cut[:nl]
    # Fecha blocos <pre>/<code>/<b>/<i> eventualmente abertos
    for tag in ("pre", "code", "b", "i"):
        if cut.count(f"<{tag}>") > cut.count(f"</{tag}>"):
            cut += f"</{tag}>"
    return cut + "\n<i>… (conteúdo resumido)</i>"


_SEGMENT_KV_RE = re.compile(r"^([^:<>\n]{2,38}?):\s+(.+)$")
_DIVIDER_CHARS = set("━─-=_┈ ")


def _fmt_segment(seg: str) -> str:
    s = seg.strip()
    m = _SEGMENT_KV_RE.match(s)
    if m and not m.group(1).strip().lower().startswith(("http", "www")):
        return f"<b>{esc(m.group(1).strip())}:</b> {esc(m.group(2).strip())}"
    return esc(s)


def legacy_to_html(text: Any, *, with_footer: bool = True, bold_header: bool = True) -> HtmlMessage:
    """
    Converte relatório em texto simples para card HTML profissional:
    - 1ª linha → título em negrito + divisor;
    - linhas `Rótulo: valor` (e segmentos separados por ` | `) → rótulo em negrito;
    - linhas terminadas em `:` → subtítulo de seção em negrito;
    - divisores textuais normalizados;
    - rodapé com horário BRT.
    """
    raw = str(text or "").strip("\n")
    if len(raw) > 3400:
        raw = raw[:3400].rsplit("\n", 1)[0] + "\n…"
    lines = raw.splitlines()
    out: List[str] = []
    header_done = not bold_header

    for idx, original in enumerate(lines):
        line = original.rstrip()
        stripped = line.strip()
        if not stripped:
            if out and out[-1] != "":
                out.append("")
            continue

        if not header_done:
            out.append(f"<b>{esc(stripped)}</b>")
            header_done = True
            nxt = next((ln.strip() for ln in lines[idx + 1:] if ln.strip()), "")
            if not (nxt and set(nxt) <= _DIVIDER_CHARS):
                out.append(DIVIDER)
            continue

        if set(stripped) <= _DIVIDER_CHARS and len(stripped) >= 3:
            out.append(DIVIDER)
            continue

        if stripped.endswith(":") and len(stripped) <= 52 and " | " not in stripped:
            out.append(f"<b>{esc(stripped)}</b>")
            continue

        lead_len = len(line) - len(line.lstrip())
        indent = line[:lead_len]
        body = stripped
        bullet = ""
        for b in ("• ", "- ", "▪ ", "▸ "):
            if body.startswith(b):
                bullet, body = "• ", body[len(b):]
                break
        segs = [s for s in body.split(" | ")]
        conv = " · ".join(_fmt_segment(s) for s in segs) if len(segs) > 1 else _fmt_segment(body)
        out.append(f"{esc(indent)}{bullet}{conv}")

    while out and out[-1] == "":
        out.pop()
    if with_footer:
        out.append("")
        out.append(footer())
    return HtmlMessage(fit_telegram("\n".join(out)))


def ensure_html(text: Any) -> HtmlMessage:
    return text if isinstance(text, HtmlMessage) else legacy_to_html(text)


def render_alert(level: str, label: str, message: Any) -> HtmlMessage:
    """Card padronizado para alertas operacionais (`send_alert`)."""
    lvl = str(level or "INFO").upper()
    icon = LEVEL_ICONS.get(lvl, "🔔")
    body = legacy_to_html(message, with_footer=False, bold_header=True)
    acc_tag = ""
    try:
        from core.infra.env_store import read_env_file
        from core.notifications.telegram import DEFAULT_ENV_PATH

        mode = str(read_env_file(DEFAULT_ENV_PATH).get("TRADING_MODE") or "").strip().lower()
        if mode:
            acc_tag = "Conta REAL" if mode == "live" else "Conta DEMO"
    except Exception:
        acc_tag = ""
    parts = [
        f"<b>{icon} {esc(label).upper()}</b>",
        DIVIDER,
        str(body),
        "",
        footer(acc_tag),
    ]
    return HtmlMessage(fit_telegram("\n".join(parts)))


def nav_keyboard(refresh_cmd: str, *, extra_row: Optional[List[dict]] = None) -> dict:
    rows: List[List[dict]] = []
    if extra_row:
        rows.append(extra_row)
    rows.append(
        [
            {"text": "🔄 Atualizar", "callback_data": f"cmd:{refresh_cmd}"},
            {"text": "🏠 Menu", "callback_data": "cmd:menu"},
        ]
    )
    return {"inline_keyboard": rows}
