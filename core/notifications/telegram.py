"""
Canal Telegram Unificado (FyNex Quant AI)
=========================================
Fonte única de configuração, validação, mascaramento e envio de mensagens
via Telegram Bot API (usado tanto por `alerts` quanto pelo `xtb_copilot`).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, Optional, Tuple

from core.infra.env_store import mask_secret, read_env_file, scrub_secrets, update_env_keys
from core.infra.sqlite import ensure_wal_mode, sqlite_connection
from core.logging_setup import BASE_DIR, DEFAULT_DB_PATH

logger = logging.getLogger("QuantTradingBot")

DEFAULT_ENV_PATH = os.path.join(BASE_DIR, ".env")
TELEGRAM_TOKEN_RE = re.compile(r"^\d{6,15}:[A-Za-z0-9_-]{20,64}$")
_TELEGRAM_URL_SAFE_TOKEN_RE = re.compile(r"^\d+:[A-Za-z0-9_-]+$")
TELEGRAM_CHAT_ID_RE = re.compile(r"^-?\d{5,20}$")

_TG_TELEMETRY_LOCK = threading.Lock()
_TG_DELIVERY_STATS: Dict[str, Any] = {
    "sent_ok": 0,
    "sent_failed": 0,
    "retries_used": 0,
    "outbox_replayed": 0,
    "last_ok_at": None,
    "last_error": None,
}
_TG_OUTBOX: Deque[Dict[str, Any]] = deque(maxlen=40)


def _record_tg_delivery(*, ok: bool, retries: int = 0, error: Optional[str] = None, replayed: bool = False) -> None:
    with _TG_TELEMETRY_LOCK:
        if retries > 0:
            _TG_DELIVERY_STATS["retries_used"] = int(_TG_DELIVERY_STATS["retries_used"]) + int(retries)
        if ok:
            _TG_DELIVERY_STATS["sent_ok"] = int(_TG_DELIVERY_STATS["sent_ok"]) + 1
            if replayed:
                _TG_DELIVERY_STATS["outbox_replayed"] = int(_TG_DELIVERY_STATS["outbox_replayed"]) + 1
            _TG_DELIVERY_STATS["last_ok_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            _TG_DELIVERY_STATS["last_error"] = None
        else:
            _TG_DELIVERY_STATS["sent_failed"] = int(_TG_DELIVERY_STATS["sent_failed"]) + 1
            if error:
                _TG_DELIVERY_STATS["last_error"] = str(error)[:240]


def _ensure_outbox_table(db_path: str) -> None:
    if not db_path or db_path == ":memory:":
        return
    ensure_wal_mode(db_path)
    with sqlite_connection(db_path, timeout=8.0) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telegram_outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                queued_hhmm TEXT NOT NULL,
                level TEXT NOT NULL DEFAULT 'INFO',
                sig TEXT NOT NULL,
                text TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'PENDING',
                attempts INTEGER NOT NULL DEFAULT 0,
                sent_at TEXT DEFAULT ''
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tg_outbox_status_id ON telegram_outbox(status, id ASC)"
        )


def enqueue_telegram_outbox(
    text: str,
    *,
    level: str = "INFO",
    db_path: Optional[str] = None,
) -> bool:
    """Enfileira alerta importante (memória + SQLite) para reenvio automático mesmo após reinício."""
    clean = str(text or "").strip()
    if not clean:
        return False
    sig = clean[:120]
    now_dt = datetime.now(timezone.utc)
    hhmm = now_dt.strftime("%H:%M UTC")
    now_iso = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    lvl = str(level or "INFO").upper()

    eff_db = db_path if db_path is not None else (None if os.environ.get("PYTEST_CURRENT_TEST") else DEFAULT_DB_PATH)
    if eff_db:
        try:
            _ensure_outbox_table(eff_db)
            with sqlite_connection(eff_db, timeout=8.0) as conn:
                dup = conn.execute(
                    "SELECT 1 FROM telegram_outbox WHERE status = 'PENDING' AND sig = ? LIMIT 1",
                    (sig,),
                ).fetchone()
                if dup is not None:
                    return False
                conn.execute(
                    """
                    INSERT INTO telegram_outbox (created_at, queued_hhmm, level, sig, text, status, attempts)
                    VALUES (?, ?, ?, ?, ?, 'PENDING', 0)
                    """,
                    (now_iso, hhmm, lvl, sig, clean),
                )
                conn.execute(
                    "DELETE FROM telegram_outbox WHERE id NOT IN (SELECT id FROM telegram_outbox ORDER BY id DESC LIMIT 100)"
                )
            return True
        except Exception:
            pass

    with _TG_TELEMETRY_LOCK:
        for item in _TG_OUTBOX:
            if item.get("sig") == sig:
                return False
        _TG_OUTBOX.append({
            "sig": sig,
            "text": clean,
            "level": lvl,
            "queued_at": hhmm,
        })
        return True


def flush_telegram_outbox(
    *,
    env_path: Optional[str] = None,
    db_path: Optional[str] = None,
    max_batch: int = 5,
    timeout: float = 5.0,
) -> int:
    """Reenvia alertas pendentes (SQLite + memória) assim que a conexão com o Telegram volta."""
    token, chat_id = load_telegram_credentials(env_path=env_path, prefer_environ=False)
    if not token or not chat_id:
        return 0
    replayed = 0
    limit_n = max(1, int(max_batch))

    eff_db = db_path if db_path is not None else (None if os.environ.get("PYTEST_CURRENT_TEST") else DEFAULT_DB_PATH)
    if eff_db and os.path.exists(eff_db):
        try:
            _ensure_outbox_table(eff_db)
            with sqlite_connection(eff_db, timeout=8.0) as conn:
                rows = conn.execute(
                    "SELECT id, queued_hhmm, text, attempts FROM telegram_outbox "
                    "WHERE status = 'PENDING' ORDER BY id ASC LIMIT ?",
                    (limit_n,),
                ).fetchall()
            for r in rows:
                body = f"⏱️ [REENVIO • {r['queued_hhmm']}]\n{r['text']}"
                ok = send_telegram_raw(body, token, chat_id, timeout=timeout, max_retries=1)
                with sqlite_connection(eff_db, timeout=8.0) as conn:
                    if ok:
                        conn.execute(
                            "UPDATE telegram_outbox SET status = 'SENT', attempts = attempts + 1, sent_at = ? WHERE id = ?",
                            (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), int(r["id"])),
                        )
                    else:
                        new_att = int(r["attempts"] or 0) + 1
                        new_st = "DROPPED" if new_att >= 12 else "PENDING"
                        conn.execute(
                            "UPDATE telegram_outbox SET status = ?, attempts = ? WHERE id = ?",
                            (new_st, new_att, int(r["id"])),
                        )
                if ok:
                    with _TG_TELEMETRY_LOCK:
                        _TG_DELIVERY_STATS["outbox_replayed"] = int(_TG_DELIVERY_STATS["outbox_replayed"]) + 1
                    replayed += 1
                else:
                    break
        except Exception:
            pass

    for _ in range(max(0, limit_n - replayed)):
        with _TG_TELEMETRY_LOCK:
            if not _TG_OUTBOX:
                break
            item = _TG_OUTBOX[0]
        body = f"⏱️ [REENVIO • {item['queued_at']}]\n{item['text']}"
        ok = send_telegram_raw(body, token, chat_id, timeout=timeout, max_retries=1)
        if ok:
            with _TG_TELEMETRY_LOCK:
                if _TG_OUTBOX and _TG_OUTBOX[0].get("sig") == item["sig"]:
                    _TG_OUTBOX.popleft()
                _TG_DELIVERY_STATS["outbox_replayed"] = int(_TG_DELIVERY_STATS["outbox_replayed"]) + 1
            replayed += 1
        else:
            break
    return replayed


def get_telegram_delivery_health(*, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Retorna telemetria de entregas, retries e fila de reenvio (SQLite + memória) do Telegram."""
    with _TG_TELEMETRY_LOCK:
        st = dict(_TG_DELIVERY_STATS)
        pending = len(_TG_OUTBOX)
    eff_db = db_path if db_path is not None else (None if os.environ.get("PYTEST_CURRENT_TEST") else DEFAULT_DB_PATH)
    if eff_db and os.path.exists(eff_db):
        try:
            with sqlite_connection(eff_db, timeout=5.0, readonly=True) as conn:
                tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='telegram_outbox'"
                ).fetchone()
                if tbl:
                    pending += int(
                        conn.execute("SELECT COUNT(*) FROM telegram_outbox WHERE status = 'PENDING'").fetchone()[0]
                    )
        except Exception:
            pass
    st["outbox_pending"] = pending
    total = int(st["sent_ok"]) + int(st["sent_failed"])
    st["success_rate_pct"] = round((int(st["sent_ok"]) / total) * 100.0, 1) if total > 0 else 100.0
    return st


def clear_telegram_outbox(*, db_path: Optional[str] = None) -> None:
    with _TG_TELEMETRY_LOCK:
        _TG_OUTBOX.clear()
    if db_path and os.path.exists(db_path):
        try:
            with sqlite_connection(db_path, timeout=5.0) as conn:
                tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='telegram_outbox'"
                ).fetchone()
                if tbl:
                    conn.execute("DELETE FROM telegram_outbox WHERE status = 'PENDING'")
        except Exception:
            pass


def _resolve_env_path(env_path: Optional[str] = None) -> str:
    if env_path:
        return env_path
    al = sys.modules.get("alerts")
    if al is not None and hasattr(al, "ENV_PATH"):
        return str(al.ENV_PATH)
    return DEFAULT_ENV_PATH


def _urlopen():
    al = sys.modules.get("alerts")
    if al is not None and hasattr(al, "urllib"):
        return al.urllib.request.urlopen
    return urllib.request.urlopen


def load_telegram_credentials(
    env_path: Optional[str] = None,
    *,
    prefer_environ: bool = False,
) -> Tuple[str, str]:
    """Lê `(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)` do `.env` / variáveis de ambiente."""
    path = _resolve_env_path(env_path)
    env_data = read_env_file(path)
    if prefer_environ:
        token = (os.getenv("TELEGRAM_BOT_TOKEN") or env_data.get("TELEGRAM_BOT_TOKEN") or "").strip()
        chat_id = (os.getenv("TELEGRAM_CHAT_ID") or env_data.get("TELEGRAM_CHAT_ID") or "").strip()
    else:
        token = (env_data.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
        chat_id = (env_data.get("TELEGRAM_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    return token, chat_id


def _resolve_public_site_url(env_path: Optional[str] = None) -> str:
    """Resolve a URL pública monitorada do site/dashboard (env ou .env)."""
    path = _resolve_env_path(env_path)
    env_data = read_env_file(path)
    explicit = (
        env_data.get("FYNEX_PUBLIC_SITE_URL")
        or os.environ.get("FYNEX_PUBLIC_SITE_URL")
        or ""
    ).strip()
    if explicit:
        return explicit.rstrip("/")
    for key in ("RAILWAY_PUBLIC_DOMAIN", "RENDER_EXTERNAL_HOSTNAME", "FYNEX_PUBLIC_HOSTS"):
        raw = (env_data.get(key) or os.environ.get(key) or "").strip()
        if raw:
            first = raw.split(",")[0].strip().rstrip("/")
            if first:
                if not first.startswith(("http://", "https://")):
                    return f"https://{first}"
                return first
    return ""


def get_telegram_config(env_path: Optional[str] = None) -> Dict[str, Any]:
    """Retorna status e configuração do Telegram com token mascarado e URL pública do site."""
    token, chat_id = load_telegram_credentials(env_path=env_path, prefer_environ=False)
    return {
        "configured": bool(token and chat_id),
        "bot_token_masked": mask_secret(token, head=6, tail=4) if token else "",
        "chat_id": chat_id,
        "public_site_url": _resolve_public_site_url(env_path=env_path),
    }


def save_telegram_config(
    bot_token: str,
    chat_id: str,
    env_path: Optional[str] = None,
    *,
    public_site_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Valida e salva `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` e opcionalmente `FYNEX_PUBLIC_SITE_URL` no `.env`."""
    token = (bot_token or "").strip()
    cid = (chat_id or "").strip()

    if any(ch in token for ch in ("\r", "\n")) or any(ch in cid for ch in ("\r", "\n")):
        raise ValueError("Credenciais do Telegram não podem conter quebras de linha.")

    updates: Dict[str, str] = {}
    if token and "..." not in token and not token.startswith(("*", "•")):
        if not TELEGRAM_TOKEN_RE.match(token):
            raise ValueError(
                "TELEGRAM_BOT_TOKEN inválido. Use o formato oficial do BotFather (ex.: 123456789:AA...)."
            )
        updates["TELEGRAM_BOT_TOKEN"] = token

    if cid:
        if not TELEGRAM_CHAT_ID_RE.match(cid):
            raise ValueError("TELEGRAM_CHAT_ID inválido. Informe apenas o ID numérico do chat/grupo.")
        updates["TELEGRAM_CHAT_ID"] = cid

    if public_site_url is not None:
        site_clean = str(public_site_url).strip()
        if any(ch in site_clean for ch in ("\r", "\n", "\x0b", "\x0c", "\x85", "\u2028", "\u2029")):
            raise ValueError("URL do site não pode conter quebras de linha.")
        if site_clean:
            if not site_clean.startswith(("http://", "https://")):
                site_clean = f"https://{site_clean}"
            site_clean = site_clean.rstrip("/")
            from core.infra.connectivity_hub import validate_probe_url

            ok_url, url_err = validate_probe_url(site_clean, allow_loopback=False, resolve_dns=False)
            if not ok_url:
                raise ValueError(f"URL pública inválida: {url_err}")
        updates["FYNEX_PUBLIC_SITE_URL"] = site_clean

    path = _resolve_env_path(env_path)
    if updates:
        update_env_keys(updates, path, sync_environ=True)

    return get_telegram_config(env_path=path)


def _retry_sleep(attempt: int, retry_after: Optional[float] = None) -> None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    delay = retry_after if (retry_after is not None and retry_after > 0) else (0.6 * (2 ** attempt))
    time.sleep(min(3.5, max(0.15, float(delay))))


def _prepare_outgoing_text(text: Any, parse_mode: Optional[str]) -> Tuple[Optional[str], str]:
    """
    Resolve `(html_text, plain_text)` para envio.
    - `parse_mode="auto"` (padrão): `HtmlMessage` vai como está; texto simples vira card HTML profissional.
    - `parse_mode="HTML"`: texto já está em HTML.
    - `parse_mode=None/"plain"`: envia texto simples.
    """
    from core.notifications.tg_format import HtmlMessage, html_to_plain, legacy_to_html

    mode = str(parse_mode or "").strip().lower()
    if mode in ("", "none", "plain", "text"):
        raw = str(text or "")
        return None, (raw if len(raw) <= 4000 else raw[:3997] + "...")
    if isinstance(text, HtmlMessage) or mode == "html":
        html_txt = str(text or "")
        plain = html_to_plain(html_txt)
    else:
        plain = str(text or "")
        try:
            html_txt = str(legacy_to_html(plain))
        except Exception:
            html_txt = ""
    if plain and len(plain) > 4000:
        plain = plain[:3997] + "..."
    if not html_txt or len(html_txt) > 4096:
        return None, plain
    return html_txt, plain


def _is_parse_entities_error(http_code: Optional[int], description: str) -> bool:
    d = str(description or "").lower()
    return http_code == 400 and ("parse" in d or "entit" in d or "tag" in d or not d)


def _read_http_error_description(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(8192)
        body = json.loads(raw.decode("utf-8", errors="ignore") or "{}")
        return str(body.get("description") or "")
    except Exception:
        return ""


def send_telegram_raw(
    full_text: str,
    token: str,
    chat_id: str,
    timeout: float = 5.0,
    *,
    max_retries: int = 3,
    parse_mode: Optional[str] = None,
    fallback_text: Optional[str] = None,
) -> bool:
    """
    Envia mensagem via Telegram Bot API com retry automático (429/5xx/rede); nunca propaga exceções.
    Com `parse_mode="HTML"`, se o Telegram recusar a formatação, reenvia automaticamente `fallback_text` em texto simples.
    """
    if not token or not chat_id:
        return False
    token_clean = str(token).strip()
    if not _TELEGRAM_URL_SAFE_TOKEN_RE.match(token_clean):
        return False
    use_html = bool(parse_mode) and str(parse_mode).upper() == "HTML" and len(full_text) <= 4096
    if use_html:
        text = full_text
    else:
        base_txt = fallback_text if (parse_mode and fallback_text) else full_text
        text = base_txt if len(base_txt) <= 4000 else (base_txt[:3997] + "...")
    url = f"https://api.telegram.org/bot{token_clean}/sendMessage"
    body_obj: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "disable_web_page_preview": True,
    }
    if use_html:
        body_obj["parse_mode"] = "HTML"
    payload = json.dumps(body_obj).encode("utf-8")
    html_fallback_used = False

    attempts = max(1, min(4, int(max_retries)))
    last_err = ""
    attempt = -1
    while attempt + 1 < attempts:
        attempt += 1
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _urlopen()(req, timeout=timeout) as resp:
                if not (200 <= resp.status < 300):
                    last_err = f"HTTP {resp.status}"
                    if resp.status in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                        _retry_sleep(attempt)
                        continue
                    _record_tg_delivery(ok=False, retries=attempt, error=last_err)
                    return False
                raw = resp.read(65536)
                if not raw:
                    _record_tg_delivery(ok=True, retries=attempt)
                    return True
                try:
                    body = json.loads(raw.decode("utf-8", errors="ignore"))
                    ok = bool(body.get("ok", True))
                    _record_tg_delivery(ok=ok, retries=attempt, error=None if ok else str(body.get("description") or "Erro Telegram"))
                    return ok
                except Exception:
                    _record_tg_delivery(ok=True, retries=attempt)
                    return True
        except urllib.error.HTTPError as e:
            last_err = scrub_secrets(f"HTTP {e.code}: {e.reason}", (token,))
            if use_html and not html_fallback_used and _is_parse_entities_error(e.code, _read_http_error_description(e)):
                html_fallback_used = True
                plain_txt = fallback_text or full_text
                body_obj.pop("parse_mode", None)
                body_obj["text"] = plain_txt if len(plain_txt) <= 4000 else (plain_txt[:3997] + "...")
                payload = json.dumps(body_obj).encode("utf-8")
                if attempt + 1 >= attempts:
                    attempts += 1
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                ra = None
                try:
                    ra_hdr = e.headers.get("Retry-After") if e.headers else None
                    if ra_hdr:
                        ra = float(ra_hdr)
                except Exception:
                    ra = None
                _retry_sleep(attempt, retry_after=ra)
                continue
            logger.debug(f"Alerta Telegram recusado: {last_err}")
            _record_tg_delivery(ok=False, retries=attempt, error=last_err)
            return False
        except Exception as e:
            last_err = scrub_secrets(e, (token,))
            if attempt + 1 < attempts:
                _retry_sleep(attempt)
                continue
            logger.debug(f"Alerta Telegram não enviado após {attempts} tentativa(s): {last_err}")
            _record_tg_delivery(ok=False, retries=attempt, error=last_err)
            return False
    _record_tg_delivery(ok=False, retries=max(0, attempts - 1), error=last_err)
    return False


def send_telegram_message(
    text: str,
    timeout: float = 8.0,
    env_path: Optional[str] = None,
    *,
    reply_markup: Optional[Dict[str, Any]] = None,
    max_retries: int = 3,
    parse_mode: Optional[str] = "auto",
    disable_notification: bool = False,
) -> Dict[str, Any]:
    """
    Envia mensagem via Telegram (retry automático, teclado inline e formatação profissional HTML).
    Retorna `{"sent": bool, "error": str | None, "message_id": int | None}`.
    Por padrão (`parse_mode="auto"`) textos simples são convertidos em cards HTML; se o Telegram
    recusar a formatação, reenvia automaticamente em texto simples (nunca perde a mensagem).
    """
    token, chat_id = load_telegram_credentials(env_path=env_path, prefer_environ=False)
    if not token or not chat_id:
        return {"sent": False, "error": "Telegram não configurado (defina TELEGRAM_BOT_TOKEN e TELEGRAM_CHAT_ID)."}
    if not TELEGRAM_TOKEN_RE.match(token) or not TELEGRAM_CHAT_ID_RE.match(chat_id):
        return {"sent": False, "error": "Configuração de Telegram inválida."}

    html_text, plain_text = _prepare_outgoing_text(text, parse_mode)

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body_obj: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": html_text or plain_text,
        "disable_web_page_preview": True,
    }
    if html_text:
        body_obj["parse_mode"] = "HTML"
    if disable_notification:
        body_obj["disable_notification"] = True
    if reply_markup:
        body_obj["reply_markup"] = reply_markup
    payload = json.dumps(body_obj).encode("utf-8")
    html_fallback_used = False

    attempts = max(1, min(4, int(max_retries)))
    attempt = -1
    while attempt + 1 < attempts:
        attempt += 1
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _urlopen()(req, timeout=timeout) as resp:
                raw_bytes = resp.read(65536)
                body = json.loads(raw_bytes.decode("utf-8", errors="ignore") or "{}")
                ok = bool(body.get("ok"))
                err = None if ok else scrub_secrets(body.get("description") or "Erro Telegram", (token,))
                _record_tg_delivery(ok=ok, retries=attempt, error=err)
                msg_id = None
                try:
                    msg_id = int(((body.get("result") or {}).get("message_id")) or 0) or None
                except Exception:
                    msg_id = None
                return {"sent": ok, "error": err, "message_id": msg_id}
        except urllib.error.HTTPError as e:
            err = scrub_secrets(f"HTTP {e.code}: {e.reason}", (token,))
            if html_text and not html_fallback_used and _is_parse_entities_error(e.code, _read_http_error_description(e)):
                # Formatação recusada -> reenvia o mesmo conteúdo em texto simples (sem perder a mensagem)
                html_fallback_used = True
                body_obj.pop("parse_mode", None)
                body_obj["text"] = plain_text
                payload = json.dumps(body_obj).encode("utf-8")
                attempts += 1
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                ra = None
                try:
                    ra_hdr = e.headers.get("Retry-After") if e.headers else None
                    if ra_hdr:
                        ra = float(ra_hdr)
                except Exception:
                    ra = None
                _retry_sleep(attempt, retry_after=ra)
                continue
            _record_tg_delivery(ok=False, retries=attempt, error=err)
            return {"sent": False, "error": err}
        except Exception as e:
            err = scrub_secrets(e, (token,))
            if attempt + 1 < attempts:
                _retry_sleep(attempt)
                continue
            _record_tg_delivery(ok=False, retries=attempt, error=err)
            return {"sent": False, "error": err}
    return {"sent": False, "error": "Falha ao enviar mensagem ao Telegram"}


def _telegram_api_call(
    method: str,
    payload_obj: Dict[str, Any],
    *,
    timeout: float = 8.0,
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Chamada genérica e segura à Bot API (`editMessageText`, `pinChatMessage`...). Nunca propaga exceções."""
    token, chat_id = load_telegram_credentials(env_path=env_path, prefer_environ=False)
    if not token or not chat_id or not TELEGRAM_TOKEN_RE.match(token) or not TELEGRAM_CHAT_ID_RE.match(chat_id):
        return {"ok": False, "error": "Telegram não configurado.", "description": ""}
    body_obj = {"chat_id": chat_id, **payload_obj}
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/{method}",
        data=json.dumps(body_obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _urlopen()(req, timeout=timeout) as resp:
            body = json.loads(resp.read(65536).decode("utf-8", errors="ignore") or "{}")
            return {
                "ok": bool(body.get("ok")),
                "error": None if body.get("ok") else scrub_secrets(body.get("description") or "Erro Telegram", (token,)),
                "description": str(body.get("description") or ""),
                "result": body.get("result"),
            }
    except urllib.error.HTTPError as e:
        desc = _read_http_error_description(e)
        return {
            "ok": False,
            "error": scrub_secrets(f"HTTP {e.code}: {desc or e.reason}", (token,)),
            "description": desc,
            "http_code": int(e.code),
        }
    except Exception as e:
        return {"ok": False, "error": scrub_secrets(e, (token,)), "description": ""}


def edit_telegram_message(
    message_id: int,
    text: Any,
    *,
    reply_markup: Optional[Dict[str, Any]] = None,
    parse_mode: Optional[str] = "auto",
    timeout: float = 8.0,
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Edita uma mensagem existente (navegação "tipo app" e Painel Ao Vivo).
    Retorna `{"ok", "error", "not_modified", "not_found"}`.
    """
    try:
        mid = int(message_id)
    except (TypeError, ValueError):
        return {"ok": False, "error": "message_id inválido", "not_modified": False, "not_found": True}
    if mid <= 0:
        return {"ok": False, "error": "message_id inválido", "not_modified": False, "not_found": True}
    html_text, plain_text = _prepare_outgoing_text(text, parse_mode)
    payload: Dict[str, Any] = {
        "message_id": mid,
        "text": html_text or plain_text,
        "disable_web_page_preview": True,
    }
    if html_text:
        payload["parse_mode"] = "HTML"
    if reply_markup:
        payload["reply_markup"] = reply_markup
    res = _telegram_api_call("editMessageText", payload, timeout=timeout, env_path=env_path)
    desc = str(res.get("description") or "").lower()
    if not res.get("ok") and html_text and _is_parse_entities_error(res.get("http_code"), desc) and "not modified" not in desc and "not found" not in desc:
        payload.pop("parse_mode", None)
        payload["text"] = plain_text
        res = _telegram_api_call("editMessageText", payload, timeout=timeout, env_path=env_path)
        desc = str(res.get("description") or "").lower()
    not_modified = "not modified" in desc
    return {
        "ok": bool(res.get("ok")) or not_modified,
        "error": None if (res.get("ok") or not_modified) else res.get("error"),
        "not_modified": not_modified,
        "not_found": ("not found" in desc) or ("can't be edited" in desc),
    }


def pin_telegram_message(
    message_id: int,
    *,
    disable_notification: bool = True,
    timeout: float = 6.0,
    env_path: Optional[str] = None,
) -> bool:
    """Fixa uma mensagem no topo do chat (Painel Ao Vivo)."""
    try:
        mid = int(message_id)
    except (TypeError, ValueError):
        return False
    res = _telegram_api_call(
        "pinChatMessage",
        {"message_id": mid, "disable_notification": bool(disable_notification)},
        timeout=timeout,
        env_path=env_path,
    )
    return bool(res.get("ok"))


def set_telegram_bot_commands(
    commands: list[Dict[str, str]],
    timeout: float = 6.0,
    env_path: Optional[str] = None,
) -> bool:
    """Registra o menu oficial de comandos `/` no Bot do Telegram (`setMyCommands`)."""
    token, _ = load_telegram_credentials(env_path=env_path, prefer_environ=False)
    if not token or not TELEGRAM_TOKEN_RE.match(token):
        return False
    url = f"https://api.telegram.org/bot{token}/setMyCommands"
    payload = json.dumps({"commands": commands}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with _urlopen()(req, timeout=timeout) as resp:
            raw = resp.read(16384)
            body = json.loads(raw.decode("utf-8", errors="ignore") or "{}")
            return bool(body.get("ok"))
    except Exception:
        return False


def send_telegram_approval_prompt(
    text: str,
    order_id: int,
    timeout: float = 8.0,
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Envia pedido de aprovação de ordem na Conta Real com botões inline no Telegram."""
    token, chat_id = load_telegram_credentials(env_path=env_path, prefer_environ=False)
    if not token or not chat_id:
        return {"sent": False, "error": "Telegram não configurado."}
    if not TELEGRAM_TOKEN_RE.match(token) or not TELEGRAM_CHAT_ID_RE.match(chat_id):
        return {"sent": False, "error": "Configuração de Telegram inválida."}

    safe_text = str(text or "")
    if len(safe_text) > 4000:
        safe_text = safe_text[:3997] + "..."

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": safe_text,
        "disable_web_page_preview": True,
        "reply_markup": {
            "inline_keyboard": [
                [
                    {"text": f"✅ Aprovar #{int(order_id)}", "callback_data": f"approve:{int(order_id)}"},
                    {"text": f"❌ Rejeitar #{int(order_id)}", "callback_data": f"reject:{int(order_id)}"},
                ]
            ]
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _urlopen()(req, timeout=timeout) as resp:
            raw_bytes = resp.read(65536)
            body = json.loads(raw_bytes.decode("utf-8", errors="ignore") or "{}")
            ok = bool(body.get("ok"))
            return {
                "sent": ok,
                "error": None if ok else scrub_secrets(body.get("description") or "Erro Telegram", (token,)),
            }
    except urllib.error.HTTPError as e:
        return {"sent": False, "error": scrub_secrets(f"HTTP {e.code}: {e.reason}", (token,))}
    except Exception as e:
        return {"sent": False, "error": scrub_secrets(e, (token,))}


def fetch_telegram_updates(
    offset: int = 0,
    timeout: float = 5.0,
    env_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Busca atualizações pendentes (`getUpdates`) apenas quando Telegram está configurado."""
    token, chat_id = load_telegram_credentials(env_path=env_path, prefer_environ=False)
    if not token or not chat_id:
        return {"ok": False, "updates": [], "chat_id": "", "error": "Telegram não configurado."}
    if not TELEGRAM_TOKEN_RE.match(token) or not TELEGRAM_CHAT_ID_RE.match(chat_id):
        return {"ok": False, "updates": [], "chat_id": "", "error": "Configuração de Telegram inválida."}

    url = f"https://api.telegram.org/bot{token}/getUpdates?timeout=0&limit=25"
    if offset > 0:
        url += f"&offset={int(offset)}"
    req = urllib.request.Request(url, method="GET")
    try:
        with _urlopen()(req, timeout=timeout) as resp:
            raw_bytes = resp.read(262144)
            body = json.loads(raw_bytes.decode("utf-8", errors="ignore") or "{}")
            if not body.get("ok"):
                return {"ok": False, "updates": [], "chat_id": chat_id, "error": "Erro getUpdates Telegram."}
            return {"ok": True, "updates": list(body.get("result") or []), "chat_id": chat_id, "error": None}
    except Exception as e:
        return {"ok": False, "updates": [], "chat_id": chat_id, "error": scrub_secrets(e, (token,))}


def answer_telegram_callback(
    callback_query_id: str,
    text: str = "",
    timeout: float = 4.0,
    env_path: Optional[str] = None,
) -> bool:
    token, _ = load_telegram_credentials(env_path=env_path, prefer_environ=False)
    if not token or not callback_query_id or not TELEGRAM_TOKEN_RE.match(str(token).strip()):
        return False
    url = f"https://api.telegram.org/bot{token}/answerCallbackQuery"
    payload = json.dumps({"callback_query_id": callback_query_id, "text": str(text or "")[:180]}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with _urlopen()(req, timeout=timeout):
            return True
    except Exception:
        return False
