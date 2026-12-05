"""
Gerenciamento Atômico de `.env` e Higienização de Segredos (FyNex Quant AI)
===========================================================================
Centraliza leitura, escrita atômica (.tmp + fsync + os.replace) sob lock global
e mascaramento/scrubbing de credenciais (Exness MT5, Telegram e CallMeBot),
evitando corridas entre módulos que atualizam o `.env`.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Sequence

from dotenv import dotenv_values

ENV_WRITE_LOCK = threading.Lock()

_KEY_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=")
_VALID_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CTRL_LINE_SEP_RE = re.compile(r"[\x00-\x1f\x7f\x85\u2028\u2029]")
_TELEGRAM_TOKEN_SCRUB_RE = re.compile(
    r"(?:bot\d{5,15}:[A-Za-z0-9_-]{10,}|\b\d{6,15}:[A-Za-z0-9_-]{20,}\b)"
)
_APIKEY_SCRUB_RE = re.compile(
    r"((?:apikey|api_key|signature|secret|password|passwd|pwd|mt5_password|token)=)[^&\s]+",
    re.IGNORECASE,
)
_JSON_SECRET_SCRUB_RE = re.compile(
    r'("(?:apikey|api_key|signature|secret|password|passwd|pwd|mt5_password|token)"\s*:\s*")[^"]+(")',
    re.IGNORECASE,
)
_HEADER_SECRET_SCRUB_RE = re.compile(r"((?:X-MBX-APIKEY|Authorization)\s*[:=]\s*(?:Bearer\s+)?)[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE)


@contextmanager
def _interprocess_env_lock(env_path: str) -> Iterator[None]:
    """Lock inter-processo via arquivo `.lock` (Windows `msvcrt` / POSIX `fcntl`) sob `ENV_WRITE_LOCK`."""
    lock_path = os.path.abspath(env_path) + ".lock"
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    with ENV_WRITE_LOCK:
        fh = None
        locked = False
        try:
            fh = open(lock_path, "a+b")
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                if os.path.getsize(lock_path) == 0:
                    fh.write(b"0")
                    fh.flush()
                for _ in range(40):
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        time.sleep(0.05)
                if not locked:
                    raise TimeoutError(f"Não foi possível adquirir lock exclusivo em {lock_path} após 2.0s.")
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            yield
        finally:
            if fh is not None:
                if locked:
                    try:
                        if os.name == "nt":
                            import msvcrt
                            fh.seek(0)
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
                try:
                    fh.close()
                except OSError:
                    pass


def atomic_write_text(path: str, content: str, prefix: str = ".env.") -> None:
    """Grava conteúdo texto de forma atômica via arquivo temporário no mesmo diretório."""
    abs_path = os.path.abspath(path)
    directory = os.path.dirname(abs_path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=prefix, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        for attempt in range(4):
            try:
                os.replace(tmp_path, abs_path)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def read_env_file(env_path: str) -> Dict[str, Optional[str]]:
    """Lê um arquivo `.env` de forma segura retornando `{}` se ausente ou ilegível."""
    if env_path and os.path.exists(env_path):
        try:
            return dict(dotenv_values(env_path))
        except Exception:
            return {}
    return {}


def get_env_value(
    env_data: Dict[str, Optional[str]],
    key: str,
    default: str = "",
    *,
    prefer_environ: bool = False,
) -> str:
    """Resolve uma variável combinando `.env` e `os.environ` com prioridade explícita."""
    if prefer_environ:
        val = os.environ.get(key)
        if val is not None and val.strip():
            return val.strip()
        env_val = env_data.get(key)
        if env_val is not None and env_val.strip():
            return env_val.strip()
        return default
    env_val = env_data.get(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    val = os.environ.get(key)
    if val is not None and val.strip():
        return val.strip()
    return default


def update_env_keys(
    updates: Dict[str, str],
    env_path: str,
    *,
    sync_environ: bool = False,
    default_template: Optional[str] = None,
) -> None:
    """
    Atualiza chaves específicas em `env_path` de forma atômica sob lock global,
    preservando comentários e demais variáveis existentes.
    Se o arquivo não existir e `default_template` for fornecido, grava o template.
    """
    # Valida nomes e valores antes de tocar no disco (bloqueia injeção de nova linha)
    clean_updates: Dict[str, str] = {}
    for k, v in updates.items():
        key_s = str(k or "").strip()
        if not _VALID_KEY_RE.match(key_s):
            raise ValueError(f"Nome de variável .env inválido: {k!r}")
        val_s = "" if v is None else str(v)
        if _CTRL_LINE_SEP_RE.search(val_s):
            raise ValueError(f"Valor da variável {key_s} não pode conter quebras de linha ou caracteres de controle.")
        clean_updates[key_s] = val_s

    with _interprocess_env_lock(env_path):
        lines: List[str] = []
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                raw_text = f.read().replace("\r\n", "\n").replace("\r", "\n")
                lines = raw_text.split("\n")
                if lines and lines[-1] == "":
                    lines.pop()
        elif default_template is not None:
            raw_tpl = default_template.replace("\r\n", "\n").replace("\r", "\n")
            lines = raw_tpl.split("\n")
            if lines and lines[-1] == "":
                lines.pop()

        seen: set[str] = set()
        new_lines: List[str] = []
        for line in lines:
            m = _KEY_LINE_RE.match(line)
            if m and m.group(1) in clean_updates:
                k = m.group(1)
                if k not in seen:
                    new_lines.append(f"{k}={clean_updates[k]}")
                    seen.add(k)
            else:
                new_lines.append(line)

        for k, v in clean_updates.items():
            if k not in seen:
                new_lines.append(f"{k}={v}")

        content = "\n".join(new_lines) + "\n"

        atomic_write_text(env_path, content)
        if sync_environ:
            for k, v in clean_updates.items():
                os.environ[k] = v


def scrub_secrets(
    err: object,
    secrets_to_hide: Sequence[str] = (),
    *,
    max_len: int = 300,
) -> str:
    """Remove tokens de bot Telegram, apikeys/headers/JSON/assinaturas e segredos literais (e URL-encoded)."""
    from urllib.parse import quote as _url_quote

    msg = str(err or "")
    for secret in secrets_to_hide:
        if secret:
            msg = msg.replace(secret, "***")
            enc = _url_quote(secret, safe="")
            if enc and enc != secret:
                msg = msg.replace(enc, "***")
    msg = _TELEGRAM_TOKEN_SCRUB_RE.sub("bot***", msg)
    msg = _APIKEY_SCRUB_RE.sub(r"\1***", msg)
    msg = _JSON_SECRET_SCRUB_RE.sub(r"\1***\2", msg)
    msg = _HEADER_SECRET_SCRUB_RE.sub(r"\1***", msg)
    return msg[:max_len]


def mask_secret(value: str, head: int = 4, tail: int = 4) -> str:
    """Mascara uma chave/token exibindo apenas pontas (ou `****` se curta)."""
    if not value:
        return ""
    if len(value) > (head + tail):
        return f"{value[:head]}...{value[-tail:]}"
    return "****"
