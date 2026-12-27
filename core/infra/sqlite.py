"""
Camada Unificada de Conexão e Migração SQLite (FyNex Quant AI)
==============================================================
Centraliza abertura de conexões SQLite com PRAGMAs consistentes (WAL,
busy_timeout, synchronous=NORMAL, cache em memória), modo somente leitura
para consultas de dashboard/chat e registro de schemas inicializados.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def ensure_wal_mode(db_path: str, timeout: float = 15.0) -> None:
    """Ativa journal_mode=WAL fora de transação apenas se o banco ainda não estiver em WAL."""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=timeout, isolation_level=None)
    try:
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)};")
        cur_mode = str((conn.execute("PRAGMA journal_mode;").fetchone() or [""])[0]).lower()
        if cur_mode != "wal":
            conn.execute("PRAGMA journal_mode=WAL;")
    finally:
        conn.close()


def connect_sqlite(
    db_path: str,
    *,
    timeout: float = 15.0,
    readonly: bool = False,
    configure_pragmas: bool = True,
    isolation_level: Optional[str] = "",
) -> sqlite3.Connection:
    """Abre uma conexão SQLite configurada com `row_factory=sqlite3.Row` e busy_timeout."""
    if not readonly and db_path and db_path != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=timeout, isolation_level=isolation_level)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)};")
    if configure_pragmas:
        conn.execute("PRAGMA cache_size=-8000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        if db_path and db_path != ":memory:":
            conn.execute("PRAGMA mmap_size=67108864;")
    if readonly:
        conn.execute("PRAGMA query_only=ON;")
    elif configure_pragmas:
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def sqlite_connection(
    db_path: str,
    *,
    timeout: float = 15.0,
    readonly: bool = False,
    configure_pragmas: bool = True,
    write_immediate: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Context manager que garante transação (incluindo BEGIN IMMEDIATE) e fechamento seguro."""
    conn = connect_sqlite(
        db_path,
        timeout=timeout,
        readonly=readonly,
        configure_pragmas=configure_pragmas,
        isolation_level=None if write_immediate else "",
    )
    try:
        if readonly:
            yield conn
        elif write_immediate:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        else:
            with conn:
                yield conn
    finally:
        conn.close()


@contextmanager
def sqlite_readonly_optional(
    db_path: str,
    *,
    timeout: float = 15.0,
) -> Iterator[Optional[sqlite3.Connection]]:
    """Abre conexão somente leitura ou produz `None` caso o arquivo ainda não exista."""
    if not db_path or not os.path.exists(db_path):
        yield None
        return
    with sqlite_connection(db_path, timeout=timeout, readonly=True) as conn:
        yield conn


def maintain_sqlite_database(
    db_path: str,
    *,
    vacuum: bool = False,
    analyze: bool = True,
    backup_path: Optional[str] = None,
    compress_gzip: bool = False,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """
    Executa manutenção segura do banco SQLite:
    - Backup online atômico opcional (`conn.backup()`), com compressão `.db.gz` opcional (~75% menor)
    - Checkpoint WAL (`PRAGMA wal_checkpoint(TRUNCATE)`)
    - Atualização de estatísticas (`ANALYZE` + `PRAGMA optimize`)
    - Compactação opcional (`VACUUM`) para recuperar páginas livres
    - Verificação completa de integridade (`PRAGMA integrity_check`)
    """
    import gzip
    import shutil

    if not db_path or not os.path.exists(db_path):
        raise FileNotFoundError(f"Banco SQLite não encontrado: {db_path}")

    size_before = os.path.getsize(db_path)
    final_backup_path = backup_path or ""
    want_gz = bool(compress_gzip) or (bool(backup_path) and str(backup_path).lower().endswith(".gz"))
    conn = sqlite3.connect(db_path, timeout=timeout, isolation_level=None)
    try:
        conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)};")
        if backup_path:
            parent = os.path.dirname(os.path.abspath(backup_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            if want_gz:
                gz_target = backup_path if str(backup_path).lower().endswith(".gz") else f"{backup_path}.gz"
                raw_tmp = gz_target[:-3] + ".tmp.db"
                dst = sqlite3.connect(raw_tmp, timeout=timeout)
                try:
                    conn.backup(dst)
                finally:
                    dst.close()
                try:
                    with open(raw_tmp, "rb") as f_in, gzip.open(gz_target, "wb", compresslevel=6) as f_out:
                        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
                finally:
                    try:
                        os.remove(raw_tmp)
                    except OSError:
                        pass
                final_backup_path = gz_target
            else:
                dst = sqlite3.connect(backup_path, timeout=timeout)
                try:
                    conn.backup(dst)
                finally:
                    dst.close()
                final_backup_path = backup_path
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        if analyze:
            conn.execute("ANALYZE;")
        conn.execute("PRAGMA optimize;")
        if vacuum:
            conn.execute("VACUUM;")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        integrity_row = conn.execute("PRAGMA integrity_check;").fetchone()
        integrity = str(integrity_row[0]) if integrity_row else "unknown"
        freelist = int((conn.execute("PRAGMA freelist_count;").fetchone() or [0])[0] or 0)
        page_count = int((conn.execute("PRAGMA page_count;").fetchone() or [0])[0] or 0)
        jmode = str((conn.execute("PRAGMA journal_mode;").fetchone() or [""])[0]).lower()
    finally:
        conn.close()

    size_after = os.path.getsize(db_path)
    backup_size_mb = (
        round(os.path.getsize(final_backup_path) / (1024 * 1024), 2)
        if (final_backup_path and os.path.exists(final_backup_path))
        else 0.0
    )
    return {
        "db_path": db_path,
        "journal_mode": jmode,
        "integrity": integrity,
        "size_before_mb": round(size_before / (1024 * 1024), 2),
        "size_after_mb": round(size_after / (1024 * 1024), 2),
        "saved_mb": round((size_before - size_after) / (1024 * 1024), 2),
        "page_count": page_count,
        "freelist_count": freelist,
        "backup_path": final_backup_path,
        "backup_size_mb": backup_size_mb,
    }


def table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    """Verifica de forma segura se `table_name` existe no banco SQLite."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def ensure_column(cursor: sqlite3.Cursor, table: str, column: str, col_def: str) -> None:
    """Executa migração idempotente adicionando `column` em `table` apenas se ainda não existir."""
    if not _SQL_IDENT_RE.match(table) or not _SQL_IDENT_RE.match(column):
        raise ValueError(f"Identificador SQL inválido: {table}.{column}")
    clean_def = str(col_def or "").strip()
    if not clean_def or any(tok in clean_def for tok in (";", "--", "/*", "*/", "\n", "\r")):
        raise ValueError(f"Definição de coluna SQL inválida: {col_def!r}")
    cols = {row[1] for row in cursor.execute(f"PRAGMA table_info({table});").fetchall()}
    if column not in cols:
        try:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {clean_def};")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise


class SchemaRegistry:
    """
    Evita reexecutar DDLs a cada instanciação de Store, mas re-inicializa
    automaticamente se o arquivo SQLite for recriado/truncado (útil em testes).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized: Dict[Tuple[str, str], Tuple[int, int]] = {}

    @staticmethod
    def _file_signature(abs_path: str) -> Tuple[int, int]:
        if not os.path.exists(abs_path):
            return (-1, -1)
        st = os.stat(abs_path)
        return (st.st_ino, 1 if st.st_size > 0 else 0)

    def ensure_initialized(
        self,
        schema_name: str,
        db_path: str,
        init_fn: Callable[[], None],
    ) -> None:
        abs_path = os.path.abspath(db_path)
        key = (schema_name, abs_path)
        with self._lock:
            sig = self._file_signature(abs_path)
            if self._initialized.get(key) != sig or sig[0] == -1 or sig[1] == 0:
                init_fn()
                self._initialized[key] = self._file_signature(abs_path)

    def reset(self, schema_name: Optional[str] = None) -> None:
        with self._lock:
            if schema_name is None:
                self._initialized.clear()
            else:
                for k in [k for k in self._initialized if k[0] == schema_name]:
                    self._initialized.pop(k, None)


SCHEMA_REGISTRY = SchemaRegistry()


class SQLiteStoreBase:
    """Base leve para stores SQLite com inicialização via SchemaRegistry e conexão padronizada."""

    _schema_name: str = ""
    _connect_timeout: float = 15.0
    _configure_pragmas: bool = False

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        if self._schema_name:
            SCHEMA_REGISTRY.ensure_initialized(self._schema_name, self.db_path, self._init_tables)

    @contextmanager
    def _connect(self, write_immediate: bool = False) -> Iterator[sqlite3.Connection]:
        with sqlite_connection(
            self.db_path,
            timeout=self._connect_timeout,
            configure_pragmas=self._configure_pragmas,
            write_immediate=write_immediate,
        ) as conn:
            yield conn

    def _init_tables(self) -> None:  # pragma: no cover - implementado nas subclasses
        raise NotImplementedError
