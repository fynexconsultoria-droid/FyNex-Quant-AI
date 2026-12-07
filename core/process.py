"""
Controle de Instância Única (PID File) e Sinalização de Parada Limpa (FyNex Quant AI)
=====================================================================================
Garante execução exclusiva do robô com lock atômico (`O_CREAT | O_EXCL`) e
desligamento cooperativo via arquivo `bot.stop`.
"""

import json
import os
import sys
from typing import Dict, List, Optional

from core.infra.utils import utc_now_str
from core.logging_setup import PID_FILE_PATH, STOP_SIGNAL_PATH

LOW_CPU_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)


def extract_account_arg(args: Optional[List[str]]) -> Optional[str]:
    """Extrai `--account demo|live` ou `--account=demo|live` de uma lista de argumentos CLI."""
    items = list(args or [])
    for idx, arg in enumerate(items):
        if arg == "--account" and idx + 1 < len(items):
            val = str(items[idx + 1]).strip().lower()
            if val in ("demo", "live"):
                return val
        elif str(arg).startswith("--account="):
            val = str(arg).split("=", 1)[1].strip().lower()
            if val in ("demo", "live"):
                return val
    return None


def apply_low_cpu_env(env: Optional[Dict[str, str]] = None, threads: str = "2") -> Dict[str, str]:
    """Retorna cópia do ambiente com limites de threads BLAS/OpenMP/Loky para não travar o PC."""
    child_env = dict(os.environ if env is None else env)
    for var in LOW_CPU_THREAD_ENV_VARS:
        child_env.setdefault(var, str(threads))
    return child_env


def is_pid_alive_bot(
    pid: int,
    expected_create_time: Optional[float] = None,
    *,
    allow_supervisor: bool = False,
) -> bool:
    """
    Verifica se `pid` pertence a um processo Python ativo rodando `trading_bot.py`
    (ou `supervisor.py` quando `allow_supervisor=True`).
    Quando `expected_create_time` é fornecido, valida também contra reuso de PID no Windows.
    Em `AccessDenied` assume processo vivo por segurança para não apagar lock ativo.
    """
    if not pid or pid <= 0:
        return False
    try:
        import psutil
        if not psutil.pid_exists(pid):
            return False
        proc = psutil.Process(pid)
        if expected_create_time is not None:
            try:
                if abs(float(proc.create_time()) - float(expected_create_time)) > 2.0:
                    return False
            except psutil.AccessDenied:
                # P1-24: Processo elevado de outro usuário/sistema (ex.: svchost após reuso de PID) NÃO é o nosso bot
                return False
        name = (proc.name() or "").lower()
        if "python" not in name:
            return False
        cmdline = proc.cmdline() or []
        valid_scripts = {"trading_bot.py", "supervisor.py"} if allow_supervisor else {"trading_bot.py"}
        return any(os.path.basename(str(arg).strip('"').strip("'")).lower() in valid_scripts for arg in cmdline)
    except Exception:
        return False


def _resolve_is_pid_alive():
    """Permite monkeypatch transparente de `trading_bot.is_pid_alive_bot` nos testes."""
    tb_mod = sys.modules.get("trading_bot")
    if tb_mod is not None:
        return getattr(tb_mod, "is_pid_alive_bot", is_pid_alive_bot)
    return is_pid_alive_bot


def _call_is_pid_alive(pid: int, expected_create_time: Optional[float] = None) -> bool:
    fn = _resolve_is_pid_alive()
    if expected_create_time is not None:
        try:
            return bool(fn(pid, expected_create_time=expected_create_time))
        except TypeError:
            return bool(fn(pid))
    return bool(fn(pid))


def get_running_bot_pid(pid_path: str = PID_FILE_PATH) -> Optional[int]:
    """Lê o PID do arquivo `bot.pid`, confirma que o processo está vivo e limpa arquivos corrompidos/órfãos."""
    if not os.path.exists(pid_path):
        return None
    try:
        with open(pid_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        pid = int(data.get("pid", 0))
        create_time = data.get("create_time")
    except Exception:
        # Remove lock truncado/corrompido (com pequena folga de 2s para escrita concorrente recém-criada)
        try:
            import time as _time
            if (_time.time() - os.path.getmtime(pid_path)) > 2.0:
                os.remove(pid_path)
        except OSError:
            pass
        return None
    if _call_is_pid_alive(pid, expected_create_time=create_time):
        return pid
    try:
        os.remove(pid_path)
    except OSError:
        pass
    return None


def acquire_single_instance_lock(
    symbol: str,
    timeframe: str,
    trading_mode: str,
    pid_path: str = PID_FILE_PATH,
) -> bool:
    """
    Garante que apenas uma instância do robô rode por vez usando criação exclusiva
    (`O_CREAT | O_EXCL`) e `create_time` contra reuso de PID.
    """
    my_pid = os.getpid()
    my_create_time: Optional[float] = None
    try:
        import psutil
        my_create_time = float(psutil.Process(my_pid).create_time())
    except Exception:
        my_create_time = None

    payload: dict = {
        "pid": my_pid,
        "symbol": symbol,
        "timeframe": timeframe,
        "trading_mode": trading_mode,
        "started_at": utc_now_str(),
    }
    if my_create_time is not None:
        payload["create_time"] = my_create_time
    payload_bytes = json.dumps(payload, indent=2).encode("utf-8")

    for attempt in range(5):
        try:
            fd = os.open(pid_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(fd, payload_bytes)
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            existing_pid = get_running_bot_pid(pid_path)
            if existing_pid == my_pid:
                return True
            if existing_pid and existing_pid != my_pid:
                return False
            import time as _time
            _time.sleep(0.08 * (attempt + 1))
            continue
    return False


def release_single_instance_lock(pid_path: str = PID_FILE_PATH) -> None:
    if not os.path.exists(pid_path):
        return
    try:
        with open(pid_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if int(data.get("pid", -1)) == os.getpid():
            os.remove(pid_path)
    except Exception:
        pass


def request_bot_stop(stop_path: str = STOP_SIGNAL_PATH) -> None:
    from core.infra.env_store import atomic_write_text

    atomic_write_text(stop_path, utc_now_str(), prefix=".stop.")


def consume_stop_signal(stop_path: str = STOP_SIGNAL_PATH) -> bool:
    if os.path.exists(stop_path):
        import time as _time
        for attempt in range(4):
            try:
                os.remove(stop_path)
                break
            except OSError:
                if not os.path.exists(stop_path):
                    break
                if attempt < 3:
                    _time.sleep(0.05 * (attempt + 1))
        return True
    return False


def stop_all_running_bots(timeout_sec: float = 20.0, poll_interval: float = 0.5) -> int:
    """Envia sinal de parada limpa (.stop) para todas as contas (legado, demo e live) e aguarda encerramento."""
    import time as _time
    from core.logging_setup import get_account_pid_path, get_account_stop_path

    accounts = (None, "demo", "live")
    pids: Dict[Optional[str], Optional[int]] = {}
    for acc in accounts:
        pid_path = get_account_pid_path(acc) if acc else PID_FILE_PATH
        stop_path = get_account_stop_path(acc) if acc else STOP_SIGNAL_PATH
        pids[acc] = get_running_bot_pid(pid_path=pid_path)
        request_bot_stop(stop_path=stop_path)

    active = {acc: pid for acc, pid in pids.items() if pid}
    if not active:
        print("Nenhum robô ativo encontrado (sinais .stop gravados).")
        return 0

    print(f"Enviando parada limpa para: {active}")
    steps = max(1, int(timeout_sec / max(0.05, poll_interval)))
    for _ in range(steps):
        if not any(_call_is_pid_alive(p) for p in active.values()):
            break
        _time.sleep(poll_interval)

    still = [p for p in active.values() if _call_is_pid_alive(p)]
    if still:
        print(f"[AVISO] Processo(s) ainda ativo(s) após {int(timeout_sec)}s: {still}")
        return 1

    print("Parada limpa concluída.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1].strip().lower() == "stop":
        sys.exit(stop_all_running_bots())
    print("Uso: python -m core.process stop")
    sys.exit(2)
