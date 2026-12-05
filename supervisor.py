"""
Supervisor de Processo (FyNex Quant AI - Fase 1)
================================================
Executa `trading_bot.py` em loop supervisionado:
- Se o robô encerrar com código 0 (parada limpa via `bot.stop` ou Ctrl+C), o supervisor encerra.
- Se o robô encerrar com código != 0 (crash), reinicia automaticamente com backoff exponencial.
"""

import os
import sys
import time
import logging
from logging.handlers import RotatingFileHandler
import subprocess
from typing import List, Optional

from core.process import apply_low_cpu_env, extract_account_arg as _extract_account_arg

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
BOT_SCRIPT = os.path.join(BASE_DIR, "trading_bot.py")
STOP_SIGNAL_PATH = os.path.join(BASE_DIR, "bot.stop")

logger = logging.getLogger("BotSupervisor")


def run_supervised(
    bot_args: Optional[List[str]] = None,
    max_restarts: int = 0,
    base_backoff_sec: float = 5.0,
    max_backoff_sec: float = 300.0,
    python_exe: Optional[str] = None,
    bot_script: str = BOT_SCRIPT,
    stop_signal_path: Optional[str] = None,
) -> int:
    """
    Executa o robô e o reinicia em caso de falha (exit_code != 0).
    `max_restarts=0` significa reiniciar indefinidamente.
    Retorna o último código de saída.
    """
    if stop_signal_path is None:
        acc = _extract_account_arg(bot_args)
        if not acc and bot_args:
            for idx, arg in enumerate(bot_args):
                if arg == "--trading-mode" and idx + 1 < len(bot_args):
                    acc = "live" if str(bot_args[idx + 1]).strip().lower() == "live" else "demo"
                    break
                if arg.startswith("--trading-mode="):
                    val = arg.split("=", 1)[1].strip().lower()
                    acc = "live" if val == "live" else "demo"
                    break
        stop_signal_path = os.path.join(BASE_DIR, f"bot_{acc}.stop") if acc else STOP_SIGNAL_PATH
    exe = python_exe or sys.executable
    cmd = [exe, bot_script] + list(bot_args or [])
    restarts = 0
    last_code = 0

    while True:
        if os.path.exists(stop_signal_path):
            logger.info("Sinal de parada detectado antes de iniciar o robô. Encerrando supervisor.")
            try:
                os.remove(stop_signal_path)
            except OSError:
                pass
            return 0

        start_time = time.monotonic()
        logger.info(f"Iniciando robô supervisionado: {' '.join(cmd)}")

        # Limita threads BLAS/OpenMP/Loky para nunca travar o PC durante retreino em segundo plano
        child_env = apply_low_cpu_env(threads="2")

        creationflags = 0
        if os.name == "nt":
            creationflags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
            creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        proc = subprocess.Popen(cmd, cwd=BASE_DIR, env=child_env, creationflags=creationflags)
        try:
            last_code = proc.wait()
        except (KeyboardInterrupt, SystemExit):
            logger.info("Sinal de interrupção recebido no supervisor. Encerrando processo filho...")
            try:
                with open(stop_signal_path, "w", encoding="utf-8") as sf:
                    sf.write("stop\n")
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
            return 0
        elapsed = time.monotonic() - start_time

        if last_code == 0 or os.path.exists(stop_signal_path):
            logger.info(f"Robô encerrado normalmente (exit_code={last_code}). Encerrando supervisor.")
            if os.path.exists(stop_signal_path):
                try:
                    os.remove(stop_signal_path)
                except OSError:
                    pass
            return last_code

        # Erros determinísticos de linha de comando (argparse exit code 2) não devem gerar loop infinito
        if last_code == 2:
            logger.critical("Robô encerrou com erro de argumentos CLI (exit_code=2). Abortando supervisor.")
            return last_code

        # Se rodou saudável por mais de 5 minutos, reseta o backoff
        if elapsed >= 300.0:
            restarts = 0

        restarts += 1
        # Circuit-breaker contra crashes rápidos consecutivos (evita loop infinito em erro fatal/lock)
        if elapsed < 10.0 and restarts >= 5 and max_restarts == 0:
            logger.critical(
                f"Circuit-breaker acionado: {restarts} crashes rápidos consecutivos (<10s, exit_code={last_code}). "
                f"Abortando supervisor para evitar loop infinito."
            )
            return last_code
        if max_restarts > 0 and restarts > max_restarts:
            logger.critical(f"Limite de reinícios ({max_restarts}) atingido. Encerrando supervisor.")
            return last_code

        delay = min(max_backoff_sec, base_backoff_sec * (2 ** min(restarts - 1, 6)))
        logger.error(
            f"Robô encerrou com erro (exit_code={last_code}) após {elapsed:.1f}s. "
            f"Reiniciando em {delay:.1f}s (tentativa #{restarts})..."
        )
        # Dorme em fatias curtas para responder imediatamente a `bot.stop` durante o backoff
        remaining = float(delay)
        while remaining > 0:
            if os.path.exists(stop_signal_path):
                logger.info("Sinal de parada recebido durante backoff. Encerrando supervisor.")
                try:
                    os.remove(stop_signal_path)
                except OSError:
                    pass
                return 0
            step = min(1.0, remaining)
            time.sleep(step)
            remaining -= step


if __name__ == "__main__":
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
    _acc = _extract_account_arg(sys.argv[1:])
    _sup_log = f"supervisor_{_acc}.log" if _acc else "supervisor.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[
            RotatingFileHandler(
                os.path.join(BASE_DIR, "logs", _sup_log),
                maxBytes=2 * 1024 * 1024,
                backupCount=2,
                encoding="utf-8",
            ),
        ],
    )
    sys.exit(run_supervised(sys.argv[1:]))
