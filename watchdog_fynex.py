"""
Watchdog & Auto-Start 24/7 (FyNex Quant AI)
===========================================
Verifica e recupera automaticamente (sem abrir janelas pretas):
  1. Conectividade real de internet (evita reinícios falsos durante queda de rede)
  2. MetaTrader 5 (`terminal64.exe`) + checagem real de conexão com a corretora
     e reconexão automática (`reconnect_mt5_session` / reinício controlado)
  3. Dashboard FastAPI/Uvicorn (`http://127.0.0.1:8000/healthz`)
  4. Robô de Trading supervisionado (`supervisor.py --account demo --timeframe 4h`)
  5. Energia/Bateria do notebook + alertas no Telegram (queda de energia, bateria baixa
     e resumo automático quando a internet/sistema volta online)

Executado pelo Agendador de Tarefas do Windows ao fazer login e a cada 5 minutos.
Para pausar temporariamente sem remover a tarefa, crie um arquivo vazio `watchdog.paused`
na pasta raiz do projeto.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import psutil

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

DEFAULT_MT5_PATHS = (
    r"C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe",
    r"C:\Program Files\MetaTrader 5\terminal64.exe",
)
PAUSE_FILE = os.path.join(BASE_DIR, "watchdog.paused")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
BACKUPS_DIR = os.path.join(BASE_DIR, "backups")
DB_PATH = os.path.join(BASE_DIR, "trading_data.db")
WATCHDOG_LOG = os.path.join(LOGS_DIR, "watchdog.log")
STATE_FILE = os.path.join(LOGS_DIR, "watchdog_state.json")

LOW_BATTERY_PCT = 25
CRITICAL_BATTERY_PCT = 15
BATTERY_ALERT_COOLDOWN_SEC = 1800  # 30 minutos entre alertas repetidos de bateria
MT5_RESTART_COOLDOWN_SEC = 900     # 15 minutos entre reinícios forçados do MT5
BACKUP_RETENTION_DAYS = 7          # Mantém 7 dias localmente (histórico completo fica no OneDrive)
DB_MAINTENANCE_INTERVAL_SEC = 7 * 86400  # Manutenção SQLite semanal


def _setup_logger() -> logging.Logger:
    os.makedirs(LOGS_DIR, exist_ok=True)
    log = logging.getLogger("FyNexWatchdog")
    if not log.handlers:
        log.setLevel(logging.INFO)
        handler = RotatingFileHandler(
            WATCHDOG_LOG,
            maxBytes=1 * 1024 * 1024,
            backupCount=2,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        log.addHandler(handler)
    return log


def _load_state() -> Dict[str, Any]:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(state: Dict[str, Any]) -> None:
    os.makedirs(LOGS_DIR, exist_ok=True)
    tmp = STATE_FILE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, STATE_FILE)
    except OSError:
        pass


def _notify_telegram(text: str, log: logging.Logger) -> bool:
    """Envia alerta pelo canal Telegram do FyNex (ignora silenciosamente se não configurado)."""
    try:
        from core.notifications.telegram import send_telegram_message

        res = send_telegram_message(text, timeout=6.0, max_retries=2)
        if res.get("sent"):
            return True
        err = str(res.get("error") or "")
        if "não configurado" not in err.lower():
            log.warning("Falha ao enviar alerta Telegram: %s", err)
    except Exception as exc:
        log.warning("Erro ao chamar Telegram: %s", exc)
    return False


def _detached_no_window_flags() -> int:
    if os.name != "nt":
        return 0
    return (
        getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
    )


def _resolve_pythonw() -> str:
    for folder in (".venv", "venv"):
        pyw = os.path.join(BASE_DIR, folder, "Scripts", "pythonw.exe")
        if os.path.exists(pyw):
            return pyw
    py_cur = sys.executable
    pyw_cur = os.path.join(os.path.dirname(py_cur), "pythonw.exe")
    return pyw_cur if os.path.exists(pyw_cur) else py_cur


def _resolve_mt5_path() -> Optional[str]:
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        try:
            with open(env_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("MT5_TERMINAL_PATH="):
                        val = line.split("=", 1)[1].strip().strip('"').strip("'")
                        if val and os.path.exists(val):
                            return val
        except OSError:
            pass
    for candidate in DEFAULT_MT5_PATHS:
        if os.path.exists(candidate):
            return candidate
    return None


def check_internet(timeout: float = 3.0) -> bool:
    """Testa conectividade externa real via TCP (Cloudflare DNS / Google DNS)."""
    for host, port in (("1.1.1.1", 443), ("8.8.8.8", 443)):
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _is_process_running(name_exact: str) -> bool:
    target = name_exact.lower()
    for proc in psutil.process_iter(["name"]):
        try:
            if (proc.info.get("name") or "").lower() == target:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return False


def _stop_process_by_name(name_exact: str, timeout: float = 8.0) -> None:
    target = name_exact.lower()
    procs = []
    for proc in psutil.process_iter(["name"]):
        try:
            if (proc.info.get("name") or "").lower() == target:
                proc.terminate()
                procs.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    if procs:
        _, alive = psutil.wait_procs(procs, timeout=timeout)
        for p in alive:
            try:
                p.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass


def _is_workspace_script_running(script_fragment: str) -> bool:
    base_norm = os.path.normcase(BASE_DIR)
    frag = script_fragment.lower()
    my_pid = os.getpid()
    for proc in psutil.process_iter(["pid", "name", "cmdline", "cwd"]):
        try:
            if proc.pid == my_pid:
                continue
            pname = (proc.info.get("name") or "").lower()
            if "python" not in pname and "uvicorn" not in pname:
                continue
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if not cmd or frag not in cmd:
                continue
            cwd_norm = (
                os.path.normcase(os.path.abspath(proc.info.get("cwd") or ""))
                if proc.info.get("cwd")
                else ""
            )
            if base_norm in os.path.normcase(cmd) or cwd_norm == base_norm:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return False


def _is_dashboard_healthy(host: str = "127.0.0.1", port: int = 8000, timeout: float = 4.0) -> bool:
    url = f"http://{host}:{port}/healthz"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _build_low_cpu_env() -> dict:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "LOKY_MAX_CPU_COUNT",
    ):
        env.setdefault(var, "2")
    return env


def _launch_mt5(mt5_exe: str, log: logging.Logger) -> bool:
    log.info("Iniciando MetaTrader 5: %s", mt5_exe)
    subprocess.Popen(
        [mt5_exe],
        cwd=os.path.dirname(mt5_exe),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=(
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            if os.name == "nt"
            else 0
        ),
    )
    for _ in range(15):
        time.sleep(1.0)
        if _is_process_running("terminal64.exe"):
            log.info("MetaTrader 5 iniciado com sucesso.")
            return True
    log.error("MetaTrader 5 não apareceu na lista de processos após 15s.")
    return False


def ensure_mt5_connected(
    internet_ok: bool,
    state: Dict[str, Any],
    log: logging.Logger,
    recoveries: List[str],
) -> Tuple[bool, Dict[str, Any]]:
    """Garante terminal64.exe ativo e conectado à corretora (com reconexão automática)."""
    mt5_info: Dict[str, Any] = {}
    mt5_exe = _resolve_mt5_path()

    if not _is_process_running("terminal64.exe"):
        if not mt5_exe:
            log.warning("MetaTrader 5 (terminal64.exe) não encontrado em disco.")
            return False, mt5_info
        if not _launch_mt5(mt5_exe, log):
            return False, mt5_info
        recoveries.append("MetaTrader 5 reiniciado")
        time.sleep(4.0)

    if not internet_ok:
        # Sem internet: mantém terminal aberto aguardando rede voltar
        return False, {"connected": False, "reason": "sem_internet"}

    try:
        from core.mt5 import get_mt5_health, list_mt5_open_positions, reconnect_mt5_session

        health = get_mt5_health()
        if health.get("connected"):
            mt5_info = health
            try:
                mt5_info["open_positions_count"] = len(list_mt5_open_positions() or [])
            except Exception:
                pass
            return True, mt5_info

        log.warning("MT5 sem conexão com a corretora — tentando reconnect_mt5_session()...")
        rec = reconnect_mt5_session(max_attempts=2)
        if rec.get("connected") or rec.get("success"):
            health2 = get_mt5_health()
            if health2.get("connected"):
                log.info("Sessão MT5 reconectada com sucesso.")
                recoveries.append("Sessão MT5 reconectada")
                try:
                    health2["open_positions_count"] = len(list_mt5_open_positions() or [])
                except Exception:
                    pass
                return True, health2

        # Se ainda estiver travado desconectado com internet ativa, reinicia o terminal (com cooldown)
        now = time.time()
        last_restart = float(state.get("last_mt5_restart_at") or 0.0)
        if mt5_exe and (now - last_restart) >= MT5_RESTART_COOLDOWN_SEC:
            log.warning("MT5 permaneceu desconectado mesmo com internet — reiniciando terminal64.exe...")
            state["last_mt5_restart_at"] = now
            _stop_process_by_name("terminal64.exe")
            time.sleep(2.0)
            if _launch_mt5(mt5_exe, log):
                time.sleep(6.0)
                health3 = get_mt5_health()
                if health3.get("connected"):
                    log.info("MT5 voltou conectado após reinício do terminal.")
                    recoveries.append("Terminal MT5 reiniciado e reconectado")
                    try:
                        health3["open_positions_count"] = len(list_mt5_open_positions() or [])
                    except Exception:
                        pass
                    return True, health3
        return False, health
    except Exception as exc:
        log.error("Erro ao verificar/reconectar MT5: %s", exc)
        return False, mt5_info


def ensure_dashboard(
    pyw_exe: str,
    host: str,
    port: int,
    log: logging.Logger,
    recoveries: List[str],
) -> Tuple[bool, bool]:
    """Retorna (saudavel, foi_iniciado_agora)."""
    if _is_dashboard_healthy(host=host, port=port):
        return True, False

    log.info("Dashboard offline em http://%s:%d — iniciando Uvicorn...", host, port)
    os.makedirs(LOGS_DIR, exist_ok=True)
    dash_log_path = os.path.join(LOGS_DIR, "dashboard.log")
    # Rotaciona dashboard.log se ultrapassar 5 MB (mantém até 3 backups)
    try:
        if os.path.exists(dash_log_path) and os.path.getsize(dash_log_path) > 5 * 1024 * 1024:
            for idx in (3, 2, 1):
                src = dash_log_path if idx == 1 else f"{dash_log_path}.{idx - 1}"
                dst = f"{dash_log_path}.{idx}"
                if os.path.exists(src):
                    if os.path.exists(dst):
                        os.remove(dst)
                    os.replace(src, dst)
    except OSError:
        pass
    dash_log = open(dash_log_path, "a", encoding="utf-8")
    try:
        subprocess.Popen(
            [pyw_exe, "-m", "uvicorn", "dashboard.server:app", "--host", host, "--port", str(port)],
            cwd=BASE_DIR,
            env=_build_low_cpu_env(),
            stdout=dash_log,
            stderr=dash_log,
            stdin=subprocess.DEVNULL,
            creationflags=_detached_no_window_flags(),
        )
    finally:
        dash_log.close()

    for _ in range(25):
        time.sleep(0.6)
        if _is_dashboard_healthy(host=host, port=port, timeout=2.0):
            log.info("Dashboard recuperado e saudável em http://%s:%d.", host, port)
            recoveries.append("Dashboard web recuperado")
            return True, True
    log.error("Dashboard não respondeu ao /healthz após 15s.")
    return False, True


def ensure_bot(
    pyw_exe: str,
    account: str,
    timeframe: str,
    just_started_dashboard: bool,
    log: logging.Logger,
    recoveries: List[str],
) -> bool:
    if _is_workspace_script_running("trading_bot.py"):
        return True

    if just_started_dashboard:
        for _ in range(10):
            time.sleep(0.8)
            if _is_workspace_script_running("trading_bot.py"):
                log.info("Robô (%s) iniciado automaticamente pelo Dashboard.", account.upper())
                recoveries.append(f"Robô ({account.upper()}/{timeframe}) iniciado")
                return True

    for sp in ("bot.stop", f"bot_{account}.stop"):
        full_sp = os.path.join(BASE_DIR, sp)
        if os.path.exists(full_sp):
            try:
                os.remove(full_sp)
            except OSError:
                pass

    cmd = [
        pyw_exe,
        os.path.join(BASE_DIR, "supervisor.py"),
        "--account",
        account,
        "--timeframe",
        timeframe,
    ]
    log.info("Robô (%s) offline — iniciando supervisor (%s)...", account.upper(), timeframe)
    subprocess.Popen(
        cmd,
        cwd=BASE_DIR,
        env=_build_low_cpu_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=_detached_no_window_flags(),
    )

    for _ in range(20):
        time.sleep(0.6)
        if _is_workspace_script_running("trading_bot.py"):
            log.info("Robô (%s / %s) recuperado com sucesso.", account.upper(), timeframe)
            recoveries.append(f"Robô ({account.upper()}/{timeframe}) recuperado")
            return True
    log.error("Robô (%s) não apareceu ativo após 12s.", account.upper())
    return False


def check_battery_and_power(
    internet_ok: bool,
    state: Dict[str, Any],
    log: logging.Logger,
) -> str:
    """Monitora tomada/bateria do notebook e envia alertas no Telegram se houver queda de energia."""
    try:
        batt = psutil.sensors_battery()
    except Exception:
        return "N/A"

    if batt is None:
        return "AC (sem bateria)"

    pct = int(round(batt.percent))
    plugged = bool(batt.power_plugged)
    prev_plugged = state.get("power_plugged")
    now = time.time()
    last_batt_alert = float(state.get("low_battery_alerted_at") or 0.0)

    state["power_plugged"] = plugged
    state["battery_percent"] = pct

    if not plugged:
        if prev_plugged is True:
            log.warning("Energia da tomada desconectada! Notebook operando na bateria (%d%%).", pct)
            if internet_ok:
                _notify_telegram(
                    f"⚠️ [FyNex Watchdog] Queda de energia detectada!\n"
                    f"Notebook operando na bateria ({pct}%).\n"
                    f"As posições abertas seguem protegidas por SL/TP nativos na Exness.",
                    log,
                )
                state["power_alert_active"] = True

        if pct <= CRITICAL_BATTERY_PCT and (now - last_batt_alert) >= 600:
            log.critical("BATERIA CRÍTICA (%d%%) fora da tomada!", pct)
            if internet_ok:
                _notify_telegram(
                    f"🚨 [FyNex Watchdog] BATERIA CRÍTICA: {pct}% (sem tomada)!\n"
                    f"O notebook pode desligar em breve. Acompanhe suas posições pelo app MT5 no celular.",
                    log,
                )
            state["low_battery_alerted_at"] = now
            state["power_alert_active"] = True
        elif pct <= LOW_BATTERY_PCT and (now - last_batt_alert) >= BATTERY_ALERT_COOLDOWN_SEC:
            log.warning("Bateria baixa (%d%%) fora da tomada.", pct)
            if internet_ok:
                _notify_telegram(
                    f"🔋 [FyNex Watchdog] Bateria baixa: {pct}% (sem energia da tomada).\n"
                    f"Se a energia não voltar logo, acompanhe pelo app MT5 no celular.",
                    log,
                )
            state["low_battery_alerted_at"] = now
            state["power_alert_active"] = True
    else:
        if state.get("power_alert_active"):
            log.info("Energia da tomada restaurada (bateria em %d%%).", pct)
            if internet_ok:
                _notify_telegram(
                    f"🔌 [FyNex Watchdog] Energia da tomada restaurada! Bateria em {pct}%.",
                    log,
                )
            state["power_alert_active"] = False
            state["low_battery_alerted_at"] = 0.0

    return f"{pct}% ({'Tomada' if plugged else 'Bateria'})"


def run_db_backup_and_maintenance(state: Dict[str, Any], log: logging.Logger) -> None:
    """
    Executa:
      - Backup diário seguro via `sqlite3.Connection.backup()` compactado em `.db.gz` (~80% menor).
      - Retenção automática (mantém últimos 14 backups compactados e limpa `.db` antigos redundantes).
      - Manutenção semanal (`PRAGMA optimize` + `PRAGMA wal_checkpoint(PASSIVE)`).
    """
    if not os.path.exists(DB_PATH):
        return

    today_str = datetime.now().strftime("%Y%m%d")
    os.makedirs(BACKUPS_DIR, exist_ok=True)
    gz_target = os.path.join(BACKUPS_DIR, f"trading_data_{today_str}.db.gz")

    if state.get("last_gz_backup_date") != today_str or not os.path.exists(gz_target):
        tmp_db = os.path.join(BACKUPS_DIR, f".tmp_backup_{today_str}.db")
        tmp_gz = gz_target + ".tmp"
        try:
            src_conn = sqlite3.connect(DB_PATH, timeout=15.0)
            dst_conn = sqlite3.connect(tmp_db)
            try:
                src_conn.backup(dst_conn, pages=500, sleep=0.05)
            finally:
                dst_conn.close()
                src_conn.close()

            with open(tmp_db, "rb") as f_in, gzip.open(tmp_gz, "wb", compresslevel=6) as f_out:
                shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
            os.replace(tmp_gz, gz_target)
            raw_mb = os.path.getsize(tmp_db) / 1048576.0
            gz_mb = os.path.getsize(gz_target) / 1048576.0
            state["last_gz_backup_date"] = today_str
            log.info(
                "Backup compactado concluído: %s (%.1f MB -> %.1f MB)",
                os.path.basename(gz_target),
                raw_mb,
                gz_mb,
            )
            try:
                from core.data.pipeline_upgrades import sync_cloud_backup_and_retention

                cloud_res = sync_cloud_backup_and_retention(db_path=DB_PATH, backups_dir=BACKUPS_DIR)
                if cloud_res.get("cloud_copied"):
                    log.info(
                        "Backup sincronizado na nuvem: %s (%s)",
                        cloud_res["cloud_copied"],
                        cloud_res.get("cloud_dir"),
                    )
            except Exception as c_err:
                log.warning("Aviso ao sincronizar backup na nuvem: %s", c_err)
        except Exception as exc:
            log.warning("Falha no backup compactado do SQLite: %s", exc)
        finally:
            for p in (tmp_db, tmp_gz):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

        # Retenção: mantém os 14 .db.gz mais recentes e remove .db sem compressão com > 5 dias
        try:
            gz_files = sorted(
                (
                    os.path.join(BACKUPS_DIR, f)
                    for f in os.listdir(BACKUPS_DIR)
                    if f.startswith("trading_data_") and f.endswith(".db.gz")
                ),
                key=os.path.getmtime,
                reverse=True,
            )
            for old_gz in gz_files[BACKUP_RETENTION_DAYS:]:
                try:
                    os.remove(old_gz)
                except OSError:
                    pass

            now_ts = time.time()
            for fname in os.listdir(BACKUPS_DIR):
                if fname.startswith("trading_data_") and fname.endswith(".db"):
                    fpath = os.path.join(BACKUPS_DIR, fname)
                    if (now_ts - os.path.getmtime(fpath)) > (5 * 86400):
                        try:
                            os.remove(fpath)
                        except OSError:
                            pass
        except OSError:
            pass

    now_ts = time.time()
    last_maint = float(state.get("last_db_maintenance_at") or 0.0)
    if (now_ts - last_maint) >= DB_MAINTENANCE_INTERVAL_SEC:
        try:
            conn = sqlite3.connect(DB_PATH, timeout=15.0)
            try:
                conn.execute("PRAGMA optimize;")
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            finally:
                conn.close()
            state["last_db_maintenance_at"] = now_ts
            log.info("Manutenção semanal SQLite executada (PRAGMA optimize + wal_checkpoint).")
        except Exception as exc:
            log.warning("Falha na manutenção SQLite: %s", exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Watchdog 24/7 para FyNex Quant AI + MT5.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--account", default="demo", choices=["demo", "live"])
    parser.add_argument("--timeframe", default="4h", choices=["4h", "1d"])
    parser.add_argument("--startup-delay", type=int, default=0, help="Atraso inicial em segundos (útil no boot)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    log = _setup_logger()

    if os.path.exists(PAUSE_FILE):
        if args.verbose:
            log.info("Watchdog pausado (arquivo watchdog.paused presente).")
        return 0

    if _is_workspace_script_running("watchdog_fynex.py"):
        return 0

    if args.startup_delay > 0:
        time.sleep(args.startup_delay)

    state = _load_state()
    recoveries: List[str] = []
    now = time.time()

    # 1. Internet
    prev_internet = state.get("internet_ok", True)
    internet_ok = check_internet()
    state["internet_ok"] = internet_ok

    outage_duration_min: Optional[int] = None
    if not internet_ok:
        if not state.get("outage_started_at"):
            state["outage_started_at"] = now
            log.warning("Internet OFFLINE detectada. Aguardando retorno da rede...")
    else:
        if prev_internet is False or state.get("outage_started_at"):
            started = float(state.get("outage_started_at") or now)
            outage_duration_min = max(1, int(round((now - started) / 60.0)))
            state["outage_started_at"] = 0.0
            log.info("Internet restaurada após ~%d min offline.", outage_duration_min)
            recoveries.append(f"Internet restaurada (~{outage_duration_min} min offline)")

    # 2. MT5 + Dashboard + Bot
    pyw_exe = _resolve_pythonw()
    mt5_ok, mt5_info = ensure_mt5_connected(internet_ok, state, log, recoveries)
    dash_ok, dash_started = ensure_dashboard(pyw_exe, args.host, args.port, log, recoveries)
    bot_ok = ensure_bot(pyw_exe, args.account, args.timeframe, dash_started, log, recoveries)

    # 3. Bateria / Energia
    power_label = check_battery_and_power(internet_ok, state, log)

    # 3.5 Backup diário compactado (.db.gz) + manutenção semanal SQLite
    run_db_backup_and_maintenance(state, log)

    # 4. Alerta consolidado no Telegram se houve recuperação após queda
    if internet_ok and recoveries:
        ts_str = datetime.now().strftime("%d/%m %H:%M")
        lines = [f"✅ [FyNex Watchdog • {ts_str}] Sistema recuperado e online:"]
        for item in recoveries:
            lines.append(f"• {item}")
        if mt5_ok and mt5_info:
            bal = mt5_info.get("balance")
            eq = mt5_info.get("equity")
            pos_cnt = mt5_info.get("open_positions_count")
            acc_type = mt5_info.get("account_type", "DEMO")
            pos_txt = f" | Posições abertas: {pos_cnt}" if pos_cnt is not None else ""
            if bal is not None and eq is not None:
                lines.append(f"💰 Exness ({acc_type}): Saldo ${bal:.2f} | Equity ${eq:.2f}{pos_txt}")
        lines.append(f"🔌 Energia: {power_label} | Dashboard: {'OK' if dash_ok else 'OFF'} | Robô: {'OK' if bot_ok else 'OFF'}")
        _notify_telegram("\n".join(lines), log)

    state["mt5_connected"] = mt5_ok
    state["last_check_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _save_state(state)

    if args.verbose or recoveries or not (internet_ok and mt5_ok and dash_ok and bot_ok):
        log.info(
            "Status Watchdog -> Net=%s | MT5=%s | Dashboard=%s | Bot(%s/%s)=%s | Energia=%s",
            internet_ok,
            mt5_ok,
            dash_ok,
            args.account.upper(),
            args.timeframe,
            bot_ok,
            power_label,
        )

    return 0 if (internet_ok and mt5_ok and dash_ok and bot_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
