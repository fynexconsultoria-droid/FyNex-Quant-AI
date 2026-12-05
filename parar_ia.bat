@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo =========================================================
echo             Parando a IA em Segundo Plano
echo =========================================================

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PY_EXE=venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

"%PY_EXE%" -c "import sys,time,trading_bot as tb; from core.logging_setup import get_account_pid_path, get_account_stop_path; accs=[None,'demo','live']; pids={a: tb.get_running_bot_pid(pid_path=get_account_pid_path(a)) if a else tb.get_running_bot_pid() for a in accs}; [tb.request_bot_stop(stop_path=get_account_stop_path(a)) if a else tb.request_bot_stop() for a in accs]; active={a:p for a,p in pids.items() if p}; print('Nenhum robô ativo encontrado (sinais .stop gravados).' if not active else f'Enviando parada limpa para: {active}'); [time.sleep(0.5) for _ in range(40) if any(tb.is_pid_alive_bot(p) for p in active.values())]; still=[p for p in active.values() if tb.is_pid_alive_bot(p)]; (print(f'[AVISO] Processo(s) ainda ativo(s) após 20s: {still}'), sys.exit(1)) if still else print('Parada limpa concluída.')"

if errorlevel 1 (
    echo.
    echo [ERRO] Falha ao enviar sinal de parada para a IA! Verifique se o processo ainda esta ativo.
    pause
    exit /b 1
)

echo.
echo Verificação concluída.
pause
