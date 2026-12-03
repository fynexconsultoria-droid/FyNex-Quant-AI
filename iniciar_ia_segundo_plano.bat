@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo =========================================================
echo    Iniciando Quant Trading Bot em Segundo Plano (24/7)
echo =========================================================

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
    if exist ".venv\Scripts\pythonw.exe" (
        set "PYW_EXE=.venv\Scripts\pythonw.exe"
    ) else (
        set "PYW_EXE=.venv\Scripts\python.exe"
    )
) else if exist "venv\Scripts\python.exe" (
    set "PY_EXE=venv\Scripts\python.exe"
    if exist "venv\Scripts\pythonw.exe" (
        set "PYW_EXE=venv\Scripts\pythonw.exe"
    ) else (
        set "PYW_EXE=venv\Scripts\python.exe"
    )
) else (
    set "PY_EXE=python"
    set "PYW_EXE=pythonw"
)

if exist "bot.stop" del /f /q "bot.stop" >nul 2>&1
if exist "bot_demo.stop" del /f /q "bot_demo.stop" >nul 2>&1

"%PY_EXE%" -c "import sys,trading_bot as tb; from core.logging_setup import get_account_pid_path; pids=[p for p in (tb.get_running_bot_pid(), tb.get_running_bot_pid(pid_path=get_account_pid_path('demo'))) if p]; (print(f'[AVISO] O robô Demo já está rodando (PID {pids[0]}).'), sys.exit(1)) if pids else sys.exit(0)"
if %ERRORLEVEL% NEQ 0 (
    pause
    exit /b 1
)

echo O robô continuará aprendendo e operando mesmo se você fechar esta janela.
echo Todos os registros são salvos em 'logs\trading_bot_demo.log' e 'trading_data.db'.
echo.

start "" "%PYW_EXE%" supervisor.py --account demo --timeframe 4h
if %ERRORLEVEL% NEQ 0 (
    echo [ERRO] Falha ao iniciar o processo em segundo plano.
    pause
    exit /b 1
)

echo [OK] Robô iniciado com sucesso em segundo plano!
echo Para acompanhar o robô ao vivo, execute: ver_logs.bat
echo Para parar o robô a qualquer momento, execute: parar_ia.bat
echo.
pause
