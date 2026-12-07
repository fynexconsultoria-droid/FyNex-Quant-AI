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

"%PY_EXE%" -m core.process stop

if errorlevel 1 (
    echo.
    echo [ERRO] Falha ao enviar sinal de parada para a IA! Verifique se o processo ainda esta ativo.
    pause
    exit /b 1
)

echo.
echo Verificação concluída.
pause
