@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo ========================================================================
echo   FyNex IA - Motor de Treinamento ML v2 (45 Features • Swing 4h–2d)
echo ========================================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PY_EXE=venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

echo Reconstruindo suíte completa ML v2 (CROSS/STOCKS, CROSS/MACRO, CROSS/CRYPTO + Líderes 4h)...
echo.
"%PY_EXE%" train_ai.py --rebuild-v2 --candles 3500
echo.
pause
