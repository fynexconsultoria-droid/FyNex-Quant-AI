@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo =========================================================
echo       FyNex IA - Treinamento Histórico Profundo (4h — Swing 4h–2d)
echo =========================================================
echo.

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else if exist "venv\Scripts\python.exe" (
    set "PY_EXE=venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

echo Treinando Rankers Cross-Asset (4h) e lideres multi-ativos...
echo.
"%PY_EXE%" train_ai.py --train-cross-asset --timeframe 4h --candles 3000
echo.
pause
