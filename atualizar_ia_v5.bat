@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================================
echo   FyNex Quant AI — Atualizacao Semanal da Base + IA v5 (Modo CPU Seguro)
echo ========================================================================
echo.
echo [1/4] Backfill incremental 4h e 1d via MetaTrader 5...
python backfill_history.py --timeframes 4h 1d
if errorlevel 1 (
    echo [AVISO] Backfill falhou ou MT5 fechado. Seguindo com a base local atual...
)

echo.
echo [2/4] Otimizando e treinando LightGBM Global v3 (Optuna 20 trials, 3 threads)...
python train_global_v3.py --tune-trials 20 --max-splits 4 --threads 3
if errorlevel 1 (
    echo [ERRO] Falha no treino LightGBM Global v3.
    pause
    exit /b 1
)

echo.
echo [3/4] Treinando Rede Neural FyNex-SeqNet (TCN Causal) e exportando ONNX...
python train_seqnet_v4.py --seq-len 32 --hidden-dim 48 --epochs 10 --max-splits 3 --threads 3
if errorlevel 1 (
    echo [ERRO] Falha no treino FyNex-SeqNet.
    pause
    exit /b 1
)

echo.
echo [4/4] Avaliando Ensemble Hibrido v5 + Meta-Labeling + Monitor de Drift...
python train_ensemble_v5.py --threads 3
if errorlevel 1 (
    echo [ERRO] Falha na avaliacao do Ensemble v5.
    pause
    exit /b 1
)

echo.
echo ========================================================================
echo   Concluido! Modelos atualizados em models\ e registrados no banco.
echo   Reinicie o robo (reiniciar_sistema.bat) para recarregar o Shadow v5.
echo ========================================================================
pause
