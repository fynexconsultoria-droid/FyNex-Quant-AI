@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo =========================================================
echo       Acompanhamento ao Vivo dos Logs da IA
echo =========================================================
echo Pressione Ctrl + C para sair desta visualização.
echo (O robô continuará rodando normalmente em segundo plano).
echo.
powershell -Command "$cands = @('logs\trading_bot_live.log','logs\trading_bot_demo.log','logs\trading_bot.log','trading_bot.log') | Where-Object { Test-Path $_ } | Sort-Object { (Get-Item $_).LastWriteTime } -Descending; if ($cands) { $f = $cands[0]; Write-Host ('Acompanhando: ' + $f); Get-Content $f -Encoding UTF8 -Wait -Tail 35 } else { Write-Host 'Arquivo de log ainda não gerado. Inicie o robô primeiro.' }"
