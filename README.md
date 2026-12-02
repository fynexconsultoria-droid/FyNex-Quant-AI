# FyNex Quant AI

Robô de trading quantitativo multi-ativos conectado à **Exness / MetaTrader 5** (Ações EUA, Forex, Metais, Commodities, Índices e Criptomoedas) com Machine Learning contínuo (Triple Barrier + validação walk-forward com purge + calibração Platt + auto-análise de erros), inteligência macroeconômica/intermercados, gestão de risco com SL/TP nativos na corretora e dashboard web em tempo real.

## Arquitetura Modular

```text
IA FyNex/
├── core/                                # Núcleo de domínio e infraestrutura modularizada
│   ├── bot/                             # Orquestrador do loop de trading
│   │   ├── runner.py                    # TradingBotRunner (ciclo de vida, PID lock por conta, loop e heartbeat)
│   │   ├── model_lifecycle.py           # Carga/treino inicial, hot-reload em disco e retreino OOS
│   │   ├── inference.py                 # Inferência em candle fechado e despacho Demo/Live
│   │   └── live_proposal_pipeline.py    # Pipeline unificado pré-ordem, filtro Sniper e micro-banca
│   ├── mt5/                             # Integração MetaTrader 5 / Exness (Demo e Conta Real)
│   │   ├── config.py                    # Credenciais .env, validação segura de terminal_path e resolução de símbolos
│   │   └── client.py                    # Conexão IPC thread-safe, travas ACCOUNT_TRADE_MODE_REAL, ordens e SL/TP nativos
│   ├── data/                            # Repositórios SQLite compostos em core/database.py
│   │   ├── schema.py                    # DDL e migrações idempotentes
│   │   ├── candles_repo.py              # Persistência OHLCV com filtragem NaN/Inf
│   │   ├── predictions_repo.py          # Previsões e avaliação Triple Barrier por contagem de candles
│   │   ├── state_repo.py                # Estado vivo isolado Demo/Live, order_in_flight e promoções
│   │   └── trades_repo.py               # Histórico e resumo de operações
│   ├── intelligence/                    # Inteligência macroeconômica, política e intermercados
│   │   ├── intermarket.py               # Correlações cross-asset e risco político/tarifário
│   │   └── macro/                       # providers, scoring direcional, store e evolution
│   ├── infra/                           # Infraestrutura compartilhada
│   │   ├── sqlite.py                    # Conexões WAL, PRAGMAs, migrações idempotentes e SchemaRegistry
│   │   ├── env_store.py                 # Escrita atômica do .env sob lock OS inter-processo + scrubbing de segredos
│   │   ├── cache.py                     # TTLCache LRU com fallback stale + locks sharded
│   │   └── utils.py                     # Conversões finitas, timestamps UTC, tail_lines e tokens seguros
│   ├── ml/                              # Pipeline de Machine Learning (27 features causais)
│   │   ├── features.py                  # 27 indicadores estacionários invariantes à escala
│   │   ├── labeling.py                  # Triple Barrier (fixa ou ATR) + create_target_for_profile
│   │   ├── calibration.py               # PlattCalibratedModel, DynamicCalibrator e limiar OOF
│   │   ├── persistence.py               # ModelPersistence atômico com checksum SHA-256 obrigatório e gate Live
│   │   └── training.py                  # RF/ET/HGB/Ensemble, walk-forward com purge e promoção
│   ├── trading/                         # Gestão de posições, risco, proteção de lucro e aprovações Live
│   │   ├── models.py                    # Dataclass Position
│   │   ├── store.py                     # PositionStore (SQLite)
│   │   ├── risk.py                      # RiskManager fail-closed (limites diários e kill-switch STOP)
│   │   ├── profit_protection.py         # Breakeven + Trailing compartilhado entre live e backtest
│   │   ├── live_approvals.py            # Fila de aprovação humana (Dashboard/Telegram) para ordens reais
│   │   └── position_manager.py          # Orquestração Paper/Demo/Live, dimensionamento seguro de lotes e reconciliação MT5
│   ├── notifications/                   # Alertas operacionais unificados
│   │   ├── telegram.py                  # Canal Telegram (alertas + aprovações Live)
│   │   ├── whatsapp.py                  # Canal WhatsApp CallMeBot com normalização E.164 e rate limit
│   │   └── daily_summary.py             # Despacho unificado, deduplicação e resumo diário atômico
│   ├── markets/                         # Catálogo multi-ativos, feed Yahoo/MT5 e mesa multi-ativos
│   │   ├── catalog.py                   # MARKET_INSTRUMENTS (Ações EUA, Forex, Metais, Energia, Índices, Cripto)
│   │   ├── yahoo_feed.py                # Cotações, candles e watchlist paralela com TTLCache
│   │   └── xtb_desk.py                  # Motor da mesa multi-ativos com reserva atômica PENDING/CLOSING
│   ├── error_learning/                  # Motor de auto-análise de erros e aprendizado adaptativo
│   ├── forex_ai_trader.py               # Scanner autônomo Forex/Commodities/Índices com roteamento MT5
│   ├── stock_ai_trader.py               # Scanner autônomo de Ações EUA (CFDs Exness 1h + 1d)
│   ├── xtb_copilot.py                   # Registro de sinais prontos (XTBCopilotStore)
│   ├── news_feed.py                     # Agregador RSS com classificação de categoria e sentimento
│   ├── ai_chat.py                       # Assistente conversacional local (métricas 24h / 7d / 30d)
│   ├── logging_setup.py                 # Caminhos base, RotatingFileHandler Windows-safe e logs por conta
│   └── process.py                       # Lock atômico (`bot_demo.pid`/`bot_live.pid`), parada e controle de CPU
├── dashboard/                           # Painel Web em Tempo Real (FastAPI + ES Modules)
│   ├── server.py                        # Entrypoint FastAPI + montagem de partials HTML + injeção CSRF
│   ├── security.py                      # Host/DNS Rebinding, Origin, Basic Auth fail-closed, CSP e CSRF
│   ├── schemas.py                       # Payloads Pydantic e padrões de validação
│   ├── bot_controller.py                # Controle do processo do robô (Demo/Live) com order_in_flight
│   ├── training_jobs.py                 # Worker e agendador automático de treinamento via dashboard
│   ├── services/                        # Camada de serviços (runtime, db_queries, finance, accounts, status)
│   ├── routers/                         # Routers por domínio (accounts, finance, status, market, broker, xtb, ai, alerts, bot)
│   ├── templates/                       # Layout modular server-side (index.html + partials/)
│   └── static/                          # Frontend modular (ES Modules + CSS por camada)
├── tests/                               # Suíte de testes automatizados (pytest)
├── trading_bot.py                       # Orquestrador principal e CLI do robô
├── train_ai.py                          # Treinamento histórico profundo e seleção de arquitetura
├── backtest.py                          # Backtest walk-forward com custos reais e paridade live
├── supervisor.py                        # Supervisor de processo com backoff exponencial
├── reiniciar_sistema.py                 # Reinício seguro do Dashboard + Robô preservando order_in_flight
├── strategy_config.py                   # Perfis de estratégia por timeframe (TP, SL, ATR, horizonte)
├── iniciar_ia_segundo_plano.bat         # Inicia o robô Demo supervisionado em segundo plano (Windows)
├── iniciar_dashboard.bat                # Inicia o dashboard em http://127.0.0.1:8000
├── reiniciar_sistema.bat                # Reinicia Dashboard + Robô com segurança
├── parar_ia.bat                         # Solicita parada limpa do robô (Demo e Live)
├── treinar_ia.bat                       # Executa treinamento histórico profundo (1h, 5.000 candles)
├── ver_logs.bat                         # Acompanha o log mais recente ao vivo
├── .env.example                         # Modelo de variáveis de ambiente (fail-closed)
├── pyproject.toml                       # Configuração pytest / ruff
├── requirements.txt                     # Dependências de produção
└── requirements-dev.txt                 # Dependências de desenvolvimento e testes
```

## Instalação

```bash
pip install -r requirements.txt
# Para rodar os testes e lint:
pip install -r requirements-dev.txt
```

Copie `.env.example` para `.env` e ajuste as variáveis desejadas. Por padrão o robô opera em `TRADING_MODE=paper`, `LIVE_AUTO_EXECUTE=false` e com a trava `LIVE_TRADING_ENABLED = False` ativa por segurança.

## Segurança da Conta Real (Live)

- **Defesa em profundidade no MT5:** a camada `core/mt5/client.py` valida `mt5.account_info().trade_mode` no terminal conectado e bloqueia qualquer operação em conta `ACCOUNT_TRADE_MODE_REAL` se a configuração estiver em modo Demo, se `LIVE_TRADING_ENABLED=False` ou se o arquivo kill-switch `STOP` existir.
- **Gate quantitativo de promoção:** nenhum modelo pode ser promovido automaticamente para Conta Real sem passar por validação OOF positiva (`roc_auc >= 0.52`, `profit_factor >= 1.15`, `sim_pnl_pct > 0`, `holdout_precision_buy > 0`) e assinatura SHA-256 verificada em disco.
- **Autenticação do Dashboard:** configure `FYNEX_DASHBOARD_PASSWORD` no `.env` (obrigatório em qualquer exposição fora de `127.0.0.1`).

## Uso Rápido

- **Treinar a IA com histórico longo (5.000 candles em 1h):** execute `treinar_ia.bat` ou `python train_ai.py --timeframe 1h --candles 5000`
- **Iniciar o robô Demo em segundo plano:** execute `iniciar_ia_segundo_plano.bat` ou `python supervisor.py --account demo --timeframe 1h`
- **Iniciar o robô no terminal:** `python trading_bot.py --account demo --timeframe 1h --symbol BTC/USDT`
- **Abrir o dashboard:** execute `iniciar_dashboard.bat` ou `python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8000`
- **Reiniciar tudo com segurança:** execute `reiniciar_sistema.bat` ou `python reiniciar_sistema.py`
- **Acompanhar logs:** execute `ver_logs.bat`
- **Parar o robô com segurança:** execute `parar_ia.bat`
- **Executar backtest:** `python backtest.py`
- **Executar testes:** `python -m pytest -q`
