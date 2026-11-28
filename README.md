# FyNex Quant AI

Robô de trading quantitativo para criptomoedas (**Binance Spot**) e monitoramento multi-ativos (**Forex, Metais, Commodities e Índices / Copiloto XTB**) com Machine Learning contínuo (Triple Barrier + validação walk-forward com purge + calibração Platt + auto-análise de erros), gestão de posição/risco com proteção OCO e dashboard web em tempo real.

## Arquitetura Modular

```text
IA FyNex/
├── core/                                # Núcleo de domínio e infraestrutura modularizada
│   ├── bot/                             # Orquestrador do loop de trading (extraído de trading_bot.py)
│   │   ├── runner.py                    # TradingBotRunner (ciclo de vida, lock, loop e heartbeat)
│   │   ├── model_lifecycle.py           # Carga/treino inicial, hot-reload em disco e retreino OOS
│   │   ├── inference.py                 # Inferência em candle fechado e despacho Demo/Live
│   │   └── live_proposal_pipeline.py    # Pipeline unificado pré-ordem, filtro Sniper e scanner multi-par
│   ├── data/                            # Repositórios SQLite compostos em core/database.py
│   │   ├── schema.py                    # DDL e migrações idempotentes
│   │   ├── candles_repo.py              # Persistência OHLCV
│   │   ├── predictions_repo.py          # Previsões e avaliação Triple Barrier / t+1
│   │   ├── state_repo.py                # Estado vivo Demo/Live, políticas e promoções
│   │   └── trades_repo.py               # Histórico e resumo de operações
│   ├── intelligence/                    # Inteligência macroeconômica e evolução
│   │   └── macro/                       # providers, scoring, store e evolution (facade em core/macro_intelligence.py)
│   ├── infra/                           # Infraestrutura compartilhada
│   │   ├── sqlite.py                    # Conexões WAL, PRAGMAs, migrações idempotentes e SchemaRegistry
│   │   ├── env_store.py                 # Leitura/escrita atômica do .env sob lock global + scrubbing
│   │   ├── cache.py                     # TTLCache thread-safe (LRU) e CooldownTracker
│   │   └── utils.py                     # Conversões finitas, timestamps UTC, tail_lines e tokens seguros
│   ├── ml/                              # Pipeline de Machine Learning
│   │   ├── features.py                  # 22 indicadores estacionários invariantes à escala
│   │   ├── labeling.py                  # Triple Barrier (fixa ou ATR) + create_target_for_profile
│   │   ├── calibration.py               # PlattCalibratedModel, DynamicCalibrator e limiar ótimo OOF
│   │   ├── persistence.py               # ModelPersistence atômico + promote_and_record_champion
│   │   └── training.py                  # RF/ET/HGB/Ensemble, walk-forward com purge e promoção
│   ├── trading/                         # Gestão de posições, risco, proteção de lucro e aprovações Live
│   │   ├── models.py                    # Dataclass Position
│   │   ├── store.py                     # PositionStore (SQLite)
│   │   ├── risk.py                      # RiskManager (limites diários e kill-switch STOP)
│   │   ├── profit_protection.py         # Breakeven + Trailing compartilhado entre live e backtest
│   │   ├── live_approvals.py            # Fila de aprovação do administrador para ordens reais
│   │   └── position_manager.py          # Orquestração Paper/Testnet/Live, reconciliação e OCO
│   ├── exchange/                        # Cliente Binance Spot (CCXT)
│   │   ├── _bridge.py                   # Ponte de compatibilidade com a facade binance_client
│   │   ├── config.py                    # Credenciais .env e resolve_environment (paper/testnet/live)
│   │   ├── connection.py                # Pool CCXT, failover de mirrors Spot, telemetria e health check
│   │   ├── market_data.py               # Ticker, order book, candles ao vivo e saldo em cache
│   │   ├── oco.py                       # Envio, monitoramento e cancelamento de ordens OCO
│   │   └── execution.py                 # Preflight, idempotência, reconciliação e ordens Spot
│   ├── notifications/                   # Alertas operacionais unificados
│   │   ├── telegram.py                  # Canal Telegram único (alertas + Copiloto XTB + aprovações)
│   │   ├── whatsapp.py                  # Canal WhatsApp CallMeBot com normalização E.164 e rate limit
│   │   └── daily_summary.py             # Despacho unificado, deduplicação e resumo diário agendado
│   ├── markets/                         # Catálogo multi-ativos, feed Forex/Commodities e mesa XTB
│   │   ├── catalog.py                   # MARKET_INSTRUMENTS (Cripto, Forex, Metais, Energia, Índices)
│   │   ├── yahoo_feed.py                # Cotações, candles e watchlist paralela com TTLCache
│   │   └── xtb_desk.py                  # Simulador da mesa XTB (XTBDeskStore)
│   ├── error_learning/                  # Motor de auto-análise de erros e aprendizado adaptativo
│   │   ├── detectors.py                 # Catálogo de causas-raiz e autópsia multi-parâmetro
│   │   ├── profile.py                   # Agregação de perfil adaptativo e avaliação de lições
│   │   ├── store.py                     # ErrorLearningStore (snapshots e post-mortems)
│   │   └── weighting.py                 # Hard-Example Weighting aplicado apenas no refit final
│   ├── database.py                      # Facade TradingDatabase composta por core/data/*
│   ├── market_data.py                   # Coleta OHLCV, backfill paginado e segmentos contíguos
│   ├── entry_guard.py                   # Guardião conservador de entradas, filtro Sniper e micro-banca
│   ├── macro_intelligence.py            # Facade -> core/intelligence/macro/*
│   ├── news_feed.py                     # Agregador RSS com classificação de categoria e sentimento
│   ├── forex_ai_trader.py               # Scanner autônomo Forex/Commodities com confluência técnica+macro
│   ├── xtb_copilot.py                   # Sinais prontos para xStation 5 (XTBCopilotStore)
│   ├── ai_chat.py                       # Assistente conversacional local (métricas 24h / 7d / 30d)
│   ├── logging_setup.py                 # Caminhos base, RotatingFileHandler Windows-safe e hooks
│   └── process.py                       # Lock atômico (bot.pid), parada (bot.stop) e utilitários CLI/CPU
├── dashboard/                           # Painel Web em Tempo Real (FastAPI + ES Modules)
│   ├── server.py                        # Entrypoint FastAPI + montagem de partials HTML + injeção CSRF
│   ├── security.py                      # Host/DNS Rebinding, Origin, Basic Auth fail-closed, CSP e CSRF
│   ├── schemas.py                       # Payloads Pydantic e padrões de validação
│   ├── bot_controller.py                # Controle do processo do robô (Demo/Live) com order_in_flight
│   ├── training_jobs.py                 # Worker e agendador automático de treinamento via dashboard
│   ├── services/                        # Camada de serviços (runtime, db_queries, finance, accounts, status)
│   ├── routers/                         # Routers finos por domínio (accounts, finance, status, market, binance, xtb, ai, alerts, bot)
│   ├── templates/                       # Layout modular server-side (index.html + 10 partials em partials/)
│   └── static/                          # Frontend modular (sem bundler, 100% compatível com CSP)
│       ├── style.css                    # Manifesto CSS importando 9 camadas consolidadas
│       ├── css/                         # 9 folhas limpas (tokens, base, layout, components, views, modal)
│       └── js/                          # 17 ES Modules (api, utils, state, finance_charts, live_approvals, etc.)
├── tests/                               # Suíte de testes automatizados (pytest)
├── trading_bot.py                       # Orquestrador principal e CLI do robô
├── train_ai.py                          # Treinamento histórico profundo e seleção de arquitetura
├── backtest.py                          # Backtest walk-forward com custos reais e paridade live
├── supervisor.py                        # Supervisor de processo com backoff exponencial
├── strategy_config.py                   # Perfis de estratégia por timeframe (TP, SL, ATR, horizonte)
├── binance_client.py                    # Facade de compatibilidade -> core.exchange
├── position_manager.py                  # Facade de compatibilidade -> core.trading
├── alerts.py                            # Facade de compatibilidade -> core.notifications
├── iniciar_ia_segundo_plano.bat         # Inicia o robô supervisionado em segundo plano (Windows)
├── iniciar_dashboard.bat                # Inicia o dashboard em http://localhost:8000
├── parar_ia.bat                         # Solicita parada limpa do robô
├── treinar_ia.bat                       # Executa treinamento histórico profundo
├── ver_logs.bat                         # Acompanha os logs ao vivo
├── .env.example                         # Modelo de variáveis de ambiente
├── requirements.txt                     # Dependências de produção
└── requirements-dev.txt                 # Dependências de desenvolvimento e testes
```

## Instalação

```bash
pip install -r requirements.txt
# Para rodar os testes:
pip install -r requirements-dev.txt
```

Copie `.env.example` para `.env` e ajuste as variáveis desejadas (por padrão o robô opera em `TRADING_MODE=paper`, com a trava `LIVE_TRADING_ENABLED = False` ativa por segurança).

## Uso Rápido

- **Treinar a IA com histórico longo (5.000 candles):** execute `treinar_ia.bat` ou `python train_ai.py --timeframe 5m --candles 5000`
- **Iniciar o robô em segundo plano:** execute `iniciar_ia_segundo_plano.bat` ou `python supervisor.py`
- **Iniciar o robô no terminal:** `python trading_bot.py --timeframe 5m --symbol BTC/USDT`
- **Abrir o dashboard:** execute `iniciar_dashboard.bat` ou `python -m uvicorn dashboard.server:app --host 127.0.0.1 --port 8000`
- **Acompanhar logs:** execute `ver_logs.bat`
- **Parar o robô com segurança:** execute `parar_ia.bat`
- **Executar backtest:** `python backtest.py`
- **Executar testes:** `pytest`
