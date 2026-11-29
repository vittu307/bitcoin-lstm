# TODO — Bitcoin LSTM Predictor

## Pipeline de dados e análise

- [x] Coletar automaticamente os últimos cinco anos de `BTC-USD` com `yfinance`, salvar o CSV original e validar datas, ausências, duplicatas, valores inválidos, colunas e quantidade de observações.
- [x] Gerar e salvar os cinco gráficos exploratórios: fechamento, volume, OHLC, distribuição de retornos e volatilidade histórica.
- [x] Ordenar e preparar os dados com as cinco variáveis, `MinMaxScaler`, janela de 30 dias e alvo Close do dia seguinte.
- [x] Dividir cronologicamente por data-alvo em aproximadamente 70% treino, 15% validação e 15% teste, sem embaralhamento e sem vazamento futuro.

## Modelo, avaliação e previsão

- [x] Implementar `LSTM(64)`, `Dropout(0.2)` e `Dense(1)` com Adam/MSE, batch size 32, até 50 épocas, EarlyStopping e restauração dos melhores pesos.
- [x] Salvar o modelo em `.keras` e a história de treinamento.
- [x] Calcular MAE, RMSE, MAPE e acurácia direcional após inversão para USD.
- [x] Comparar com o baseline do último fechamento conhecido usando exatamente as datas de teste.
- [x] Gerar gráficos de real versus previsto, perda de treino/validação e resíduos; salvar tabela de métricas.
- [x] Gerar a previsão operacional usando os 30 dias mais recentes, exibindo data de referência, último fechamento, estimativa e variação percentual, sem tratar a estimativa como garantia.

## Dashboard e integração

- [x] Implementar dashboard responsivo apenas com HTML5, CSS3 e JavaScript, em tema escuro azul-marinho/grafite, com verde/vermelho para variações.
- [x] Carregar `summary.json`, `metrics.json`, `predictions.json`, `historical_data.json` e `training_history.json` gerados pelo Python.
- [x] Exibir visão geral, histórico com filtros 30d/90d/1 ano/completo, fluxo da IA, resultados do treinamento, real versus previsto, tabela LSTM versus baseline e limitações.
- [x] Mostrar claramente o estado de resultados indisponíveis quando os JSON ainda não existirem; não exibir números fictícios.
- [x] Servir a interface com Flask, incluindo `manus-routes.json` e instruções para VS Code/Windows.

## Documentação e qualidade

- [x] Documentar instalação, execução, troubleshooting e interpretação acadêmica no README.
- [x] Criar estrutura de relatório acadêmico com fontes reais e seção de resultados dependente da execução.
- [x] Garantir comentários em português, seed, tratamento específico de erros e separação entre coleta, treino, avaliação e previsão.
- [x] Executar compilação, testes automatizados, teste de integração HTTP e revisão de campos JSON consumidos no dashboard.
- [ ] Atualizar este arquivo somente com evidências concretas de cada resultado concluído.

## Melhorias adicionais solicitadas — concluídas

- [x] Gerar `data_integrity.json` com linhas recebidas e finais, ausências, duplicidades, colunas, datas e valores inválidos.
- [x] Salvar sequências de treino, validação e teste em `data/processed/`, com datas-alvo, `scalers.json` e resumo das partições.
- [x] Expandir docstrings e comentários acadêmicos em coleta, pré-processamento e análise exploratória.
- [x] Adicionar ao dashboard os detalhes do experimento e a explicação visual do controle contra data leakage.
- [x] Criar `update_dashboard.py` para executar coleta, processamento, treinamento, avaliação e atualização dos artefatos com um único comando.

## Reformulação de precisão — concluída

- [x] Trocar o alvo de preço bruto por retorno percentual do próximo dia.
- [x] Adicionar retornos de múltiplos horizontes, SMA/EMA, RSI, MACD, volatilidade, faixa diária e volume.
- [x] Reconstruir o preço estimado para manter a interface interpretável.
- [x] Implementar validação walk-forward com três origens temporais expansivas.
- [x] Registrar métricas de preço, retorno, direção e comparação com o baseline.
