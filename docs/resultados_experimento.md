# Resultados efetivamente obtidos

Esta seção foi preenchida após a execução real do pipeline em 14/11/2026, usando dados coletados automaticamente de `BTC-USD` pelo Yahoo Finance.

## Configuração executada

Foram coletadas 1.831 observações diárias entre 2021-11-10 e 2026-11-14, com as variáveis Open, High, Low, Close e Volume. O modelo usou janelas de 30 dias, divisão cronológica por data-alvo, escalonamento ajustado no treino, LSTM com 64 unidades, dropout de 0,2 e uma saída densa. O EarlyStopping encerrou o treinamento na época 19, restaurando os melhores pesos da época 11.

O conjunto de teste possui 275 alvos do dia seguinte.

## Métricas na escala original

| Modelo | MAE (USD) | RMSE (USD) | MAPE | Acurácia direcional |
|---|---:|---:|---:|---:|
| LSTM | 2.079,50 | 2.890,83 | 2,91% | 52,36% |
| Baseline — último fechamento | 1.087,92 | 1.507,84 | 1,51% | n/a |

A acurácia direcional do baseline é não aplicável porque o baseline não produz uma direção; ele simplesmente repete o último fechamento. O valor não foi convertido artificialmente em 0%.

## Discussão

Neste experimento, o baseline foi superior à LSTM nas três métricas de erro. A LSTM apresentou acurácia direcional de 52,36%, próxima de uma vantagem pequena sobre uma decisão aleatória, mas isso não compensou o erro absoluto maior. Portanto, a resposta desta execução é que a arquitetura testada não superou o modelo de referência no período e divisão utilizados.

Essa conclusão não invalida o uso acadêmico da LSTM: ela evidencia a importância de comparar contra um baseline forte, especialmente em séries com persistência temporal. Melhorias futuras devem avaliar walk-forward validation, regularização e features adicionais, sem alterar retrospectivamente as métricas já obtidas.

## Previsão operacional

Na data de referência 2026-11-14, o último fechamento conhecido foi **US$ 64.498,21**. A previsão da LSTM para o próximo fechamento foi **US$ 70.528,05**, uma variação estimada de **+9,35%**. Esta é uma previsão do modelo, não uma garantia de comportamento do mercado e não constitui recomendação de investimento.

Os valores acima foram lidos dos arquivos `results/summary.json` e `results/metrics/metrics.json`. Os gráficos, previsões individuais e histórico completo permanecem nos diretórios `results/graphs/`, `results/predictions/` e `results/`.
