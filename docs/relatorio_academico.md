# Relatório acadêmico — Previsão do Bitcoin com LSTM

## 1. Introdução

Este trabalho investiga a utilização de redes neurais recorrentes do tipo Long Short-Term Memory para estimar o fechamento diário do Bitcoin a partir de seu histórico OHLCV.

## 2. Problema e objetivos

**Problema:** é possível utilizar uma LSTM para estimar o fechamento futuro do Bitcoin com base em movimentações históricas?

**Objetivo geral:** desenvolver e avaliar um modelo LSTM reproduzível para o próximo fechamento diário de BTC-USD.

**Objetivos específicos:** coletar dados, explorar, preparar sem vazamento, treinar, avaliar contra baseline e apresentar os resultados em dashboard.

## 3. Fundamentação teórica

Redes recorrentes processam sequências mantendo estado ao longo do tempo. A LSTM introduz portas de entrada, esquecimento e saída para controlar o fluxo de informação e reduzir problemas de dependência de longo prazo. A arquitetura deste projeto é deliberadamente simples para manter a interpretação acadêmica e evitar complexidade desnecessária.

## 4. Dataset e metodologia

Os dados são coletados automaticamente de Yahoo Finance por `yfinance`, com Open, High, Low, Close e Volume. A frequência é diária e o período nominal é de cinco anos. As sequências usam 30 dias para prever o Close do dia seguinte. A divisão é cronológica por data-alvo, com escalonamento ajustado somente no treino.

## 5. Arquitetura e treinamento

A rede possui uma camada LSTM com 64 unidades, dropout de 0,2 e uma camada densa de saída. Utiliza Adam, MSE, batch size 32, máximo de 50 épocas e EarlyStopping com restauração dos melhores pesos.

## 6. Avaliação quantitativa

São reportados MAE, RMSE, MAPE e acurácia direcional na escala original em USD. O baseline é o último fechamento conhecido. Os resultados definitivos devem ser transcritos de `results/metrics/metrics.json` após uma execução real; não preencher esta seção com valores estimados.

## 7. Resultados e discussão

Preencher após a execução real com: quantidade de observações, datas, épocas, melhor época, tabela LSTM versus baseline, gráficos e discussão transparente sobre eventual superioridade ou inferioridade do modelo.

## 8. Limitações e melhorias futuras

O experimento não incorpora notícias, indicadores macroeconômicos, sentimento, liquidez ou regimes de mercado. O mercado é não estacionário e altamente volátil. Melhorias possíveis incluem validação walk-forward, modelos multivariados com indicadores técnicos, comparação com XGBoost/GRU e calibração de intervalos de incerteza.

## 9. Conclusão

Redigir somente depois da avaliação real, respondendo ao problema de pesquisa sem transformar desempenho histórico em recomendação de investimento.

## 10. Referências

1. Hochreiter, S.; Schmidhuber, J. **Long Short-Term Memory**. *Neural Computation*, 9(8), 1997, p. 1735–1780. DOI: 10.1162/neco.1997.9.8.1735.
2. TensorFlow. **Keras LSTM layer documentation**. https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM
3. TensorFlow. **Keras EarlyStopping callback documentation**. https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping
4. yfinance documentation. **yfinance: Yahoo Finance market data downloader**. https://ranaroussi.github.io/yfinance/
5. scikit-learn documentation. **MinMaxScaler**. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html
6. Fama, E. F. **The Behavior of Stock-Market Prices**. *The Journal of Business*, 38(1), 1965, p. 34–105. DOI: 10.1086/294743.
