# Melhoria de precisão — experimento técnico

A segunda versão do experimento deixou de prever diretamente o preço bruto. O alvo agora é o retorno percentual do fechamento do dia seguinte, e o preço exibido é reconstruído por `último fechamento × (1 + retorno previsto)`.

Foram adicionados 17 atributos ao modelo: OHLCV, retornos de 1, 7 e 30 dias, razões entre preço e SMA/EMA, RSI de 14 períodos, MACD normalizado, volatilidade anualizada de 14 dias, faixa máxima-mínima e variação de volume. Todos são calculados causalmente, usando apenas dados disponíveis até a data da janela.

A avaliação principal continua comparando a LSTM com o baseline de persistência. Também foi incluída validação walk-forward com três origens temporais expansivas, nas quais cada scaler e modelo são ajustados apenas com o histórico anterior ao bloco avaliado.

## Resultado da execução real

Na execução de 2026-11-29, o teste fixo teve 270 observações. A LSTM obteve MAE de **US$ 1.143,08**, RMSE de **US$ 1.550,98**, MAPE de **1,60%** e acurácia direcional de **48,89%**. O baseline obteve MAE de **US$ 1.069,51**, RMSE de **US$ 1.487,54** e MAPE de **1,49%**.

A validação walk-forward agregada obteve MAE de **US$ 1.777,57**, RMSE de **US$ 2.427,85**, acurácia direcional de **51,27%** e erro absoluto médio do retorno de **0,01979**. Os resultados mostram que a nova formulação reduziu o erro em relação à versão anterior, mas ainda não superou o baseline. Essa conclusão é mantida no dashboard para evitar alegações de precisão não sustentadas pelos dados.

A previsão operacional da execução foi retorno estimado de **+0,0016%**, equivalente a preço estimado de aproximadamente **US$ 59.303,63**, partindo de **US$ 59.302,68**.
