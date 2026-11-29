# Plano de implementação — Bitcoin LSTM Predictor

## Arquitetura geral

O projeto terá quatro camadas separadas:

1. **Dados**: `src/data_collection.py` coleta `BTC-USD` via `yfinance`, valida o esquema, remove apenas inconsistências justificadas e salva `data/raw/bitcoin.csv`.
2. **Análise e preparação**: `src/exploratory_analysis.py` gera gráficos Matplotlib; `src/preprocessing.py` ordena, divide cronologicamente pela data-alvo, ajusta `MinMaxScaler` apenas no treino e constrói janelas de 30 dias.
3. **Modelo e avaliação**: `src/model.py` define a LSTM de uma camada; `src/train.py`, `src/evaluate.py` e `src/predict.py` treinam, avaliam contra o baseline ingênuo e exportam artefatos JSON/CSV/Keras.
4. **Apresentação**: `dashboard/index.html`, `style.css` e `script.js` carregam os JSON reais servidos pelo Flask. A interface não possui números de exemplo embutidos: quando os artefatos não existem, mostra estado de indisponibilidade.

`main.py` coordena coleta, EDA, treinamento, avaliação, previsão operacional e exportação. `server.py` serve o dashboard e arquivos de resultados em `0.0.0.0:3000`, permitindo Preview e execução local no VS Code.

## Decisões metodológicas

- Fonte: Yahoo Finance via `yfinance`, símbolo `BTC-USD`, últimos cinco anos, frequência diária.
- Variáveis: Open, High, Low, Close e Volume; alvo: Close do próximo dia.
- Divisão: cronológica por data-alvo em aproximadamente 70%/15%/15%; as janelas de validação/teste podem usar o histórico anterior, mas nenhum alvo posterior participa do treino.
- Escalonamento: dois `MinMaxScaler` ajustados somente nas linhas de treino: um para as cinco entradas e um para o alvo Close. A inversão usa a escala do alvo.
- Modelo: `LSTM(64) -> Dropout(0.2) -> Dense(1)`, Adam, MSE, batch 32, máximo 50 épocas, EarlyStopping com restauração dos melhores pesos.
- Avaliação: MAE, RMSE, MAPE e acurácia direcional na escala USD, comparados com a previsão do último fechamento conhecido nas mesmas datas.
- Reprodutibilidade: seed configurável, determinismo best-effort e metadados do experimento exportados.
- Transparência: nenhum resultado será inventado; a conclusão acadêmica será marcada como dependente da execução real.

## Design do dashboard

Estilos considerados: terminal editorial de pesquisa (0,07), glassmorphism corporativo (0,05), **terminal financeiro editorial** (0,08). Escolhido: **terminal financeiro editorial**.

- **Movimento**: dashboard de mercado com leitura de terminal, mas com hierarquia editorial acadêmica.
- **Princípios**: evidência antes de decoração; contraste para leitura; estados positivos/negativos explícitos; densidade controlada.
- **Cores**: azul-marinho/grafite para estabilidade, ciano como eixo de navegação e verde/vermelho somente para variações e alertas.
- **Layout**: cabeçalho compacto e uma coluna de narrativa com blocos assimétricos, cards de métricas e painéis largos para séries temporais.
- **Assinaturas**: faixa de status de dados; marcador `BTC / LSTM`; linhas de gráfico com brilho sutil e grades discretas.
- **Interação**: filtros de período, tooltips, cards atualizados pelos JSON e mensagens de estado para artefatos ausentes.
- **Animação**: apenas entradas suaves e transições curtas; nenhuma animação que prejudique leitura de valores.
- **Tipografia**: `Space Grotesk` para títulos e `IBM Plex Mono` para dados, com fallback local sans/monospace.
- **Essência**: laboratório visual de séries temporais para explicar, não vender, uma previsão de mercado; preciso, transparente e didático.
- **Voz**: títulos diretos e notas metodológicas curtas, por exemplo “O que o modelo realmente viu” e “Sem dados, sem narrativa”.
- **Marca**: wordmark `BTC / LSTM` com barra vertical e um pequeno traço ascendente simbolizando janela temporal.

## Estrutura prevista

```text
bitcoin-lstm/
├── data/raw/bitcoin.csv
├── data/processed/
├── models/lstm_model.keras
├── results/{graphs,metrics,predictions}
├── dashboard/{index.html,style.css,script.js}
├── src/{config,data_collection,exploratory_analysis,preprocessing,model,train,evaluate,predict}.py
├── tests/
├── main.py
├── server.py
├── requirements.txt
├── README.md
└── docs/relatorio_academico.md
```

## Fluxo de build e validação

1. Criar arquivos e diretórios.
2. Compilar todos os módulos Python e executar testes unitários sem rede.
3. Instalar dependências em ambiente virtual e executar o pipeline real, se TensorFlow/yfinance estiverem disponíveis.
4. Conferir os artefatos JSON, CSV, gráficos e modelo; não declarar treinamento realizado se uma dependência ou a fonte remota falhar.
5. Subir Flask, verificar `GET /`, `GET /manus-routes.json` e carregamento dos assets.
6. Executar teste de integração do dashboard e revisar a conexão entre os nomes dos JSON e os campos consumidos em JavaScript.

## Dependências

Python 3.10+; pandas, numpy, yfinance, scikit-learn, matplotlib, tensorflow-cpu, Flask e pytest. O Chart.js será carregado por CDN no dashboard, com mensagem de degradação caso a rede esteja indisponível.
