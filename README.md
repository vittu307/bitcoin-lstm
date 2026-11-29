# Bitcoin LSTM Predictor

Projeto acadêmico de previsão do fechamento diário do Bitcoin (`BTC-USD`) com uma rede LSTM e dashboard web. O pipeline coleta dados reais do Yahoo Finance, salva o CSV bruto, gera análise exploratória, prepara janelas temporais de 30 dias, treina a rede, avalia contra um baseline ingênuo e exporta JSONs consumidos pelo dashboard.

## Requisitos

Python 3.10 ou superior e acesso à internet durante a coleta. No Windows, abra a pasta no VS Code e use o terminal PowerShell. TensorFlow pode exigir uma versão de Python suportada; se a instalação falhar, confira a matriz oficial do TensorFlow antes de trocar a versão.

## Instalação no VS Code

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

No Linux/macOS, use `python3 -m venv .venv` e `source .venv/bin/activate`.

## Execução completa

```bash
python main.py
python server.py
```

Abra `http://localhost:3000`. A primeira execução coleta os últimos cinco anos e pode levar alguns minutos durante o treinamento. O pipeline cria `data/raw/bitcoin.csv`, `models/lstm_model.keras`, gráficos em `results/graphs/`, métricas em `results/metrics/`, previsões em `results/predictions/` e JSONs de integração em `results/`.

Para testar sem treinar: `python -m pytest -q` e `python -m compileall src main.py server.py tests`.

## Metodologia

A divisão é cronológica por data-alvo, em aproximadamente 70%/15%/15%. Os 30 dias anteriores à previsão podem atravessar o limite de uma partição como histórico observado, mas o alvo da sequência é atribuído a uma única partição. Os escalonadores MinMax são ajustados somente com as linhas de treinamento. O baseline prevê que o próximo fechamento será igual ao último fechamento conhecido.

As métricas MAE, RMSE, MAPE e acurácia direcional são calculadas depois da inversão para USD. Se a LSTM não superar o baseline, o dashboard e os arquivos preservam essa informação.

## Dashboard

O frontend é HTML5/CSS3/JavaScript puro e usa Chart.js por CDN. Ele lê somente JSON gerado pelo Python. Se os JSONs não existirem, mostra “Aguardando execução do pipeline” e não apresenta valores inventados. O Flask serve a aplicação na porta 3000 para que caminhos relativos e carregamento dos JSONs funcionem no navegador.

## Limitações e reprodutibilidade

A seed padrão é 42 e pode ser alterada com `BTC_LSTM_SEED`. A coleta depende da disponibilidade do Yahoo Finance. O modelo não considera notícias, fatores macroeconômicos, política, liquidez ou eventos extraordinários. Uma previsão histórica não é garantia de comportamento futuro nem recomendação de investimento.

## Estrutura

`src/` contém coleta, EDA, pré-processamento, modelo, treino, avaliação e previsão. `main.py` coordena o pipeline. `server.py` serve o dashboard. `docs/relatorio_academico.md` fornece o esqueleto do relatório e lista referências reais para fundamentação.

## Melhorias adicionadas

O pipeline agora gera `results/metrics/data_integrity.json` com a fonte, período solicitado, colunas recebidas e verificadas, valores ausentes por coluna, duplicidades removidas, valores inválidos, datas disponíveis e resultado de cada verificação.

Os dados processados ficam em `data/processed/`. São salvos três arquivos `.npz` com as sequências de treino, validação e teste, três CSVs com as datas-alvo, `scalers.json` com os parâmetros dos normalizadores e `processed_data_summary.json` com os tamanhos das partições.

O dashboard ganhou a seção **Detalhes do experimento**, que mostra fonte, período, observações, tamanho das partições, variáveis, colunas verificadas, duplicidades removidas e a explicação do controle contra data leakage.

Para atualizar tudo com um único comando, use:

```powershell
python update_dashboard.py
```

Esse comando coleta os dados mais recentes, recria o relatório de integridade, salva as sequências processadas, treina o modelo, recalcula as métricas, atualiza a previsão operacional e reescreve os gráficos e JSONs consumidos pelo dashboard.

## Experimento técnico para melhorar a precisão

O pipeline atualizado prevê o retorno percentual do próximo dia, em vez de prever diretamente o preço bruto. O preço é reconstruído para exibição usando o último fechamento conhecido. Além do OHLCV, o modelo usa retornos de múltiplos horizontes, médias móveis, EMA, RSI, MACD, volatilidade, faixa diária e variação de volume.

A validação adicional usa três blocos walk-forward com janela expansiva. Em cada bloco, o modelo e os scalers são ajustados somente com dados anteriores à origem da previsão. O arquivo `results/metrics/walk_forward.json` registra os resultados por fold e o agregado.

Para repetir o experimento atualizado:

```powershell
python update_dashboard.py
```

A execução real mais recente está documentada em `docs/melhoria_precisao.md`.
