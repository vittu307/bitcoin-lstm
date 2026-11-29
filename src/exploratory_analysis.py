"""Análise exploratória das séries de preço e volume do Bitcoin.

Os gráficos são artefatos do experimento, não ilustrações fictícias. Cada
visualização responde a uma pergunta distinta sobre tendência, liquidez,
faixa intradiária, distribuição de retornos e risco observado.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import GRAPHS


def run_eda(frame: pd.DataFrame, output_dir: Path = GRAPHS) -> list[Path]:
    """Gera cinco gráficos exploratórios e retorna os caminhos criados.

    O fechamento mostra tendência e regimes de preço; o volume ajuda a
    identificar períodos de maior atividade; o OHLC mostra a faixa diária;
    os retornos ajudam a observar assimetria e caudas; e a volatilidade
    anualizada em janela móvel resume a variação recente do risco.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = frame.copy().sort_index()
    returns = frame["Close"].pct_change().dropna()
    # Multiplicar o desvio-padrão diário por raiz de 365 anualiza a medida.
    volatility = returns.rolling(30).std().dropna() * (365**0.5)
    plt.style.use("seaborn-v0_8-darkgrid")
    paths: list[Path] = []

    # Tendência do fechamento: útil para contextualizar os regimes do período.
    charts = [
        ("close_history.png", "Evolução histórica do fechamento", frame[["Close"]], "Preço (USD)"),
        ("volume.png", "Volume diário negociado", frame[["Volume"]], "Volume"),
        ("ohlc.png", "Abertura, máxima, mínima e fechamento", frame[["Open", "High", "Low", "Close"]], "Preço (USD)"),
    ]
    for filename, title, data, ylabel in charts:
        fig, ax = plt.subplots(figsize=(12, 5))
        data.plot(ax=ax)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Data")
        fig.tight_layout()
        path = output_dir / filename
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)

    # Histograma de retornos: evidencia concentração, dispersão e eventos extremos.
    fig, ax = plt.subplots(figsize=(10, 5))
    returns.hist(ax=ax, bins=60, color="#25d695")
    ax.set_title("Distribuição dos retornos diários")
    ax.set_xlabel("Retorno")
    ax.set_ylabel("Frequência")
    fig.tight_layout()
    path = output_dir / "returns_distribution.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(path)

    # Volatilidade móvel: compara a intensidade do risco ao longo do tempo.
    fig, ax = plt.subplots(figsize=(12, 5))
    volatility.plot(ax=ax, color="#36b9ff")
    ax.set_title("Volatilidade histórica anualizada (janela de 30 dias)")
    ax.set_ylabel("Volatilidade")
    ax.set_xlabel("Data")
    fig.tight_layout()
    path = output_dir / "volatility.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(path)
    return paths
