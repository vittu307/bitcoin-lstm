"""Indicadores técnicos calculados somente com o histórico disponível."""
from __future__ import annotations
import numpy as np
import pandas as pd
RAW_FEATURES = ["Open", "High", "Low", "Close", "Volume"]
MODEL_FEATURES = RAW_FEATURES + ["Return_1D", "Return_7D", "Return_30D", "SMA_7_Ratio", "SMA_21_Ratio", "EMA_12_Ratio", "EMA_26_Ratio", "RSI_14", "MACD", "Volatility_14", "High_Low_Range", "Volume_Change"]
TARGET = "Next_Return"

def add_technical_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Cria retornos, médias móveis, RSI, MACD, volatilidade e volume."""
    data = frame[RAW_FEATURES].copy().sort_index()
    close, volume = data["Close"], data["Volume"]
    returns = close.pct_change()
    delta = close.diff()
    gains = delta.clip(lower=0).rolling(14).mean()
    losses = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gains / losses.replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).fillna(100.0)
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    data["Return_1D"], data["Return_7D"], data["Return_30D"] = returns, close.pct_change(7), close.pct_change(30)
    data["SMA_7_Ratio"], data["SMA_21_Ratio"] = close / close.rolling(7).mean() - 1, close / close.rolling(21).mean() - 1
    data["EMA_12_Ratio"], data["EMA_26_Ratio"] = close / ema12 - 1, close / ema26 - 1
    data["RSI_14"], data["MACD"] = rsi / 100, (ema12 - ema26) / close
    data["Volatility_14"] = returns.rolling(14).std() * np.sqrt(365)
    data["High_Low_Range"] = (data["High"] - data["Low"]) / close
    data["Volume_Change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
    data[TARGET] = close.shift(-1) / close - 1
    return data.replace([np.inf, -np.inf], np.nan).dropna()
