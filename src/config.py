from pathlib import Path
import os
from .feature_engineering import MODEL_FEATURES, RAW_FEATURES, TARGET
ROOT=Path(__file__).resolve().parents[1]
DATA_RAW=ROOT/'data'/'raw'; DATA_PROCESSED=ROOT/'data'/'processed'; MODELS=ROOT/'models'; RESULTS=ROOT/'results'; GRAPHS=RESULTS/'graphs'; METRICS=RESULTS/'metrics'; PREDICTIONS=RESULTS/'predictions'; DASHBOARD=ROOT/'dashboard'
SEED=int(os.getenv('BTC_LSTM_SEED','42')); SYMBOL='BTC-USD'; WINDOW_SIZE=30; FEATURES=MODEL_FEATURES

def ensure_directories():
    for path in (DATA_RAW,DATA_PROCESSED,MODELS,GRAPHS,METRICS,PREDICTIONS): path.mkdir(parents=True,exist_ok=True)
