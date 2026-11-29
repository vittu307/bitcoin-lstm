import os
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from .config import SEED


def set_seed(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)


def build_model(window_size: int, n_features: int) -> keras.Model:
    model = keras.Sequential([
        keras.layers.Input(shape=(window_size, n_features)),
        keras.layers.LSTM(64),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse")
    return model
