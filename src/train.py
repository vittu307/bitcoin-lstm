from pathlib import Path
import json
from tensorflow import keras
from .config import MODELS, METRICS
from .model import build_model, set_seed


def train_model(data, output_path: Path = MODELS / "lstm_model.keras", epochs: int = 50, batch_size: int = 32):
    set_seed()
    model = build_model(data.X_train.shape[1], data.X_train.shape[2])
    callback = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    history = model.fit(data.X_train, data.y_train, validation_data=(data.X_val, data.y_val), epochs=epochs, batch_size=batch_size, shuffle=False, callbacks=[callback], verbose=1)
    output_path.parent.mkdir(parents=True, exist_ok=True); model.save(output_path)
    history_data = {key: [float(value) for value in values] for key, values in history.history.items()}
    (METRICS / "training_history.json").parent.mkdir(parents=True, exist_ok=True)
    (METRICS / "training_history.json").write_text(json.dumps(history_data, indent=2), encoding="utf-8")
    return model, history_data
