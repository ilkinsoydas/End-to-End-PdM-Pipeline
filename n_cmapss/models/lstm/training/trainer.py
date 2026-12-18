"""Vanilla LSTM training with independent outer evaluation."""
from time import perf_counter

import numpy as np
import tensorflow as tf

from ..architectures.lstm_architectures import build_vanilla_lstm
from .reproducibility import reset_seed
from .scaling import inverse_rul, scale_targets


def run_variant(data, seed, SCALE_TARGET=True):
    """Use pre-scaled inputs, raw RUL labels and inner validation for stopping."""
    (x, y), (xi, yi), (xo, yo) = data
    target, inner_target, mean, std = scale_targets(y, yi, SCALE_TARGET)

    reset_seed(seed)
    model = build_vanilla_lstm(units=32, dropout=0.2)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="mse", metrics=["mae"])
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    start = perf_counter()
    history = model.fit(
        x, target, validation_data=(xi, inner_target), batch_size=64,
        epochs=50, shuffle=True, callbacks=[stop], verbose=2
    ).history
    seconds = perf_counter() - start
    predictions = inverse_rul(model.predict(xo, verbose=0).ravel(), mean, std)
    assert predictions.shape == yo.shape
    error = predictions.astype(np.float64) - yo
    return {
        "SCALE_TARGET": SCALE_TARGET, "target_offset": mean, "target_scale": std,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "best_epoch": int(np.argmin(history["val_loss"])) + 1,
        "training_seconds": seconds,
        "loss_units": "standardized_RUL_squared" if SCALE_TARGET else "RUL_squared",
        "loss": list(map(float, history["loss"])),
        "val_loss": list(map(float, history["val_loss"])),
    }
