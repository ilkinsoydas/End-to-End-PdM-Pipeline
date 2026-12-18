import gc
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.lstm.architectures.lstm_architectures import build_vanilla_lstm
from features.feature_engineering import append_hpc_pressure_ratio_channel
from preprocessing.config import DATA_PATH, WINDOW_SIZE
from preprocessing.data_loader import load_feature_names


OUTPUT_DIR = PROJECT_ROOT / "processed" / "experiments"
METRICS_PATH = OUTPUT_DIR / "pressure_ratio_ablation_metrics.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "pressure_ratio_ablation_predictions.csv"
WORKBOOK_PATH = OUTPUT_DIR / "pressure_ratio_ablation.xlsx"

STRIDE = 256
SEED = 42
UNITS = 64
DROPOUT = 0.2
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
VARIANTS = {
    "baseline_18ch": 18,
    "physics_19ch": 19,
}


def load_experiment_sequences(
    feature_names: list[str],
    stride: int = STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if stride != WINDOW_SIZE:
        raise ValueError("This ablation requires Window 256 — Stride 256.")

    with h5py.File(DATA_PATH, mode="r") as h5_file:
        identifiers = h5_file["A_dev"][:, :2].astype(np.int32)
        rul_values = h5_file["Y_dev"][:, 0].astype(np.float32)
        units = identifiers[:, 0]
        cycles = identifiers[:, 1]
        changed = (units[1:] != units[:-1]) | (cycles[1:] != cycles[:-1])
        starts = np.concatenate(([0], np.flatnonzero(changed) + 1))
        ends = np.concatenate((starts[1:], [len(units)]))

        window_count = sum(
            1 + (end - start - WINDOW_SIZE) // stride
            for start, end in zip(starts, ends)
            if end - start >= WINDOW_SIZE
        )
        sequences = np.empty(
            (window_count, WINDOW_SIZE, len(feature_names) + 1),
            dtype=np.float32,
        )
        targets = np.empty(window_count, dtype=np.float32)
        window_units = np.empty(window_count, dtype=np.int32)
        window_ids = np.arange(window_count, dtype=np.int32)

        output_index = 0
        for flight_start, flight_end in zip(starts, ends):
            flight_length = int(flight_end - flight_start)
            if flight_length < WINDOW_SIZE:
                continue

            flight_values = np.concatenate(
                [
                    h5_file["W_dev"][flight_start:flight_end],
                    h5_file["X_s_dev"][flight_start:flight_end],
                ],
                axis=1,
            ).astype(np.float32)

            for local_start in range(
                0,
                flight_length - WINDOW_SIZE + 1,
                stride,
            ):
                global_start = int(flight_start + local_start)
                raw_window = flight_values[local_start:local_start + WINDOW_SIZE]
                sequences[output_index] = append_hpc_pressure_ratio_channel(
                    raw_window,
                    feature_names,
                )
                targets[output_index] = rul_values[global_start]
                window_units[output_index] = units[global_start]
                output_index += 1
                if output_index % 2000 == 0:
                    print(
                        f"Loaded stride-{stride} windows: "
                        f"{output_index}/{window_count}",
                        flush=True,
                    )

    if output_index != window_count:
        raise ValueError(
            f"Loaded {output_index} windows; expected {window_count}."
        )

    if not np.isfinite(sequences).all() or not np.isfinite(targets).all():
        raise ValueError("Experiment data contains non-finite values.")

    return sequences, targets, window_units, window_ids


def scale_sequences(
    train: np.ndarray,
    validation: np.ndarray,
    n_features: int,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(
        train.reshape(-1, n_features)
    ).reshape(train.shape).astype(np.float32)
    validation_scaled = scaler.transform(
        validation.reshape(-1, n_features)
    ).reshape(validation.shape).astype(np.float32)
    return train_scaled, validation_scaled


def fit_and_predict(
    train_sequences: np.ndarray,
    train_targets: np.ndarray,
    validation_sequences: np.ndarray,
    n_features: int,
) -> np.ndarray:
    train_scaled, validation_scaled = scale_sequences(
        train_sequences,
        validation_sequences,
        n_features,
    )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = build_vanilla_lstm(
        units=UNITS,
        dropout=DROPOUT,
        window_size=WINDOW_SIZE,
        n_features=n_features,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"],
    )
    model.fit(
        train_scaled,
        train_targets,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
    )
    predictions = model.predict(validation_scaled, verbose=0).reshape(-1)
    del model, train_scaled, validation_scaled
    gc.collect()
    return predictions.astype(np.float32)


def write_results(
    metrics: pd.DataFrame,
    predictions: pd.DataFrame,
    input_features: list[str],
) -> None:
    pivot = metrics.pivot(
        index="validation_motor",
        columns="variant",
        values=["mae", "rmse"],
    )
    pivot.columns = [f"{metric}_{variant}" for metric, variant in pivot.columns]
    paired = pivot.reset_index()
    paired["delta_mae_19_minus_18"] = (
        paired["mae_physics_19ch"] - paired["mae_baseline_18ch"]
    )
    paired["delta_rmse_19_minus_18"] = (
        paired["rmse_physics_19ch"] - paired["rmse_baseline_18ch"]
    )

    summary = (
        metrics.groupby("variant", as_index=False)
        .agg(
            engines=("validation_motor", "nunique"),
            macro_mean_mae=("mae", "mean"),
            macro_std_mae=("mae", "std"),
            macro_mean_rmse=("rmse", "mean"),
            macro_std_rmse=("rmse", "std"),
        )
    )
    notes = pd.DataFrame(
        [
            ("Purpose", "Exploratory paired ablation: baseline 18 channels vs. the same channels plus Ps30/P24."),
            ("Windowing", "Window size 256, stride 256. Windows advance contiguously within each flight; only a final tail shorter than 256 samples is omitted."),
            ("Inputs", "Per-timestep ratio is appended as channel 19; each sequence has 256 steps."),
            ("Model", "Vanilla LSTM(64), dropout=0.2, Dense(32, relu), Dense(1), Adam(lr=0.001), MSE."),
            ("Training", "30 epochs, batch size 64, seed 42. Outer validation motor is not passed to model.fit."),
            ("Scaling", "StandardScaler is fit only on the five outer training engines, across their timesteps."),
            ("Evaluation", "Leave-one-engine-out across six development engines; per-engine MAE/RMSE and an equally weighted engine macro-average."),
            ("Selection caveat", "The ratio was explored using all six development engines, so these results are exploratory, not independent confirmation."),
            ("Test-set boundary", "Official test engines 11, 14, and 15 are not loaded or used."),
            ("Physics caveat", "Ps30 is static pressure and P24 is total pressure; Ps30/P24 is an approximate proxy, not the canonical total-to-total HPC ratio."),
        ],
        columns=["Item", "Details"],
    )
    feature_frame = pd.DataFrame(
        {
            "channel_index": range(len(input_features) + 1),
            "feature": [*input_features, "HPC_Pressure_Ratio_Proxy (Ps30/P24)"],
            "variant": ["Both"] * len(input_features) + ["Physics-based only"],
        }
    )

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    with pd.ExcelWriter(WORKBOOK_PATH, engine="openpyxl") as writer:
        notes.to_excel(writer, sheet_name="Protocol", index=False)
        feature_frame.to_excel(writer, sheet_name="Input_Channels", index=False)
        metrics.to_excel(writer, sheet_name="Fold_Metrics", index=False)
        paired.to_excel(writer, sheet_name="Paired_Deltas", index=False)
        summary.to_excel(writer, sheet_name="Macro_Summary", index=False)
        predictions.to_excel(writer, sheet_name="Predictions", index=False)


def run_experiment() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"N-CMAPSS data file not found: {DATA_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_names = load_feature_names()
    sequences, targets, window_units, window_ids = load_experiment_sequences(
        feature_names,
    )
    engines = sorted(np.unique(window_units).tolist())

    if sequences.shape[1:] != (WINDOW_SIZE, len(feature_names) + 1):
        raise ValueError(f"Unexpected sequence shape: {sequences.shape}")
    if len(engines) != 6:
        raise ValueError(f"Expected six development engines, found {engines}.")

    metric_rows = []
    prediction_frames = []
    for fold_number, validation_motor in enumerate(engines, start=1):
        train_units = set(engines) - {validation_motor}
        train_mask = np.isin(window_units, list(train_units))
        validation_mask = window_units == validation_motor
        if np.any(np.isin(window_units[train_mask], [validation_motor])):
            raise ValueError("Training and validation engines overlap.")

        validation_predictions = {}
        for variant, n_features in VARIANTS.items():
            train_sequences = sequences[train_mask, :, :n_features]
            validation_sequences = sequences[validation_mask, :, :n_features]
            predictions = fit_and_predict(
                train_sequences,
                targets[train_mask],
                validation_sequences,
                n_features,
            )
            true_values = targets[validation_mask]
            mae = float(np.mean(np.abs(true_values - predictions)))
            rmse = float(np.sqrt(np.mean((true_values - predictions) ** 2)))
            metric_rows.append(
                {
                    "fold": fold_number,
                    "validation_motor": validation_motor,
                    "variant": variant,
                    "window_size": WINDOW_SIZE,
                    "stride": STRIDE,
                    "seed": SEED,
                    "epochs": EPOCHS,
                    "batch_size": BATCH_SIZE,
                    "units": UNITS,
                    "dropout": DROPOUT,
                    "learning_rate": LEARNING_RATE,
                    "input_channels": n_features,
                    "train_windows": int(np.count_nonzero(train_mask)),
                    "validation_windows": int(np.count_nonzero(validation_mask)),
                    "mae": mae,
                    "rmse": rmse,
                }
            )
            validation_predictions[variant] = predictions
            print(
                f"Fold {fold_number}/6 | Motor {validation_motor} | {variant} | "
                f"MAE={mae:.3f} RMSE={rmse:.3f}",
                flush=True,
            )

        prediction_frames.append(
            pd.DataFrame(
                {
                    "fold": fold_number,
                    "validation_motor": validation_motor,
                    "window_id": window_ids[validation_mask],
                    "true_rul": targets[validation_mask],
                    "prediction_18ch": validation_predictions["baseline_18ch"],
                    "prediction_19ch": validation_predictions["physics_19ch"],
                    "error_18ch": validation_predictions["baseline_18ch"] - targets[validation_mask],
                    "error_19ch": validation_predictions["physics_19ch"] - targets[validation_mask],
                }
            )
        )

        partial_metrics = pd.DataFrame(metric_rows)
        partial_predictions = pd.concat(prediction_frames, ignore_index=True)
        partial_metrics.to_csv(METRICS_PATH, index=False)
        partial_predictions.to_csv(PREDICTIONS_PATH, index=False)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    write_results(metrics, predictions, feature_names)

    print("\nPer-engine paired comparison (negative delta favors 19 channels):")
    paired = metrics.pivot(
        index="validation_motor",
        columns="variant",
        values=["mae", "rmse"],
    )
    paired.columns = [f"{metric}_{variant}" for metric, variant in paired.columns]
    paired["delta_mae_19_minus_18"] = (
        paired["mae_physics_19ch"] - paired["mae_baseline_18ch"]
    )
    paired["delta_rmse_19_minus_18"] = (
        paired["rmse_physics_19ch"] - paired["rmse_baseline_18ch"]
    )
    print(paired.round(3).to_string())
    print("\nMacro mean MAE by variant:")
    print(metrics.groupby("variant")["mae"].mean().round(3).to_string())
    print(f"\nWorkbook: {WORKBOOK_PATH}")
    return metrics, predictions


if __name__ == "__main__":
    run_experiment()
