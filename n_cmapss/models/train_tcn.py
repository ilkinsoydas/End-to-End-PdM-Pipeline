import torch
from torch import nn
from torch.utils.data import DataLoader
from n_cmapss.models.tcn_model import TCNRegressor
from n_cmapss.features.dl_sequences import (
    DLSequenceConfig,
    build_dl_loaders,
    prepare_fold,
    FeatureStandardizer,
)
from n_cmapss.preprocessing.data_loader import load_window_metadata, split_windows_by_fold, NCmapssDataLoader
import math
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from typing import Literal
from n_cmapss.preprocessing.config import WINDOW_SIZE, STRIDE, DATA_PATH
import h5py
import numpy as np
from sklearn.preprocessing import StandardScaler

from n_cmapss.features.operating_condition_normalization import (
    select_healthy_windows,
    transform_to_residuals,
)
from n_cmapss.preprocessing.inspect_data import decode_column_names

import joblib
import sklearn

@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    pooling: Literal["last", "mean", "attention"] = "last"
    include_raw_sensors: bool = False
    include_t50_minus_t48: bool = False
    include_t30_minus_t24: bool = False
    loss_type: Literal["mse", "weighted_mse", "asymmetric_mse"] = "weighted_mse"
    critical_rul_threshold: float = 20.0
    critical_rul_weight: float = 2.0
    critical_underestimation_weight: float = 2.0
    critical_overestimation_weight: float = 4.0
    use_ocn: bool = True
    use_hbn: bool = True
    initial_flights: int = 2
    validate_only: bool = False

    def __post_init__(self) -> None:
        if self.loss_type not in ("mse", "weighted_mse", "asymmetric_mse"):
            raise ValueError(f"Unknown loss_type: {self.loss_type}")


WMSE_W2 = {
    "use_ocn": True,
    "use_hbn": True,
    "initial_flights": 2,
    "loss_type": "weighted_mse",
    "critical_rul_weight": 2.0,
    "include_raw_sensors": False,
    "pooling": "last",
}

SETUPS = {
    "wmse_w2": WMSE_W2,
    "raw32": {**WMSE_W2, "include_raw_sensors": True},
    "attention": {**WMSE_W2, "pooling": "attention"},
    "mean_pool": {**WMSE_W2, "pooling": "mean"},
    "mean_pool_t50_t48": {
        **WMSE_W2,
        "pooling": "mean",
        "include_t50_minus_t48": True,
    },
    "mean_pool_t30_t24": {
        **WMSE_W2,
        "pooling": "mean",
        "include_t30_minus_t24": True,
    },
    "asym": {
        **WMSE_W2,
        "loss_type": "asymmetric_mse",
        "critical_underestimation_weight": 2.0,
        "critical_overestimation_weight": 4.0,
    },
}
DEFAULT_SETUP = "wmse_w2"


def build_config(setup_name: str, seed: int = 42) -> ExperimentConfig:
    return ExperimentConfig(seed=seed, **SETUPS[setup_name])


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def prepare_data(fold_number: int, config: ExperimentConfig):
    sequence_config = DLSequenceConfig(
        fold_number=fold_number,
        batch_size=64,
        random_seed=config.seed,
        use_operating_condition_normalization=config.use_ocn,
        use_healthy_baseline_normalization=config.use_hbn,
        initial_flights=config.initial_flights,
        include_raw_sensors=config.include_raw_sensors,
        include_t50_minus_t48=config.include_t50_minus_t48,
        include_t30_minus_t24=config.include_t30_minus_t24,
    )
    return build_dl_loaders(sequence_config)

def validate_preprocessing(
    fold_number: int,
    standardizer: FeatureStandardizer,
    config: ExperimentConfig,
) -> None:
    train_windows, validation_windows = split_windows_by_fold(
        load_window_metadata(),
        fold_number=fold_number,
    )

    train_units = {window.unit for window in train_windows}
    validation_units = {window.unit for window in validation_windows}

    assert len(train_units) == 5
    assert len(validation_units) == 1
    assert train_units.isdisjoint(validation_units)

    reference_model = standardizer.reference_model
    healthy_references = standardizer.healthy_references

    assert (reference_model is not None) == config.use_ocn

    assert bool(healthy_references) == config.use_hbn

    if reference_model is not None:
        healthy_windows = select_healthy_windows(train_windows)
        healthy_sample_count = len(healthy_windows) * WINDOW_SIZE

        steps = reference_model.named_steps

        assert steps["polynomial_features"].degree == 2
        assert steps["ridge"].alpha == 1.0

        assert (
            steps["condition_scaler"].n_samples_seen_
            == healthy_sample_count
        )
        assert (
            steps["polynomial_scaler"].n_samples_seen_
            == healthy_sample_count
        )

    if healthy_references:
        assert set(healthy_references) == train_units | validation_units
        assert set(standardizer.calibration_end_cycles) == set(
            healthy_references
        )

        train_windows = [
            window for window in train_windows
            if window.cycle
            > standardizer.calibration_end_cycles[window.unit]
        ]

        validation_windows = [
            window for window in validation_windows
            if window.cycle
            > standardizer.calibration_end_cycles[window.unit]
        ]

    assert train_windows and validation_windows

    assert standardizer.scaler.n_samples_seen_ == (
        len(train_windows) * WINDOW_SIZE
    )
    
    assert standardizer.include_raw_sensors == config.include_raw_sensors
    assert standardizer.include_t50_minus_t48 == config.include_t50_minus_t48
    assert standardizer.include_t30_minus_t24 == config.include_t30_minus_t24
    input_channels = (
        32 if config.include_raw_sensors else 18
    ) + config.include_t50_minus_t48 + config.include_t30_minus_t24
    assert standardizer.scaler.n_features_in_ == input_channels

    with NCmapssDataLoader() as loader:
        for window in (train_windows[0], validation_windows[0]):
            features, _ = loader.load_window(window)
            samples = features.astype(np.float64, copy=True)

            if reference_model is not None:
                samples[:, 4:] -= reference_model.predict(
                    features[:, :4]
                )

            if healthy_references:
                samples[:, 4:] -= healthy_references[window.unit]

            if standardizer.include_t50_minus_t48:
                samples = np.column_stack(
                    (samples, samples[:, 7] - samples[:, 6])
                )

            if standardizer.include_t30_minus_t24:
                samples = np.column_stack(
                    (samples, samples[:, 5] - samples[:, 4])
                )

            if standardizer.include_raw_sensors:
                samples = np.concatenate(
                    (features, samples[:, 4:]),
                    axis=-1,
                )

            expected = standardizer.scaler.transform(
                samples
            ).astype(np.float32)

            actual = standardizer.transform(
                features[None, ...],
                records=[window],
            )

            assert actual.shape == (1, WINDOW_SIZE, input_channels)
            assert actual.dtype == np.float32
            assert np.isfinite(actual).all()

            np.testing.assert_allclose(
                actual[0],
                expected,
                rtol=1e-5,
                atol=1e-6,
            )

    print(f"Fold {fold_number}: preprocessing kontrolleri geçti.")

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    config: ExperimentConfig,
) -> float:
    model.train()
    
    total_loss = 0.0
    total_samples = 0
    
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad(set_to_none=True)
        
        predictions = model(features)
        if config.loss_type == "asymmetric_mse":
            errors = predictions - targets
            critical_weights = torch.where(
                errors > 0,
                config.critical_overestimation_weight,
                config.critical_underestimation_weight,
            )
            weights = torch.where(
                targets <= config.critical_rul_threshold,
                critical_weights,
                1.0,
            )
            loss = (weights * errors.square()).mean()
        elif config.loss_type == "weighted_mse":
            errors = (predictions - targets).square()
            weights = torch.where(
                targets <= config.critical_rul_threshold,
                config.critical_rul_weight,
                1.0,
            )
            loss = (weights * errors).mean()
        else:
            loss = criterion(predictions, targets)
        
        if not torch.isfinite(loss).item():
            raise RuntimeError("Training loss became NaN or infinite.")
        
        loss.backward()
        
        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
            error_if_nonfinite=True,
        )
        
        optimizer.step()
        
        batch_size = features.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        
    if total_samples == 0:
        raise ValueError("Train loader is empty")

    return total_loss / total_samples

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)

        predictions = model(features)
        loss = criterion(predictions, targets)

        if not torch.isfinite(loss).item():
            raise RuntimeError("Validation loss became NaN or infinite.")

        batch_size = features.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Validation DataLoader is empty.")

    return total_loss / total_samples

def save_history(history: list[dict], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys()),
        )
        writer.writeheader()
        writer.writerows(history)


@torch.no_grad()
def save_validation_results(model, loader, fold_number, output_dir, device, standardizer: FeatureStandardizer):
    checkpoint = torch.load(output_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, records = split_windows_by_fold(load_window_metadata(), fold_number)
    if standardizer.healthy_references:
        records = [
            record for record in records
            if record.cycle > standardizer.calibration_end_cycles[record.unit]
        ]

    assert len(records) == len(loader.dataset)
    rows = []
    for features, targets in loader:
        predictions = model(features.to(device)).cpu().tolist()
        for target, prediction in zip(targets.tolist(), predictions, strict=True):
            record = records[len(rows)]
            if target != record.rul or not math.isfinite(prediction):
                raise ValueError(f"Invalid validation result for window {record.window_id}")
            rows.append(dict(window_id=record.window_id, unit=record.unit, cycle=record.cycle,
                             actual_rul=target, predicted_rul=prediction))

    if not rows or len(rows) != len(records):
        raise ValueError("Validation window count mismatch")
    errors = [row["predicted_rul"] - row["actual_rul"] for row in rows]
    mae = sum(abs(error) for error in errors) / len(errors)
    rmse = math.sqrt(sum(error ** 2 for error in errors) / len(errors))
    save_history(rows, output_dir / "predictions.csv")
    save_history([dict(fold=fold_number, validation_unit=records[0].unit,
                       best_epoch=checkpoint["epoch"], windows=len(rows),
                       mae=mae, rmse=rmse)], output_dir / "metrics.csv")
    print(f"Fold {fold_number} | Validation MAE: {mae:.4f} | RMSE: {rmse:.4f}")


def build_model_config(input_channels: int, config: ExperimentConfig) -> dict:
    return {
        "input_channels": input_channels,
        "channels": (32, 32, 64, 64, 64, 64, 64),
        "kernel_size": 3,
        "dropout": 0.01,
        "pooling": config.pooling,
    }


def build_experiment_name(config: ExperimentConfig) -> str:
    if config.use_ocn and config.use_hbn:
        experiment_name = (
            f"seed_{config.seed}_ocn_degree_2_alpha_1"
            f"_hbn_initial_flights_{config.initial_flights}"
        )
    elif config.use_hbn:
        experiment_name = (
            f"seed_{config.seed}_hbn_initial_flights_{config.initial_flights}"
        )
    elif config.use_ocn:
        experiment_name = f"seed_{config.seed}_ocn_degree_2_alpha_1"
    else:
        experiment_name = f"seed_{config.seed}_lr_0p001"
    if config.loss_type == "asymmetric_mse":
        experiment_name += (
            f"_asym_mse_rul_le_{config.critical_rul_threshold:g}"
            f"_under_{config.critical_underestimation_weight:g}"
            f"_over_{config.critical_overestimation_weight:g}"
        )
    elif config.loss_type == "weighted_mse":
        experiment_name += (
            f"_wmse_rul_le_{config.critical_rul_threshold:g}"
            f"_weight_{config.critical_rul_weight:g}"
        )
    if config.include_raw_sensors:
        experiment_name += "_raw_residual_32ch"

    if config.pooling == "attention":
        experiment_name += "_temporal_attention"
    elif config.pooling != "last":
        experiment_name += f"_{config.pooling}_pooling"

    if config.include_t50_minus_t48:
        experiment_name += "_t50_minus_t48"
    if config.include_t30_minus_t24:
        experiment_name += "_t30_minus_t24"

    if config.validate_only:
        experiment_name = f"validation_only_{experiment_name}"

    return experiment_name


def train_fold(fold_number: int, config: ExperimentConfig) -> Path:
    torch.manual_seed(config.seed)
    
    device = get_device()
    
    train_loader, validation_loader, scaler, feature_names = (
        prepare_data(fold_number=fold_number, config=config)
    )
    validate_preprocessing(fold_number, scaler, config)

    learning_rate = 1e-3
    model_config = build_model_config(len(feature_names), config)
    model = TCNRegressor(**model_config).to(device)
    
    criterion = nn.MSELoss()
    
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )
    max_epochs = 100
    patience = 20
    
    best_validation_mse = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"fold_{fold_number}_{timestamp}"
    
    experiment_name = build_experiment_name(config)

    output_dir = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "tcn"
        / f"window_{WINDOW_SIZE}_stride_{STRIDE}"
        / experiment_name
        / run_name
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    
    joblib.dump(
        {
            "reference_model": scaler.reference_model,
            "standard_scaler": scaler.scaler,
            "feature_names": feature_names,
            "fold": fold_number,
            "window_size": WINDOW_SIZE,
            "stride": STRIDE,
            "use_operating_condition_normalization": (
                scaler.reference_model is not None
            ),
            "sklearn_version": sklearn.__version__,
            "healthy_references": scaler.healthy_references,
            "calibration_end_cycles": scaler.calibration_end_cycles, 
            "use_healthy_baseline_normalization": config.use_hbn,
            "initial_flights": (
                config.initial_flights if config.use_hbn else None
            ),
            "include_raw_sensors": scaler.include_raw_sensors,
            "include_t50_minus_t48": scaler.include_t50_minus_t48,
            "include_t30_minus_t24": scaler.include_t30_minus_t24,
        },
        output_dir / "preprocessing.joblib",
    )
    
    saved_preprocessing = joblib.load(
        output_dir / "preprocessing.joblib"
    )

    assert saved_preprocessing["fold"] == fold_number
    assert saved_preprocessing["feature_names"] == feature_names
    assert saved_preprocessing["window_size"] == WINDOW_SIZE
    assert saved_preprocessing["stride"] == STRIDE
    assert saved_preprocessing["use_operating_condition_normalization"] == (
        config.use_ocn
    )

    restored_standardizer = FeatureStandardizer(
        scaler=saved_preprocessing["standard_scaler"],
        reference_model=saved_preprocessing["reference_model"],
        include_raw_sensors=saved_preprocessing.get("include_raw_sensors", False),
        include_t50_minus_t48=saved_preprocessing.get("include_t50_minus_t48", False),
        include_t30_minus_t24=saved_preprocessing.get("include_t30_minus_t24", False),
        healthy_references=saved_preprocessing["healthy_references"],
        calibration_end_cycles=saved_preprocessing["calibration_end_cycles"],
    )

    _, validation_windows = split_windows_by_fold(
        load_window_metadata(),
        fold_number=fold_number,
    )
    
    if scaler.healthy_references:
        validation_windows = [
            window for window in validation_windows
            if window.cycle > scaler.calibration_end_cycles[window.unit]
    ]

    window = validation_windows[0]

    with NCmapssDataLoader() as loader:
        features, _ = loader.load_window(window)

    np.testing.assert_array_equal(
        restored_standardizer.transform(features[None, ...], [window]),
        scaler.transform(features[None, ...], [window]),
    )

    if config.validate_only:
        print(
            f"Fold {fold_number}: kaydetme–yükleme kontrolü geçti. "
            "Eğitim çalıştırılmadı."
        )
        return output_dir

    print("Device:", device)
    print("Prediction window:", len(train_loader.dataset))
    print("Validation window:", len(validation_loader.dataset))
    
    training_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        epoch_start = time.perf_counter()
        
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            config=config,
        )
        
        validation_mse = evaluate(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
        )
        
        epoch_seconds = time.perf_counter() - epoch_start
        improved = validation_mse < best_validation_mse
        
        if improved:
            best_validation_mse = validation_mse
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    },
                    "validation_mse": validation_mse,
                    "validation_rmse": validation_mse ** 0.5,
                    "model_config": model_config,
                    "learning_rate": learning_rate,
                    "feature_names": feature_names,
                    "preprocessing_file": "preprocessing.joblib",
                    "use_operating_condition_normalization": (
                        scaler.reference_model is not None
                    ),
                    "scaler_mean": scaler.scaler.mean_.tolist(),
                    "scaler_scale": scaler.scaler.scale_.tolist(),
                    "fold": fold_number,
                    "seed": config.seed,
                    "window_size": WINDOW_SIZE,
                    "stride": STRIDE,
                    "dataset_version": f"window_{WINDOW_SIZE}_stride_{STRIDE}",
                    "training_loss_type": config.loss_type,
                    "critical_rul_threshold": config.critical_rul_threshold,
                    "critical_rul_weight": (
                        None if config.loss_type == "asymmetric_mse"
                        else config.critical_rul_weight if config.loss_type == "weighted_mse"
                        else 1.0
                    ),
                    "critical_underestimation_weight": (
                        config.critical_underestimation_weight
                        if config.loss_type == "asymmetric_mse" else None
                    ),
                    "critical_overestimation_weight": (
                        config.critical_overestimation_weight
                        if config.loss_type == "asymmetric_mse" else None
                    ),
                    "include_raw_sensors": scaler.include_raw_sensors,
                    "include_t50_minus_t48": scaler.include_t50_minus_t48,
                    "include_t30_minus_t24": scaler.include_t30_minus_t24,
                },
                output_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "training_loss_type": config.loss_type,
                "validation_mse": validation_mse,
                "validation_rmse": validation_mse ** 0.5,
                "epoch_seconds": epoch_seconds,
                "elapsed_seconds": time.perf_counter() - training_start,
                "is_best": improved,
            }
        )

        save_history(history, output_dir / "history.csv")

        
        print(
            f"Epoch {epoch}/{max_epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation MSE: {validation_mse:.4f} | "
            f"Validation RMSE: {validation_mse ** 0.5:.4f}",
            flush=True,
        )
        
        if epochs_without_improvement >= patience:
            print("Early stopping: training stopped.")
            break

    print(
        f"Best epoch: {best_epoch} | "
        f"Validation RMSE: {best_validation_mse ** 0.5:.4f}"
    )
    save_validation_results(model, validation_loader, fold_number, output_dir, device, standardizer=scaler)
    print("Results:", output_dir)
    return output_dir
    
def main() -> None:
    config = build_config(DEFAULT_SETUP)
    for fold_number in range(1, 7):
        print(f"\nFold {fold_number} starting..")
        train_fold(fold_number=fold_number, config=config)
    

if __name__ == "__main__":
    main()
