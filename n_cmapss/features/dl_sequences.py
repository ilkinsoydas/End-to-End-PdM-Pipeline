
from dataclasses import dataclass, field
from collections.abc import Sequence

import numpy as np
import torch

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from n_cmapss.preprocessing.create_windows import WindowRecord, require_dev_windows
from n_cmapss.preprocessing.config import WINDOW_SIZE

from n_cmapss.features.operating_condition_normalization import (
    transform_to_residuals,
    fit_reference_model,
    select_healthy_windows,
)

from n_cmapss.features.healthy_baseline_normalization import (
    transform_to_baseline_differences,
    fit_healthy_baselines,
)

from n_cmapss.preprocessing.data_loader import (
    NCmapssDataLoader,
    load_feature_names,
    load_window_metadata,
    split_windows_by_fold,
)


@dataclass(frozen=True)
class DLSequenceConfig:
    fold_number: int = 1
    batch_size: int = 64
    random_seed: int = 42
    num_workers: int = 0
    pin_memory: bool = False
    use_operating_condition_normalization: bool = False
    use_healthy_baseline_normalization: bool = False
    initial_flights: int = 3
    include_raw_sensors: bool = False
    include_t50_minus_t48: bool = False
    include_t30_minus_t24: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.fold_number <= 6:
            raise ValueError("Fold number must be between 1 and 6.")
        if self.batch_size <= 0:
            raise ValueError("Batch size must be positive.")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")
        if self.initial_flights < 1:
            raise ValueError("initial_flights must be positive.")


def append_difference(features: np.ndarray, left: int, right: int) -> np.ndarray:
    return np.concatenate(
        (features, features[..., left:left + 1] - features[..., right:right + 1]),
        axis=-1,
    )


@dataclass(frozen=True)
class FeatureStandardizer:
    scaler: StandardScaler
    reference_model: Pipeline | None = None
    healthy_references: dict[int, np.ndarray] = field(default_factory=dict)
    calibration_end_cycles: dict[int, int] = field(default_factory=dict)
    include_raw_sensors: bool = False
    include_t50_minus_t48: bool = False
    include_t30_minus_t24: bool = False

    @classmethod
    def fit(
        cls,
        windows: Sequence[WindowRecord],
        read_batch_size: int = 64,
        reference_model: Pipeline | None = None,
        healthy_references: dict[int, np.ndarray] | None = None,
        calibration_end_cycles: dict[int, int] | None = None,
        include_raw_sensors: bool = False,
        include_t50_minus_t48: bool = False,
        include_t30_minus_t24: bool = False,
    ) -> "FeatureStandardizer":
        if not windows:
            raise ValueError("Training windows cannot be empty.")

        require_dev_windows(windows, "Scaler fitting")

        healthy_references = healthy_references or {}
        calibration_end_cycles = calibration_end_cycles or {}

        scaler = StandardScaler()

        with NCmapssDataLoader() as loader:
            for features, _, records in loader.iter_batches(
                windows,
                batch_size=read_batch_size,
            ):
                raw_features = features.copy() if include_raw_sensors else None
                if reference_model is not None:
                    features = transform_to_residuals(
                        features,
                        reference_model,
                    )

                if healthy_references:
                    features = transform_to_baseline_differences(
                        features,
                        records,
                        healthy_references,
                        calibration_end_cycles,
                    )

                if include_t50_minus_t48:
                    features = append_difference(features, 7, 6)
                if include_t30_minus_t24:
                    features = append_difference(features, 5, 4)

                if include_raw_sensors:
                    features = np.concatenate(
                        (raw_features, features[..., 4:]),
                        axis=-1,
                    )

                flattened = features.reshape(-1, features.shape[-1])

                if not np.isfinite(flattened).all():
                    raise ValueError(
                        "Training features contain NaN or infinite values."
                    )

                scaler.partial_fit(flattened)

        return cls(
            scaler=scaler,
            reference_model=reference_model,
            healthy_references=healthy_references,
            calibration_end_cycles=calibration_end_cycles,
            include_raw_sensors=include_raw_sensors,
            include_t50_minus_t48=include_t50_minus_t48,
            include_t30_minus_t24=include_t30_minus_t24,
        )

    def transform(
        self,
        features: np.ndarray,
        records: Sequence[WindowRecord] | None = None,
    ) -> np.ndarray:
        if features.ndim not in (2, 3) or features.shape[-1] != 18:
            raise ValueError(
                "Expected shape (time, 18) or (batch, time, 18)."
            )

        if not np.isfinite(features).all():
            raise ValueError("Features contain NaN or infinite values.")

        original_shape = features.shape
        raw_features = features.copy() if self.include_raw_sensors else None


        if self.reference_model is not None:
            features = transform_to_residuals(
                features,
                self.reference_model,
            )

        if self.healthy_references:
            if records is None:
                raise ValueError(
                    "Window records are required for healthy baseline normalization."
                )

            if features.ndim == 2:
                features = features[None, ...]

            features = transform_to_baseline_differences(
                features,
                records,
                self.healthy_references,
                self.calibration_end_cycles,
            )
        features = features.reshape(original_shape)

        if self.include_t50_minus_t48:
            features = append_difference(features, 7, 6)
        if self.include_t30_minus_t24:
            features = append_difference(features, 5, 4)

        if self.include_raw_sensors:
            features = np.concatenate(
                (raw_features, features[..., 4:]),
                axis=-1,
            )
        output_shape = features.shape
        normalized = self.scaler.transform(
            features.reshape(-1, output_shape[-1])
        )

        return normalized.reshape(output_shape).astype(
            np.float32,
            copy=False,
        )


def prepare_fold(
    config: DLSequenceConfig,
) -> tuple[
    list[WindowRecord],
    list[WindowRecord],
    FeatureStandardizer,
]:
    windows = load_window_metadata()

    train_windows, validation_windows = split_windows_by_fold(
        windows,
        fold_number=config.fold_number,
    )

    reference_model = None
    healthy_references = {}
    calibration_end_cycles = {}

    if config.use_operating_condition_normalization:
        healthy_windows = select_healthy_windows(train_windows)

        reference_model = fit_reference_model(
            healthy_windows,
            degree=2,
            alpha=1.0,
        )

    if config.use_healthy_baseline_normalization:
        for records in (train_windows, validation_windows):
            references, end_cycles = fit_healthy_baselines(
                records,
                initial_flights=config.initial_flights,
                reference_model=reference_model,
            )

            healthy_references.update(references)
            calibration_end_cycles.update(end_cycles)

        train_windows = [
            window for window in train_windows
            if window.cycle > calibration_end_cycles[window.unit]
        ]

        validation_windows = [
            window for window in validation_windows
            if window.cycle > calibration_end_cycles[window.unit]
        ]

        assert train_windows and validation_windows

    scaler = FeatureStandardizer.fit(
        train_windows,
        read_batch_size=config.batch_size,
        reference_model=reference_model,
        healthy_references=healthy_references,
        calibration_end_cycles=calibration_end_cycles,
        include_raw_sensors=config.include_raw_sensors,
        include_t50_minus_t48=config.include_t50_minus_t48,
        include_t30_minus_t24=config.include_t30_minus_t24,
    )

    return train_windows, validation_windows, scaler


def load_normalized_sequences(
    windows: Sequence[WindowRecord],
    scaler: FeatureStandardizer,
    read_batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    if not windows:
        raise ValueError("Windows list cannot be empty.")

    sequences = np.empty(
        (len(windows), WINDOW_SIZE, scaler.scaler.n_features_in_),
        dtype=np.float32,
    )

    targets = np.empty(len(windows), dtype=np.float32)

    offset = 0

    with NCmapssDataLoader() as loader:
        for features, batch_targets, records in loader.iter_batches(
            windows,
            batch_size=read_batch_size,
        ):
            batch_end = offset + len(records)

            sequences[offset:batch_end] = scaler.transform(
                features,
                records,
            )
            targets[offset:batch_end] = batch_targets

            offset = batch_end

    return sequences, targets


def create_tensor_dataset(
    sequences: np.ndarray,
    targets: np.ndarray,
) -> TensorDataset:
    if (
        sequences.ndim != 3
        or sequences.shape[1] != WINDOW_SIZE
        or sequences.shape[2] not in (18, 19, 20, 32, 33, 34)
    ):
        raise ValueError(
            f"Expected shape (N, {WINDOW_SIZE}, 18-20 or 32-34), "
            f"found {sequences.shape}."
        )

    if targets.shape != (len(sequences),):
        raise ValueError("Each sequence must have one RUL target.")

    features_tensor = torch.from_numpy(
        np.ascontiguousarray(
            sequences.transpose(0, 2, 1),
            dtype=np.float32,
        )
    )

    targets_tensor = torch.from_numpy(
        np.ascontiguousarray(targets, dtype=np.float32)
    )

    return TensorDataset(features_tensor, targets_tensor)


def build_dl_loaders(
    config: DLSequenceConfig,
) -> tuple[DataLoader, DataLoader, FeatureStandardizer, list[str]]:
    train_windows, validation_windows, scaler = prepare_fold(config)

    train_sequences, train_targets = load_normalized_sequences(
        train_windows,
        scaler,
        read_batch_size=config.batch_size,
    )

    validation_sequences, validation_targets = load_normalized_sequences(
        validation_windows,
        scaler,
        read_batch_size=config.batch_size,
    )

    train_dataset = create_tensor_dataset(
        train_sequences,
        train_targets,
    )

    validation_dataset = create_tensor_dataset(
        validation_sequences,
        validation_targets,
    )

    generator = torch.Generator()
    generator.manual_seed(config.random_seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=False,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=False,
    )

    feature_names = load_feature_names()
    if config.include_raw_sensors:
        feature_names = [
            *feature_names[:4],
            *(f"raw_{name}" for name in feature_names[4:]),
            *(f"residual_{name}" for name in feature_names[4:]),
        ]
    if config.include_t50_minus_t48:
        feature_names = [*feature_names, "residual_T50_minus_T48"]
    if config.include_t30_minus_t24:
        feature_names = [*feature_names, "residual_T30_minus_T24"]

    return train_loader, validation_loader, scaler, feature_names
  
def build_sequences(windows):
    X_sequences = []
    y_values = []

    with NCmapssDataLoader() as loader:
        for i, window in enumerate(windows):
            X_window, y_rul = loader.load_window(window)

            X_sequences.append(X_window)
            y_values.append(y_rul)

            if (i + 1) % 500 == 0:
                print(f"İşlenen pencere: {i + 1}/{len(windows)}")

    X = np.asarray(X_sequences, dtype=np.float32)
    y = np.asarray(y_values, dtype=np.float32)

    return X, y


if __name__ == "__main__":
    config = DLSequenceConfig(fold_number=1, batch_size=64)

    train_loader, validation_loader, scaler, feature_names = (
        build_dl_loaders(config)
    )

    features, targets = next(iter(train_loader))

    print("Train windows:", len(train_loader.dataset))
    print("Validation windows:", len(validation_loader.dataset))
    print("Input shape:", features.shape)
    print("Target shape:", targets.shape)

