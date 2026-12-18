from collections.abc import Sequence

import numpy as np

from n_cmapss.preprocessing.create_windows import WindowRecord
from n_cmapss.preprocessing.data_loader import NCmapssDataLoader

from sklearn.pipeline import Pipeline
from n_cmapss.features.operating_condition_normalization import (
    transform_to_residuals,
)


def fit_healthy_baselines(
    windows: Sequence[WindowRecord],
    initial_flights: int = 3,
    reference_model: Pipeline | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    if initial_flights < 1:
        raise ValueError("initial_flights must be positive.")

    windows_by_unit = {}
    for window in windows:
        flights = windows_by_unit.setdefault(window.unit, {})
        flights.setdefault(window.cycle, []).append(window)

    references = {}
    calibration_end_cycles = {}

    with NCmapssDataLoader() as loader:
        for unit, flights in windows_by_unit.items():
            cycles = sorted(flights)[:initial_flights]
            if len(cycles) < initial_flights:
                raise ValueError(
                    f"Unit {unit} has fewer than {initial_flights} flights."
                )

            flight_means = []

            for cycle in cycles:
                sensor_sum = np.zeros(14, dtype=np.float64)
                sample_count = 0

                for features, _, _ in loader.iter_batches(flights[cycle]):
                    if reference_model is not None:
                        features = transform_to_residuals(
                            features,
                            reference_model,
                        )

                    sensors = features[:, :, 4:]
                    
                    sensor_sum += sensors.sum(
                    axis=(0, 1),
                    dtype=np.float64,
                    )

                    sample_count += sensors.shape[0] * sensors.shape[1]

                flight_means.append(sensor_sum / sample_count)

            reference = np.mean(flight_means, axis=0)
            assert np.isfinite(reference).all()

            references[unit] = reference
            calibration_end_cycles[unit] = cycles[-1]

    return references, calibration_end_cycles

def transform_to_baseline_differences(
    features: np.ndarray,
    records: Sequence[WindowRecord],
    references: dict[int, np.ndarray],
    calibration_end_cycles: dict[int, int],
) -> np.ndarray:
    assert features.ndim == 3 and features.shape[2] == 18
    assert features.shape[0] == len(records)
    assert all(
        record.cycle > calibration_end_cycles[record.unit]
        for record in records
    )

    baseline = np.stack([
        references[record.unit]
        for record in records
    ])

    transformed = features.astype(np.float64, copy=True)
    transformed[:, :, 4:] -= baseline[:, None, :]

    return transformed