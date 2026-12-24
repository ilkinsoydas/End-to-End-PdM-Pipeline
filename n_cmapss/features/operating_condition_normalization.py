from collections.abc import Sequence
import h5py
import numpy as np

from n_cmapss.preprocessing.config import DATA_PATH, WINDOW_SIZE
from n_cmapss.preprocessing.create_windows import WindowRecord, require_dev_windows
from n_cmapss.preprocessing.inspect_data import decode_column_names

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from n_cmapss.preprocessing.data_loader import NCmapssDataLoader

def select_healthy_windows(
    train_windows: Sequence[WindowRecord],
) -> list[WindowRecord]:
    require_dev_windows(train_windows, "Healthy window selection")

    healthy_windows = []
    
    with h5py.File(DATA_PATH, mode="r") as h5_file:
        auxiliary_names = decode_column_names(h5_file, "A_var")
        health_index = auxiliary_names.index("hs")
        auxiliary_data = h5_file["A_dev"]
        
        for window in train_windows:
            health_values = auxiliary_data[
                window.start_row:window.end_row,
                health_index
            ]
            
            if np.all(health_values == 1):
                healthy_windows.append(window)
    
    return healthy_windows

def fit_reference_model(
    healthy_windows: Sequence[WindowRecord],
    degree: int = 2,
    alpha: float = 1.0,
) -> Pipeline:
    assert healthy_windows, "Healthy training windows cannot be empty."
    require_dev_windows(healthy_windows, "Reference model fitting")
    
    sample_count = len(healthy_windows) * WINDOW_SIZE
    conditions = np.empty((sample_count, 4), dtype=np.float64)
    sensors = np.empty((sample_count, 14), dtype=np.float64)
    
    offset = 0
    
    with NCmapssDataLoader() as loader:
        for features, _, _ in loader.iter_batches(healthy_windows):
            samples = features.reshape(-1, 18)
            batch_end = offset + len(samples)
            
            conditions[offset:batch_end] = samples[:, :4]
            sensors[offset:batch_end] = samples[:, 4:]
            offset = batch_end
    
    reference_model = Pipeline(
        steps=[
            ("condition_scaler", StandardScaler()),
            (
                "polynomial_features",
                PolynomialFeatures(
                    degree=degree,
                    include_bias=False,
                ),
            ),
            ("polynomial_scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )
    
    reference_model.fit(conditions, sensors)
    return reference_model

def transform_to_residuals(
    features: np.ndarray,
    reference_model: Pipeline,
) -> np.ndarray:
    assert features.ndim in (2, 3) and features.shape[-1] == 18, (
        "Expected shape (time, 18) or (batch, time, 18)."
    )
    
    samples = features.reshape(-1, 18)
    expected_sensors = reference_model.predict(samples[:, :4])
    transformed = np.empty(samples.shape, dtype=np.float64)
    transformed[:, :4] = samples[:, :4]
    transformed[:, 4:] = samples[:, 4:] - expected_sensors
    
    assert np.isfinite(transformed).all(), (
        "Transformed features contain NaN or infinite values."
    )

    return transformed.reshape(features.shape)