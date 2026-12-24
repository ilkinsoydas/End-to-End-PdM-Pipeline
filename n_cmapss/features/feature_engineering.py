from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


STATISTICS = (
    "mean",
    "std",
    "min",
    "max",
    "rms",
    "slope",
    "skewness",
    "kurtosis",
)

DERIVED_FEATURES = {
    "HPC_Temperature_Rise": {
        "formula": "T30 - T24",
        "meaning": "Temperature rise from LPC discharge to HPC discharge.",
    },
    "HPC_Pressure_Ratio_Proxy": {
        "formula": "Ps30 / P24",
        "meaning": "Approximate pressure-ratio proxy using HPC static and LPC total pressure.",
    },
    "LPT_Temperature_Drop": {
        "formula": "T48 - T50",
        "meaning": "Temperature drop from HPT discharge to LPT discharge.",
    },
    "Fan_Pressure_Ratio_Proxy": {
        "formula": "P21 / P2",
        "meaning": "Approximate fan pressure-ratio proxy.",
    },
    "Shaft_Speed_Ratio": {
        "formula": "Nc / Nf",
        "meaning": "Core-to-fan shaft speed ratio; not a calibrated health measure.",
    },
}

TEMPORAL_TRANSFORMS = (
    "rolling_mean_5",
    "rolling_std_5",
    "flight_difference",
    "baseline_deviation_5",
    "degradation_rate",
)

TEMPORAL_DEFINITIONS = {
    "rolling_mean_5": "Mean of the current and up to four preceding observed flights.",
    "rolling_std_5": "Sample standard deviation over the current and up to four preceding observed flights.",
    "flight_difference": "Current flight value minus the previous observed flight value.",
    "baseline_deviation_5": "Current value minus the expanding mean of available initial flights during the first five cycles, then the frozen mean of those five flights.",
    "degradation_rate": "Flight difference divided by the change in cycle number.",
}

STATISTIC_DEFINITIONS = {
    "mean": "Average signal level.",
    "std": "Sample standard deviation (signal variability).",
    "min": "Minimum observed value in the window.",
    "max": "Maximum observed value in the window.",
    "rms": "Root mean square (effective signal magnitude).",
    "slope": "Ordinary least-squares slope per sample index.",
    "skewness": "Third standardized central moment; zero for a constant signal.",
    "kurtosis": "Fisher excess kurtosis; zero for a constant signal.",
}


def append_hpc_pressure_ratio_channel(
    values: np.ndarray,
    feature_names: list[str],
) -> np.ndarray:
    """Append the per-timestep Ps30/P24 proxy to one or more sequences."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim not in {2, 3} or values.shape[-1] != len(feature_names):
        raise ValueError("Input must be a sequence or batch matching feature_names.")
    if not np.isfinite(values).all():
        raise ValueError("Sequence input contains non-finite values.")

    try:
        ps30_index = feature_names.index("Ps30")
        p24_index = feature_names.index("P24")
    except ValueError as exc:
        raise ValueError("Ps30 and P24 are required to derive the pressure ratio.") from exc

    denominator = values[..., p24_index]
    if np.any(np.abs(denominator) <= np.finfo(np.float32).eps):
        raise ValueError("Cannot derive Ps30/P24: zero denominator.")

    ratio = values[..., ps30_index] / denominator
    return np.concatenate([values, ratio[..., np.newaxis]], axis=-1)


def extract_window_features(
    values: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    """Extract window statistics for input channels and derived physical proxies."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(feature_names):
        raise ValueError("Window values must be 2D and match feature_names.")
    if values.shape[0] < 2:
        raise ValueError("A window must contain at least two samples.")
    if not np.isfinite(values).all():
        raise ValueError("Window input contains non-finite values.")

    channel_index = {name: index for index, name in enumerate(feature_names)}
    required = {"T24", "T30", "T48", "T50", "Ps30", "P24", "P21", "P2", "Nc", "Nf"}
    missing = required.difference(channel_index)
    if missing:
        raise ValueError(f"Missing channels required for derived features: {sorted(missing)}")

    signals = {
        name: values[:, index]
        for index, name in enumerate(feature_names)
    }

    def ratio(numerator: str, denominator: str) -> np.ndarray:
        denominator_values = signals[denominator]
        if np.any(np.abs(denominator_values) <= np.finfo(np.float64).eps):
            raise ValueError(f"Cannot derive {numerator}/{denominator}: zero denominator.")
        return signals[numerator] / denominator_values

    signals.update(
        {
            "HPC_Temperature_Rise": signals["T30"] - signals["T24"],
            "HPC_Pressure_Ratio_Proxy": ratio("Ps30", "P24"),
            "LPT_Temperature_Drop": signals["T48"] - signals["T50"],
            "Fan_Pressure_Ratio_Proxy": ratio("P21", "P2"),
            "Shaft_Speed_Ratio": ratio("Nc", "Nf"),
        }
    )

    time = np.arange(values.shape[0], dtype=np.float64)
    centered_time = time - time.mean()
    slope_denominator = float(np.dot(centered_time, centered_time))
    features: dict[str, float] = {}

    for name, signal in signals.items():
        mean = float(np.mean(signal))
        centered = signal - mean
        variance = float(np.mean(centered**2))
        std = float(np.std(signal, ddof=1))
        rms = float(np.sqrt(np.mean(signal**2)))
        skewness = float(np.mean(centered**3) / variance**1.5) if variance > 0 else 0.0
        kurtosis = float(np.mean(centered**4) / variance**2 - 3.0) if variance > 0 else 0.0

        features.update(
            {
                f"{name}_mean": mean,
                f"{name}_std": std,
                f"{name}_min": float(np.min(signal)),
                f"{name}_max": float(np.max(signal)),
                f"{name}_rms": rms,
                f"{name}_slope": float(np.dot(centered_time, signal) / slope_denominator),
                f"{name}_skewness": skewness,
                f"{name}_kurtosis": kurtosis,
            }
        )

    return features


def add_flight_temporal_features(
    flight_features: pd.DataFrame,
    signal_columns: list[str],
) -> pd.DataFrame:
    """Create causal, per-engine temporal features from ordered flight summaries."""
    required_columns = {"engine", "cycle", "rul", *signal_columns}
    missing = required_columns.difference(flight_features.columns)
    if missing:
        raise ValueError(f"Flight feature table is missing columns: {sorted(missing)}")

    temporal_frames = []
    for engine, engine_flights in flight_features.groupby("engine", sort=True):
        ordered = engine_flights.sort_values("cycle").reset_index(drop=True)
        signals = ordered[signal_columns]
        cycle_gap = ordered["cycle"].diff()
        if (cycle_gap.dropna() <= 0).any():
            raise ValueError(f"Cycle values must increase for engine {engine}.")

        metadata_columns = [
            column
            for column in ("first_window_id", "engine", "cycle", "rul")
            if column in ordered.columns
        ]
        metadata = ordered[metadata_columns].reset_index(drop=True)
        rolling = signals.rolling(window=5, min_periods=1)
        rolling_std = signals.rolling(window=5, min_periods=2).std()
        difference = signals.diff()
        baseline = signals.iloc[:5].expanding(min_periods=1).mean().reindex(signals.index)
        if len(signals) > 5:
            baseline.loc[5:] = signals.iloc[:5].mean().to_numpy()
        temporal_columns = {}
        for column in signal_columns:
            temporal_columns[f"{column}__rolling_mean_5"] = rolling.mean()[column].reset_index(drop=True)
            temporal_columns[f"{column}__rolling_std_5"] = rolling_std[column].reset_index(drop=True)
            temporal_columns[f"{column}__flight_difference"] = difference[column].reset_index(drop=True)
            temporal_columns[f"{column}__baseline_deviation_5"] = (
                signals[column] - baseline[column]
            ).reset_index(drop=True)
            temporal_columns[f"{column}__degradation_rate"] = (
                difference[column] / cycle_gap
            ).reset_index(drop=True)

        temporal_frames.append(
            pd.concat([metadata, pd.DataFrame(temporal_columns)], axis=1)
        )

    return pd.concat(temporal_frames, ignore_index=True)


def _score_features(
    frame: pd.DataFrame,
    feature_columns: list[str],
    sensor_names: set[str],
    condition_names: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    engine_rows: list[dict[str, Any]] = []
    for feature in feature_columns:
        for engine, group in frame.groupby("engine", sort=True):
            values = group[[feature, "rul"]].replace([np.inf, -np.inf], np.nan).dropna()
            rho = np.nan
            if len(values) >= 3 and values[feature].nunique() > 1 and values["rul"].nunique() > 1:
                rho = float(spearmanr(values[feature], values["rul"]).statistic)
            engine_rows.append({"feature": feature, "engine": int(engine), "spearman_rul": rho})

    per_engine = pd.DataFrame(engine_rows)
    score_rows = []
    for feature, group in per_engine.groupby("feature", sort=False):
        values = group["spearman_rul"].dropna().to_numpy(dtype=float)
        base_feature = feature.split("__", maxsplit=1)[0]
        suffix = base_feature.rsplit("_", maxsplit=1)
        stem = suffix[0] if len(suffix) == 2 and suffix[1] in STATISTICS else base_feature
        if stem in DERIVED_FEATURES:
            feature_group = "derived"
        elif stem in condition_names:
            feature_group = "condition"
        elif stem in sensor_names:
            feature_group = "sensor"
        else:
            feature_group = "other"
        feature_group += "_temporal" if "__" in feature else "_window_stat"

        nonzero_signs = np.sign(values[values != 0])
        score_rows.append(
            {
                "feature": feature,
                "feature_group": feature_group,
                "mean_abs_spearman_rul": float(np.mean(np.abs(values))) if len(values) else np.nan,
                "mean_signed_spearman_rul": float(np.mean(values)) if len(values) else np.nan,
                "direction_consistency": (
                    float(max(np.count_nonzero(nonzero_signs > 0), np.count_nonzero(nonzero_signs < 0)) / len(nonzero_signs))
                    if len(nonzero_signs)
                    else np.nan
                ),
                "engines_scored": int(len(values)),
            }
        )

    scores = pd.DataFrame(score_rows).sort_values(
        ["mean_abs_spearman_rul", "feature"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)
    return scores, per_engine


def build_feature_analysis(
    windows: list[Any],
    feature_names: list[str],
    sensor_names: list[str],
    condition_names: list[str],
    selected_sensors: list[str],
    data_path: Path,
) -> dict[str, pd.DataFrame]:
    """Build window, flight, temporal and candidate combined feature tables."""
    # Features are ranked against RUL here, so test windows would leak labels.
    if any(getattr(window, "partition", "dev") != "dev" for window in windows):
        raise ValueError("Feature analysis accepts development windows only.")

    records = []
    with h5py.File(data_path, mode="r") as h5_file:
        for window in windows:
            values = np.concatenate(
                [
                    h5_file["W_dev"][window.start_row:window.end_row],
                    h5_file["X_s_dev"][window.start_row:window.end_row],
                ],
                axis=1,
            )
            if values.shape[1] != len(feature_names):
                raise ValueError(
                    f"Window {window.window_id} has {values.shape[1]} channels; "
                    f"expected {len(feature_names)}."
                )
            records.append(
                {
                    "window_id": window.window_id,
                    "engine": window.unit,
                    "cycle": window.cycle,
                    "rul": window.rul,
                    **extract_window_features(values, feature_names),
                }
            )

    window_features = pd.DataFrame(records).sort_values(
        ["engine", "cycle", "window_id"]
    ).reset_index(drop=True).copy()
    feature_columns = [
        column
        for column in window_features.columns
        if column not in {"window_id", "engine", "cycle", "rul"}
    ]
    grouped_windows = window_features.groupby(["engine", "cycle"], sort=True)
    flight_metadata = grouped_windows.agg(
        first_window_id=("window_id", "first"),
        window_count=("window_id", "size"),
        rul=("rul", "mean"),
    )
    flight_statistics = grouped_windows[feature_columns].mean()
    flight_features = (
        flight_metadata.join(flight_statistics)
        .reset_index()
        .sort_values(["engine", "cycle"])
        .reset_index(drop=True)
    )

    signal_columns = [
        f"{name}_mean"
        for name in [*feature_names, *DERIVED_FEATURES]
    ]
    temporal_features = add_flight_temporal_features(flight_features, signal_columns)
    temporal_columns = [
        column
        for column in temporal_features.columns
        if "__" in column
    ]
    combined_features = flight_features.merge(
        temporal_features[["engine", "cycle", *temporal_columns]],
        on=["engine", "cycle"],
        how="left",
        validate="one_to_one",
    )

    base_scores, base_engine_scores = _score_features(
        flight_features,
        feature_columns,
        set(sensor_names),
        set(condition_names),
    )
    temporal_scores, temporal_engine_scores = _score_features(
        temporal_features,
        temporal_columns,
        set(sensor_names),
        set(condition_names),
    )
    feature_scores = pd.concat([base_scores, temporal_scores], ignore_index=True)
    engine_correlations = pd.concat(
        [
            base_engine_scores.assign(source="window_or_flight_stat"),
            temporal_engine_scores.assign(source="flight_temporal"),
        ],
        ignore_index=True,
    )
    group_summary = (
        feature_scores.groupby("feature_group", as_index=False)
        .agg(
            feature_count=("feature", "count"),
            mean_abs_spearman_rul=("mean_abs_spearman_rul", "mean"),
            median_abs_spearman_rul=("mean_abs_spearman_rul", "median"),
            max_abs_spearman_rul=("mean_abs_spearman_rul", "max"),
        )
        .sort_values("mean_abs_spearman_rul", ascending=False)
        .reset_index(drop=True)
    )

    candidate_stems = set(condition_names) | set(selected_sensors) | set(DERIVED_FEATURES)
    candidate_base_columns = [
        column
        for column in feature_columns
        if column.rsplit("_", maxsplit=1)[0] in candidate_stems
    ]
    candidate_signal_columns = [
        f"{name}_mean"
        for name in [*condition_names, *selected_sensors, *DERIVED_FEATURES]
    ]
    candidate_temporal_columns = [
        f"{column}__{transform}"
        for column in candidate_signal_columns
        for transform in TEMPORAL_TRANSFORMS
    ]
    candidate_feature_matrix = combined_features[
        [
            "first_window_id",
            "engine",
            "cycle",
            "rul",
            *candidate_base_columns,
            *candidate_temporal_columns,
        ]
    ].copy()

    return {
        "window_features": window_features,
        "flight_features": flight_features,
        "combined_features": combined_features,
        "candidate_feature_matrix": candidate_feature_matrix,
        "feature_scores": feature_scores,
        "engine_correlations": engine_correlations,
        "group_summary": group_summary,
        "feature_definitions": build_feature_definitions(),
    }


def build_feature_definitions() -> pd.DataFrame:
    definitions = [
        {
            "feature": statistic,
            "family": "Window statistic",
            "definition": meaning,
        }
        for statistic, meaning in STATISTIC_DEFINITIONS.items()
    ]
    definitions.extend(
        {
            "feature": name,
            "family": "Derived physical proxy",
            "definition": f"{details['formula']}: {details['meaning']}",
        }
        for name, details in DERIVED_FEATURES.items()
    )
    definitions.extend(
        {
            "feature": name,
            "family": "Flight temporal",
            "definition": meaning,
        }
        for name, meaning in TEMPORAL_DEFINITIONS.items()
    )
    definitions.extend(
        [
            {
                "feature": "Flight aggregation",
                "family": "Combination",
                "definition": "Mean of the features from existing windows sharing the same engine and cycle; it is not a full-flight raw-data average.",
            },
            {
                "feature": "Baseline",
                "family": "Combination",
                "definition": "Expanding mean of available initial observed cycles until five are available, then frozen at the mean of those first five cycles; uses no future flight.",
            },
            {
                "feature": "Statistics convention",
                "family": "Method",
                "definition": "Skewness and Fisher excess kurtosis use population central moments; slope is per sample index. Pressure and speed ratios are approximate proxies, not validated health indices.",
            },
            {
                "feature": "Evaluation caution",
                "family": "Method",
                "definition": "Spearman associations are descriptive on all six development engines. Re-select features and fit any preprocessing inside each training fold before model evaluation.",
            },
        ]
    )
    return pd.DataFrame(definitions)
