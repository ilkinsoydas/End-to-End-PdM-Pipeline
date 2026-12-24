import h5py

from .config import (
    DATA_PATH,
    DEV_PARTITION,
    INPUT_GROUPS,
    OUTPUT_DIR,
    REQUIRED_GROUPS,
    STRIDE,
    TEST_PARTITION,
    TEST_STRIDE,
    TEST_WINDOW_METADATA_PATH,
    WINDOW_SIZE,
    dataset_name,
)


def validate_paths() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEST_WINDOW_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)


def decode_column_names(h5_file: h5py.File, dataset_name: str) -> list[str]:
    return [value.decode("utf-8") for value in h5_file[dataset_name][:]]


def inspect_dataset() -> None:
    with h5py.File(DATA_PATH, mode="r") as h5_file:
        print(f"Data path: {DATA_PATH}")
        print("\nHDF5 sections:")

        for dataset_name in sorted(h5_file.keys()):
            dataset = h5_file[dataset_name]
            print(f" {dataset_name}: {dataset.shape}")

        a_columns = decode_column_names(h5_file, "A_var")
        w_columns = decode_column_names(h5_file, "W_var")
        sensor_columns = decode_column_names(h5_file, "X_s_var")
        feature_columns = w_columns + sensor_columns

        print(f"\nIdentifier columns ({len(a_columns)}): {a_columns}")
        print(f"Operating conditions ({len(w_columns)}): {w_columns}")
        print(f"Physical sensors ({len(sensor_columns)}): {sensor_columns}")
        print(f"Model features ({len(feature_columns)}): {feature_columns}")


def _validate_partition(h5_file: h5py.File, partition: str) -> int:
    required_datasets = [
        dataset_name(group, partition) for group in REQUIRED_GROUPS
    ]
    missing_datasets = [
        name for name in required_datasets if name not in h5_file
    ]

    if missing_datasets:
        raise KeyError(f"Missing HDF5 sections: {missing_datasets}")

    row_counts = {
        name: h5_file[name].shape[0] for name in required_datasets
    }

    if len(set(row_counts.values())) != 1:
        raise ValueError(
            f"The tables do not have the same number of rows: {row_counts}"
        )

    feature_count = sum(
        h5_file[dataset_name(group, partition)].shape[1]
        for group in INPUT_GROUPS
    )

    if feature_count != 18:
        raise ValueError(
            "The expected number of features is 18; "
            f"the number found is: {feature_count}"
        )

    target_name = dataset_name("Y", partition)

    if h5_file[target_name].shape[1] != 1:
        raise ValueError(f"{target_name} yalnızca bir RUL sütunu içermeli.")

    return row_counts[target_name]


def validate_dataset_structure() -> None:
    with h5py.File(DATA_PATH, mode="r") as h5_file:
        dev_rows = _validate_partition(h5_file, DEV_PARTITION)
        test_rows = _validate_partition(h5_file, TEST_PARTITION)

    print("\nDataset structure validation passed.")
    print(f"Development rows: {dev_rows:,}")
    print(f"Official test rows: {test_rows:,}")
    print("Input features: 18")
    print(f"Window size: {WINDOW_SIZE}")
    print(f"Development stride: {STRIDE}")
    print(f"Test stride: {TEST_STRIDE}")
