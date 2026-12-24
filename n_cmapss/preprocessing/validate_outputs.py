import csv
import math
import h5py
import numpy as np
import json

from .config import (
    DATA_PATH,
    DEV_PARTITION,
    OFFICIAL_TEST_UNITS,
    OUTPUT_DIR,
    TEST_PARTITION,
    TEST_STRIDE,
    TEST_WINDOW_METADATA_PATH,
    WINDOW_SIZE,
    dataset_name,
)
from pathlib import Path
from .create_windows import WindowRecord, build_window_records
from .data_loader import (
    NCmapssDataLoader,
    load_test_windows,
    load_window_metadata,
)
from .discover_flights import discover_flights

WINDOW_METADATA_PATH = OUTPUT_DIR / "window_metadata.csv"
SPLIT_FOLDS_PATH = OUTPUT_DIR / "split_folds.json"

def validate_output_files() -> None:
    required_files: tuple[Path, ...] = (
        WINDOW_METADATA_PATH,
        SPLIT_FOLDS_PATH,
        TEST_WINDOW_METADATA_PATH,
    )

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Output file not found: {file_path}"
            )

        if file_path.stat().st_size == 0:
            raise ValueError(
                f"Output file is empty: {file_path}"
            )

        print(f"Valid output file: {file_path.name}")
        
def validate_window_metadata(
    metadata_path: Path = WINDOW_METADATA_PATH,
) -> None:
    required_columns = {
        "window_id",
        "unit",
        "cycle",
        "rul",
        "start_row",
        "end_row",
    }

    with metadata_path.open(
        mode="r",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        if reader.fieldnames is None:
            raise ValueError("Metadata has no header.")

        missing_columns = required_columns - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"Missing metadata columns: {sorted(missing_columns)}"
            )

        rows = list(reader)

    if not rows:
        raise ValueError("Metadata contains no windows.")

    window_ids: list[int] = []
    window_ranges: set[tuple[int, int]] = set()

    for row in rows:
        window_id = int(row["window_id"])
        start_row = int(row["start_row"])
        end_row = int(row["end_row"])
        rul = float(row["rul"])

        if end_row - start_row != WINDOW_SIZE:
            raise ValueError(
                f"Window {window_id} does not contain "
                f"{WINDOW_SIZE} rows."
            )

        if start_row < 0 or end_row <= start_row:
            raise ValueError(
                f"Window {window_id} has invalid row boundaries."
            )

        if not math.isfinite(rul):
            raise ValueError(
                f"Window {window_id} has an invalid RUL."
            )

        window_range = (start_row, end_row)

        if window_range in window_ranges:
            raise ValueError(
                f"Duplicate window range: {window_range}"
            )

        window_ids.append(window_id)
        window_ranges.add(window_range)

    expected_ids = list(range(len(rows)))

    if window_ids != expected_ids:
        raise ValueError(
            "Window IDs are not unique and sequential."
        )

    print("\nWindow metadata validation passed.")
    print(f"Windows checked: {len(rows):,}")
    
def validate_windows_against_hdf5(
    metadata_path: Path = WINDOW_METADATA_PATH,
    partition: str = DEV_PARTITION,
) -> None:
    identifier_dataset = dataset_name("A", partition)
    target_dataset = dataset_name("Y", partition)

    with metadata_path.open(
        mode="r",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        rows = list(csv.DictReader(csv_file))

    with h5py.File(DATA_PATH, mode="r") as h5_file:
        total_rows = h5_file[identifier_dataset].shape[0]

        for row in rows:
            window_id = int(row["window_id"])
            expected_unit = int(row["unit"])
            expected_cycle = int(row["cycle"])
            expected_rul = float(row["rul"])
            start_row = int(row["start_row"])
            end_row = int(row["end_row"])

            if end_row > total_rows:
                raise ValueError(
                    f"Window {window_id} exceeds HDF5 boundaries."
                )

            identifiers = h5_file[identifier_dataset][
                start_row:end_row,
                :2,
            ]

            rul_values = h5_file[target_dataset][
                start_row:end_row,
                0,
            ]

            if not np.all(identifiers[:, 0] == expected_unit):
                raise ValueError(
                    f"Window {window_id} contains multiple units."
                )

            if not np.all(identifiers[:, 1] == expected_cycle):
                raise ValueError(
                    f"Window {window_id} contains multiple cycles."
                )

            if not np.all(rul_values == expected_rul):
                raise ValueError(
                    f"Window {window_id} has inconsistent RUL values."
                )

    print("\nHDF5 window validation passed.")
    print(f"Windows compared with HDF5: {len(rows):,}")
    
def validate_split_folds() -> None:
    """Train, validation ve test motor ayrımlarını doğrular."""
    with WINDOW_METADATA_PATH.open(
        mode="r",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        metadata_rows = list(csv.DictReader(csv_file))

    metadata_units = {
        int(row["unit"])
        for row in metadata_rows
    }

    with SPLIT_FOLDS_PATH.open(
        mode="r",
        encoding="utf-8",
    ) as json_file:
        split_config = json.load(json_file)

    dev_units = set(split_config["dev_units"])
    test_units = set(split_config["official_test_units"])
    folds = split_config["folds"]

    if dev_units != metadata_units:
        raise ValueError(
            "Split dev units do not match metadata units."
        )

    if dev_units & test_units:
        raise ValueError(
            "Test units overlap with development units."
        )

    validation_units_seen: list[int] = []

    for fold in folds:
        train_units = set(fold["train_units"])
        validation_units = set(fold["validation_units"])

        if train_units & validation_units:
            raise ValueError(
                f"Fold {fold['fold']} has train-validation overlap."
            )

        if train_units | validation_units != dev_units:
            raise ValueError(
                f"Fold {fold['fold']} does not contain all dev units."
            )

        if len(validation_units) != 1:
            raise ValueError(
                f"Fold {fold['fold']} must have one validation unit."
            )

        validation_units_seen.extend(validation_units)

    if sorted(validation_units_seen) != sorted(dev_units):
        raise ValueError(
            "Each dev unit must be validation exactly once."
        )

    print("\nSplit fold validation passed.")
    print(f"Folds checked: {len(folds)}")
    print(f"Development units: {sorted(dev_units)}")
    print(f"Official test units: {sorted(test_units)}")
    
def validate_test_set() -> None:
    """Resmî test setinin eksiksiz ve geliştirme verisinden ayrı olduğunu doğrular."""
    windows = load_test_windows()
    expected_windows = build_window_records(
        discover_flights(TEST_PARTITION),
        stride=TEST_STRIDE,
    )

    if windows != expected_windows:
        raise ValueError(
            "Test metadata does not match the official HDF5 test set."
        )

    dev_units = {window.unit for window in load_window_metadata()}

    if dev_units & set(OFFICIAL_TEST_UNITS):
        raise ValueError("Test units overlap with development units.")

    with SPLIT_FOLDS_PATH.open(mode="r", encoding="utf-8") as json_file:
        split_config = json.load(json_file)

    if set(split_config["official_test_units"]) != set(OFFICIAL_TEST_UNITS):
        raise ValueError("Split configuration lists different test units.")

    print("\nOfficial test set validation passed.")
    print(f"Test windows checked: {len(windows):,}")


def validate_data_loader(
    windows: list[WindowRecord] | None = None,
) -> None:
    if windows is None:
        windows = load_window_metadata()

    windows_checked = 0

    with NCmapssDataLoader() as loader:
        for features, targets, records in loader.iter_batches(
            windows,
            batch_size=64,
        ):
            if features.shape[1:] != (WINDOW_SIZE, 18):
                raise ValueError(
                    f"Invalid batch feature shape: {features.shape}"
                )

            if features.dtype != np.float32:
                raise ValueError(
                    f"Invalid feature dtype: {features.dtype}"
                )

            if targets.dtype != np.float32:
                raise ValueError(
                    f"Invalid target dtype: {targets.dtype}"
                )

            if not np.isfinite(features).all():
                raise ValueError(
                    "Features contain NaN or infinite values."
                )

            if not np.isfinite(targets).all():
                raise ValueError(
                    "Targets contain NaN or infinite values."
                )

            windows_checked += len(records)

    if windows_checked != len(windows):
        raise ValueError(
            "Not all metadata windows were loaded."
        )

    print("\nData loader validation passed.")
    print(f"Windows loaded: {windows_checked:,}")
    
if __name__ == "__main__":
    validate_output_files()
    validate_window_metadata()
    validate_windows_against_hdf5()
    validate_split_folds()
    validate_data_loader()

    validate_window_metadata(TEST_WINDOW_METADATA_PATH)
    validate_windows_against_hdf5(TEST_WINDOW_METADATA_PATH, TEST_PARTITION)
    validate_test_set()
    validate_data_loader(load_test_windows())
