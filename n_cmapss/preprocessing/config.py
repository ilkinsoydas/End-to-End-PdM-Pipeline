from pathlib import Path


N_CMAPSS_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = N_CMAPSS_DIR / "data" / "N-CMAPSS_DS02-006.h5"

WINDOW_SIZE = 256
STRIDE = 256

# The shared test set must stay identical for every model, so its stride is
# independent of the development stride above. Do not change it per model.
TEST_STRIDE = 256

OUTPUT_DIR = (
    N_CMAPSS_DIR
    / "processed"
    / f"window_{WINDOW_SIZE}_stride_{STRIDE}"
)

TEST_WINDOW_METADATA_PATH = (
    N_CMAPSS_DIR
    / "processed"
    / f"window_{WINDOW_SIZE}_stride_{TEST_STRIDE}"
    / "test_window_metadata.csv"
)

DEV_PARTITION = "dev"
TEST_PARTITION = "test"
PARTITIONS = (DEV_PARTITION, TEST_PARTITION)
OFFICIAL_TEST_UNITS = (11, 14, 15)

INPUT_GROUPS = ("W", "X_s")
REQUIRED_GROUPS = ("A", "W", "X_s", "Y")

INPUT_DATASETS = ("W_dev", "X_s_dev")
REQUIRED_DATASETS = ("A_dev", "W_dev", "X_s_dev", "Y_dev")

FEATURE_NAME_DATASETS = ("W_var", "X_s_var")


def dataset_name(group: str, partition: str) -> str:
    """Return the HDF5 dataset name, e.g. ("W", "test") -> "W_test"."""
    if partition not in PARTITIONS:
        raise ValueError(
            f"Unknown partition {partition!r}, expected one of {PARTITIONS}."
        )

    return f"{group}_{partition}"
