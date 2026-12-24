import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .config import (
    DEV_PARTITION,
    OUTPUT_DIR,
    STRIDE,
    TEST_PARTITION,
    TEST_WINDOW_METADATA_PATH,
    WINDOW_SIZE,
)
from .discover_flights import FlightSegment


@dataclass(frozen=True)
class WindowRecord:
    window_id: int
    unit: int
    cycle: int
    rul: float
    start_row: int
    end_row: int
    # start_row and end_row are only meaningful within this HDF5 partition.
    partition: str = DEV_PARTITION


def require_dev_windows(windows: Iterable[WindowRecord], operation: str) -> None:
    """Prevent leakage: anything that learns from data must use dev windows."""
    for window in windows:
        partition = getattr(window, "partition", DEV_PARTITION)

        if partition != DEV_PARTITION:
            raise ValueError(
                f"{operation} accepts development windows only; "
                f"window {window.window_id} belongs to {partition!r}."
            )


def build_window_records(
    flights: list[FlightSegment],
    stride: int = STRIDE,
) -> list[WindowRecord]:
    windows: list[WindowRecord] = []
    window_id = 0

    for flight in flights:
        last_start = flight.end_row - WINDOW_SIZE

        for start_row in range(flight.start_row, last_start + 1, stride):
            windows.append(
                WindowRecord(
                    window_id=window_id,
                    unit=flight.unit,
                    cycle=flight.cycle,
                    rul=flight.rul,
                    start_row=start_row,
                    end_row=start_row + WINDOW_SIZE,
                    partition=flight.partition,
                )
            )
            window_id += 1

    return windows


METADATA_FIELDS = (
    "window_id",
    "unit",
    "cycle",
    "rul",
    "start_row",
    "end_row",
)


def _write_metadata(
    windows: Sequence[WindowRecord],
    output_path: Path,
    field_names: Sequence[str],
) -> Path:
    with output_path.open(mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(
            {name: getattr(window, name) for name in field_names}
            for window in windows
        )

    return output_path


def save_window_metadata(windows: list[WindowRecord]) -> Path:
    require_dev_windows(windows, "window_metadata.csv")

    return _write_metadata(
        windows,
        OUTPUT_DIR / "window_metadata.csv",
        METADATA_FIELDS,
    )


def save_test_window_metadata(windows: list[WindowRecord]) -> Path:
    if any(window.partition != TEST_PARTITION for window in windows):
        raise ValueError(
            "test_window_metadata.csv accepts official test windows only."
        )

    return _write_metadata(
        windows,
        TEST_WINDOW_METADATA_PATH,
        (*METADATA_FIELDS, "partition"),
    )
