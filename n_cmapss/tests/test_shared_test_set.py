import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from n_cmapss.features.dl_sequences import FeatureStandardizer
from n_cmapss.features.feature_engineering import build_feature_analysis
from n_cmapss.features.operating_condition_normalization import (
    fit_reference_model,
    select_healthy_windows,
)
from n_cmapss.preprocessing import create_windows, data_loader
from n_cmapss.preprocessing.config import (
    DATA_PATH,
    TEST_STRIDE,
    WINDOW_SIZE,
    dataset_name,
)
from n_cmapss.preprocessing.create_windows import (
    WindowRecord,
    build_window_records,
    save_test_window_metadata,
    save_window_metadata,
)
from n_cmapss.preprocessing.data_loader import (
    NCmapssDataLoader,
    load_test_windows,
    load_window_metadata,
    split_windows_by_fold,
)
from n_cmapss.preprocessing.discover_flights import FlightSegment


DEV_WINDOW = WindowRecord(0, 2, 1, 74.0, 0, 256)
TEST_WINDOW = WindowRecord(0, 11, 1, 58.0, 0, 256, partition="test")


class LeakageGuardTests(unittest.TestCase):
    """Nothing that learns from data may receive official test windows."""

    def assert_rejected(self, function, *arguments) -> None:
        with self.assertRaisesRegex(ValueError, "development windows only"):
            function(*arguments)

    def test_folds_reject_test_windows(self) -> None:
        self.assert_rejected(
            split_windows_by_fold, [DEV_WINDOW, TEST_WINDOW], 1
        )

    def test_scaler_rejects_test_windows(self) -> None:
        self.assert_rejected(
            FeatureStandardizer.fit, [DEV_WINDOW, TEST_WINDOW]
        )

    def test_reference_model_rejects_test_windows(self) -> None:
        self.assert_rejected(select_healthy_windows, [TEST_WINDOW])
        self.assert_rejected(fit_reference_model, [TEST_WINDOW])

    def test_feature_analysis_rejects_test_windows(self) -> None:
        self.assert_rejected(
            build_feature_analysis, [TEST_WINDOW], [], [], [], [], DATA_PATH
        )

    def test_metadata_files_cannot_be_mixed(self) -> None:
        self.assert_rejected(save_window_metadata, [TEST_WINDOW])

        with self.assertRaises(ValueError):
            save_test_window_metadata([DEV_WINDOW])


class PartitionTests(unittest.TestCase):
    def test_records_default_to_development(self) -> None:
        self.assertEqual(DEV_WINDOW.partition, "dev")

    def test_unknown_partition_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dataset_name("W", "validation")

    def test_windows_inherit_partition_and_drop_incomplete_tail(self) -> None:
        flight = FlightSegment(11, 1, 100, 100 + 2 * 256 + 255, 5.0, "test")
        windows = build_window_records([flight], stride=256)

        self.assertEqual(
            [(w.start_row, w.end_row, w.partition) for w in windows],
            [(100, 356, "test"), (356, 612, "test")],
        )

    def test_metadata_round_trip(self) -> None:
        windows = [
            replace(TEST_WINDOW, window_id=index, unit=unit)
            for index, unit in enumerate((11, 14, 15))
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_window_metadata.csv"

            with (
                patch.object(create_windows, "TEST_WINDOW_METADATA_PATH", path),
                patch.object(data_loader, "TEST_WINDOW_METADATA_PATH", path),
            ):
                save_test_window_metadata(windows)
                self.assertEqual(load_test_windows(), windows)

                save_test_window_metadata(windows[:2])
                with self.assertRaisesRegex(ValueError, "Expected test units"):
                    load_test_windows()

    def test_missing_metadata_explains_how_to_create_it(self) -> None:
        with patch.object(
            data_loader, "TEST_WINDOW_METADATA_PATH", Path("missing.csv")
        ):
            with self.assertRaisesRegex(FileNotFoundError, "run_pipeline"):
                load_test_windows()


@unittest.skipUnless(DATA_PATH.exists(), "N-CMAPSS HDF5 file is not available")
class SharedTestSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.windows = load_test_windows()

    def test_every_model_gets_the_same_windows(self) -> None:
        self.assertEqual((WINDOW_SIZE, TEST_STRIDE), (256, 256))
        self.assertEqual(
            Counter(window.unit for window in self.windows),
            {11: 2562, 14: 570, 15: 1661},
        )

    def test_loader_reads_each_window_from_its_own_partition(self) -> None:
        dev_window = load_window_metadata()[0]
        test_window = self.windows[0]
        self.assertEqual(dev_window.start_row, test_window.start_row)

        with h5py.File(DATA_PATH, mode="r") as h5_file:
            for window in (dev_window, test_window):
                expected = np.concatenate(
                    [
                        h5_file[f"{group}_{window.partition}"][
                            window.start_row:window.end_row
                        ]
                        for group in ("W", "X_s")
                    ],
                    axis=1,
                ).astype(np.float32)

                with NCmapssDataLoader() as loader:
                    actual, target = loader.load_window(window)

                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(float(target), window.rul)


if __name__ == "__main__":
    unittest.main()
