import io
import unittest
from contextlib import redirect_stdout

from n_cmapss.preprocessing.config import (
    DATA_PATH,
    TEST_PARTITION,
    TEST_WINDOW_METADATA_PATH,
)
from n_cmapss.preprocessing.data_loader import load_test_windows
from n_cmapss.preprocessing.validate_outputs import (
    validate_data_loader,
    validate_output_files,
    validate_split_folds,
    validate_test_set,
    validate_window_metadata,
    validate_windows_against_hdf5,
)


class PreprocessingValidationBase(unittest.TestCase):
    def run_silently(self, validation_function, *arguments) -> None:
        with redirect_stdout(io.StringIO()):
            validation_function(*arguments)


@unittest.skipUnless(DATA_PATH.exists(), "N-CMAPSS HDF5 file is not available")
class PreprocessingValidationTests(PreprocessingValidationBase):
    def test_output_files(self) -> None:
        self.run_silently(validate_output_files)

    def test_window_metadata(self) -> None:
        self.run_silently(validate_window_metadata)

    def test_windows_match_hdf5(self) -> None:
        self.run_silently(validate_windows_against_hdf5)

    def test_split_folds(self) -> None:
        self.run_silently(validate_split_folds)

    def test_all_windows_load(self) -> None:
        self.run_silently(validate_data_loader)


@unittest.skipUnless(DATA_PATH.exists(), "N-CMAPSS HDF5 file is not available")
class OfficialTestSetValidationTests(PreprocessingValidationBase):
    def test_window_metadata(self) -> None:
        self.run_silently(validate_window_metadata, TEST_WINDOW_METADATA_PATH)

    def test_windows_match_hdf5(self) -> None:
        self.run_silently(
            validate_windows_against_hdf5,
            TEST_WINDOW_METADATA_PATH,
            TEST_PARTITION,
        )

    def test_set_is_complete_and_separate(self) -> None:
        self.run_silently(validate_test_set)

    def test_all_windows_load(self) -> None:
        self.run_silently(validate_data_loader, load_test_windows())


if __name__ == "__main__":
    unittest.main()
