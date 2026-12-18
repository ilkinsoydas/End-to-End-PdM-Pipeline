import unittest

import numpy as np
import pandas as pd

from n_cmapss.features.feature_engineering import (
    add_flight_temporal_features,
    extract_window_features,
)


FEATURE_NAMES = [
    "alt",
    "Mach",
    "TRA",
    "T2",
    "T24",
    "T30",
    "T48",
    "T50",
    "P15",
    "P2",
    "P21",
    "P24",
    "Ps30",
    "P40",
    "P50",
    "Nf",
    "Nc",
    "Wf",
]


class WindowFeatureTests(unittest.TestCase):
    def test_extracts_statistics_and_physical_proxies(self) -> None:
        values = np.arange(1, 7, dtype=float)[:, None] + (
            10 * np.arange(len(FEATURE_NAMES), dtype=float)[None, :]
        )

        features = extract_window_features(values, FEATURE_NAMES)

        self.assertEqual(len(features), 23 * 8)
        self.assertAlmostEqual(features["T30_slope"], 1.0)
        self.assertAlmostEqual(features["HPC_Temperature_Rise_mean"], 10.0)
        self.assertIn("HPC_Pressure_Ratio_Proxy_mean", features)
        self.assertIn("Shaft_Speed_Ratio_rms", features)
        self.assertTrue(np.isfinite(list(features.values())).all())

    def test_rejects_zero_denominators_for_ratios(self) -> None:
        values = np.ones((4, len(FEATURE_NAMES)), dtype=float)
        values[:, FEATURE_NAMES.index("P2")] = 0.0

        with self.assertRaisesRegex(ValueError, "zero denominator"):
            extract_window_features(values, FEATURE_NAMES)


class FlightTemporalFeatureTests(unittest.TestCase):
    def test_temporal_features_are_causal_and_isolated_by_engine(self) -> None:
        flights = pd.DataFrame(
            {
                "first_window_id": range(9),
                "engine": [1] * 6 + [2] * 3,
                "cycle": [1, 2, 4, 5, 6, 7, 1, 2, 3],
                "rul": [70, 60, 50, 40, 30, 20, 70, 60, 50],
                "sensor_mean": [10, 20, 30, 40, 50, 60, 100, 90, 80],
            }
        )

        result = add_flight_temporal_features(flights, ["sensor_mean"])
        engine_one = result[result["engine"] == 1].reset_index(drop=True)
        engine_two = result[result["engine"] == 2].reset_index(drop=True)

        self.assertTrue(np.isnan(engine_one.loc[0, "sensor_mean__flight_difference"]))
        self.assertAlmostEqual(engine_one.loc[2, "sensor_mean__flight_difference"], 10.0)
        self.assertAlmostEqual(engine_one.loc[2, "sensor_mean__degradation_rate"], 5.0)
        self.assertAlmostEqual(engine_one.loc[5, "sensor_mean__rolling_mean_5"], 40.0)
        self.assertAlmostEqual(engine_one.loc[5, "sensor_mean__baseline_deviation_5"], 30.0)
        self.assertTrue(np.isnan(engine_two.loc[0, "sensor_mean__flight_difference"]))
        self.assertAlmostEqual(engine_two.loc[0, "sensor_mean__baseline_deviation_5"], 0.0)


if __name__ == "__main__":
    unittest.main()
