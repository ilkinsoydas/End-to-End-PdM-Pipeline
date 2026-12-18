import unittest
from types import SimpleNamespace
from unittest.mock import patch, call

import numpy as np

from n_cmapss.models.lstm.training import scaling, splitting, trainer, reproducibility


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.windows = [SimpleNamespace(unit=u, cycle=1, start_row=0, end_row=256)
                        for u in splitting.ENGINES]
        x = np.array([1, 3], dtype=np.float32).reshape(2, 1, 1)
        y = np.array([10, 20], dtype=np.float32)
        self.data = ((x, y), (x + 100, y + 100), (x + 200, y + 200))

    def test_all_folds(self):
        for i, w in enumerate(self.windows):
            pool = [v for v in self.windows if v != w]
            train, inner, outer = splitting.split_engines(
                self.windows, pool, [w], i + 1, window_size=256, stride=1024)
            self.assertEqual(inner, [self.windows[(i + 1) % 6]])
            self.assertEqual(outer, [w])
            self.assertEqual(train, [v for v in pool if v not in inner])

    def test_overlap_rejected(self):
        with self.assertRaises(AssertionError):
            splitting.split_engines(self.windows, self.windows, self.windows[:1], 1,
                                    window_size=256, stride=1024)

    def test_training_statistics(self):
        train, inner, outer = scaling.scale_features(*self.data)
        np.testing.assert_allclose(train[0].ravel(), [-1, 1])
        np.testing.assert_allclose(inner[0].ravel(), [99, 101])
        np.testing.assert_allclose(outer[0].ravel(), [199, 201])
        y, yi, mean, std = scaling.scale_targets(train[1], inner[1])
        self.assertEqual((mean, std), (15, 5))
        np.testing.assert_allclose(y, [-1, 1])
        np.testing.assert_allclose(yi, [19, 21])
        np.testing.assert_allclose(scaling.inverse_rul(yi, mean, std), inner[1])

    def test_constant_target_rejected(self):
        with self.assertRaises(AssertionError):
            scaling.scale_targets(np.ones(2), np.ones(2))

    @patch.object(reproducibility.tf.keras.utils, 'set_random_seed')
    @patch.object(trainer, 'build_vanilla_lstm')
    def test_paired_training_contract(self, build, seed):
        model = build.return_value
        model.fit.return_value.history = dict(loss=[4, 3, 2], val_loss=[3, 1, 2])
        for flag in (False, True):
            pred = np.array([207., 224.])
            model.predict.return_value = (pred - 15) / 5 if flag else pred
            result = trainer.run_variant(self.data, 42, **({} if flag else {'SCALE_TARGET': False}))
            build.assert_called_with(units=32, dropout=0.2)
            args, kwargs = model.fit.call_args
            self.assertIs(args[0], self.data[0][0])
            np.testing.assert_allclose(args[1], [-1, 1] if flag else [10, 20])
            xi, yi = kwargs['validation_data']
            self.assertIs(xi, self.data[1][0])
            np.testing.assert_allclose(yi, [19, 21] if flag else [110, 120])
            self.assertIs(model.predict.call_args.args[0], self.data[2][0])
            self.assertEqual((kwargs['epochs'], kwargs['batch_size']), (50, 64))
            stop, = kwargs['callbacks']
            self.assertEqual((stop.monitor, stop.patience, stop.restore_best_weights),
                             ('val_loss', 5, True))
            self.assertEqual(result['SCALE_TARGET'], flag)
            self.assertEqual(result['best_epoch'], 2)
            self.assertEqual(result['mae'], 3.5)
            self.assertAlmostEqual(result['rmse'], np.sqrt(12.5))
        self.assertEqual(seed.call_args_list, [call(42), call(42)])
