"""Fit scaling statistics exclusively on training examples."""
import numpy as np
from sklearn.preprocessing import StandardScaler


def scale_features(train, inner, outer):
    x, y = train
    xi, yi = inner
    xo, yo = outer
    channels = x.shape[-1]
    assert x.ndim == 3 and xi.shape[1:] == xo.shape[1:] == x.shape[1:]
    flat = x.reshape(-1, channels)
    scaler = StandardScaler().fit(flat)
    assert scaler.n_samples_seen_ == len(flat)
    np.testing.assert_allclose(scaler.mean_, flat.mean(axis=0, dtype=np.float64))
    np.testing.assert_allclose(scaler.var_, flat.var(axis=0, dtype=np.float64))

    def transform(values):
        return scaler.transform(values.reshape(-1, channels)).reshape(values.shape)

    return (transform(x), y), (transform(xi), yi), (transform(xo), yo)


def scale_targets(y, yi, scale_target=True):
    """Return training and inner targets, offset and population std."""
    mean, std = (float(y.mean()), float(y.std())) if scale_target else (0., 1.)
    assert np.isfinite(mean) and np.isfinite(std) and std > 0
    target = (y - mean) / std
    inner_target = (yi - mean) / std
    if scale_target:
        np.testing.assert_allclose([target.mean(), target.std()], [0, 1], atol=1e-5)
    else:
        np.testing.assert_array_equal(target, y)
    np.testing.assert_allclose(inner_target * std + mean, yi, atol=1e-5)
    return target, inner_target, mean, std


def inverse_rul(predictions, mean, std):
    return predictions * std + mean
