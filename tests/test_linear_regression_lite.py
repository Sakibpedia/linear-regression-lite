import numpy as np
from linear_regression_lite.linear_regression_lite import fit, predict


def test_recovers_linear_relationship():
    X = np.arange(20, dtype=float).reshape(-1, 1)
    y = 3 * X.ravel() + 2
    w = fit(X, y)
    assert np.allclose(predict(X, w), y, atol=0.2)
