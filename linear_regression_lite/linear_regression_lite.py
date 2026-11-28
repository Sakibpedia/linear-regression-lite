import numpy as np


def fit(X, y):
    """Closed-form ordinary least squares, no learning rate to tune."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    Xb = np.column_stack([np.ones(len(X)), X])
    weights, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return weights


def predict(X, weights):
    X = np.asarray(X, float)
    return np.column_stack([np.ones(len(X)), X]) @ weights
