"""Tests for dataset generation utilities."""

import numpy as np

from app.dataset import generate_1d_threshold_data, split_dataset


def test_generate_shapes_and_labels():
    X, y = generate_1d_threshold_data(n_points=20, random_state=1)
    assert X.shape == (20, 1)
    assert y.shape == (20,)
    assert set(np.unique(y)).issubset({0, 1})


def test_train_test_split_shapes():
    X, y = generate_1d_threshold_data(n_points=12, random_state=2)
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.25, random_state=0)
    assert len(X_train) + len(X_test) == 12
    assert len(y_train) + len(y_test) == 12

