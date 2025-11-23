"""Dataset utilities for generating a tiny 1D binary classification problem."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def generate_1d_threshold_data(n_points: int = 40, threshold: float = 0.5, noise: float = 0.05, random_state: int | None = 0):
    """Generate a simple 1D dataset where labels switch around a threshold.

    Args:
        n_points: Number of samples to draw.
        threshold: True underlying threshold for the label rule.
        noise: Gaussian noise added to the feature before thresholding.
        random_state: Optional seed for reproducibility.

    Returns:
        Tuple of arrays (X, y) with shapes (n_points, 1) and (n_points,).
    """

    rng = np.random.default_rng(random_state)
    # Sample features uniformly from [0, 1].
    X = rng.uniform(0.0, 1.0, size=(n_points, 1))
    # Additive noise before comparing to the true threshold.
    noisy_feature = X[:, 0] + rng.normal(0.0, noise, size=n_points)
    y = (noisy_feature > threshold).astype(int)
    return X, y


def split_dataset(X: np.ndarray, y: np.ndarray, test_size: float = 0.25, random_state: int | None = 0):
    """Split the dataset into train and test sets using sklearn helper.

    Args:
        X: Feature matrix.
        y: Binary labels.
        test_size: Fraction reserved for testing.
        random_state: Seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test arrays.
    """

    return train_test_split(X, y, test_size=test_size, random_state=random_state, shuffle=True)

