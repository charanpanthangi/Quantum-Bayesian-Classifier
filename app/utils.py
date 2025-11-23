"""Small helper utilities for the Quantum Bayesian Classifier."""

from __future__ import annotations

import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute simple classification accuracy."""

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.mean(y_true == y_pred))


def log_loss(y_true: np.ndarray, p_pred: np.ndarray, eps: float = 1e-12) -> float:
    """Compute binary log-loss given predicted probabilities."""

    y_true = np.asarray(y_true).reshape(-1)
    p_pred = np.clip(np.asarray(p_pred).reshape(-1), eps, 1 - eps)
    loss = -np.mean(y_true * np.log(p_pred) + (1 - y_true) * np.log(1 - p_pred))
    return float(loss)


def normalize(vector: np.ndarray) -> np.ndarray:
    """Normalize a vector to sum to one, avoiding division by zero."""

    total = float(np.sum(vector))
    if total == 0:
        return np.ones_like(vector) / len(vector)
    return vector / total


def bitstring_to_index(bitstring: str) -> int:
    """Convert a computational basis bitstring to an integer index."""

    return int(bitstring, 2)

