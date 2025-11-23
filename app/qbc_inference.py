"""Variational training and inference routines for the Quantum Bayesian Classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .hypotheses import predict_with_hypothesis
from .qbc_circuit import (
    build_qbc_ansatz,
    map_basis_to_hypotheses,
    normalize_probabilities,
    statevector_probabilities,
)


@dataclass
class TrainingResult:
    """Container for trained parameters and the loss history."""

    params: np.ndarray
    losses: List[float]


def compute_classical_target_posterior(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hypotheses: np.ndarray,
    prior_probs: np.ndarray,
    noise_level: float = 0.1,
) -> np.ndarray:
    """Compute normalized posterior weights using exact Bayes rule.

    Args:
        X_train: Training features.
        y_train: Training labels.
        hypotheses: Threshold values.
        prior_probs: Prior probabilities over hypotheses.
        noise_level: Noise parameter for likelihood computation.

    Returns:
        Normalized posterior probabilities over hypotheses.
    """

    likelihoods = []
    for theta in hypotheses:
        preds = predict_with_hypothesis(theta, X_train)
        prob_correct = 1.0 - noise_level
        prob_wrong = noise_level
        likelihood = np.prod(np.where(preds == y_train, prob_correct, prob_wrong))
        likelihoods.append(likelihood)
    unnormalized = np.array(likelihoods) * prior_probs
    return normalize_probabilities(unnormalized)


def qbc_cost(params: np.ndarray, base_circuit, target_probs: np.ndarray) -> float:
    """Cross-entropy between target probabilities and circuit output."""

    basis_probs = statevector_probabilities(params, base_circuit)
    hyp_probs = map_basis_to_hypotheses(basis_probs, len(target_probs))
    epsilon = 1e-10
    return float(-np.sum(target_probs * np.log(hyp_probs + epsilon)))


def finite_difference_gradient(
    params: np.ndarray, base_circuit, target_probs: np.ndarray, epsilon: float = 1e-3
) -> np.ndarray:
    """Compute a simple finite-difference gradient for the cost function."""

    grad = np.zeros_like(params)
    base_cost = qbc_cost(params, base_circuit, target_probs)
    for i in range(len(params)):
        shifted = params.copy()
        shifted[i] += epsilon
        grad[i] = (qbc_cost(shifted, base_circuit, target_probs) - base_cost) / epsilon
    return grad


def train_qbc_posterior(
    target_probs: np.ndarray,
    num_layers: int = 2,
    n_steps: int = 80,
    lr: float = 0.8,
    num_hypotheses: int | None = None,
) -> TrainingResult:
    """Train circuit parameters so probabilities approximate the target posterior."""

    if num_hypotheses is None:
        num_hypotheses = len(target_probs)
    num_qubits = int(np.ceil(np.log2(num_hypotheses)))
    base_circuit = build_qbc_ansatz(num_qubits=num_qubits, num_layers=num_layers)
    num_params = len(base_circuit.parameters)
    params = np.zeros(num_params)
    losses: List[float] = []

    for _ in range(n_steps):
        loss = qbc_cost(params, base_circuit, target_probs)
        losses.append(loss)
        grad = finite_difference_gradient(params, base_circuit, target_probs)
        params -= lr * grad
    return TrainingResult(params=params, losses=losses)


def predictive_distribution_quantum(x: np.ndarray, params: np.ndarray, hypotheses: np.ndarray):
    """Compute predictive probability p(y=1 | x, D) using quantum posterior samples."""

    num_qubits = int(np.ceil(np.log2(len(hypotheses))))
    base_circuit = build_qbc_ansatz(num_qubits=num_qubits)
    basis_probs = statevector_probabilities(params, base_circuit)
    posterior = map_basis_to_hypotheses(basis_probs, len(hypotheses))

    prob = 0.0
    for theta, weight in zip(hypotheses, posterior):
        prob += weight * predict_with_hypothesis(theta, x)
    return np.asarray(prob, dtype=float)

