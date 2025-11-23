"""High-level orchestration for running the Quantum Bayesian Classifier experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .classical_bayes import compute_classical_posterior, predictive_distribution_classical
from .dataset import generate_1d_threshold_data, split_dataset
from .hypotheses import build_threshold_hypotheses
from .plots import (
    plot_accuracy_comparison,
    plot_predictive_distributions,
    plot_prior_vs_posterior,
)
from .qbc_circuit import build_qbc_ansatz, map_basis_to_hypotheses, statevector_probabilities
from .qbc_inference import TrainingResult, compute_classical_target_posterior, train_qbc_posterior
from .utils import accuracy_score, log_loss


@dataclass
class ExperimentResult:
    """Container for experiment outputs such as posteriors and metrics."""

    prior: np.ndarray
    posterior_classical: np.ndarray
    posterior_quantum: np.ndarray
    predictive_grid_classical: np.ndarray
    predictive_grid_quantum: np.ndarray
    metrics: Dict[str, float]
    training: TrainingResult


def run_experiment(
    n_points: int = 40,
    threshold: float = 0.5,
    noise: float = 0.05,
    prior_bias: float = 1.0,
    num_layers: int = 2,
    n_steps: int = 60,
    lr: float = 0.8,
    random_state: int = 0,
    generate_plots: bool = True,
) -> ExperimentResult:
    """Run the end-to-end experiment and optionally save SVG visualizations."""

    # 1) Generate dataset and split.
    X, y = generate_1d_threshold_data(n_points=n_points, threshold=threshold, noise=noise, random_state=random_state)
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.25, random_state=random_state)

    # 2) Build hypotheses and prior.
    hypotheses = build_threshold_hypotheses()
    prior = np.ones(len(hypotheses)) * prior_bias
    prior_probs = prior / np.sum(prior)

    # 3) Classical posterior using Bayes rule.
    posterior_classical = compute_classical_posterior(X_train, y_train, hypotheses, prior_probs)

    # 4) Target distribution for quantum training.
    target_probs = compute_classical_target_posterior(X_train, y_train, hypotheses, prior_probs)

    # 5) Train quantum circuit to match the target posterior.
    training = train_qbc_posterior(target_probs=target_probs, num_layers=num_layers, n_steps=n_steps, lr=lr)
    num_qubits = int(np.ceil(np.log2(len(hypotheses))))
    base_circuit = build_qbc_ansatz(num_qubits=num_qubits, num_layers=num_layers)
    basis_probs = statevector_probabilities(training.params, base_circuit)
    posterior_quantum = map_basis_to_hypotheses(basis_probs, len(hypotheses))

    # 6) Predictive distributions on a grid for visualization.
    X_grid = np.linspace(0, 1, 50)
    predictive_grid_classical = predictive_distribution_classical(X_grid, posterior_classical, hypotheses)
    predictive_grid_quantum = predictive_distribution_classical(X_grid, posterior_quantum, hypotheses)

    # 7) Evaluate on test data.
    p_test_classical = predictive_distribution_classical(X_test[:, 0], posterior_classical, hypotheses)
    p_test_quantum = predictive_distribution_classical(X_test[:, 0], posterior_quantum, hypotheses)
    y_pred_classical = (p_test_classical >= 0.5).astype(int)
    y_pred_quantum = (p_test_quantum >= 0.5).astype(int)

    metrics = {
        "accuracy_classical": accuracy_score(y_test, y_pred_classical),
        "accuracy_quantum": accuracy_score(y_test, y_pred_quantum),
        "log_loss_classical": log_loss(y_test, p_test_classical),
        "log_loss_quantum": log_loss(y_test, p_test_quantum),
    }

    # 8) Optionally create SVG plots.
    if generate_plots:
        plot_prior_vs_posterior(
            prior_probs,
            posterior_classical,
            posterior_quantum,
            output_path="examples/qbc_hypothesis_prior_vs_posterior.svg",
        )
        plot_predictive_distributions(
            X_grid,
            predictive_grid_classical,
            predictive_grid_quantum,
            output_path="examples/qbc_predictive_distributions.svg",
        )
        plot_accuracy_comparison(
            metrics["accuracy_classical"],
            metrics["accuracy_quantum"],
            output_path="examples/qbc_vs_classical_accuracy.svg",
        )

    return ExperimentResult(
        prior=prior_probs,
        posterior_classical=posterior_classical,
        posterior_quantum=posterior_quantum,
        predictive_grid_classical=predictive_grid_classical,
        predictive_grid_quantum=predictive_grid_quantum,
        metrics=metrics,
        training=training,
    )

