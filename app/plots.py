"""Plotting utilities that save SVG figures for visualizing QBC behavior."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["figure.dpi"] = 120


def plot_prior_vs_posterior(prior_probs, posterior_classical, posterior_quantum, output_path: str) -> None:
    """Create a bar chart comparing prior, classical posterior, and quantum posterior."""

    indices = np.arange(len(prior_probs))
    width = 0.25
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(indices - width, prior_probs, width=width, label="Prior")
    ax.bar(indices, posterior_classical, width=width, label="Classical posterior")
    ax.bar(indices + width, posterior_quantum, width=width, label="Quantum posterior")
    ax.set_xlabel("Hypothesis index")
    ax.set_ylabel("Probability")
    ax.legend()
    ax.set_title("Prior vs posterior distributions")
    fig.tight_layout()
    fig.savefig(output_path, format="svg")
    plt.close(fig)


def plot_predictive_distributions(X_grid, p_classical, p_quantum, output_path: str) -> None:
    """Line plot showing predictive probabilities for classical and quantum models."""

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(X_grid, p_classical, label="Classical Bayes", linewidth=2)
    ax.plot(X_grid, p_quantum, label="Quantum Bayes", linewidth=2, linestyle="--")
    ax.set_xlabel("Input x")
    ax.set_ylabel("P(y=1 | x)")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Predictive distributions")
    fig.tight_layout()
    fig.savefig(output_path, format="svg")
    plt.close(fig)


def plot_accuracy_comparison(acc_classical: float, acc_quantum: float, output_path: str) -> None:
    """Bar chart comparing classification accuracy for classical and quantum models."""

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Classical"], [acc_classical], label="Classical")
    ax.bar(["Quantum"], [acc_quantum], label="Quantum")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Model accuracy on test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, format="svg")
    plt.close(fig)

