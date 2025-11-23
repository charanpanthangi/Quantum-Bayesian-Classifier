"""Command-line entrypoint for running the Quantum Bayesian Classifier demo."""

from __future__ import annotations

import argparse

from .trainer import run_experiment


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the demo script."""

    parser = argparse.ArgumentParser(description="Quantum Bayesian Classifier")
    parser.add_argument("--n-points", type=int, default=40, help="Number of data points to generate")
    parser.add_argument("--threshold", type=float, default=0.5, help="True threshold used to label data")
    parser.add_argument("--noise", type=float, default=0.05, help="Noise added to the synthetic labels")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of layers in the quantum ansatz")
    parser.add_argument("--steps", type=int, default=60, help="Number of optimization steps")
    parser.add_argument("--lr", type=float, default=0.8, help="Learning rate for simple gradient descent")
    parser.add_argument("--no-plots", action="store_true", help="Disable plot generation")
    return parser.parse_args()


def main() -> None:
    """Run the experiment and print a human-readable summary."""

    args = parse_args()
    result = run_experiment(
        n_points=args.n_points,
        threshold=args.threshold,
        noise=args.noise,
        num_layers=args.num_layers,
        n_steps=args.steps,
        lr=args.lr,
        generate_plots=not args.no_plots,
    )

    print("Quantum Bayesian Classifier experiment complete!\n")
    print("Classical accuracy:\t", round(result.metrics["accuracy_classical"], 3))
    print("Quantum accuracy:\t", round(result.metrics["accuracy_quantum"], 3))
    print("Classical log-loss:\t", round(result.metrics["log_loss_classical"], 3))
    print("Quantum log-loss:\t", round(result.metrics["log_loss_quantum"], 3))
    if not args.no_plots:
        print("\nSVG visualizations saved to the examples/ folder.")


if __name__ == "__main__":
    main()

