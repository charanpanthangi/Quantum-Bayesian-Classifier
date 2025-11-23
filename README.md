# Quantum Bayesian Classifier – Posterior Sampling with Qiskit

## What this project does
- Builds a tiny Bayesian classifier with a handful of simple threshold hypotheses.
- Uses a quantum circuit to store a probability distribution (posterior) over those hypotheses.
- Trains the circuit so that its measurement probabilities match the Bayesian posterior derived from data.
- Makes predictions on new points by averaging across all hypotheses using the learned posterior.
- Compares the quantum approach to a classical Bayesian baseline on the same hypothesis space.

## Why quantum Bayesian inference is interesting
- Quantum states naturally store probability distributions over many hypotheses.
- Sampling from these distributions can be efficient and expressive.
- This provides a small, runnable example of quantum-enhanced probabilistic modeling.

## Why we use SVG instead of PNG
> GitHub’s CODEX interface cannot preview binary image files like PNG or JPG and often shows “Binary files are not supported” in pull request views. To avoid this, all visualizations in this repository are saved as lightweight SVG (vector) images. SVGs are text-based, easy to diff, and render cleanly inside GitHub and CODEX.

## How the Quantum Bayesian Classifier works (plain English)
- We define a few simple candidate rules (hypotheses) for classifying data.
- Bayesian statistics tell us how to update a prior belief over these rules after seeing data.
- The quantum circuit creates a superposition over hypotheses.
- By adjusting its parameters, we make its measurement probabilities match the posterior.
- Predictions average over all hypotheses, weighted by this posterior.

## Repository structure
- `app/` – source code (datasets, hypotheses, quantum circuit, inference, plotting, CLI)
- `notebooks/` – end-to-end demo notebook
- `examples/` – SVG plots (prior vs posterior, predictions, accuracy comparison)
- `tests/` – lightweight pytest suite

## How to run
Install dependencies and run the CLI:
```bash
pip install -r requirements.txt
python app/main.py
```

Notebook demo:
```bash
jupyter notebook notebooks/qbc_demo.ipynb
```

## What you should see
- A bar plot comparing prior, classical posterior, and quantum posterior distributions.
- Predictive probability curves for classical and quantum Bayesian classifiers.
- Accuracy or log-loss comparison on a small test split.

## Future work
- Larger or more complex hypothesis spaces.
- Continuous parameter posteriors (variational parameter states).
- Experiments that sample from actual quantum hardware.

