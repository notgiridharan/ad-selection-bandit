"""Shared experiment settings used by the scripts, notebook and dashboard."""
import json

import numpy as np

from .data import ROOT, dataset_ctrs

ARTIFACTS = ROOT / "artifacts"
TUNING_SEEDS = range(10_000, 10_200)   # used only to choose parameters
TEST_SEEDS = range(0, 200)             # never used for tuning
TUNING_ROUNDS = 2_000

GRID = {
    "Epsilon-greedy": ("epsilon", [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]),
    "UCB": ("c", [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 2 ** 0.5]),
    "Test-then-commit": ("trials", [10, 25, 50, 75, 100, 150, 200, 300]),
}

SCENARIOS = {
    "Dataset ads": dataset_ctrs(),
    "Clear winner": np.array([0.02, 0.03, 0.04, 0.05, 0.15]),
    "Near tie": np.array([0.060, 0.062, 0.064, 0.066, 0.070]),
    "Many ads": np.linspace(0.01, 0.08, 15).round(4),
}

COLORS = {  # colour follows the strategy everywhere
    "Epsilon-greedy": "#257de0",
    "UCB": "#f47230",
    "Thompson sampling": "#00b894",
    "Test-then-commit": "#f2a600",
    "Random": "#ee7fac",
}


def load_tuned():
    return json.loads((ARTIFACTS / "tuned_parameters.json").read_text(encoding="utf-8"))
