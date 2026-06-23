from __future__ import annotations

import numpy as np
import pandas as pd

from .core import PortfolioProblem


class ParetoFrontLearner:
    """Lightweight nearest-neighbor surrogate for Pareto front exploration.

    It learns from evaluated portfolios and proposes new portfolios near objective
    regions that are sparse. This is deliberately small enough to run in Colab
    without scikit-learn, while still supporting the "front learning" workflow:
    evaluate, fit, propose, evaluate again, merge.
    """

    def __init__(self, k_neighbors: int = 8, seed: int | None = 42):
        self.k_neighbors = k_neighbors
        self.rng = np.random.default_rng(seed)
        self.weights_: np.ndarray | None = None
        self.objectives_: np.ndarray | None = None

    def fit(self, weights: np.ndarray, objectives: np.ndarray) -> "ParetoFrontLearner":
        self.weights_ = np.asarray(weights, dtype=float)
        self.objectives_ = np.asarray(objectives, dtype=float)
        return self

    def propose(self, problem: PortfolioProblem, n_candidates: int = 128, jitter: float = 0.04) -> np.ndarray:
        if self.weights_ is None or self.objectives_ is None:
            raise ValueError("fit must be called before propose")
        y = self.objectives_
        scaled = (y - y.mean(axis=0)) / np.clip(y.std(axis=0), 1e-9, None)
        density = np.zeros(len(y))
        for i in range(len(y)):
            dist = np.linalg.norm(scaled - scaled[i], axis=1)
            density[i] = np.partition(dist, min(self.k_neighbors, len(dist) - 1))[min(self.k_neighbors, len(dist) - 1)]
        seeds = self.weights_[np.argsort(-density)[: max(2, min(len(y), n_candidates // 2))]]
        parents = seeds[self.rng.integers(0, len(seeds), size=(n_candidates, 2))]
        alpha = self.rng.random((n_candidates, 1))
        proposed = alpha * parents[:, 0, :] + (1.0 - alpha) * parents[:, 1, :]
        proposed += self.rng.normal(0.0, jitter, size=proposed.shape)
        return problem.project(proposed)

    def score_candidates(self, problem: PortfolioProblem, candidates: np.ndarray) -> pd.DataFrame:
        objectives = problem.evaluate(candidates)
        return problem.pareto_frame(problem.project(candidates), objectives)
