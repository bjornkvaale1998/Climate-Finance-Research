from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


Array = np.ndarray


def normalize_weights(weights: Array, long_only: bool = True) -> Array:
    """Project candidate portfolios onto the budget simplex."""
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        w = w[None, :]
        squeeze = True
    else:
        squeeze = False

    if long_only:
        w = np.clip(w, 0.0, None)

    denom = w.sum(axis=1, keepdims=True)
    empty = np.isclose(denom, 0.0).ravel()
    denom[empty] = 1.0
    w = w / denom
    if empty.any():
        w[empty, :] = 1.0 / w.shape[1]
    return w[0] if squeeze else w


def softmax(values: Array, temperature: float = 1.0) -> Array:
    x = np.asarray(values, dtype=float) / max(float(temperature), 1e-12)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / ex.sum()


def non_dominated_mask(objectives: Array) -> Array:
    """Return mask for non-dominated rows, assuming all objectives are minimized."""
    y = np.asarray(objectives, dtype=float)
    keep = np.ones(y.shape[0], dtype=bool)
    for i, point in enumerate(y):
        if not keep[i]:
            continue
        dominates_i = np.all(y <= point, axis=1) & np.any(y < point, axis=1)
        dominates_i[i] = False
        if dominates_i.any():
            keep[i] = False
    return keep


def crowding_distance(objectives: Array) -> Array:
    y = np.asarray(objectives, dtype=float)
    n, m = y.shape
    distance = np.zeros(n)
    if n == 0:
        return distance
    if n <= 2:
        return np.full(n, np.inf)

    for j in range(m):
        order = np.argsort(y[:, j])
        distance[order[0]] = np.inf
        distance[order[-1]] = np.inf
        span = y[order[-1], j] - y[order[0], j]
        if np.isclose(span, 0.0):
            continue
        distance[order[1:-1]] += (y[order[2:], j] - y[order[:-2], j]) / span
    return distance


def pareto_rank(objectives: Array) -> Array:
    y = np.asarray(objectives, dtype=float)
    remaining = np.arange(y.shape[0])
    ranks = np.empty(y.shape[0], dtype=int)
    rank = 0
    while remaining.size:
        mask = non_dominated_mask(y[remaining])
        front = remaining[mask]
        ranks[front] = rank
        remaining = remaining[~mask]
        rank += 1
    return ranks


def select_by_rank_and_crowding(weights: Array, objectives: Array, size: int) -> tuple[Array, Array]:
    ranks = pareto_rank(objectives)
    chosen: list[int] = []
    for rank in range(ranks.max() + 1):
        idx = np.flatnonzero(ranks == rank)
        if len(chosen) + idx.size <= size:
            chosen.extend(idx.tolist())
            continue
        dist = crowding_distance(objectives[idx])
        fill = size - len(chosen)
        chosen.extend(idx[np.argsort(-dist)[:fill]].tolist())
        break
    chosen_arr = np.asarray(chosen, dtype=int)
    return weights[chosen_arr], objectives[chosen_arr]


@dataclass(slots=True)
class PortfolioProblem:
    expected_returns: Array
    covariance: Array
    esg_scores: Array
    tickers: list[str] | None = None
    long_only: bool = True
    esg_softmax_temperature: float = 1.0
    return_scenarios: Array | None = None
    covariance_scenarios: Array | None = None
    scenario_penalty: float = 0.0
    scenario_quantile: float = 0.25

    def __post_init__(self) -> None:
        self.expected_returns = np.asarray(self.expected_returns, dtype=float)
        self.covariance = np.asarray(self.covariance, dtype=float)
        self.esg_scores = np.asarray(self.esg_scores, dtype=float)
        if self.expected_returns.ndim != 1:
            raise ValueError("expected_returns must be a 1D array")
        if self.covariance.shape != (self.n_assets, self.n_assets):
            raise ValueError("covariance must be square with one row per asset")
        if self.esg_scores.shape != (self.n_assets,):
            raise ValueError("esg_scores must have one value per asset")
        if self.tickers is None:
            self.tickers = [f"Asset {i + 1}" for i in range(self.n_assets)]

    @property
    def n_assets(self) -> int:
        return int(self.expected_returns.shape[0])

    @property
    def softmax_esg_scores(self) -> Array:
        return softmax(self.esg_scores, self.esg_softmax_temperature)

    def random_weights(self, n: int, rng: np.random.Generator) -> Array:
        return rng.dirichlet(np.ones(self.n_assets), size=n)

    def project(self, weights: Array) -> Array:
        return normalize_weights(weights, self.long_only)

    def evaluate(self, weights: Array, robust: bool = False) -> Array:
        w = self.project(weights)
        returns = w @ self.expected_returns
        variance = np.einsum("ij,jk,ik->i", w, self.covariance, w)
        volatility = np.sqrt(np.maximum(variance, 0.0))
        esg = w @ self.esg_scores
        objectives = np.column_stack([-returns, volatility, esg])
        if robust and self.return_scenarios is not None and self.covariance_scenarios is not None:
            objectives = self._robust_objectives(w, objectives)
        return objectives

    def _robust_objectives(self, weights: Array, base_objectives: Array) -> Array:
        scenario_returns = weights @ self.return_scenarios.T
        scenario_vars = np.einsum("ij,sjk,ik->is", weights, self.covariance_scenarios, weights)
        scenario_vols = np.sqrt(np.maximum(scenario_vars, 0.0))
        downside_return = np.quantile(scenario_returns, self.scenario_quantile, axis=1)
        upside_vol = np.quantile(scenario_vols, 1.0 - self.scenario_quantile, axis=1)
        robust = base_objectives.copy()
        robust[:, 0] = -downside_return
        robust[:, 1] = upside_vol
        if self.scenario_penalty > 0:
            robust[:, 0] += self.scenario_penalty * np.std(scenario_returns, axis=1)
            robust[:, 1] += self.scenario_penalty * np.std(scenario_vols, axis=1)
        return robust

    def scalar_objective(
        self,
        weights: Array,
        alpha: float = 0.5,
        lambda_esg: float = 1.0,
        return_reward: float = 0.0,
    ) -> Array:
        w = self.project(weights)
        variance = np.einsum("ij,jk,ik->i", w, self.covariance, w)
        soft_esg = w @ self.softmax_esg_scores
        ret = w @ self.expected_returns
        return (1.0 - alpha) * variance + alpha * lambda_esg * soft_esg - return_reward * ret

    def pareto_frame(self, weights: Array, objectives: Array):
        import pandas as pd

        rows = {
            "return": -objectives[:, 0],
            "volatility": objectives[:, 1],
            "esg_risk": objectives[:, 2],
        }
        for idx, ticker in enumerate(self.tickers or []):
            rows[f"weight_{ticker}"] = weights[:, idx]
        return pd.DataFrame(rows)


@dataclass(slots=True)
class OptimizationResult:
    algorithm: str
    weights: Array
    objectives: Array
    metadata: dict = field(default_factory=dict)

    @property
    def pareto_mask(self) -> Array:
        return non_dominated_mask(self.objectives)

    @property
    def pareto_weights(self) -> Array:
        return self.weights[self.pareto_mask]

    @property
    def pareto_objectives(self) -> Array:
        return self.objectives[self.pareto_mask]

    def pareto_frame(self, problem: PortfolioProblem):
        return problem.pareto_frame(self.pareto_weights, self.pareto_objectives)


def merge_results(results: Iterable[OptimizationResult], algorithm: str = "merged") -> OptimizationResult:
    weights = np.vstack([r.pareto_weights for r in results])
    objectives = np.vstack([r.pareto_objectives for r in results])
    mask = non_dominated_mask(objectives)
    return OptimizationResult(algorithm, weights[mask], objectives[mask])
