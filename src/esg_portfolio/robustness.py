from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .core import OptimizationResult, PortfolioProblem, merge_results


@dataclass(slots=True)
class RobustnessConfig:
    n_scenarios: int = 64
    block_size: int = 20
    scenario_penalty: float = 0.15
    scenario_quantile: float = 0.25
    seed: int | None = 42


def bootstrap_scenarios(returns: pd.DataFrame | np.ndarray, config: RobustnessConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Generate annualized return and covariance scenarios using moving block bootstrap."""
    cfg = config or RobustnessConfig()
    rng = np.random.default_rng(cfg.seed)
    x = np.asarray(returns, dtype=float)
    x = x[~np.isnan(x).any(axis=1)]
    if x.shape[0] < 2:
        raise ValueError(
            "not enough usable return observations after dropping rows with missing values; "
            "try fewer tickers, a longer date range, or less aggressive NA filtering"
        )

    block_size = min(cfg.block_size, x.shape[0])

    means = []
    covs = []
    max_start = x.shape[0] - block_size
    blocks_per_sample = int(np.ceil(x.shape[0] / block_size))
    for _ in range(cfg.n_scenarios):
        starts = rng.integers(0, max_start + 1, size=blocks_per_sample)
        sample = np.vstack([x[s : s + block_size] for s in starts])[: x.shape[0]]
        means.append(sample.mean(axis=0) * 252.0)
        covs.append(np.cov(sample, rowvar=False) * 252.0)
    return np.asarray(means), np.asarray(covs)


def with_robust_scenarios(
    problem: PortfolioProblem,
    returns: pd.DataFrame | np.ndarray,
    config: RobustnessConfig | None = None,
) -> PortfolioProblem:
    cfg = config or RobustnessConfig()
    scenario_returns, scenario_covs = bootstrap_scenarios(returns, cfg)
    return PortfolioProblem(
        expected_returns=problem.expected_returns,
        covariance=problem.covariance,
        esg_scores=problem.esg_scores,
        tickers=problem.tickers,
        long_only=problem.long_only,
        esg_softmax_temperature=problem.esg_softmax_temperature,
        return_scenarios=scenario_returns,
        covariance_scenarios=scenario_covs,
        scenario_penalty=cfg.scenario_penalty,
        scenario_quantile=cfg.scenario_quantile,
    )


def replicate_optimizer(
    optimizer: Callable,
    problem: PortfolioProblem,
    optimizer_config,
    n_replications: int = 10,
    seed: int = 42,
) -> list[OptimizationResult]:
    """Run an optimizer multiple times with deterministic but distinct seeds."""
    results = []
    for i in range(n_replications):
        cfg = optimizer_config.__class__(**{**asdict(optimizer_config), "seed": seed + i})
        results.append(optimizer(problem, cfg))
    return results


def summarize_replications(problem: PortfolioProblem, results: list[OptimizationResult]) -> pd.DataFrame:
    """Summarize front quality and dispersion across optimizer replications."""
    rows = []
    for run, result in enumerate(results):
        y = result.pareto_objectives
        w = result.pareto_weights
        rows.append(
            {
                "run": run,
                "algorithm": result.algorithm,
                "n_pareto": len(y),
                "best_return": float((-y[:, 0]).max()),
                "median_return": float(np.median(-y[:, 0])),
                "min_volatility": float(y[:, 1].min()),
                "median_volatility": float(np.median(y[:, 1])),
                "min_esg_risk": float(y[:, 2].min()),
                "median_esg_risk": float(np.median(y[:, 2])),
                "mean_weight_entropy": float(np.mean(-(w * np.log(np.clip(w, 1e-12, 1.0))).sum(axis=1))),
            }
        )
    merged = merge_results(results, algorithm="replicated")
    rows.append(
        {
            "run": "merged",
            "algorithm": "replicated_pareto",
            "n_pareto": len(merged.objectives),
            "best_return": float((-merged.objectives[:, 0]).max()),
            "median_return": float(np.median(-merged.objectives[:, 0])),
            "min_volatility": float(merged.objectives[:, 1].min()),
            "median_volatility": float(np.median(merged.objectives[:, 1])),
            "min_esg_risk": float(merged.objectives[:, 2].min()),
            "median_esg_risk": float(np.median(merged.objectives[:, 2])),
            "mean_weight_entropy": float(np.mean(-(merged.weights * np.log(np.clip(merged.weights, 1e-12, 1.0))).sum(axis=1))),
        }
    )
    return pd.DataFrame(rows)
