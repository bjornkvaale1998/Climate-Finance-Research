import numpy as np

from esg_portfolio import OptimizerConfig, PortfolioProblem, optimize_differential_evolution, optimize_nsga2
from esg_portfolio.core import non_dominated_mask


def make_problem():
    returns = np.array([0.08, 0.12, 0.04, 0.16])
    cov = np.array(
        [
            [0.04, 0.01, 0.00, 0.01],
            [0.01, 0.09, 0.01, 0.02],
            [0.00, 0.01, 0.03, 0.00],
            [0.01, 0.02, 0.00, 0.16],
        ]
    )
    esg = np.array([18.0, 25.0, 12.0, 35.0])
    return PortfolioProblem(returns, cov, esg, tickers=["A", "B", "C", "D"])


def test_nsga2_returns_simplex_pareto_points():
    problem = make_problem()
    result = optimize_nsga2(problem, OptimizerConfig(population_size=32, generations=4, archive_size=16, seed=1))
    assert result.weights.shape[1] == 4
    assert np.allclose(result.weights.sum(axis=1), 1.0)
    assert non_dominated_mask(result.objectives).all()


def test_mode_returns_simplex_pareto_points():
    problem = make_problem()
    result = optimize_differential_evolution(problem, OptimizerConfig(population_size=32, generations=4, archive_size=16, seed=2))
    assert result.weights.shape[1] == 4
    assert np.allclose(result.weights.sum(axis=1), 1.0)
    assert result.objectives.shape[1] == 3
