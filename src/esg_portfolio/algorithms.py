from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .core import (
    OptimizationResult,
    PortfolioProblem,
    non_dominated_mask,
    select_by_rank_and_crowding,
)


@dataclass(slots=True)
class OptimizerConfig:
    population_size: int = 256
    generations: int = 100
    archive_size: int = 256
    seed: int | None = 42
    robust: bool = False
    mutation_scale: float = 0.08
    crossover_rate: float = 0.75


def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def _mutate_simplex(weights: np.ndarray, rng: np.random.Generator, scale: float) -> np.ndarray:
    noise = rng.normal(0.0, scale, size=weights.shape)
    return weights + noise


def _pareto_archive(problem: PortfolioProblem, weights: np.ndarray, objectives: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    mask = non_dominated_mask(objectives)
    w = weights[mask]
    y = objectives[mask]
    if w.shape[0] > size:
        w, y = select_by_rank_and_crowding(w, y, size)
    return problem.project(w), y


def optimize_nsga2(problem: PortfolioProblem, config: OptimizerConfig | None = None) -> OptimizationResult:
    """NSGA-II style optimizer using rank and crowding selection."""
    cfg = config or OptimizerConfig()
    rng = _rng(cfg.seed)
    pop = problem.random_weights(cfg.population_size, rng)
    obj = problem.evaluate(pop, robust=cfg.robust)

    for _ in range(cfg.generations):
        parents = pop[rng.integers(0, len(pop), size=(cfg.population_size, 2))]
        alpha = rng.random((cfg.population_size, 1))
        children = alpha * parents[:, 0, :] + (1.0 - alpha) * parents[:, 1, :]
        mutate = rng.random(cfg.population_size) < cfg.crossover_rate
        children[mutate] = _mutate_simplex(children[mutate], rng, cfg.mutation_scale)
        children = problem.project(children)
        child_obj = problem.evaluate(children, robust=cfg.robust)
        pop, obj = select_by_rank_and_crowding(
            np.vstack([pop, children]),
            np.vstack([obj, child_obj]),
            cfg.population_size,
        )
    w, y = _pareto_archive(problem, pop, obj, cfg.archive_size)
    return OptimizationResult("nsga2", w, y, {"config": cfg})


def optimize_spea2(problem: PortfolioProblem, config: OptimizerConfig | None = None) -> OptimizationResult:
    """Strength Pareto Evolutionary Algorithm 2 with a compact archive."""
    cfg = config or OptimizerConfig()
    rng = _rng(cfg.seed)
    pop = problem.random_weights(cfg.population_size, rng)
    archive_w = np.empty((0, problem.n_assets))
    archive_y = np.empty((0, 3))

    for _ in range(cfg.generations):
        obj = problem.evaluate(pop, robust=cfg.robust)
        candidates_w = np.vstack([archive_w, pop])
        candidates_y = np.vstack([archive_y, obj])
        archive_w, archive_y = _pareto_archive(problem, candidates_w, candidates_y, cfg.archive_size)

        if archive_w.shape[0] == 0:
            mating = pop
        else:
            mating = archive_w
        parents = mating[rng.integers(0, len(mating), size=(cfg.population_size, 2))]
        beta = rng.random((cfg.population_size, 1))
        pop = beta * parents[:, 0, :] + (1.0 - beta) * parents[:, 1, :]
        pop = _mutate_simplex(pop, rng, cfg.mutation_scale)
        pop = problem.project(pop)

    return OptimizationResult("spea2", archive_w, archive_y, {"config": cfg})


def optimize_differential_evolution(problem: PortfolioProblem, config: OptimizerConfig | None = None) -> OptimizationResult:
    """Multi-objective differential evolution with Pareto replacement."""
    cfg = config or OptimizerConfig()
    rng = _rng(cfg.seed)
    pop = problem.random_weights(cfg.population_size, rng)
    obj = problem.evaluate(pop, robust=cfg.robust)
    archive_w, archive_y = _pareto_archive(problem, pop, obj, cfg.archive_size)

    for _ in range(cfg.generations):
        trial = np.empty_like(pop)
        for i in range(cfg.population_size):
            a, b, c = pop[rng.choice(cfg.population_size, size=3, replace=False)]
            mutant = a + 0.65 * (b - c)
            cross = rng.random(problem.n_assets) < cfg.crossover_rate
            if not cross.any():
                cross[rng.integers(0, problem.n_assets)] = True
            trial[i] = np.where(cross, mutant, pop[i])
        trial = problem.project(trial)
        trial_obj = problem.evaluate(trial, robust=cfg.robust)
        combined_w = np.vstack([pop, trial, archive_w])
        combined_y = np.vstack([obj, trial_obj, archive_y])
        selected_w, selected_y = select_by_rank_and_crowding(combined_w, combined_y, cfg.population_size)
        pop, obj = selected_w, selected_y
        archive_w, archive_y = _pareto_archive(problem, combined_w, combined_y, cfg.archive_size)

    return OptimizationResult("mode", archive_w, archive_y, {"config": cfg})


def optimize_mopso(problem: PortfolioProblem, config: OptimizerConfig | None = None) -> OptimizationResult:
    """Multi-objective particle swarm optimization on portfolio weights."""
    cfg = config or OptimizerConfig()
    rng = _rng(cfg.seed)
    position = problem.random_weights(cfg.population_size, rng)
    velocity = rng.normal(0.0, 0.02, size=position.shape)
    obj = problem.evaluate(position, robust=cfg.robust)
    personal_best = position.copy()
    personal_obj = obj.copy()
    archive_w, archive_y = _pareto_archive(problem, position, obj, cfg.archive_size)

    for _ in range(cfg.generations):
        leaders = archive_w[rng.integers(0, len(archive_w), size=cfg.population_size)]
        velocity = (
            0.55 * velocity
            + 1.35 * rng.random(position.shape) * (personal_best - position)
            + 1.35 * rng.random(position.shape) * (leaders - position)
        )
        position = problem.project(position + velocity)
        obj = problem.evaluate(position, robust=cfg.robust)
        combined_pair_w = np.stack([personal_best, position], axis=1)
        combined_pair_y = np.stack([personal_obj, obj], axis=1)
        for i in range(cfg.population_size):
            if non_dominated_mask(combined_pair_y[i])[1]:
                personal_best[i] = position[i]
                personal_obj[i] = obj[i]
        archive_w, archive_y = _pareto_archive(
            problem,
            np.vstack([archive_w, position]),
            np.vstack([archive_y, obj]),
            cfg.archive_size,
        )

    return OptimizationResult("mopso", archive_w, archive_y, {"config": cfg})


def optimize_simulated_annealing(
    problem: PortfolioProblem,
    config: OptimizerConfig | None = None,
    scalarizers: list[Callable[[np.ndarray], np.ndarray]] | None = None,
) -> OptimizationResult:
    """Run many scalarized simulated annealing chains and return their Pareto set."""
    cfg = config or OptimizerConfig()
    rng = _rng(cfg.seed)
    chains = max(8, min(cfg.population_size, cfg.archive_size))
    weights = problem.random_weights(chains, rng)

    if scalarizers is None:
        alphas = np.linspace(0.1, 0.9, chains)
        lambdas = np.geomspace(0.25, 10.0, chains)

        def make_scalarizer(alpha: float, lam: float):
            return lambda w: problem.scalar_objective(w, alpha=alpha, lambda_esg=lam, return_reward=0.2)

        scalarizers = [make_scalarizer(a, l) for a, l in zip(alphas, lambdas)]

    values = np.array([scalarizers[i % len(scalarizers)](weights[i : i + 1])[0] for i in range(chains)])
    archive_w = weights.copy()
    archive_y = problem.evaluate(weights, robust=cfg.robust)
    temperature = 1.0

    for _ in range(cfg.generations):
        proposal = problem.project(_mutate_simplex(weights, rng, cfg.mutation_scale * temperature))
        proposal_values = np.array([scalarizers[i % len(scalarizers)](proposal[i : i + 1])[0] for i in range(chains)])
        delta = proposal_values - values
        accept = (delta < 0.0) | (rng.random(chains) < np.exp(-delta / max(temperature, 1e-9)))
        weights[accept] = proposal[accept]
        values[accept] = proposal_values[accept]
        proposal_y = problem.evaluate(proposal, robust=cfg.robust)
        archive_w, archive_y = _pareto_archive(
            problem,
            np.vstack([archive_w, proposal]),
            np.vstack([archive_y, proposal_y]),
            cfg.archive_size,
        )
        temperature *= 0.96

    return OptimizationResult("simulated_annealing", archive_w, archive_y, {"config": cfg})
