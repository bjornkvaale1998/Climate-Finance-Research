# ESG Portfolio Optimization

This repo turns the exploratory notebooks into reusable portfolio-optimization code that can run locally or in Google Colab.

## What Is Included

- `src/esg_portfolio/core.py`: portfolio objective evaluation for return, volatility, and ESG risk.
- `src/esg_portfolio/algorithms.py`: NSGA-II style search, SPEA-2, multi-objective differential evolution, multi-objective particle swarm optimization, and scalarized simulated annealing.
- `src/esg_portfolio/robustness.py`: moving-block bootstrap scenarios, robust objective evaluation, optimizer replications, and replication summaries.
- `src/esg_portfolio/front_learning.py`: a lightweight Pareto-front learner that proposes new portfolios in sparse front regions.
- `notebooks/colab_pareto_robust_optimizers.ipynb`: a Colab-oriented workflow for comparing algorithms.

## Colab Setup

```python
!git clone <your-repo-url>
%cd <repo-folder>
!pip install -e .
```

If you upload the folder directly to Colab instead of cloning it, run:

```python
import sys
sys.path.append("/content/<repo-folder>/src")
```

Optional GPU support is intentionally light. The optimizers use NumPy by default because typical portfolio dimensions are small. For larger bootstrap or population experiments in a Colab GPU runtime, install a compatible CuPy wheel and use `esg_portfolio.gpu.get_array_module(prefer_gpu=True)` in custom vectorized experiments.

## Minimal Example

```python
import pandas as pd
import yfinance as yf

from esg_portfolio import (
    OptimizerConfig,
    PortfolioProblem,
    RobustnessConfig,
    optimize_nsga2,
    replicate_optimizer,
    summarize_replications,
)
from esg_portfolio.data import align_prices_to_esg, annualized_inputs, load_esg_scores, log_returns
from esg_portfolio.robustness import with_robust_scenarios

esg = load_esg_scores("ESG Data.csv", year=2024)
prices = yf.download(list(esg.index), start="2023-01-01", auto_adjust=True, progress=False)["Close"]
prices, esg = align_prices_to_esg(prices, esg)
returns = log_returns(prices)
mu, cov = annualized_inputs(returns)

problem = PortfolioProblem(mu, cov, esg.to_numpy(), tickers=list(esg.index))
robust_problem = with_robust_scenarios(problem, returns, RobustnessConfig(n_scenarios=32))

config = OptimizerConfig(population_size=256, generations=50, archive_size=128, robust=True)
runs = replicate_optimizer(optimize_nsga2, robust_problem, config, n_replications=5)
summary = summarize_replications(robust_problem, runs)
summary
```

## Recommended Experiment Design

1. Use the same `PortfolioProblem` for every optimizer.
2. Turn on robust evaluation with moving-block bootstrap scenarios.
3. Run at least 5 to 20 replications per optimizer with different seeds.
4. Compare the merged Pareto front, not just a single chosen portfolio.
5. Use Pareto front learning after a first optimizer pass to propose extra candidate portfolios in sparse regions.

The original notebooks remain available for the narrative analysis. New work should import from `src/esg_portfolio` so results are easier to reproduce.
