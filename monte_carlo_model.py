"""
Monte Carlo simulation with 10 input variables using mixed distributions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Distribution helpers
# ---------------------------------------------------------------------------

def sample_normal(rng: np.random.Generator, n: int, mean: float, std: float) -> NDArray[np.float64]:
    return rng.normal(mean, std, size=n)


def sample_lognormal(rng: np.random.Generator, n: int, mean: float, sigma: float) -> NDArray[np.float64]:
    return rng.lognormal(mean=mean, sigma=sigma, size=n)


def sample_uniform(rng: np.random.Generator, n: int, low: float, high: float) -> NDArray[np.float64]:
    return rng.uniform(low, high, size=n)


def sample_triangular(rng: np.random.Generator, n: int, left: float, mode: float, right: float) -> NDArray[np.float64]:
    return rng.triangular(left, mode, right, size=n)


def sample_beta_scaled(
    rng: np.random.Generator, n: int, alpha: float, beta: float, low: float, high: float
) -> NDArray[np.float64]:
    return low + (high - low) * rng.beta(alpha, beta, size=n)


def sample_exponential(rng: np.random.Generator, n: int, scale: float) -> NDArray[np.float64]:
    return rng.exponential(scale, size=n)


def sample_pert(rng: np.random.Generator, n: int, min_val: float, most_likely: float, max_val: float) -> NDArray[np.float64]:
    if not (min_val <= most_likely <= max_val):
        raise ValueError("PERT requires min <= most_likely <= max")
    if max_val == min_val:
        return np.full(n, min_val, dtype=float)

    alpha = 1.0 + 4.0 * (most_likely - min_val) / (max_val - min_val)
    beta = 1.0 + 4.0 * (max_val - most_likely) / (max_val - min_val)
    return min_val + (max_val - min_val) * rng.beta(alpha, beta, size=n)


def sample_discrete_points(
    rng: np.random.Generator,
    n: int,
    values: NDArray[np.float64],
    probabilities: NDArray[np.float64],
) -> NDArray[np.float64]:
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != values.shape:
        raise ValueError("values and probabilities must have the same shape")
    if not np.isclose(probabilities.sum(), 1.0):
        raise ValueError("probabilities must sum to 1")
    return rng.choice(values, size=n, p=probabilities)


def sample_piecewise_cdf(
    rng: np.random.Generator,
    n: int,
    x_points: NDArray[np.float64],
    cdf_points: NDArray[np.float64],
) -> NDArray[np.float64]:
    x_points = np.asarray(x_points, dtype=float)
    cdf_points = np.asarray(cdf_points, dtype=float)

    if x_points.ndim != 1 or cdf_points.ndim != 1:
        raise ValueError("x_points and cdf_points must be 1-D arrays")
    if x_points.shape != cdf_points.shape:
        raise ValueError("x_points and cdf_points must have the same length")
    if len(x_points) < 2:
        raise ValueError("need at least 2 points")
    if not np.all(np.diff(x_points) > 0):
        raise ValueError("x_points must be strictly increasing")
    if not np.all(np.diff(cdf_points) >= 0):
        raise ValueError("cdf_points must be non-decreasing")
    if not (np.isclose(cdf_points[0], 0.0) and np.isclose(cdf_points[-1], 1.0)):
        raise ValueError("cdf_points must start at 0 and end at 1")

    u = rng.random(n)
    return np.interp(u, cdf_points, x_points)


@dataclass(frozen=True)
class RandomVariable:
    name: str
    unit: str
    distribution: str
    sampler: Callable[[np.random.Generator, int], NDArray[np.float64]]


@dataclass
class SimulationResult:
    n_iterations: int
    seed: int
    variables: list[RandomVariable]
    samples: dict[str, NDArray[np.float64]]
    npv: NDArray[np.float64]
    input_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    output_summary: dict[str, float] = field(default_factory=dict)
    sensitivity: dict[str, float] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        data = dict(self.samples)
        data["npv"] = self.npv
        return pd.DataFrame(data)

    def save(self, output_dir: Path) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)

        samples_path = output_dir / "simulation_samples.csv"
        summary_path = output_dir / "summary.json"
        sensitivity_path = output_dir / "sensitivity.csv"

        self.to_dataframe().to_csv(samples_path, index=False)

        summary = {
            "n_iterations": self.n_iterations,
            "seed": self.seed,
            "inputs": {
                var.name: {
                    "unit": var.unit,
                    "distribution": var.distribution,
                    **self.input_summary[var.name],
                }
                for var in self.variables
            },
            "output": {
                "name": "npv",
                "unit": "USD",
                **self.output_summary,
            },
            "sensitivity_spearman": self.sensitivity,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        pd.DataFrame(
            [{"variable": name, "spearman_rho": rho} for name, rho in self.sensitivity.items()]
        ).to_csv(sensitivity_path, index=False)

        return {
            "samples": samples_path,
            "summary": summary_path,
            "sensitivity": sensitivity_path,
        }


def build_variables() -> list[RandomVariable]:
    return [
        RandomVariable(
            name="market_growth_rate",
            unit="fraction",
            distribution="normal",
            sampler=lambda rng, n: sample_normal(rng, n, mean=0.06, std=0.015),
        ),
        RandomVariable(
            name="initial_investment",
            unit="USD",
            distribution="triangular",
            sampler=lambda rng, n: sample_triangular(rng, n, left=800_000, mode=1_000_000, right=1_400_000),
        ),
        RandomVariable(
            name="annual_revenue_y1",
            unit="USD",
            distribution="lognormal",
            sampler=lambda rng, n: sample_lognormal(rng, n, mean=12.5, sigma=0.25),
        ),
        RandomVariable(
            name="operating_margin",
            unit="fraction",
            distribution="beta_scaled",
            sampler=lambda rng, n: sample_beta_scaled(rng, n, alpha=5, beta=2, low=0.15, high=0.45),
        ),
        RandomVariable(
            name="discount_rate",
            unit="fraction",
            distribution="uniform",
            sampler=lambda rng, n: sample_uniform(rng, n, low=0.07, high=0.12),
        ),
        RandomVariable(
            name="project_duration_years",
            unit="years",
            distribution="discrete_5pt",
            sampler=lambda rng, n: sample_discrete_points(
                rng,
                n,
                values=np.array([3.0, 4.0, 5.0, 6.0, 7.0]),
                probabilities=np.array([0.10, 0.20, 0.40, 0.20, 0.10]),
            ),
        ),
        RandomVariable(
            name="capex_overrun_factor",
            unit="multiplier",
            distribution="exponential_shifted",
            sampler=lambda rng, n: sample_exponential(rng, n, scale=0.08) + 1.0,
        ),
        RandomVariable(
            name="market_share",
            unit="fraction",
            distribution="pert",
            sampler=lambda rng, n: sample_pert(rng, n, min_val=0.05, most_likely=0.12, max_val=0.25),
        ),
        RandomVariable(
            name="regulatory_delay_months",
            unit="months",
            distribution="piecewise_cdf_5pt",
            sampler=lambda rng, n: sample_piecewise_cdf(
                rng,
                n,
                x_points=np.array([0.0, 3.0, 6.0, 12.0, 24.0]),
                cdf_points=np.array([0.0, 0.35, 0.65, 0.90, 1.0]),
            ),
        ),
        RandomVariable(
            name="competitor_price_pressure",
            unit="fraction",
            distribution="discrete_5pt",
            sampler=lambda rng, n: sample_discrete_points(
                rng,
                n,
                values=np.array([0.00, 0.03, 0.06, 0.10, 0.15]),
                probabilities=np.array([0.25, 0.30, 0.25, 0.15, 0.05]),
            ),
        ),
    ]


def simulate_project_npv(
    rng: np.random.Generator,
    n_iterations: int,
    variables: list[RandomVariable],
) -> tuple[dict[str, NDArray[np.float64]], NDArray[np.float64]]:
    samples: dict[str, NDArray[np.float64]] = {
        var.name: var.sampler(rng, n_iterations) for var in variables
    }

    investment = samples["initial_investment"] * samples["capex_overrun_factor"]
    base_revenue = samples["annual_revenue_y1"]
    margin = samples["operating_margin"]
    discount = samples["discount_rate"]
    growth = samples["market_growth_rate"]
    share = samples["market_share"]
    price_pressure = samples["competitor_price_pressure"]
    duration = np.round(samples["project_duration_years"]).astype(int)
    delay_years = samples["regulatory_delay_months"] / 12.0

    npv = np.empty(n_iterations, dtype=float)

    for i in range(n_iterations):
        years = int(duration[i])
        r = discount[i]
        delay = delay_years[i]

        cash = -investment[i]
        for t in range(1, years + 1):
            effective_t = t + delay
            revenue_t = base_revenue[i] * share[i] * ((1.0 + growth[i]) ** (t - 1))
            profit_t = revenue_t * margin[i] * (1.0 - price_pressure[i])
            cash += profit_t / ((1.0 + r) ** effective_t)

        npv[i] = cash

    return samples, npv


def summarize(values: NDArray[np.float64]) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p5": float(np.percentile(values, 5)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def compute_sensitivity(samples: dict[str, NDArray[np.float64]], npv: NDArray[np.float64]) -> dict[str, float]:
    """Spearman rank correlation: standard tornado-chart driver for Monte Carlo."""
    from scipy.stats import spearmanr

    correlations: dict[str, float] = {}
    for name, values in samples.items():
        rho, _ = spearmanr(values, npv)
        correlations[name] = float(rho)
    return dict(sorted(correlations.items(), key=lambda item: abs(item[1]), reverse=True))


def run_simulation(n_iterations: int = 20_000, seed: int = 42) -> SimulationResult:
    rng = np.random.default_rng(seed)
    variables = build_variables()
    samples, npv = simulate_project_npv(rng, n_iterations, variables)

    return SimulationResult(
        n_iterations=n_iterations,
        seed=seed,
        variables=variables,
        samples=samples,
        npv=npv,
        input_summary={var.name: summarize(samples[var.name]) for var in variables},
        output_summary={
            **summarize(npv),
            "prob_positive": float(np.mean(npv > 0)),
        },
        sensitivity=compute_sensitivity(samples, npv),
    )


def print_summary(result: SimulationResult) -> None:
    print(f"Monte Carlo simulation ({result.n_iterations:,} iterations)\n")
    print("Input variables:")
    for var in result.variables:
        stats = result.input_summary[var.name]
        print(
            f"  {var.name:28s} [{var.unit:10s}]  "
            f"mean={stats['mean']:>10.4f}  p5={stats['p5']:>10.4f}  "
            f"p50={stats['p50']:>10.4f}  p95={stats['p95']:>10.4f}"
        )

    out = result.output_summary
    print("\nOutput: project NPV (USD)")
    print(
        f"  mean={out['mean']:,.0f}  std={out['std']:,.0f}  "
        f"p5={out['p5']:,.0f}  p50={out['p50']:,.0f}  p95={out['p95']:,.0f}"
    )
    print(f"  P(NPV > 0) = {out['prob_positive']:.1%}")
