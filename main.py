#!/usr/bin/env python3
"""Run Monte Carlo simulation, save results, and generate plots."""

from __future__ import annotations

import argparse
from pathlib import Path

from monte_carlo_model import print_summary, run_simulation
from visualize import create_all_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Monte Carlo NPV simulation with plots and exports.")
    parser.add_argument("--iterations", type=int, default=20_000, help="Number of simulation draws.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for CSV/JSON results and PNG plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_simulation(n_iterations=args.iterations, seed=args.seed)
    print_summary(result)

    data_paths = result.save(output_dir)
    plot_paths = create_all_plots(result, output_dir)

    print("\nSaved results:")
    for label, path in {**data_paths, **plot_paths}.items():
        print(f"  {label}: {path}")

    print(f"\nAll artifacts written to: {output_dir}")


if __name__ == "__main__":
    main()
