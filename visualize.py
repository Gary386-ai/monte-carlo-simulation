"""Publication-quality plots for Monte Carlo simulation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec

from monte_carlo_model import SimulationResult

PALETTE = sns.color_palette("crest", as_cmap=False)
ACCENT = "#2A9D8F"
NEGATIVE = "#E76F51"
POSITIVE = "#264653"


def _apply_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=1.05,
        rc={
            "figure.facecolor": "#FAFAFA",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CCCCCC",
            "grid.color": "#E6E6E6",
            "axes.titleweight": "bold",
            "axes.labelweight": "semibold",
        },
    )


def _format_dollars(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.0f}K"
    return f"${value:,.0f}"


def plot_npv_distribution(result: SimulationResult, output_path: Path) -> None:
    _apply_theme()
    fig, ax = plt.subplots(figsize=(10, 6))

    npv = result.npv
    p5, p50, p95 = np.percentile(npv, [5, 50, 95])
    prob_positive = result.output_summary["prob_positive"]

    sns.histplot(npv, bins=60, kde=True, ax=ax, color=ACCENT, edgecolor="white", alpha=0.85)
    ax.axvline(0, color=NEGATIVE, linestyle="--", linewidth=1.5, label="Break-even")
    ax.axvline(p5, color="#457B9D", linestyle=":", linewidth=1.5, label=f"P5 {_format_dollars(p5)}")
    ax.axvline(p50, color=POSITIVE, linestyle="-", linewidth=2.0, label=f"P50 {_format_dollars(p50)}")
    ax.axvline(p95, color="#457B9D", linestyle=":", linewidth=1.5, label=f"P95 {_format_dollars(p95)}")

    ax.set_title("Project NPV Distribution")
    ax.set_xlabel("NPV (USD)")
    ax.set_ylabel("Frequency")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _pos: _format_dollars(x)))
    ax.legend(frameon=True, loc="upper right")
    ax.text(
        0.02,
        0.98,
        f"P(NPV > 0) = {prob_positive:.1%}\nMean = {_format_dollars(np.mean(npv))}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#DDDDDD"},
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_tornado(result: SimulationResult, output_path: Path) -> None:
    _apply_theme()
    fig, ax = plt.subplots(figsize=(10, 7))

    items = list(result.sensitivity.items())
    items.reverse()
    names = [name.replace("_", " ").title() for name, _rho in items]
    rhos = [rho for _name, rho in items]
    colors = [POSITIVE if rho >= 0 else NEGATIVE for rho in rhos]

    ax.barh(names, rhos, color=colors, alpha=0.85, edgecolor="white")
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman correlation with NPV")
    ax.set_title("Tornado Chart — Input Sensitivity")
    ax.grid(axis="x", linestyle="--", alpha=0.6)

    for i, rho in enumerate(rhos):
        offset = 0.04 if rho >= 0 else -0.04
        ha = "left" if rho >= 0 else "right"
        ax.text(rho + offset, i, f"{rho:+.2f}", va="center", ha=ha, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_input_distributions(result: SimulationResult, output_path: Path) -> None:
    _apply_theme()
    df = result.to_dataframe()
    var_names = [var.name for var in result.variables]
    n_vars = len(var_names)
    n_cols = 5
    n_rows = int(np.ceil(n_vars / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 3.2 * n_rows))
    axes = np.atleast_1d(axes).flatten()

    discrete_vars = {"project_duration_years", "competitor_price_pressure"}

    for idx, var in enumerate(result.variables):
        ax = axes[idx]
        series = df[var.name]
        title = var.name.replace("_", " ").title()

        if var.name in discrete_vars:
            counts = series.value_counts().sort_index()
            sns.barplot(x=counts.index, y=counts.values, ax=ax, color=PALETTE[2], edgecolor="white")
            ax.set_xticklabels([f"{x:g}" for x in counts.index], rotation=45, ha="right")
            ax.set_ylabel("Count")
        else:
            sns.histplot(series, kde=True, ax=ax, color=PALETTE[3], edgecolor="white", alpha=0.85)
            ax.set_ylabel("Count")

        ax.set_title(title, fontsize=10)
        ax.set_xlabel(var.unit)

    for ax in axes[n_vars:]:
        ax.axis("off")

    fig.suptitle("Input Variable Distributions", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_matrix(result: SimulationResult, output_path: Path) -> None:
    _apply_theme()
    top_vars = list(result.sensitivity.keys())[:4]
    df = result.to_dataframe()[top_vars + ["npv"]].copy()
    df.columns = [col.replace("_", " ").title() for col in df.columns]

    g = sns.pairplot(
        df,
        corner=True,
        diag_kind="kde",
        plot_kws={"alpha": 0.35, "s": 14, "color": ACCENT, "edgecolor": "white", "linewidth": 0.2},
        diag_kws={"fill": True, "alpha": 0.45, "color": ACCENT},
        height=2.2,
    )
    g.figure.suptitle("Top Drivers vs NPV", y=1.02, fontsize=14, fontweight="bold")
    g.figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(g.figure)


def plot_dashboard(result: SimulationResult, output_path: Path) -> None:
    """Single summary figure combining NPV, tornado, and correlation heatmap."""
    _apply_theme()
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.1, 1])

    # NPV histogram
    ax_npv = fig.add_subplot(gs[0, 0])
    npv = result.npv
    p5, p50, p95 = np.percentile(npv, [5, 50, 95])
    sns.histplot(npv, bins=50, kde=True, ax=ax_npv, color=ACCENT, edgecolor="white", alpha=0.85)
    ax_npv.axvline(0, color=NEGATIVE, linestyle="--", linewidth=1.2)
    ax_npv.axvline(p50, color=POSITIVE, linewidth=2)
    ax_npv.set_title("NPV Distribution")
    ax_npv.set_xlabel("NPV (USD)")
    ax_npv.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _pos: _format_dollars(x)))

    # Tornado
    ax_tor = fig.add_subplot(gs[0, 1])
    items = list(result.sensitivity.items())[:8]
    items.reverse()
    labels = [name.replace("_", " ").title() for name, _ in items]
    rhos = [rho for _, rho in items]
    colors = [POSITIVE if rho >= 0 else NEGATIVE for rho in rhos]
    ax_tor.barh(labels, rhos, color=colors, alpha=0.85)
    ax_tor.axvline(0, color="#333333", linewidth=1)
    ax_tor.set_xlim(-1, 1)
    ax_tor.set_title("Sensitivity (Spearman ρ)")
    ax_tor.set_xlabel("Correlation with NPV")

    # Correlation heatmap
    ax_heat = fig.add_subplot(gs[1, :])
    df = result.to_dataframe()
    corr = df.corr(numeric_only=True)[["npv"]].drop("npv").sort_values("npv", ascending=False)
    corr.index = [idx.replace("_", " ").title() for idx in corr.index]
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax_heat,
        cbar_kws={"label": "Pearson r with NPV"},
    )
    ax_heat.set_title("Linear Correlation with NPV")
    ax_heat.set_xlabel("")
    ax_heat.set_ylabel("")

    fig.suptitle(
        f"Monte Carlo Summary — {result.n_iterations:,} iterations (seed={result.seed})",
        fontsize=16,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_all_plots(result: SimulationResult, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "npv_distribution": output_dir / "npv_distribution.png",
        "tornado_sensitivity": output_dir / "tornado_sensitivity.png",
        "input_distributions": output_dir / "input_distributions.png",
        "scatter_matrix": output_dir / "scatter_matrix.png",
        "dashboard": output_dir / "dashboard.png",
    }

    plot_npv_distribution(result, paths["npv_distribution"])
    plot_tornado(result, paths["tornado_sensitivity"])
    plot_input_distributions(result, paths["input_distributions"])
    plot_scatter_matrix(result, paths["scatter_matrix"])
    plot_dashboard(result, paths["dashboard"])

    return paths
