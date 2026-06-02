# Monte Carlo Simulation

Python Monte Carlo model with **10 input variables** and mixed probability distributions. Simulates project NPV, exports results to CSV/JSON, and generates publication-quality plots with **Seaborn + Matplotlib**.

Works on **Linux, macOS, and Windows**.

## Distributions

| Variable | Distribution |
|---|---|
| `market_growth_rate` | Normal |
| `initial_investment` | Triangular |
| `annual_revenue_y1` | Log-normal |
| `operating_margin` | Scaled Beta |
| `discount_rate` | Uniform |
| `project_duration_years` | Discrete (5 fixed points) |
| `capex_overrun_factor` | Exponential (shifted) |
| `market_share` | PERT |
| `regulatory_delay_months` | Piecewise CDF (5 fixed points) |
| `competitor_price_pressure` | Discrete (5 fixed points) |

## Setup (Linux)

```bash
git clone <your-repo-url>
cd monte-carlo-simulation

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Optional flags:

```bash
python main.py --iterations 50000 --seed 123 --output-dir output
```

## Outputs

All artifacts are written to `output/` (gitignored; regenerate anytime):

| File | Description |
|---|---|
| `simulation_samples.csv` | Full draw-level data (all inputs + NPV) |
| `summary.json` | Input/output statistics and metadata |
| `sensitivity.csv` | Spearman rank correlations for tornado chart |
| `npv_distribution.png` | NPV histogram with P5/P50/P95 |
| `tornado_sensitivity.png` | Tornado chart (Spearman ρ) |
| `input_distributions.png` | Grid of all 10 input distributions |
| `scatter_matrix.png` | Top 4 drivers vs NPV |
| `dashboard.png` | Combined summary figure |

## Project layout

```
monte-carlo-simulation/
├── main.py                 # CLI entry point
├── monte_carlo_model.py    # Distributions, simulation, export
├── visualize.py            # Plotting
├── requirements.txt
└── README.md
```

## Customize

- Edit `build_variables()` in `monte_carlo_model.py` to change inputs.
- Edit `simulate_project_npv()` to change the business logic.
- Edit `visualize.py` to adjust chart styling.
