# Gold Macro Research Platform

Systematic gold pricing research platform for a macro-focused investment fund. Multi-factor model with regime detection, scenario analysis, and monitoring dashboard.

## Project Structure

```
gold_model/
├── config.py              # All config: FRED API key, series IDs, date ranges, model params
├── data/
│   ├── fred_loader.py     # Fetch data from FRED
│   ├── wgc_loader.py      # WGC CSV data (CB purchases, physical demand)
│   ├── other_loaders.py   # EPU, GPR, IMF COFER
│   └── data_manager.py    # Unified merge, frequency alignment, missing value handling
├── analysis/
│   ├── single_factor.py   # Single-factor: visualization, OLS, rolling, subsample, cointegration
│   ├── multi_factor.py    # Multi-factor: correlation, stepwise, diagnostics, rolling R²
│   └── regime.py          # Regime detection: Chow breakpoint, rolling R²
├── scenarios/
│   └── scenario_matrix.py # Scenario matrix and gold return projections
├── dashboard/
│   └── app.py             # Streamlit dashboard
├── notebooks/
│   └── exploration.ipynb  # Exploratory analysis
├── outputs/               # Charts and report output
├── data_cache/            # Local data cache
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Set `FRED_API_KEY` (or configure in `config.py`) for FRED data.

## Research Question

Gold's traditional driver (real interest rates via TIPS) appears to have broken down since ~2022. This platform systematically tests whether central bank purchases and de-dollarization trends explain the gap.

## Conventions

- **Frequency**: Monthly primary; quarterly for central bank data
- **Sample**: 2003-01 to present
- **Data**: Log returns for regressions, levels for visualization
- **Code**: Type hints, Google-style docstrings, config-driven
