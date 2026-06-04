"""Configuration for the gold macro research platform.

All magic numbers, API keys, FRED series IDs, date ranges, and model parameters
are centralized here. Config-driven design per project conventions.
"""

import os
import warnings
from pathlib import Path

try:
    from config_local import FRED_API_KEY
except ImportError:
    FRED_API_KEY: str = os.environ.get("FRED_API_KEY", "")
    if not FRED_API_KEY:
        warnings.warn(
            "FRED_API_KEY not found. Set it in config_local.py or as environment variable."
        )
# --- Paths ---
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_CACHE_DIR: Path = PROJECT_ROOT / "data_cache"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
CHART_OUTPUT_DIR: Path = OUTPUTS_DIR / "charts"
REPORT_OUTPUT_DIR: Path = OUTPUTS_DIR / "reports"

# --- Cache ---
FRED_CACHE_DAYS: int = 7  # Use cached parquet if less than this many days old

# --- Data Manager ---
FORWARD_FILL_MONTHS: int = 3  # Max months to forward-fill missing values before dropping

# --- Date Ranges ---
SAMPLE_START: str = "2003-01-01"
SAMPLE_END: str | None = None  # None = today / present
# Long gold (post–Bretton Woods window) for annual return / long-chart analysis
GOLD_ANNUAL_RETURNS_WINDOW_START: str = "1971-01-01"  # UTC; Macrotrends + yf combined

# --- FRED Series IDs ---
FRED_SERIES: dict[str, str] = {
    "tips_5y": "DFII5",
    "tips_10y": "DFII10",
    "tips_30y": "DFII30",
    "breakeven_10y": "T10YIE",
    "nominal_yield_10y": "DGS10",
    "m2": "M2SL",
    "cpi_headline": "CPIAUCSL",
    "fed_balance_sheet": "WALCL",
    "fed_funds_rate": "FEDFUNDS",
    "epu_us": "USEPUINDXM",
    "epu_global": "GEPUCURRENT",
    "vix": "VIXCLS",
    "hy_spread": "BAMLH0A0HYM2",
    "em_corporate_spread": "BAMLEMCBPIOAS",
    "em_aaa_spread": "BAMLEM1BRRAAA2ACRPIOAS",
}

# --- yfinance (gold via futures; FRED GOLDPMGBD228NLBM discontinued) ---
GOLD_YFINANCE_TICKER: str = "GC=F"
# --- yfinance (DXY; FRED DTWEXBGS fallback from 2006) ---
DXY_TICKER: str = "DX=F"
DXY_FRED_FALLBACK: str = "DTWEXBGS"  # Nominal broad trade-weighted USD index (monthly)
DXY_FRED_FALLBACK_START: str = "2006-01-01"

# --- Model Parameters ---
ROLLING_WINDOW_36M: int = 36
ROLLING_WINDOW_60M: int = 60
SUBSAMPLE_BREAKPOINT_DATES: list[str] = ["2012-12", "2019-12", "2020-01"]
STEPWISE_SIGNIFICANCE_LEVEL: float = 0.05
VIF_THRESHOLD: float = 10.0

# --- Visualization ---
KEY_EVENTS: dict[str, str] = {
    "2008-09": "GFC (Lehman)",
    "2013-05": "Taper Tantrum",
    "2020-03": "COVID",
    "2022-02": "Russia-Ukraine",
}
LONG_TERM_KEY_EVENTS: dict[str, str] = {
    "1971-08": "Nixon Shock",
    "1980-01": "Gold Peak",
    "2001-04": "Gold Bottom",
    "2008-09": "GFC",
    "2011-09": "Gold Peak",
    "2020-03": "COVID",
    "2022-02": "Russia-Ukraine",
}
# Factor columns and labels for visualization (level for dual-axis, change for scatter)
VISUALIZATION_FACTORS: dict[str, str] = {
    "tips_10y": "10Y TIPS Yield (%)",
    "dxy": "Dollar Index (DXY)",
    "cpi_headline": "Headline CPI (1982-84=100)",
    "fed_balance_sheet": "Fed Balance Sheet ($bn)",
    "fed_funds_rate": "Fed Funds Rate (%)",
    "epu_us": "US EPU Index",
    "epu_global": "Global EPU Index",
}

# --- Data Sources ---
WGC_CB_PURCHASES_PATH: str = "data_cache/manual/wgc_cb_purchases.xlsx"
WGC_PHYSICAL_DEMAND_PATH: str = "data_cache/manual/wgc_gold_demand.xlsx"
WGC_SUPPLY_DEMAND_PATH: str = "data_cache/manual/wgc_gold_supply_demand.xlsx"
# Country-level central bank gold (monthly); Country × dates wide sheet
WGC_GOLD_RESERVES_PATH: str = "data_cache/manual/wgc_gold_reserves.xlsx"
IMF_COFER_PATH: str = "data_cache/manual/imf_cofer.xlsx"
IMF_GOLD_RESERVES_PATH: str = "data_cache/manual/imf_gold_reserves.csv"
# IMF wide table: COUNTRY rows, YYYY-Mn columns, gold in million troy oz → tonnes (5 regions + World)
IMF_RESERVES_TOTAL_PATH: str = "data_cache/manual/imf_reserves_total.csv"
# USD millions total reserves by indicator (gold at market vs excl. gold); gold-share pipeline
IMF_TOTAL_RESERVES_USD_PATH: str = "data_cache/manual/imf_total_reserves_usd.csv"
GPR_INDEX_PATH: str = "data_cache/manual/gpr.xlsx"
ETF_DEMAND_PATH: str = "data_cache/manual/etf_demand.xlsx"
GOLD_PRICE_MACROTRENDS_PATH: str = "data_cache/manual/gold_price_macrotrends.csv"
# Frozen monthly ICE BofA OAS (%); merged with truncated live FRED in fred_loader
EM_AAA_SPREAD_HISTORICAL_PATH: str = "data_cache/manual/em_aaa_spread_historical.csv"
EM_CORPORATE_SPREAD_HISTORICAL_PATH: str = "data_cache/manual/em_corporate_spread_historical.csv"
HY_SPREAD_HISTORICAL_PATH: str = "data_cache/manual/hy_spread_historical.csv"

# International CPI (manual xlsx, data_cache/manual/cpi/)
CPI_EURO_PATH: str = "data_cache/manual/cpi/euro_cpi.xlsx"
CPI_UK_PATH: str = "data_cache/manual/cpi/uk_cpi.xlsx"
CPI_JAPAN_PATH: str = "data_cache/manual/cpi/japan_cpi.xlsx"
CPI_AUSTRALIA_PATH: str = "data_cache/manual/cpi/Australia_cpi.xlsx"
CPI_CANADA_PATH: str = "data_cache/manual/cpi/Canada_cpi.xlsx"

# China CPI (OECD via FRED) — not in main FRED_SERIES to avoid changing default pipeline
FRED_CHINA_CPI: str = "CHNCPIALLMINMEI"

# International gold / FX
LBMA_GOLD_PM_JSON_URL: str = "https://prices.lbma.org.uk/json/gold_pm.json"
# FRED: JPY per USD; USD per AUD (for converting USD gold to local currency)
FRED_DEXJPUS: str = "DEXJPUS"
FRED_DEXUSAL: str = "DEXUSAL"
# CNY per USD; CAD per USD (for gold in local currency)
FRED_DEXCHUS: str = "DEXCHUS"
FRED_DEXCAUS: str = "DEXCAUS"
