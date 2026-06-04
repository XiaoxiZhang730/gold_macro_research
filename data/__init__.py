"""Data layer for the gold macro research platform.

Handles data fetching from FRED, manual sources (WGC, IMF, GPR),
and unified data management including merging, frequency alignment,
and missing value handling.
"""

from .data_manager import DataManager
from .fred_loader import (
    compute_transforms,
    fetch_all_fred_data,
    fetch_fred_series,
    fetch_gold_price,
)
from .international_loader import (
    compute_country_purchasing_power,
    fetch_gold_cny_cad,
    fetch_gold_gbp_eur,
    fetch_gold_jpy_aud,
    load_cpi_australia,
    load_cpi_canada,
    load_cpi_china,
    load_cpi_euro,
    load_cpi_japan,
    load_cpi_uk,
)
from .other_loaders import load_gpr_index
from .wgc_loader import (
    load_central_bank_purchases,
    load_cofer_data,
    load_gold_demand,
)

__all__ = [
    "DataManager",
    "compute_transforms",
    "fetch_all_fred_data",
    "fetch_fred_series",
    "fetch_gold_price",
    "load_central_bank_purchases",
    "load_gold_demand",
    "load_cofer_data",
    "load_gpr_index",
    "compute_country_purchasing_power",
    "fetch_gold_cny_cad",
    "fetch_gold_gbp_eur",
    "fetch_gold_jpy_aud",
    "load_cpi_australia",
    "load_cpi_canada",
    "load_cpi_china",
    "load_cpi_euro",
    "load_cpi_japan",
    "load_cpi_uk",
]
