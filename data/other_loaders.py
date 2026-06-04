"""Loaders for GPR index, ETF demand, and other manual data sources.

EPU is fetched from FRED (USEPUINDXM, GEPUCURRENT); no manual loader needed.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

# Ensure gold_model dir is on path so config is found
_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

logger = logging.getLogger(__name__)


def _resolve_path(filepath: str) -> Path:
    """Resolve filepath against project root if relative."""
    p = Path(filepath)
    if not p.is_absolute():
        p = config.PROJECT_ROOT / filepath
    return p


def load_gpr_index(filepath: str) -> pd.Series:
    """Load Geopolitical Risk (GPR) index from xlsx.

    Data is sequential monthly starting from January 1900. No date column
    parsing; index is generated from row count.

    Args:
        filepath: Path to xlsx file (relative to project root or absolute).

    Returns:
        pd.Series with DatetimeIndex (month-end), GPR index values.
        No date filtering; DataManager handles that.
        Empty Series if file not found or parse fails.
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.Series(dtype=float)

    try:
        df = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return pd.Series(dtype=float)

    if df.empty:
        return pd.Series(dtype=float)

    # Drop metadata columns
    for col in ("var_name", "var_label"):
        if col in df.columns:
            df = df.drop(columns=col)

    # Extract GPR column only (main index, not threats/acts)
    if "GPR" in df.columns:
        gpr_col = "GPR"
    elif "GPRD" in df.columns:
        gpr_col = "GPRD"
    else:
        logger.warning("No GPR or GPRD column found in %s", path)
        return pd.Series(dtype=float)

    # Generate sequential monthly index starting Jan 1900, convert to month-end
    dates = pd.date_range(start="1900-01", periods=len(df), freq="MS") + pd.offsets.MonthEnd(0)

    series = pd.Series(
        pd.to_numeric(df[gpr_col], errors="coerce").values,
        index=dates,
    )
    series = series.dropna()
    series.name = "gpr_index"

    logger.info("Loaded GPR index: %d months from %s", len(series), path.name)
    return series


def load_etf_demand(filepath: str | None = None) -> pd.Series:
    """Load physical gold ETF demand from Excel (monthly tonnes).

    Expects columns ``Date`` and ``Tonnes`` (case-insensitive match for Tonnes).

    Args:
        filepath: Path to xlsx (relative to project root or absolute).
            Defaults to :data:`config.ETF_DEMAND_PATH`.

    Returns:
        ``pd.Series`` named ``etf_demand`` with month-end DatetimeIndex (UTC).
        Empty series if the file is missing or parsing fails.
    """
    path = _resolve_path(filepath or config.ETF_DEMAND_PATH)
    if not path.exists():
        logger.warning("ETF demand file not found: %s", path)
        return pd.Series(dtype=float, name="etf_demand")

    try:
        raw = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        logger.warning("Failed to read ETF demand %s: %s", path, e)
        return pd.Series(dtype=float, name="etf_demand")

    if raw.empty:
        return pd.Series(dtype=float, name="etf_demand")

    date_col = None
    for c in raw.columns:
        if str(c).strip().lower() == "date":
            date_col = c
            break
    if date_col is None:
        logger.warning("No Date column in %s", path)
        return pd.Series(dtype=float, name="etf_demand")

    tonnes_col = None
    for c in raw.columns:
        if str(c).strip().lower() == "tonnes":
            tonnes_col = c
            break
    if tonnes_col is None:
        logger.warning("No Tonnes column in %s", path)
        return pd.Series(dtype=float, name="etf_demand")

    df = raw[[date_col, tonnes_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.set_index(date_col)
    df.index = pd.DatetimeIndex(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC", ambiguous="infer")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df.sort_index()
    df = df.resample("ME").last()

    series = pd.Series(
        pd.to_numeric(df[tonnes_col], errors="coerce"),
        index=df.index,
        name="etf_demand",
    )
    series = series.dropna()
    logger.info("Loaded ETF demand: %d months from %s", len(series), path.name)
    return series
