"""Unified data management.

Handles merging of all data sources, frequency alignment (monthly/quarterly),
missing value handling (forward fill then drop remaining NaN), and output
of consolidated monthly and quarterly datasets for analysis.
All other modules should call DataManager; it is the single entry point.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

# Ensure gold_model dir is on path so config is found
_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

from .fred_loader import compute_transforms, fetch_all_fred_data
from .other_loaders import load_etf_demand, load_gpr_index
from .wgc_loader import (
    load_central_bank_purchases,
    load_cofer_data,
    load_gold_demand,
)

logger = logging.getLogger(__name__)

# Forward-fill limit for missing values (months)
FFILL_LIMIT = 3


class DataManager:
    """Unified data manager for the gold research platform.

    Orchestrates loading, merging, frequency alignment, and preprocessing
    of all data sources into consistent monthly and quarterly datasets.
    """

    def __init__(self) -> None:
        """Initialize DataManager using config values."""
        self.sample_start = config.SAMPLE_START
        self.sample_end = config.SAMPLE_END
        self.wgc_cb_path = config.WGC_CB_PURCHASES_PATH
        self.wgc_demand_path = config.WGC_PHYSICAL_DEMAND_PATH
        self.imf_cofer_path = config.IMF_COFER_PATH
        self.gpr_path = config.GPR_INDEX_PATH
        self.etf_demand_path = config.ETF_DEMAND_PATH

    def load_monthly_dataset(self) -> pd.DataFrame:
        """Load monthly dataset combining all sources.

        Columns include:
        - From FRED / yfinance: ``gold_price`` and ``dxy`` (yfinance); all keys in
          ``config.FRED_SERIES`` (including ``vix``, HY/EM spread levels such as
          ``hy_spread``, ``em_corporate_spread``, ``em_aaa_spread``) via
          :func:`fetch_all_fred_data`.
        - Transforms from :func:`compute_transforms` (e.g. ``gold_log_return``,
          ``tips_change`` (10Y), ``tips_5y_change``, ``tips_30y_change``,
          ``dxy_log_return``, ``fed_bs_change``, ``fed_bs_yoy``,
          ``vix_change``, ``epu_global_change``, ``epu_us_change``, ``hy_spread_change``,
          ``em_corporate_spread_change``, ``em_aaa_spread_change`` when present).
        - After joining GPR: ``gpr_change`` = first difference of ``gpr_index``.
        - From manual sources: gpr_index, central_bank_purchases (monthly from WGC),
          ``etf_demand`` / ``etf_demand_change`` (from :data:`config.ETF_DEMAND_PATH`)

        Processing:
        - Align all to month-end dates
        - Forward fill up to 3 months of missing values
        - Drop rows still containing NaN
        - Print data summary (date range, shape, missing % per column before/after)

        Returns:
            pd.DataFrame with DatetimeIndex (month-end), monthly frequency.
        """
        # FRED panel: every series in config.FRED_SERIES (incl. vix=VIXCLS); transforms add vix_change
        df_fred = fetch_all_fred_data(start=self.sample_start, end=self.sample_end)
        df_fred = compute_transforms(df_fred)

        # Ensure month-end, UTC
        df_fred.index = df_fred.index.tz_localize("UTC", ambiguous="infer") if df_fred.index.tz is None else df_fred.index.tz_convert("UTC")
        df_fred = df_fred.resample("ME").last()

        # Load manual sources (GPR and CB have tz-naive index; FRED is tz-aware UTC)
        gpr = load_gpr_index(self.gpr_path)
        cb_purchases = load_central_bank_purchases(self.wgc_cb_path)
        etf_demand = load_etf_demand(self.etf_demand_path)

        if not gpr.empty:
            if gpr.index.tz is None:
                gpr.index = gpr.index.tz_localize("UTC")
            else:
                gpr.index = gpr.index.tz_convert("UTC")
            gpr = gpr.resample("ME").last()

        if not cb_purchases.empty:
            if cb_purchases.index.tz is None:
                cb_purchases.index = cb_purchases.index.tz_localize("UTC")
            else:
                cb_purchases.index = cb_purchases.index.tz_convert("UTC")
            cb_purchases = cb_purchases.resample("ME").last()

        if not etf_demand.empty:
            if etf_demand.index.tz is None:
                etf_demand.index = etf_demand.index.tz_localize("UTC")
            else:
                etf_demand.index = etf_demand.index.tz_convert("UTC")
            etf_demand = etf_demand.resample("ME").last()

        # Verify tz alignment for join (both UTC)
        if not gpr.empty:
            print("gpr.index[:3]", gpr.index[:3].tolist())
            print("df_fred.index[:3]", df_fred.index[:3].tolist())

        df = df_fred.copy()
        if not gpr.empty:
            df = df.join(gpr, how="outer")
        if not cb_purchases.empty:
            df = df.join(cb_purchases, how="outer")
        if not etf_demand.empty:
            df = df.join(etf_demand, how="outer")

        # gpr_change: monthly Δ of GPR (manual series joined above; not in FRED transform batch)
        if "gpr_index" in df.columns:
            df["gpr_change"] = df["gpr_index"].diff()

        if "etf_demand" in df.columns:
            df["etf_demand_change"] = df["etf_demand"].diff()

        # Summary before cleaning
        _print_data_summary(df, "Before cleaning")

        # Forward fill up to 3 months
        df = df.ffill(limit=FFILL_LIMIT)

        # Drop rows with NaN in core columns only (exclude fed_bs_yoy, cpi_headline_yoy — 12m lookback).
        # Omit columns that are entirely NaN (e.g. dxy / dxy_log_return when DX=F is unavailable).
        core_cols = [
            "gold_price",
            "gold_log_return",
            "tips_10y",
            "tips_change",
            "dxy",
            "dxy_log_return",
            "em_aaa_spread",
            "em_aaa_spread_change",
        ]
        core_cols = [
            c
            for c in core_cols
            if c in df.columns and df[c].notna().any()
        ]
        if core_cols:
            df = df.dropna(subset=core_cols)

        _print_data_summary(df, "After cleaning")
        logger.info(
            "Monthly dataset: %d rows, %d columns, range %s to %s",
            len(df),
            len(df.columns),
            df.index.min(),
            df.index.max(),
        )

        # Fix splice artifact: ICE DXY → DTWEXBGS transition at 2006-01
        splice_mask = df.index.to_period("M") == "2006-01"
        if splice_mask.any():
            df.loc[splice_mask, "dxy_log_return"] = float("nan")

        return df

    def load_quarterly_dataset(self) -> pd.DataFrame:
        """Load quarterly dataset.

        Takes monthly data and resamples to quarter-end, then adds quarterly-only
        sources:
        - usd_reserve_share (from COFER)
        - Gold demand components (from WGC, annual — only available 2010+)

        Returns:
            pd.DataFrame with DatetimeIndex (quarter-end), quarterly frequency.
        """
        df_monthly = self.load_monthly_dataset()
        df = df_monthly.resample("QE").last()

        # Add COFER USD reserve share (quarterly)
        cofer = load_cofer_data(self.imf_cofer_path)
        if not cofer.empty:
            if cofer.index.tz is None:
                cofer.index = cofer.index.tz_localize("UTC", ambiguous="infer")
            else:
                cofer.index = cofer.index.tz_convert("UTC")
            cofer = cofer.resample("QE").last()
            cofer.name = "usd_reserve_share"
            df = df.join(cofer, how="outer")

        # Add WGC gold demand (annual, 2010+)
        demand = load_gold_demand(self.wgc_demand_path)
        if not demand.empty:
            if demand.index.tz is None:
                demand.index = demand.index.tz_localize("UTC", ambiguous="infer")
            else:
                demand.index = demand.index.tz_convert("UTC")
            for col in demand.columns:
                # Merge asof: for each quarter, use most recent year-end value
                left = pd.DataFrame(index=df.index)
                merged = pd.merge_asof(
                    left.sort_index(),
                    demand[[col]].sort_index(),
                    left_index=True,
                    right_index=True,
                    direction="backward",
                )
                df[col] = merged[col].values

        # Forward fill and dropna
        df = df.ffill(limit=FFILL_LIMIT)
        df = df.dropna()

        logger.info(
            "Quarterly dataset: %d rows, %d columns, range %s to %s",
            len(df),
            len(df.columns),
            df.index.min(),
            df.index.max(),
        )
        return df

    def get_analysis_sample(
        self,
        frequency: str = "monthly",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Get analysis sample at specified frequency and date range.

        This is the main function that analysis modules will call.

        Args:
            frequency: 'monthly' or 'quarterly'.
            start: Start date YYYY-MM-DD. Defaults to config.SAMPLE_START.
            end: End date YYYY-MM-DD. Defaults to config.SAMPLE_END (present).

        Returns:
            pd.DataFrame with DatetimeIndex, filtered to date range.
        """
        start = start or config.SAMPLE_START
        end = end or config.SAMPLE_END

        if frequency == "monthly":
            df = self.load_monthly_dataset()
        elif frequency == "quarterly":
            df = self.load_quarterly_dataset()
        else:
            raise ValueError(f"frequency must be 'monthly' or 'quarterly', got {frequency}")

        # Filter to date range
        start_ts = pd.Timestamp(start, tz="UTC")
        df = df[df.index >= start_ts]
        if end:
            end_ts = pd.Timestamp(end, tz="UTC")
            df = df[df.index <= end_ts]

        return df


def _print_data_summary(df: pd.DataFrame, label: str) -> None:
    """Print data summary: date range, shape, missing % per column."""
    if df.empty:
        print(f"{label}: empty DataFrame")
        return
    print(f"\n--- {label} ---")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    missing_pct = (df.isna().sum() / len(df) * 100).round(1)
    for col in df.columns:
        print(f"  {col}: {missing_pct[col]:.1f}% missing")
    print()
