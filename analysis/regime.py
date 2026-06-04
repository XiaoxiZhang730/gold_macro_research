"""Regime detection.

Chow breakpoint tests, rolling R² analysis, and identification
of structural breaks in gold-factor relationships.
"""

from typing import Optional

import pandas as pd


def chow_breakpoint_test(
    y: pd.Series,
    x: pd.Series,
    break_date: str,
) -> dict:
    """Chow test for structural break at given date.

    Args:
        y: Gold log returns.
        x: Factor series.
        break_date: Break date (YYYY-MM).

    Returns:
        Dict with F-statistic, pvalue, pre/post coefficients.
    """
    ...


def chow_breakpoint_scan(
    y: pd.Series,
    x: pd.Series,
    candidate_dates: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Scan multiple candidate break dates with Chow test.

    Args:
        y: Gold log returns.
        x: Factor series.
        candidate_dates: List of dates to test. If None, use grid.

    Returns:
        pd.DataFrame with break_date, F_stat, pvalue.
    """
    ...


def run_rolling_regression(
    y: pd.Series,
    x: pd.Series,
    window: int = 36,
) -> pd.DataFrame:
    """Rolling OLS for regime detection.

    Args:
        y: Gold log returns.
        x: Factor series.
        window: Rolling window in months.

    Returns:
        pd.DataFrame with rolling beta, rsquared, pvalue.
    """
    ...


def identify_regime_shifts(
    rolling_rsquared: pd.Series,
    threshold: float = 0.1,
) -> list[str]:
    """Identify regime shift dates from rolling R².

    Args:
        rolling_rsquared: Rolling R² series.
        threshold: Minimum drop to flag regime shift.

    Returns:
        List of candidate regime shift dates (YYYY-MM).
    """
    ...
