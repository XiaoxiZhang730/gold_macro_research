"""Multi-factor model.

Correlation matrix, stepwise regression starting from TIPS baseline,
final 3-4 factor model with diagnostics (VIF, Breusch-Pagan, Durbin-Watson),
rolling R² analysis for regime detection. Quarterly model with CB purchases.
"""

from typing import Optional

import pandas as pd


def build_correlation_matrix(
    df: pd.DataFrame,
    columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Build correlation matrix of factors and gold returns.

    Args:
        df: DataFrame with gold returns and factor columns.
        columns: Subset of columns. Defaults to all numeric.

    Returns:
        pd.DataFrame correlation matrix.
    """
    ...


def run_stepwise_regression(
    y: pd.Series,
    x_df: pd.DataFrame,
    baseline_factor: str = "tips_10y_real_yield",
    significance_level: float = 0.05,
) -> tuple[pd.DataFrame, list[str]]:
    """Stepwise regression starting from TIPS baseline.

    Args:
        y: Gold log returns.
        x_df: DataFrame of factor candidates.
        baseline_factor: First factor to include.
        significance_level: p-value threshold for inclusion.

    Returns:
        Tuple of (coefficients DataFrame, selected factor list).
    """
    ...


def run_model_diagnostics(
    y: pd.Series,
    x_df: pd.DataFrame,
) -> dict:
    """Full model diagnostics: VIF, Breusch-Pagan, Durbin-Watson.

    Args:
        y: Gold log returns.
        x_df: Selected factor DataFrame.

    Returns:
        Dict with vif, breusch_pagan_stat, breusch_pagan_pval, durbin_watson.
    """
    ...


def run_rolling_r2_analysis(
    y: pd.Series,
    x_df: pd.DataFrame,
    window: int = 36,
) -> pd.Series:
    """Rolling R² to detect regime changes in multi-factor model.

    Args:
        y: Gold log returns.
        x_df: Factor DataFrame.
        window: Rolling window in months.

    Returns:
        pd.Series of rolling R².
    """
    ...


def build_quarterly_model_with_cb_purchases(
    y: pd.Series,
    x_monthly: pd.DataFrame,
    cb_purchases: pd.Series,
) -> dict:
    """Quarterly model adding central bank purchases.

    Tests if CB purchases are the 'missing factor' post-2022.

    Args:
        y: Gold log returns (quarterly).
        x_monthly: Monthly factors resampled to quarterly.
        cb_purchases: Central bank net purchases (quarterly).

    Returns:
        Dict with model results, post_2022_contribution.
    """
    ...
