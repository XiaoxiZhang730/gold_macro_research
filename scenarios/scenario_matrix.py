"""Scenario matrix construction and analysis.

Four macro scenarios with projected gold returns based on factor assumptions.
"""

from typing import Optional

import pandas as pd


def build_scenario_matrix() -> pd.DataFrame:
    """Build scenario matrix with factor assumptions per scenario.

    Scenarios: structurally bullish, moderately bullish, bearish, tail-risk.

    Returns:
        pd.DataFrame with scenario names and factor-level assumptions.
    """
    ...


def project_gold_returns(
    scenario_assumptions: pd.DataFrame,
    model_coefficients: pd.Series,
    base_level: float = 1.0,
) -> pd.Series:
    """Project gold returns for each scenario.

    Args:
        scenario_assumptions: Factor levels per scenario.
        model_coefficients: OLS coefficients from multi-factor model.
        base_level: Base gold level for projections.

    Returns:
        pd.Series of projected gold returns by scenario.
    """
    ...


def define_scenarios() -> dict[str, dict[str, float]]:
    """Define the four macro scenarios with factor inputs.

    Returns:
        Dict mapping scenario name to factor assumptions.
    """
    ...
