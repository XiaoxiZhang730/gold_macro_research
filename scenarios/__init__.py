"""Scenario analysis module.

Four macro scenarios (structurally bullish, moderately bullish, bearish,
tail-risk extreme bullish) with projected gold returns.
"""

from gold_model.scenarios.scenario_matrix import (
    build_scenario_matrix,
    project_gold_returns,
)

__all__ = ["build_scenario_matrix", "project_gold_returns"]
