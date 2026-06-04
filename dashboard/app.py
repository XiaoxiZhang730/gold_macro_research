"""Streamlit dashboard application.

Monitoring dashboard for key gold macro indicators with threshold alerts.
"""

from pathlib import Path
from typing import Optional


def run_dashboard(
    data_path: Optional[Path] = None,
    port: int = 8501,
) -> None:
    """Launch Streamlit dashboard.

    Args:
        data_path: Path to pre-loaded data. Defaults to data_manager output.
        port: Streamlit port.
    """
    ...


def render_indicator_panel(
    indicator_name: str,
    current_value: float,
    threshold_high: Optional[float] = None,
    threshold_low: Optional[float] = None,
    alert_enabled: bool = True,
) -> None:
    """Render a single indicator panel with optional threshold alert.

    Args:
        indicator_name: Display name of indicator.
        current_value: Current value.
        threshold_high: Upper alert threshold.
        threshold_low: Lower alert threshold.
        alert_enabled: Whether to show alerts.
    """
    ...


def render_gold_chart(data_path: Optional[Path] = None) -> None:
    """Render gold price chart with key levels.

    Args:
        data_path: Path to gold price data. Optional.
    """
    ...
