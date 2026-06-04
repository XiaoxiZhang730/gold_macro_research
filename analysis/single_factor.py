"""Single-factor analysis.

For each factor: dual-axis visualization with gold, full-sample OLS regression,
36/60-month rolling regressions, subsample analysis with Chow breakpoint tests,
and cointegration tests. Outputs summary table rating factor explanatory power.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

# Ensure gold_model dir is on path so config is found
_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

logger = logging.getLogger(__name__)

try:
    from ..data.fred_loader import fetch_long_term_real_gold, fetch_purchasing_power_data
    from ..data.international_loader import (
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
except ImportError:
    from data.fred_loader import fetch_long_term_real_gold, fetch_purchasing_power_data
    from data.international_loader import (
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

try:
    from .monetary_asset import _fmt_cell, _save_styled_plotly_table
except ImportError:
    from analysis.monetary_asset import _fmt_cell, _save_styled_plotly_table


def plot_gold_vs_factor(
    df: pd.DataFrame,
    gold_col: str = "gold_price",
    factor_col: str = "tips_10y",
    factor_label: str = "10Y TIPS Yield (%)",
    save_path: Optional[str] = None,
) -> go.Figure:
    """Create a dual-axis time series chart of gold price vs. a single factor.

    Requirements:
    - Left Y-axis: gold price (log scale), gold-colored line
    - Right Y-axis: factor value, blue line
    - Add grey vertical lines marking key events (2008 GFC, 2013 Taper Tantrum,
      2020 COVID, 2022 Russia-Ukraine)
    - Event dates read from config.py
    - Chart style: white background, clean fonts, professional look
    - If save_path is not None, save as interactive HTML and PNG (for reports).

    Args:
        df: DataFrame with DatetimeIndex, gold_col and factor_col.
        gold_col: Column name for gold price.
        factor_col: Column name for factor.
        factor_label: Label for right Y-axis.
        save_path: Path to save HTML (PNG saved alongside). If None, do not save.

    Returns:
        plotly.graph_objects.Figure
    """
    valid = df[[gold_col, factor_col]].dropna()
    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

    fig = go.Figure()

    # Left axis: gold price (log scale)
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid[gold_col],
            name="Gold Price",
            line=dict(color="#D4AF37", width=2),
            yaxis="y",
        )
    )

    # Right axis: factor
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid[factor_col],
            name=factor_label,
            line=dict(color="#1f77b4", width=2),
            yaxis="y2",
        )
    )

    # Vertical lines for key events (use add_shape - add_vline has issues with date strings)
    for event_date, event_label in config.KEY_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if valid.index.min() <= ts <= valid.index.max():
            x_val = ts.timestamp() * 1000  # Plotly uses milliseconds since epoch
            fig.add_shape(
                type="line",
                x0=x_val,
                x1=x_val,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="lightgray", width=1, dash="dash"),
            )
            fig.add_annotation(
                x=x_val,
                y=1,
                xref="x",
                yref="paper",
                text=event_label,
                showarrow=False,
                yanchor="bottom",
                font=dict(size=10),
            )

    fig.update_layout(
        title=dict(text=f"Gold Price vs {factor_label}", font=dict(size=16)),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=80, t=80, b=60),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Gold Price (log scale)",
            type="log",
            side="left",
            showgrid=True,
            gridcolor="lightgray",
            tickformat=",.0f",
        ),
        yaxis2=dict(
            title=factor_label,
            side="right",
            overlaying="y",
            showgrid=False,
            tickformat=".2f",
        ),
    )

    if save_path is not None:
        fig.write_html(save_path)
        fig.write_image(
            save_path.replace(".html", ".png"),
            width=1200,
            height=600,
            scale=2,
        )

    return fig


def plot_gold_nominal_vs_real(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Plot nominal and real gold price on the same chart.

    - Left Y-axis, log scale
    - Gold/yellow line: nominal gold price
    - Red/dark line: real (CPI-adjusted) gold price
    - Add key event vertical lines (GFC, Taper Tantrum, COVID, Russia-Ukraine)
    - Title: "Gold Price: Nominal vs Real (CPI-Adjusted)"
    - Save as both .html and .png if save_path provided.

    Args:
        df: DataFrame with gold_price and gold_price_real columns.
        save_path: Path to save HTML (PNG saved alongside). If None, do not save.

    Returns:
        plotly.graph_objects.Figure
    """
    required = {"gold_price", "gold_price_real"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing gold_price or gold_price_real",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
        )
        return fig

    valid = df[["gold_price", "gold_price_real"]].dropna()
    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["gold_price"],
            name="Nominal",
            line=dict(color="#D4AF37", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["gold_price_real"],
            name="Real (CPI-Adjusted)",
            line=dict(color="#8B0000", width=2),
        )
    )

    # Vertical lines for key events
    for event_date, event_label in config.KEY_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if valid.index.min() <= ts <= valid.index.max():
            x_val = ts.timestamp() * 1000
            fig.add_shape(
                type="line",
                x0=x_val,
                x1=x_val,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="lightgray", width=1, dash="dash"),
            )
            fig.add_annotation(
                x=x_val,
                y=1,
                xref="x",
                yref="paper",
                text=event_label,
                showarrow=False,
                yanchor="bottom",
                font=dict(size=10),
            )

    fig.update_layout(
        title=dict(text="Gold Price: Nominal vs Real (CPI-Adjusted)", font=dict(size=16)),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=60, t=80, b=60),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Gold Price (log scale)",
            type="log",
            showgrid=True,
            gridcolor="lightgray",
            tickformat=",.0f",
        ),
    )

    if save_path is not None:
        fig.write_html(save_path)
        fig.write_image(
            save_path.replace(".html", ".png"),
            width=1200,
            height=600,
            scale=2,
        )

    return fig


def plot_real_gold_index(
    save_path: Optional[str] = None,
) -> go.Figure:
    """Fetch long-term data and plot real gold price index (1971 = 100).

    - Single Y-axis, log scale
    - real_gold_index as main line (gold/yellow)
    - Horizontal dashed line at y=100 "Inflation Parity"
    - Above 100 = gold outperformed inflation, below = underperformed
    - Key event vertical lines (Nixon Shock, Gold Peak/Bottom, GFC, COVID, etc.)
    - Save as both .html and .png if save_path provided.

    Args:
        save_path: Path to save HTML (PNG saved alongside). If None, do not save.

    Returns:
        plotly.graph_objects.Figure
    """
    df = fetch_long_term_real_gold()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["real_gold_index"])
    valid = df[["real_gold_index"]]

    print(f"real_gold_index min: {df['real_gold_index'].min()}")
    print(f"real_gold_index max: {df['real_gold_index'].max()}")
    print(f"inf count: {np.isinf(df['real_gold_index']).sum()}")
    print(f"NaN count: {df['real_gold_index'].isna().sum()}")

    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

    fig = go.Figure()

    # Main line: real gold index
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["real_gold_index"],
            name="Real Gold Index",
            line=dict(color="#D4AF37", width=2),
        )
    )

    # Horizontal line at 100 (Inflation Parity)
    fig.add_hline(
        y=100,
        line=dict(color="gray", width=1, dash="dash"),
        annotation_text="Inflation Parity",
        annotation_position="right",
    )

    # Vertical lines for key events with text labels
    event_annotations = []
    for event_date, event_label in config.LONG_TERM_KEY_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if valid.index.min() <= ts <= valid.index.max():
            date_str = ts.strftime("%Y-%m-%d")
            x_val = ts.timestamp() * 1000
            fig.add_shape(
                type="line",
                x0=x_val,
                x1=x_val,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="lightgray", width=1, dash="dash"),
            )
            event_annotations.append(
                dict(
                    x=date_str,
                    y=1.05,
                    xref="x",
                    yref="paper",
                    text=event_label,
                    showarrow=False,
                    textangle=-45,
                    font=dict(size=10, color="grey"),
                )
            )

    all_annotations = event_annotations + [
        dict(
            text="Above 100 = outperforming inflation | Below 100 = underperforming",
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.12,
            xanchor="center",
            yanchor="top",
            showarrow=False,
            font=dict(size=11, color="gray"),
        ),
    ]

    fig.update_layout(
        title=dict(
            text="Real Gold Price Index (1971 = 100, CPI-Adjusted to Today's Dollars)",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=60, t=100, b=60),
        hovermode="x unified",
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Index (log scale)",
            type="log",
            showgrid=True,
            gridcolor="lightgray",
            tickformat=",.0f",
        ),
        annotations=all_annotations,
    )

    y_min = df["real_gold_index"].min() * 0.8
    y_max = df["real_gold_index"].max() * 1.2
    fig.update_yaxes(range=[np.log10(y_min), np.log10(y_max)], type="log")

    if save_path is not None:
        base = save_path.rstrip(".html") if save_path.endswith(".html") else save_path
        fig.write_html(base + ".html")
        fig.write_image(
            base + ".png",
            width=1200,
            height=600,
            scale=2,
        )

    return fig


def plot_scatter_with_regression(
    df: pd.DataFrame,
    x_col: str,
    y_col: str = "gold_log_return",
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    subsample_col: Optional[str] = None,
) -> go.Figure:
    """Scatter plot with regression line for factor change vs. gold return.

    - Add regression line with confidence interval
    - Annotate β, R², t-stat on the chart
    - Optionally color points by subsample (if subsample_col is provided)

    Args:
        df: DataFrame with x_col and y_col.
        x_col: Column for x-axis (factor change).
        y_col: Column for y-axis (gold return).
        title: Chart title. If None, auto-generate.
        save_path: Path to save HTML (PNG saved alongside). If None, do not save.
        subsample_col: Optional column for point colors by subsample.

    Returns:
        plotly.graph_objects.Figure
    """
    valid = df[[x_col, y_col]].dropna()
    if subsample_col and subsample_col in df.columns:
        valid = valid.join(df[[subsample_col]], how="inner")
    if valid.empty or len(valid) < 3:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

    x = valid[x_col].values
    y = valid[y_col].values

    # OLS regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value**2
    t_stat = slope / std_err if std_err > 0 else 0
    n = len(x)

    # Confidence interval for regression line (95%)
    x_line = np.linspace(x.min(), x.max(), 100)
    y_pred = slope * x_line + intercept
    se = std_err * np.sqrt(1 / n + (x_line - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    ci = 1.96 * se

    fig = go.Figure()

    # Scatter points
    if subsample_col and subsample_col in valid.columns:
        for subsample_val in valid[subsample_col].dropna().unique():
            mask = valid[subsample_col] == subsample_val
            fig.add_trace(
                go.Scatter(
                    x=valid.loc[mask, x_col],
                    y=valid.loc[mask, y_col],
                    mode="markers",
                    name=str(subsample_val),
                    marker=dict(size=6, opacity=0.7),
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=valid[x_col],
                y=valid[y_col],
                mode="markers",
                name="Data",
                marker=dict(size=6, color="#1f77b4", opacity=0.6),
            )
        )

    # Regression line
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_pred,
            mode="lines",
            name="Regression",
            line=dict(color="#D4AF37", width=2, dash="solid"),
        )
    )

    # Confidence interval
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_line, x_line[::-1]]),
            y=np.concatenate([y_pred + ci, (y_pred - ci)[::-1]]),
            fill="toself",
            fillcolor="rgba(212, 175, 55, 0.2)",
            line=dict(color="rgba(255,255,255,0)"),
            showlegend=False,
        )
    )

    # Annotation with β, R², t-stat
    annot_text = f"β = {slope:.4f}<br>R² = {r_squared:.4f}<br>t-stat = {t_stat:.2f}<br>n = {n}"
    fig.add_annotation(
        text=annot_text,
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.98,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="lightgray",
        borderwidth=1,
        font=dict(size=11, family="monospace"),
    )

    chart_title = title or f"{y_col} vs {x_col}"
    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=16)),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=60, t=80, b=60),
        hovermode="closest",
        xaxis=dict(title=x_col, showgrid=True, gridcolor="lightgray", zeroline=True, zerolinecolor="gray"),
        yaxis=dict(title=y_col, showgrid=True, gridcolor="lightgray", zeroline=True, zerolinecolor="gray"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    if save_path is not None:
        fig.write_html(save_path)
        fig.write_image(
            save_path.replace(".html", ".png"),
            width=1200,
            height=600,
            scale=2,
        )

    return fig


def _zscore_series(s: pd.Series) -> pd.Series:
    """Z-score using sample mean and std (ddof=0); constant series -> zeros."""
    x = s.astype(float)
    std = float(x.std(ddof=0))
    if std == 0 or np.isnan(std):
        return pd.Series(0.0, index=x.index)
    return (x - x.mean()) / std


def plot_real_yield_vs_gold_real_return(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Dual-axis time series: monthly gold real log return vs monthly TIPS yield change.

    Includes ``updatemenus`` buttons: **Auto** (raw units, independent axis autoscale)
    and **Sync** (both series as z-scores on a common numeric range). Both y-axes use
    ``fixedrange=False`` so users can zoom each axis independently (e.g. scroll on the
    left or right side of the plot area).

    Args:
        df: DataFrame with ``gold_real_log_return`` and ``tips_change``.
        save_path: Base path without extension for HTML/PNG. If None, do not save.

    Returns:
        plotly.graph_objects.Figure
    """
    required = {"gold_real_log_return", "tips_change"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing gold_real_log_return or tips_change",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df[["gold_real_log_return", "tips_change"]].dropna()
    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
        )
        return fig

    g = valid["gold_real_log_return"]
    t = valid["tips_change"]
    zg = _zscore_series(g)
    zt = _zscore_series(t)
    z_combined = np.concatenate([zg.to_numpy(dtype=float), zt.to_numpy(dtype=float)])
    z_lo = float(np.nanmin(z_combined))
    z_hi = float(np.nanmax(z_combined))
    z_span = z_hi - z_lo
    z_pad = z_span * 0.05 if z_span > 0 else 1.0
    sync_range = [z_lo - z_pad, z_hi + z_pad]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=g,
            name="Gold real log return",
            line=dict(color="#D4AF37", width=2),
            yaxis="y",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=t,
            name="10Y TIPS yield change (Δ p.p.)",
            line=dict(color="#1f77b4", width=2),
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=zg,
            name="Gold (z-score)",
            line=dict(color="#D4AF37", width=2),
            yaxis="y",
            visible=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=zt,
            name="TIPS Δ (z-score)",
            line=dict(color="#1f77b4", width=2),
            yaxis="y2",
            visible=False,
        )
    )

    for event_date, event_label in config.KEY_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if valid.index.min() <= ts <= valid.index.max():
            x_val = ts.timestamp() * 1000
            fig.add_shape(
                type="line",
                x0=x_val,
                x1=x_val,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="lightgray", width=1, dash="dash"),
            )
            fig.add_annotation(
                x=x_val,
                y=1,
                xref="x",
                yref="paper",
                text=event_label,
                showarrow=False,
                yanchor="bottom",
                font=dict(size=10),
            )

    _y_common = dict(
        fixedrange=False,
        showgrid=True,
        gridcolor="lightgray",
        zeroline=True,
        zerolinecolor="gray",
    )
    _y2_extra = dict(
        overlaying="y",
        side="right",
        showgrid=False,
        zeroline=True,
        zerolinecolor="lightgray",
    )

    fig.update_layout(
        title=dict(
            text="Gold Real Return vs 10Y Real Yield Change (Monthly)",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=80, t=100, b=60),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Gold real log return (monthly)",
            side="left",
            tickformat=".4f",
            **_y_common,
        ),
        yaxis2=dict(
            title="10Y TIPS yield change (p.p.)",
            tickformat=".3f",
            fixedrange=False,
            **_y2_extra,
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                active=0,
                x=0.0,
                y=1.14,
                xanchor="left",
                yanchor="bottom",
                showactive=True,
                pad=dict(r=10, t=8),
                buttons=[
                    dict(
                        label="Auto",
                        method="update",
                        args=[
                            {"visible": [True, True, False, False]},
                            {
                                "yaxis": {
                                    "autorange": True,
                                    "title": "Gold real log return (monthly)",
                                    "tickformat": ".4f",
                                    "fixedrange": False,
                                    "showgrid": True,
                                    "gridcolor": "lightgray",
                                    "zeroline": True,
                                    "zerolinecolor": "gray",
                                },
                                "yaxis2": {
                                    "autorange": True,
                                    "title": "10Y TIPS yield change (p.p.)",
                                    "tickformat": ".3f",
                                    "fixedrange": False,
                                    "overlaying": "y",
                                    "side": "right",
                                    "showgrid": False,
                                    "zeroline": True,
                                    "zerolinecolor": "lightgray",
                                },
                            },
                        ],
                    ),
                    dict(
                        label="Sync",
                        method="update",
                        args=[
                            {"visible": [False, False, True, True]},
                            {
                                "yaxis": {
                                    "autorange": False,
                                    "range": list(sync_range),
                                    "title": "Gold (z-score)",
                                    "tickformat": ".2f",
                                    "fixedrange": False,
                                    "showgrid": True,
                                    "gridcolor": "lightgray",
                                    "zeroline": True,
                                    "zerolinecolor": "gray",
                                },
                                "yaxis2": {
                                    "autorange": False,
                                    "range": list(sync_range),
                                    "title": "TIPS Δ (z-score)",
                                    "tickformat": ".2f",
                                    "fixedrange": False,
                                    "overlaying": "y",
                                    "side": "right",
                                    "showgrid": False,
                                    "zeroline": True,
                                    "zerolinecolor": "lightgray",
                                },
                            },
                        ],
                    ),
                ],
            )
        ],
    )

    fig.update_yaxes(fixedrange=False)

    if save_path is not None:
        base = save_path.rstrip(".html") if save_path.endswith(".html") else save_path
        fig.write_html(base + ".html")
        fig.write_image(base + ".png", width=1200, height=600, scale=2)

    return fig


def export_real_yield_interactive(df: pd.DataFrame, save_path: str | Path) -> Path:
    """Simple dual-axis time series chart using plotly, same as other charts.

    - Left Y-axis: gold_real_log_return (gold/yellow line)
    - Right Y-axis: tips_change (blue line)
    - Key event vertical lines (GFC, Taper Tantrum, COVID, Russia-Ukraine)
    - Title: "Gold Real Return vs 10Y TIPS Monthly Change"
    - White background, clean fonts
    - Save as .html and .png
    - No custom sliders, no D3, no subplots — just a standard plotly chart

    Args:
        df: Monthly dataset with ``gold_real_log_return`` and ``tips_change``.
        save_path: Base path for outputs; ``.html`` / ``.png`` are written next to this stem.

    Returns:
        Path to the written ``.html`` file.

    Raises:
        ValueError: If required columns are missing or no valid rows exist.
    """
    required = {"gold_real_log_return", "tips_change"}
    if required - set(df.columns):
        raise ValueError(
            f"df must contain columns {required}, missing {required - set(df.columns)}"
        )
    valid = df[list(required)].dropna()
    if valid.empty:
        raise ValueError("No rows after dropping NaN in gold_real_log_return / tips_change")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["gold_real_log_return"],
            name="Gold real log return",
            line=dict(color="#D4AF37", width=2),
            yaxis="y",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["tips_change"],
            name="10Y TIPS change (Δ p.p.)",
            line=dict(color="#1f77b4", width=2),
            yaxis="y2",
        )
    )

    for event_date, event_label in config.KEY_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if valid.index.min() <= ts <= valid.index.max():
            x_val = ts.timestamp() * 1000
            fig.add_shape(
                type="line",
                x0=x_val,
                x1=x_val,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="lightgray", width=1, dash="dash"),
            )
            fig.add_annotation(
                x=x_val,
                y=1,
                xref="x",
                yref="paper",
                text=event_label,
                showarrow=False,
                yanchor="bottom",
                font=dict(size=10),
            )

    fig.update_layout(
        title=dict(
            text="Gold Real Return vs 10Y TIPS Monthly Change",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=80, t=80, b=60),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Gold real log return",
            side="left",
            showgrid=True,
            gridcolor="lightgray",
            tickformat=".4f",
            zeroline=True,
            zerolinecolor="gray",
        ),
        yaxis2=dict(
            title="10Y TIPS yield change (p.p.)",
            side="right",
            overlaying="y",
            showgrid=False,
            tickformat=".3f",
            zeroline=True,
            zerolinecolor="lightgray",
        ),
    )

    base = Path(save_path)
    stem = base.with_suffix("") if base.suffix.lower() == ".html" else base
    stem.parent.mkdir(parents=True, exist_ok=True)
    html_path = stem.with_suffix(".html")
    png_path = stem.with_suffix(".png")
    fig.write_html(str(html_path))
    fig.write_image(str(png_path), width=1200, height=600, scale=2)
    return html_path


def _write_plotly_html_png(
    fig: go.Figure,
    save_path: Optional[str],
    width: int = 1200,
    height: int = 600,
) -> None:
    """Write interactive HTML and static PNG next to the same stem."""
    if save_path is None:
        return
    p = Path(save_path)
    if p.suffix.lower() != ".html":
        p = p.with_suffix(".html")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(p))
    fig.write_image(str(p.with_suffix(".png")), width=width, height=height, scale=2)


def _load_combined_gold_price_longterm(
    macrotrends_path: str | Path | None = None,
    yf_parquet_path: str | Path | None = None,
) -> Optional[pd.DataFrame]:
    """Macrotrends before 2000-08 + yfinance parquet from 2000-08; month-end UTC index."""
    mt_path = Path(macrotrends_path or (config.PROJECT_ROOT / config.GOLD_PRICE_MACROTRENDS_PATH))
    yf_path = Path(yf_parquet_path or (config.DATA_CACHE_DIR / "yf_GC=F_longterm.parquet"))
    if not mt_path.exists():
        logger.error("Macrotrends gold file not found: %s", mt_path)
        return None
    if not yf_path.exists():
        logger.error("yfinance long-term parquet not found: %s", yf_path)
        return None

    df_raw = pd.read_csv(mt_path)
    if df_raw.empty or "Date" not in df_raw.columns or "Value" not in df_raw.columns:
        logger.error("Macrotrends CSV missing Date/Value: %s", mt_path)
        return None

    df_raw["Date"] = pd.to_datetime(df_raw["Date"], format="%m/%d/%Y", errors="coerce")
    df_raw = df_raw.dropna(subset=["Date"])
    df_macro = df_raw.set_index("Date")[["Value"]].rename(columns={"Value": "gold_price"})
    df_macro["gold_price"] = pd.to_numeric(df_macro["gold_price"], errors="coerce")
    df_macro = df_macro.dropna()
    df_macro = df_macro.resample("ME").last().dropna()
    if df_macro.index.tz is None:
        df_macro.index = df_macro.index.tz_localize("UTC", ambiguous="infer")
    else:
        df_macro.index = df_macro.index.tz_convert("UTC")

    df_yf = pd.read_parquet(yf_path)
    if df_yf.empty:
        logger.error("Empty yfinance parquet: %s", yf_path)
        return None
    if "gold_price" in df_yf.columns:
        df_yf = df_yf[["gold_price"]].copy()
    else:
        c0 = df_yf.columns[0]
        df_yf = df_yf[[c0]].rename(columns={c0: "gold_price"})
    df_yf["gold_price"] = pd.to_numeric(df_yf["gold_price"], errors="coerce")
    df_yf = df_yf.dropna(subset=["gold_price"])
    df_yf.index = pd.to_datetime(df_yf.index, utc=True)
    df_yf = df_yf.resample("ME").last().dropna()

    cut = pd.Timestamp("2000-08-01", tz="UTC")
    macro_before = df_macro[df_macro.index < cut]
    combined = pd.concat([macro_before, df_yf], axis=0).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined


def plot_gold_longterm(
    save_path: str | Path | None = None,
    macrotrends_path: str | Path | None = None,
    yf_parquet_path: str | Path | None = None,
) -> go.Figure:
    """Line chart of nominal gold (USD/oz): Macrotrends history + yfinance from 2000-08.

    Macrotrends monthly series is used before 2000-08-01; ``yf_GC=F_longterm.parquet``
    (month-end futures) is the primary source from 2000-08 onward.

    Args:
        save_path: Stem or ``.html`` path under ``outputs/charts/`` (HTML + PNG).
        macrotrends_path: CSV path (default: ``config.GOLD_PRICE_MACROTRENDS_PATH``).
        yf_parquet_path: Parquet path (default: ``data_cache/yf_GC=F_longterm.parquet``).

    Returns:
        Plotly figure (empty with annotation if inputs are missing).
        On success, also writes the log-return chart via :func:`plot_gold_longterm_return`
        and GMM outputs via :func:`run_gold_gmm_clustering`.
    """
    out_stem = (
        Path(save_path)
        if save_path is not None
        else (config.CHART_OUTPUT_DIR / "gold_price_longterm")
    )

    fig = go.Figure()
    combined = _load_combined_gold_price_longterm(macrotrends_path, yf_parquet_path)
    if combined is None or combined.empty:
        fig.add_annotation(
            text="Could not load combined gold price (Macrotrends + yfinance parquet).",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        _write_plotly_html_png(fig, str(out_stem), height=500)
        return fig

    fig.add_trace(
        go.Scatter(
            x=combined.index,
            y=combined["gold_price"],
            mode="lines",
            name="Gold (USD/oz)",
            line=dict(color="#D4AF37", width=2),
        )
    )
    fig.add_shape(
        type="line",
        x0="1971-08-01",
        x1="1971-08-01",
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(dash="dash", color="grey", width=1.5),
    )
    fig.add_annotation(
        x="1971-08-01",
        y=1,
        xref="x",
        yref="paper",
        text="Nixon Shock",
        showarrow=False,
        yanchor="bottom",
    )
    fig.add_shape(
        type="line",
        x0="2000-08-01",
        x1="2000-08-01",
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(dash="dash", color="grey", width=1.5),
    )
    fig.add_annotation(
        x="2000-08-01",
        y=1,
        xref="x",
        yref="paper",
        text="yfinance data starts",
        showarrow=False,
        yanchor="bottom",
    )
    fig.update_layout(
        title=dict(text="Gold Price 1915-Present (USD/oz)", font=dict(size=16)),
        template="plotly_white",
        xaxis=dict(title="Date"),
        yaxis=dict(title="USD/oz"),
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        margin=dict(l=60, r=40, t=80, b=60),
        showlegend=False,
        height=640,
    )
    _write_plotly_html_png(fig, str(out_stem), width=1200, height=640)
    plot_gold_longterm_return(
        save_path=config.CHART_OUTPUT_DIR / "gold_return_longterm",
        macrotrends_path=macrotrends_path,
        yf_parquet_path=yf_parquet_path,
    )
    run_gold_gmm_clustering(
        macrotrends_path=macrotrends_path,
        yf_parquet_path=yf_parquet_path,
        output_dir=config.CHART_OUTPUT_DIR / "gmm",
    )
    return fig


def plot_gold_longterm_return(
    save_path: str | Path | None = None,
    macrotrends_path: str | Path | None = None,
    yf_parquet_path: str | Path | None = None,
) -> go.Figure:
    """Bar chart of monthly gold log returns from the same combined series as price chart.

    Green bars for positive months, red for negative; horizontal line at zero.

    Args:
        save_path: Stem or ``.html`` path (default: ``outputs/charts/gold_return_longterm``).
        macrotrends_path: CSV path (default: ``config.GOLD_PRICE_MACROTRENDS_PATH``).
        yf_parquet_path: Parquet path (default: ``data_cache/yf_GC=F_longterm.parquet``).

    Returns:
        Plotly figure.
    """
    out_stem = (
        Path(save_path)
        if save_path is not None
        else (config.CHART_OUTPUT_DIR / "gold_return_longterm")
    )
    fig = go.Figure()
    combined = _load_combined_gold_price_longterm(macrotrends_path, yf_parquet_path)
    if combined is None or combined.empty:
        fig.add_annotation(
            text="Could not load combined gold price (Macrotrends + yfinance parquet).",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        _write_plotly_html_png(fig, str(out_stem), height=500)
        return fig

    gold_log_return = np.log(
        combined["gold_price"] / combined["gold_price"].shift(1)
    ).dropna()
    if gold_log_return.empty:
        fig.add_annotation(
            text="No gold log returns computed",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        _write_plotly_html_png(fig, str(out_stem), height=500)
        return fig

    colors = ["#2ca02c" if float(v) >= 0 else "#d62728" for v in gold_log_return.values]
    fig.add_trace(
        go.Bar(
            x=gold_log_return.index,
            y=gold_log_return.values,
            marker=dict(color=colors),
            showlegend=False,
        )
    )
    fig.add_hline(y=0, line_width=1, line_color="black")
    fig.update_layout(
        title=dict(text="Gold Monthly Log Return 1915-Present", font=dict(size=16)),
        template="plotly_white",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Log return"),
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        margin=dict(l=60, r=40, t=80, b=60),
        showlegend=False,
        height=640,
    )
    _write_plotly_html_png(fig, str(out_stem), width=1200, height=640)
    return fig


def run_gold_gmm_clustering(
    macrotrends_path: str | Path | None = None,
    yf_parquet_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit 3-component GMM on post-1971 gold monthly log returns; save charts under ``gmm/``.

    Uses :func:`_load_combined_gold_price_longterm`. Clusters ordered by mean return:
    Bear (lowest), Neutral, Bull (highest).

    Args:
        macrotrends_path: CSV path for Macrotrends gold.
        yf_parquet_path: Parquet path for yfinance long series.
        output_dir: Directory for ``gmm_*.html`` (default: ``outputs/charts/gmm``).

    Returns:
        Dict with ``gmm`` (fitted model or ``None``), ``gold_log_return`` series,
        ``regime`` labels, and ``cluster_probs`` array.
    """
    out_dir = Path(output_dir or (config.CHART_OUTPUT_DIR / "gmm"))
    out_dir.mkdir(parents=True, exist_ok=True)
    empty: dict[str, Any] = {
        "gmm": None,
        "gold_log_return": pd.Series(dtype=float),
        "regime": np.array([]),
        "cluster_probs": np.empty((0, 3)),
    }

    combined = _load_combined_gold_price_longterm(macrotrends_path, yf_parquet_path)
    if combined is None or combined.empty:
        logger.warning("run_gold_gmm_clustering: no combined gold price")
        return empty

    gl = np.log(combined["gold_price"] / combined["gold_price"].shift(1)).dropna()
    start = pd.Timestamp("1971-08-01", tz="UTC")
    gl = gl[gl.index >= start]
    if len(gl) < 30:
        logger.warning(
            "run_gold_gmm_clustering: insufficient observations (%s)", len(gl)
        )
        return empty

    X = gl.values.reshape(-1, 1)
    gmm = GaussianMixture(n_components=3, random_state=42)
    gmm.fit(X)

    order = np.argsort(gmm.means_.ravel())
    comp_bear, comp_neu, comp_bull = int(order[0]), int(order[1]), int(order[2])
    comp_to_regime: dict[int, str] = {
        comp_bear: "Bear",
        comp_neu: "Neutral",
        comp_bull: "Bull",
    }
    regime_colors = {"Bear": "#d62728", "Neutral": "#7f7f7f", "Bull": "#2ca02c"}

    raw_labels = gmm.predict(X)
    proba = gmm.predict_proba(X)
    regime_str = np.array([comp_to_regime[int(c)] for c in raw_labels])
    vals = gl.values.astype(float)

    gmm_assign = pd.DataFrame(
        {
            "date": gl.index,
            "gold_log_return": gl.values.astype(float),
            "cluster_id": raw_labels.astype(int),
            "cluster_label": regime_str,
        }
    )
    gmm_assign["date"] = gmm_assign["date"].map(
        lambda x: x.isoformat() if hasattr(x, "isoformat") else str(x)
    )
    gmm_assign_path = out_dir / "gmm_assignments.csv"
    gmm_assign.to_csv(gmm_assign_path, index=False)
    logger.info("Wrote %s", gmm_assign_path)

    # --- 1. Return distribution: histogram + component PDFs
    fig_h = go.Figure()
    for regime in ("Bear", "Neutral", "Bull"):
        mask = regime_str == regime
        if not mask.any():
            continue
        fig_h.add_trace(
            go.Histogram(
                x=vals[mask],
                name=regime,
                marker_color=regime_colors[regime],
                opacity=0.55,
                histnorm="probability density",
                nbinsx=70,
                bingroup="gmm_bins",
            )
        )
    x_grid = np.linspace(float(vals.min()), float(vals.max()), 400)
    for k in range(3):
        mu = float(gmm.means_[k, 0])
        var = float(gmm.covariances_[k, 0, 0])
        sig = max(np.sqrt(max(var, 1e-16)), 1e-12)
        y_pdf = norm.pdf(x_grid, mu, sig)
        rn = comp_to_regime[k]
        fig_h.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_pdf,
                mode="lines",
                name=f"{rn} (Gaussian)",
                line=dict(color=regime_colors[rn], width=2),
            )
        )
    fig_h.update_layout(
        title=dict(
            text=(
                "Gold Monthly Log Return Distribution - GMM Clusters"
                "<br><sup style='font-size:11px'>"
                "Gaussian curves shown unweighted for visibility"
                "</sup>"
            ),
            font=dict(size=15),
        ),
        template="plotly_white",
        barmode="overlay",
        xaxis=dict(title="Monthly log return"),
        yaxis=dict(title="Density"),
        font=dict(family="Open Sans, sans-serif", size=11),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=100, b=60),
        height=640,
    )
    _write_plotly_html_png(fig_h, str(out_dir / "gmm_return_distribution"), width=1200, height=640)

    # --- 2. Time series of returns colored by regime
    bar_colors = [regime_colors[r] for r in regime_str]
    fig_t = go.Figure(
        data=[
            go.Bar(
                x=gl.index,
                y=gl.values,
                marker_color=bar_colors,
                showlegend=False,
            )
        ]
    )
    fig_t.update_layout(
        title=dict(
            text="Gold Monthly Log Return - GMM Regime Classification",
            font=dict(size=15),
        ),
        template="plotly_white",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Log return"),
        font=dict(family="Open Sans, sans-serif", size=11),
        margin=dict(l=60, r=40, t=80, b=60),
        height=640,
    )
    _write_plotly_html_png(fig_t, str(out_dir / "gmm_time_series"), width=1200, height=640)

    # --- 2b. Regime calendar (fixed decade rows: 10 years = 120 months each)
    calendar_colors = {"Bear": "#6A0DAD", "Neutral": "#CFB53B", "Bull": "#1E90FF"}
    pct_regime = {r: 100.0 * (regime_str == r).mean() for r in ("Bear", "Neutral", "Bull")}
    calendar_decade_starts = (1971, 1981, 1991, 2001, 2011, 2021)
    n_cal_months = 120  # 10 years × 12 months
    n_dec = len(calendar_decade_starts)
    row_heights_cal = [1] * n_dec
    fig_cal = make_subplots(
        rows=n_dec,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.03,
        row_heights=row_heights_cal,
        subplot_titles=None,
    )

    legend_shown = {r: False for r in ("Bear", "Neutral", "Bull")}
    for row_i, decade_start in enumerate(calendar_decade_starts, start=1):
        ts_dec_start = pd.Timestamp(year=decade_start, month=1, day=1, tz="UTC")
        ts_dec_end = pd.Timestamp(year=decade_start + 10, month=1, day=1, tz="UTC")
        m = (gl.index >= ts_dec_start) & (gl.index < ts_dec_end)
        if np.any(m):
            sub_reg = regime_str[m]
            sub_idx = gl.index[m]
            months_in_decade = (sub_idx.year - decade_start) * 12 + (
                sub_idx.month - 1
            )
            months_in_decade = np.asarray(months_in_decade, dtype=int)
            valid = (months_in_decade >= 0) & (months_in_decade < n_cal_months)
            if np.any(valid):
                sub_reg = sub_reg[valid]
                sub_idx = sub_idx[valid]
                months_in_decade = months_in_decade[valid]
                # Month centers on a continuous year scale: full row spans
                # [decade_start, decade_start + 10).
                x_year = decade_start + (months_in_decade.astype(float) + 0.5) / 12.0
                bar_width_years = 1.0 / 12.0
                for regime in ("Bear", "Neutral", "Bull"):
                    reg_mask = sub_reg == regime
                    if not np.any(reg_mask):
                        continue
                    color = calendar_colors[regime]
                    show_leg = not legend_shown[regime]
                    if show_leg:
                        legend_shown[regime] = True
                    xi = x_year[reg_mask]
                    fig_cal.add_trace(
                        go.Bar(
                            x=xi,
                            y=np.ones(int(np.sum(reg_mask))),
                            marker=dict(color=color, opacity=1),
                            width=bar_width_years,
                            name=f"{regime} ({pct_regime[regime]:.1f}%)",
                            showlegend=show_leg,
                            legendgroup=regime,
                            hovertemplate="%{customdata}<extra></extra>",
                            customdata=[
                                f"{ts.strftime('%Y-%m')}: {regime}"
                                for ts in sub_idx[reg_mask]
                            ],
                        ),
                        row=row_i,
                        col=1,
                    )

        x0 = float(decade_start)
        x1 = float(decade_start + 10)
        tick_years = [decade_start + k for k in range(10)]
        fig_cal.update_xaxes(
            range=[x0, x1],
            tickmode="array",
            tickvals=tick_years,
            ticktext=[str(y) for y in tick_years],
            row=row_i,
            col=1,
        )
        if row_i == n_dec:
            fig_cal.update_xaxes(title_text="Year", row=row_i, col=1)
        fig_cal.update_yaxes(
            showticklabels=False,
            range=[0, 1],
            fixedrange=True,
            row=row_i,
            col=1,
        )

    cal_height = 600
    fig_cal.update_layout(
        title=dict(
            text="Gold Return Regime Classification (GMM)",
            font=dict(size=15),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=10),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.12,
            x=0.5,
            xanchor="center",
        ),
        margin=dict(l=50, r=40, t=90, b=130),
        height=cal_height,
        barmode="overlay",
    )
    _write_plotly_html_png(
        fig_cal, str(out_dir / "gmm_regime_calendar"), width=1200, height=cal_height
    )

    # --- 3. Cluster statistics table
    n_tot = len(gl)
    stat_rows: list[dict[str, str]] = []
    for regime in ("Bear", "Neutral", "Bull"):
        sub = gl[regime_str == regime]
        if len(sub) == 0:
            stat_rows.append(
                {
                    "Cluster": regime,
                    "N": "0",
                    "Mean": "—",
                    "Std": "—",
                    "Min": "—",
                    "Max": "—",
                    "% of sample": "0%",
                }
            )
            continue
        stat_rows.append(
            {
                "Cluster": regime,
                "N": str(len(sub)),
                "Mean": _fmt_cell(float(sub.mean()), 6),
                "Std": _fmt_cell(float(sub.std(ddof=1)), 6),
                "Min": _fmt_cell(float(sub.min()), 6),
                "Max": _fmt_cell(float(sub.max()), 6),
                "% of sample": f"{100.0 * len(sub) / n_tot:.2f}%",
            }
        )
    stats_df = pd.DataFrame(stat_rows)
    _save_styled_plotly_table(
        stats_df,
        "GMM cluster summary",
        out_dir / "gmm_cluster_stats",
        height=100 + len(stats_df) * 50,
    )

    # --- 4. Transition matrix (row = t, col = t+1)
    regime_to_code = {"Bear": 0, "Neutral": 1, "Bull": 2}
    codes = np.array([regime_to_code[r] for r in regime_str], dtype=int)
    T = np.zeros((3, 3), dtype=float)
    for t in range(len(codes) - 1):
        T[codes[t], codes[t + 1]] += 1.0
    row_sums = T.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.divide(T, row_sums, out=np.zeros_like(T), where=row_sums > 0)
    labels = ["Bear", "Neutral", "Bull"]
    trans_rows: list[dict[str, str]] = []
    for i, ri in enumerate(labels):
        row = {"Current": ri}
        for j, cj in enumerate(labels):
            row[cj] = _fmt_cell(float(P[i, j]), 4)
        trans_rows.append(row)
    trans_df = pd.DataFrame(trans_rows)
    _save_styled_plotly_table(
        trans_df,
        "GMM regime transition probabilities (row = month t, column = month t+1)",
        out_dir / "gmm_transition_matrix",
        height=100 + len(trans_df) * 50,
    )

    return {
        "gmm": gmm,
        "gold_log_return": gl,
        "regime": regime_str,
        "cluster_probs": proba,
    }


def plot_gold_log_return(
    df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Plot gold monthly log return as a bar chart over time."""
    fig = go.Figure()
    if "gold_log_return" not in df.columns:
        fig.add_annotation(
            text="Missing gold_log_return",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        _write_plotly_html_png(fig, str(save_path))
        return fig

    series = df["gold_log_return"].dropna()
    if series.empty:
        fig.add_annotation(
            text="No gold_log_return data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        _write_plotly_html_png(fig, str(save_path))
        return fig

    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in series]

    fig.add_trace(
        go.Bar(
            x=series.index,
            y=series,
            marker_color=colors,
            name="Gold log return",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="grey", line_width=1)

    fig.update_layout(
        title="Gold Monthly Log Return",
        template="plotly_white",
        hovermode="x unified",
        xaxis=dict(title=""),
        yaxis=dict(title="Log return"),
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    _write_plotly_html_png(fig, str(save_path))
    return fig


def _add_key_event_lines_to_figure(fig: go.Figure, t_min: pd.Timestamp, t_max: pd.Timestamp) -> None:
    """Add dashed vertical lines and top labels for ``config.KEY_EVENTS`` in range."""
    for event_date, event_label in config.KEY_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if t_min <= ts <= t_max:
            x_val = ts.timestamp() * 1000
            fig.add_shape(
                type="line",
                x0=x_val,
                x1=x_val,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="lightgray", width=1, dash="dash"),
            )
            fig.add_annotation(
                x=x_val,
                y=1,
                xref="x",
                yref="paper",
                text=event_label,
                showarrow=False,
                yanchor="bottom",
                font=dict(size=10),
            )


def _correlation_at_lag(s1: pd.Series, s2: pd.Series, k: int) -> tuple[float, int]:
    """Pearson r between ``s1`` and ``s2.shift(-k)`` (aligned overlap); N = pair count."""
    pair = pd.concat([s1, s2.shift(-k)], axis=1).dropna()
    if len(pair) < 3:
        return float("nan"), 0
    a = pair.iloc[:, 0].astype(float)
    b = pair.iloc[:, 1].astype(float)
    r, _ = stats.pearsonr(a, b)
    return float(r), int(len(pair))


def plot_gold_tips_levels(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Figure 1a: Gold price vs 10Y TIPS (levels) on dual axes with full-sample Pearson r.

    Left Y-axis: gold price (log). Right Y-axis: TIPS in normal direction (low at
    bottom, high at top). Key events and correlation annotation. Saves HTML and PNG
    when ``save_path`` is set.
    """
    required = {"gold_price", "tips_10y"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing gold_price or tips_10y",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df[list(required)].dropna()
    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
        )
        return fig

    r_p, p_p = stats.pearsonr(
        valid["gold_price"].astype(float), valid["tips_10y"].astype(float)
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["gold_price"],
            name="Gold price",
            line=dict(color="#D4AF37", width=2),
            yaxis="y",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["tips_10y"],
            name="10Y TIPS real yield",
            line=dict(color="#1f77b4", width=2),
            yaxis="y2",
        )
    )

    _add_key_event_lines_to_figure(fig, valid.index.min(), valid.index.max())

    fig.add_annotation(
        x=0.02,
        y=0.98,
        xref="paper",
        yref="paper",
        text=f"Pearson r = {r_p:.3f} (p = {p_p:.4g})",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="lightgray",
        borderwidth=1,
        font=dict(size=11, family="monospace"),
    )

    fig.update_layout(
        title=dict(
            text="Gold Price vs 10Y Real Yield (Levels)",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=80, t=80, b=60),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Gold price (log scale)",
            type="log",
            side="left",
            showgrid=True,
            gridcolor="lightgray",
            tickformat=",.0f",
        ),
        yaxis2=dict(
            title="10Y TIPS real yield (%)",
            side="right",
            overlaying="y",
            showgrid=False,
            tickformat=".2f",
        ),
    )

    _write_plotly_html_png(fig, save_path, height=600)
    return fig


def plot_gold_tips_changes(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Figure 1b: Gold log return vs TIPS change stacked subplots with Pearson r."""
    required = {"gold_log_return", "tips_change"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing gold_log_return or tips_change",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df[list(required)].dropna()
    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
        )
        return fig

    r_p, p_p = stats.pearsonr(
        valid["gold_log_return"].astype(float), valid["tips_change"].astype(float)
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.5, 0.5],
        subplot_titles=("Gold Log Return", "TIPS Yield Change"),
    )

    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["gold_log_return"],
            name="Gold log return",
            line=dict(color="#D4AF37", width=2),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["tips_change"],
            name="TIPS change",
            line=dict(color="#1f77b4", width=2),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    t_min, t_max = valid.index.min(), valid.index.max()
    for event_date, event_label in config.KEY_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if t_min <= ts <= t_max:
            x_val = ts.timestamp() * 1000
            for row in (1, 2):
                fig.add_shape(
                    type="line",
                    x0=x_val,
                    x1=x_val,
                    y0=0,
                    y1=1,
                    yref="y domain",
                    xref="x",
                    line=dict(color="lightgray", width=1, dash="dash"),
                    layer="below",
                    row=row,
                    col=1,
                )
            fig.add_annotation(
                x=x_val,
                xref="x",
                y=1,
                yref="y domain",
                text=event_label,
                showarrow=False,
                yanchor="bottom",
                font=dict(size=10),
                row=1,
                col=1,
            )

    fig.add_annotation(
        x=0.02,
        y=0.98,
        xref="paper",
        yref="paper",
        text=f"Pearson r = {r_p:.3f} (p = {p_p:.4g})",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="lightgray",
        borderwidth=1,
        font=dict(size=11, family="monospace"),
    )

    fig.update_layout(
        height=700,
        title=dict(
            text="Gold Return vs TIPS Change (Monthly)",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=40, t=100, b=60),
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(showgrid=True, gridcolor="lightgray", row=2, col=1)
    fig.update_yaxes(showgrid=True, gridcolor="lightgray", row=1, col=1)
    fig.update_yaxes(showgrid=True, gridcolor="lightgray", row=2, col=1)

    _write_plotly_html_png(fig, save_path, height=700)
    return fig


def plot_rolling_correlation_levels(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Figure 2a: Rolling correlation of gold price vs TIPS (levels)."""
    required = {"gold_price", "tips_10y"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing gold_price or tips_10y",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df[list(required)].dropna()
    if len(valid) < 40:
        fig = go.Figure()
        fig.add_annotation(
            text="Insufficient data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    gp = valid["gold_price"].astype(float)
    ty = valid["tips_10y"].astype(float)
    roll12 = gp.rolling(12).corr(ty)
    roll24 = gp.rolling(24).corr(ty)
    roll36 = gp.rolling(36).corr(ty)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=roll12,
            name="12-month",
            line=dict(color="#9ecae1", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=roll24,
            name="24-month",
            line=dict(color="#3182bd", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=roll36,
            name="36-month",
            line=dict(color="#08519c", width=3.5),
        )
    )

    t_min, t_max = valid.index.min(), valid.index.max()
    if t_max >= pd.Timestamp("2022-01-01", tz="UTC"):
        fig.add_vrect(
            x0=pd.Timestamp("2022-01-01", tz="UTC"),
            x1=t_max,
            fillcolor="rgba(255, 220, 0, 0.18)",
            layer="below",
            line_width=0,
        )

    fig.add_hline(y=0, line_dash="dash", line_color="gray")

    _add_key_event_lines_to_figure(fig, t_min, t_max)

    fig.update_layout(
        title=dict(
            text="Rolling Correlation: Gold Price vs Real Yield (Levels)",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=40, t=80, b=60),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Correlation",
            range=[-1, 1],
            showgrid=True,
            gridcolor="lightgray",
            tickformat=".2f",
        ),
    )

    _write_plotly_html_png(fig, save_path, height=600)
    return fig


def plot_rolling_correlation_changes(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Figure 2b: Rolling correlation of gold log return vs TIPS change."""
    required = {"gold_log_return", "tips_change"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing gold_log_return or tips_change",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df[list(required)].dropna()
    if len(valid) < 40:
        fig = go.Figure()
        fig.add_annotation(
            text="Insufficient data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    gp = valid["gold_log_return"].astype(float)
    ty = valid["tips_change"].astype(float)
    roll12 = gp.rolling(12).corr(ty)
    roll24 = gp.rolling(24).corr(ty)
    roll36 = gp.rolling(36).corr(ty)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=roll12,
            name="12-month",
            line=dict(color="#9ecae1", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=roll24,
            name="24-month",
            line=dict(color="#3182bd", width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=roll36,
            name="36-month",
            line=dict(color="#08519c", width=3.5),
        )
    )

    t_min, t_max = valid.index.min(), valid.index.max()
    if t_max >= pd.Timestamp("2022-01-01", tz="UTC"):
        fig.add_vrect(
            x0=pd.Timestamp("2022-01-01", tz="UTC"),
            x1=t_max,
            fillcolor="rgba(255, 220, 0, 0.18)",
            layer="below",
            line_width=0,
        )

    fig.add_hline(y=0, line_dash="dash", line_color="gray")

    _add_key_event_lines_to_figure(fig, t_min, t_max)

    fig.update_layout(
        title=dict(
            text="Rolling Correlation: Gold Return vs TIPS Change",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=40, t=80, b=60),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Correlation",
            range=[-1, 1],
            showgrid=True,
            gridcolor="lightgray",
            tickformat=".2f",
        ),
    )

    _write_plotly_html_png(fig, save_path, height=600)
    return fig


def plot_cross_correlation_levels(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Figure 3a: Cross-correlation of gold price vs TIPS at lags -6..+6 months."""
    required = {"gold_price", "tips_10y"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing gold_price or tips_10y",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df[list(required)].dropna()
    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
        )
        return fig

    s1 = valid["gold_price"].astype(float)
    s2 = valid["tips_10y"].astype(float)
    lags = list(range(-6, 7))
    rs: list[float] = []
    ns: list[int] = []
    for k in lags:
        r, n = _correlation_at_lag(s1, s2, k)
        rs.append(r)
        ns.append(n)

    positive_ns = [n for n in ns if n > 0]
    n_ref = min(positive_ns) if positive_ns else 0
    ci = 1.96 / np.sqrt(n_ref) if n_ref > 0 else 1.0

    bar_colors: list[str] = []
    for r in rs:
        if np.isnan(r):
            bar_colors.append("#888888")
        elif r < 0:
            bar_colors.append("#1f77b4")
        else:
            bar_colors.append("#d62728")

    fig = go.Figure()
    fig.add_hline(y=ci, line_dash="dash", line_color="gray", line_width=1)
    fig.add_hline(y=-ci, line_dash="dash", line_color="gray", line_width=1)
    fig.add_trace(
        go.Bar(
            x=lags,
            y=rs,
            marker_color=bar_colors,
            name="Correlation",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text="Cross-Correlation: Gold Price vs Real Yield (Levels)",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=40, t=80, b=60),
        xaxis=dict(
            title="Lag (months, negative = TIPS leads)",
            tickmode="linear",
            dtick=1,
            showgrid=True,
            gridcolor="lightgray",
        ),
        yaxis=dict(
            title="Correlation",
            range=[-1, 1],
            showgrid=True,
            gridcolor="lightgray",
            tickformat=".2f",
        ),
    )

    _write_plotly_html_png(fig, save_path, height=600)
    return fig


def plot_cross_correlation_changes(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Figure 3b: Cross-correlation of gold log return vs TIPS change at lags -6..+6."""
    required = {"gold_log_return", "tips_change"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing gold_log_return or tips_change",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df[list(required)].dropna()
    if valid.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
        )
        return fig

    s1 = valid["gold_log_return"].astype(float)
    s2 = valid["tips_change"].astype(float)
    lags = list(range(-6, 7))
    rs: list[float] = []
    ns: list[int] = []
    for k in lags:
        r, n = _correlation_at_lag(s1, s2, k)
        rs.append(r)
        ns.append(n)

    positive_ns = [n for n in ns if n > 0]
    n_ref = min(positive_ns) if positive_ns else 0
    ci = 1.96 / np.sqrt(n_ref) if n_ref > 0 else 1.0

    bar_colors = []
    for r in rs:
        if np.isnan(r):
            bar_colors.append("#888888")
        elif r < 0:
            bar_colors.append("#1f77b4")
        else:
            bar_colors.append("#d62728")

    fig = go.Figure()
    fig.add_hline(y=ci, line_dash="dash", line_color="gray", line_width=1)
    fig.add_hline(y=-ci, line_dash="dash", line_color="gray", line_width=1)
    fig.add_trace(
        go.Bar(
            x=lags,
            y=rs,
            marker_color=bar_colors,
            name="Correlation",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text="Cross-Correlation: Gold Return vs TIPS Change",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=40, t=80, b=60),
        xaxis=dict(
            title="Lag (months, negative = TIPS leads)",
            tickmode="linear",
            dtick=1,
            showgrid=True,
            gridcolor="lightgray",
        ),
        yaxis=dict(
            title="Correlation",
            range=[-1, 1],
            showgrid=True,
            gridcolor="lightgray",
            tickformat=".2f",
        ),
    )

    _write_plotly_html_png(fig, save_path, height=600)
    return fig


def generate_gold_tips_analysis(
    df: pd.DataFrame,
    output_dir: str | Path = "outputs/charts/gold_tips_analysis",
) -> None:
    """Run all gold–TIPS relationship charts and save HTML/PNG under ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plot_gold_tips_levels(df, save_path=str(out / "fig1a_levels"))
    plot_gold_tips_changes(df, save_path=str(out / "fig1b_changes"))
    plot_rolling_correlation_levels(df, save_path=str(out / "fig2a_rolling_corr_levels"))
    plot_rolling_correlation_changes(df, save_path=str(out / "fig2b_rolling_corr_changes"))
    plot_cross_correlation_levels(df, save_path=str(out / "fig3a_cross_corr_levels"))
    plot_cross_correlation_changes(df, save_path=str(out / "fig3b_cross_corr_changes"))


def _real_yield_regime(ts: pd.Timestamp) -> Optional[str]:
    """Label subsample for scatter coloring (2004+ only)."""
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC")
    start = pd.Timestamp("2004-01-01", tz="UTC")
    if t.tzinfo is None:
        start = pd.Timestamp("2004-01-01")
    if t < start:
        return None
    if t.year <= 2012:
        return "2004-2012"
    if t.year <= 2019:
        return "2013-2019"
    return "2020-present"


def plot_real_yield_scatter(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Scatter: monthly TIPS change vs CPI-adjusted gold log return, by regime.

    Args:
        df: DataFrame with ``tips_change`` and ``gold_real_log_return``.
        save_path: Base path without extension for HTML/PNG. If None, do not save.

    Returns:
        plotly.graph_objects.Figure
    """
    required = {"tips_change", "gold_real_log_return"}
    if required - set(df.columns):
        fig = go.Figure()
        fig.add_annotation(
            text="Missing tips_change or gold_real_log_return",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    plot_df = df[list(required)].dropna().copy()
    plot_df["_regime"] = [_real_yield_regime(ix) for ix in plot_df.index]
    plot_df = plot_df.dropna(subset=["_regime"])
    if plot_df.empty or len(plot_df) < 3:
        fig = go.Figure()
        fig.add_annotation(
            text="Insufficient data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    x = plot_df["tips_change"].values
    y = plot_df["gold_real_log_return"].values
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value**2
    t_stat = slope / std_err if std_err > 0 else 0.0
    n = len(x)

    x_line = np.linspace(x.min(), x.max(), 100)
    y_pred = slope * x_line + intercept
    se = std_err * np.sqrt(
        1 / n + (x_line - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)
    )
    ci = 1.96 * se

    regime_colors = {
        "2004-2012": "#1f77b4",
        "2013-2019": "#2ca02c",
        "2020-present": "#d62728",
    }

    fig = go.Figure()
    for regime in ("2004-2012", "2013-2019", "2020-present"):
        sub = plot_df[plot_df["_regime"] == regime]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["tips_change"],
                y=sub["gold_real_log_return"],
                mode="markers",
                name=regime,
                marker=dict(size=7, opacity=0.75, color=regime_colors[regime]),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_pred,
            mode="lines",
            name="OLS",
            line=dict(color="#D4AF37", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_line, x_line[::-1]]),
            y=np.concatenate([y_pred + ci, (y_pred - ci)[::-1]]),
            fill="toself",
            fillcolor="rgba(212, 175, 55, 0.2)",
            line=dict(color="rgba(255,255,255,0)"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    annot_text = (
        f"β = {slope:.4f}<br>R² = {r_squared:.4f}<br>t-stat = {t_stat:.2f}<br>n = {n}"
    )
    fig.add_annotation(
        text=annot_text,
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.98,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="lightgray",
        borderwidth=1,
        font=dict(size=11, family="monospace"),
    )

    fig.update_layout(
        title=dict(
            text="Real Yield Change vs Gold Real Return",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=60, t=80, b=60),
        hovermode="closest",
        xaxis=dict(
            title="Δ 10Y TIPS (monthly)",
            showgrid=True,
            gridcolor="lightgray",
            zeroline=True,
            zerolinecolor="gray",
        ),
        yaxis=dict(
            title="Gold real log return",
            showgrid=True,
            gridcolor="lightgray",
            zeroline=True,
            zerolinecolor="gray",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    if save_path is not None:
        base = save_path.rstrip(".html") if save_path.endswith(".html") else save_path
        fig.write_html(base + ".html")
        fig.write_image(base + ".png", width=1200, height=600, scale=2)

    return fig


# Events shown on purchasing-power chart (subset of long-term narrative)
PP_CHART_EVENTS: dict[str, str] = {
    "1971-08": "Nixon Shock",
    "1980-01": "Gold Peak",
    "2001-04": "Gold Bottom",
    "2008-09": "GFC",
    "2020-03": "COVID",
    "2022-02": "Russia-Ukraine",
}


def plot_purchasing_power_comparison(
    save_path: Optional[str] = None,
) -> go.Figure:
    """Plot Dollar vs Gold purchasing power indices (1947 = 100).

    Args:
        save_path: Base path for HTML/PNG (no extension). If None, do not save.

    Returns:
        plotly.graph_objects.Figure
    """
    df = fetch_purchasing_power_data()
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["dollar_pp_index", "gold_pp_index"]
    )
    df = df[
        np.isfinite(df["dollar_pp_index"])
        & np.isfinite(df["gold_pp_index"])
        & (df["dollar_pp_index"] > 0)
        & (df["gold_pp_index"] > 0)
    ]

    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["gold_pp_index"],
            name="Gold Purchasing Power",
            line=dict(color="#D4AF37", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["dollar_pp_index"],
            name="Dollar Purchasing Power",
            line=dict(color="#C0392B", width=2),
        )
    )

    fig.add_hline(
        y=100,
        line=dict(color="gray", width=1, dash="dash"),
        annotation_text="1947 Baseline",
        annotation_position="right",
    )

    event_annotations = []
    for event_date, event_label in PP_CHART_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if valid.index.min() <= ts <= valid.index.max():
            date_str = ts.strftime("%Y-%m-%d")
            x_val = ts.timestamp() * 1000
            fig.add_shape(
                type="line",
                x0=x_val,
                x1=x_val,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="lightgray", width=1, dash="dash"),
            )
            event_annotations.append(
                dict(
                    x=date_str,
                    y=1.05,
                    xref="x",
                    yref="paper",
                    text=event_label,
                    showarrow=False,
                    textangle=-45,
                    font=dict(size=10, color="grey"),
                )
            )

    all_values = pd.concat(
        [valid["dollar_pp_index"], valid["gold_pp_index"]]
    ).dropna()
    y_min = max(float(all_values.min()) * 0.8, 0.1)
    y_max = float(all_values.max()) * 1.2

    all_annotations = event_annotations + [
        dict(
            text="Gold above 100 = buys more than 1947, Dollar below 100 = buys less than 1947",
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.12,
            xanchor="center",
            yanchor="top",
            showarrow=False,
            font=dict(size=11, color="gray"),
        ),
    ]

    fig.update_layout(
        title=dict(
            text="Purchasing Power Index: Gold vs Dollar (1947 = 100)",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=60, t=100, b=60),
        hovermode="x unified",
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Index (log scale)",
            type="log",
            showgrid=True,
            gridcolor="lightgray",
            tickformat=",.0f",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=all_annotations,
    )
    fig.update_yaxes(range=[np.log10(y_min), np.log10(y_max)], type="log")
    fig.update_xaxes(
        range=[valid.index.min(), valid.index.max() + pd.DateOffset(months=1)]
    )

    if save_path is not None:
        base = save_path.rstrip(".html") if save_path.endswith(".html") else save_path
        fig.write_html(base + ".html")
        fig.write_image(
            base + ".png",
            width=1200,
            height=600,
            scale=2,
        )

    return fig


def plot_country_purchasing_power(
    country_name: str,
    currency_name: str,
    gold_local: pd.Series,
    cpi: pd.Series,
    save_path: Optional[str] = None,
) -> go.Figure:
    """Plot gold vs local-currency purchasing power (same style as USD chart).

    Computes indices via ``compute_country_purchasing_power``.

    Args:
        country_name: Label for logging (e.g. UK, Eurozone).
        currency_name: Display name for the currency line (e.g. British Pound).
        gold_local: Gold price in local currency (month-end).
        cpi: Local CPI index (month-end).
        save_path: Base path for HTML/PNG (no extension). If None, do not save.

    Returns:
        plotly.graph_objects.Figure
    """
    df = compute_country_purchasing_power(
        gold_local, cpi, country_name=country_name
    )
    # Clean inf/NaN and non-finite values (avoids log axis blow-up to 1e+99)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["currency_pp_index", "gold_pp_index"]
    )
    df = df[
        np.isfinite(df["currency_pp_index"])
        & np.isfinite(df["gold_pp_index"])
        & (df["currency_pp_index"] > 0)
        & (df["gold_pp_index"] > 0)
    ]

    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    valid = df
    base_year = int(valid.index[0].year)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["gold_pp_index"],
            name="Gold Purchasing Power",
            line=dict(color="#D4AF37", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid.index,
            y=valid["currency_pp_index"],
            name=f"{currency_name} Purchasing Power",
            line=dict(color="#C0392B", width=2),
        )
    )

    fig.add_hline(
        y=100,
        line=dict(color="gray", width=1, dash="dash"),
        annotation_text=f"{base_year} Baseline",
        annotation_position="right",
    )

    event_annotations = []
    for event_date, event_label in PP_CHART_EVENTS.items():
        ts = pd.Timestamp(event_date + "-01").tz_localize("UTC")
        if valid.index.min() <= ts <= valid.index.max():
            date_str = ts.strftime("%Y-%m-%d")
            x_val = ts.timestamp() * 1000
            fig.add_shape(
                type="line",
                x0=x_val,
                x1=x_val,
                y0=0,
                y1=1,
                xref="x",
                yref="paper",
                line=dict(color="lightgray", width=1, dash="dash"),
            )
            event_annotations.append(
                dict(
                    x=date_str,
                    y=1.05,
                    xref="x",
                    yref="paper",
                    text=event_label,
                    showarrow=False,
                    textangle=-45,
                    font=dict(size=10, color="grey"),
                )
            )

    all_values = pd.concat(
        [valid["currency_pp_index"], valid["gold_pp_index"]]
    ).dropna()
    y_min = max(float(all_values.min()) * 0.8, 0.1)  # floor for log scale
    y_max = float(all_values.max()) * 1.2

    all_annotations = event_annotations + [
        dict(
            text=(
                f"Gold above 100 = buys more than {base_year}, "
                f"Currency below 100 = buys less than {base_year}"
            ),
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.12,
            xanchor="center",
            yanchor="top",
            showarrow=False,
            font=dict(size=11, color="gray"),
        ),
    ]

    fig.update_layout(
        title=dict(
            text=f"Purchasing Power Index: Gold vs {currency_name} ({base_year} = 100)",
            font=dict(size=16),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=60, t=100, b=60),
        hovermode="x unified",
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(
            title="Index (log scale)",
            type="log",
            showgrid=True,
            gridcolor="lightgray",
            tickformat=",.0f",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=all_annotations,
    )
    fig.update_yaxes(range=[np.log10(y_min), np.log10(y_max)], type="log")
    fig.update_xaxes(
        range=[valid.index.min(), valid.index.max() + pd.DateOffset(months=1)]
    )

    if save_path is not None:
        base = save_path.rstrip(".html") if save_path.endswith(".html") else save_path
        fig.write_html(base + ".html")
        fig.write_image(
            base + ".png",
            width=1200,
            height=600,
            scale=2,
        )

    return fig


def generate_all_country_charts(output_dir: str) -> None:
    """Generate purchasing power charts for all configured countries.

    Loads CPI from ``config`` paths or FRED (China); gold from LBMA, FRED FX (JPY/AUD/CNY/CAD).

    Args:
        output_dir: Directory for HTML and PNG outputs (``purchasing_power_uk``, etc.).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    lbma = fetch_gold_gbp_eur()
    fx = fetch_gold_jpy_aud()
    cny_cad = fetch_gold_cny_cad()

    plot_country_purchasing_power(
        "UK",
        "British Pound",
        lbma["gold_gbp"],
        load_cpi_uk(config.CPI_UK_PATH),
        save_path=str(out / "purchasing_power_uk"),
    )
    plot_country_purchasing_power(
        "Eurozone",
        "Euro",
        lbma["gold_eur"],
        load_cpi_euro(config.CPI_EURO_PATH),
        save_path=str(out / "purchasing_power_euro"),
    )
    plot_country_purchasing_power(
        "Japan",
        "Japanese Yen",
        fx["gold_jpy"],
        load_cpi_japan(config.CPI_JAPAN_PATH),
        save_path=str(out / "purchasing_power_japan"),
    )
    plot_country_purchasing_power(
        "Australia",
        "Australian Dollar",
        fx["gold_aud"],
        load_cpi_australia(config.CPI_AUSTRALIA_PATH),
        save_path=str(out / "purchasing_power_australia"),
    )
    plot_country_purchasing_power(
        "China",
        "Chinese Yuan",
        cny_cad["gold_cny"],
        load_cpi_china(),
        save_path=str(out / "purchasing_power_china"),
    )
    plot_country_purchasing_power(
        "Canada",
        "Canadian Dollar",
        cny_cad["gold_cad"],
        load_cpi_canada(config.CPI_CANADA_PATH),
        save_path=str(out / "purchasing_power_canada"),
    )


def generate_all_visualizations(df: pd.DataFrame, output_dir: str) -> None:
    """Call both visualization functions for each factor, save all charts.

    Args:
        df: DataFrame from DataManager.load_monthly_dataset().
        output_dir: Directory to save HTML charts.
    """
    from pathlib import Path

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = df.copy()

    plot_gold_log_return(df, save_path=str(out / "gold_log_return"))

    # Nominal vs real gold chart
    save_nominal_real = str(out / "gold_nominal_vs_real.html")
    plot_gold_nominal_vs_real(df, save_path=save_nominal_real)

    # Long-term real gold index (1971 = 100) — fetches its own data from 1971
    plot_real_gold_index(save_path=str(out / "real_gold_index"))

    # Purchasing power: Gold vs Dollar (1947 = 100)
    plot_purchasing_power_comparison(save_path=str(out / "purchasing_power_comparison"))

    # Real yield vs gold real return
    plot_real_yield_vs_gold_real_return(
        df, save_path=str(out / "real_yield_vs_gold_real")
    )
    plot_real_yield_scatter(
        df, save_path=str(out / "scatter_real_yield_vs_gold_real")
    )

    # Map factor to x_col for scatter (factor change / return)
    scatter_x_map = {
        "tips_10y": "tips_change",
        "dxy": "dxy_log_return",
        "cpi_headline": "cpi_headline_yoy",
        "fed_balance_sheet": "fed_bs_change",
        "fed_funds_rate": "fed_funds_change",
        "epu_us": "epu_us_change",
        "epu_global": "epu_global_change",
    }

    # Add diff columns for factors without transform
    if "fed_funds_rate" in df.columns:
        df["fed_funds_change"] = df["fed_funds_rate"].diff()
    if "epu_us" in df.columns:
        df["epu_us_change"] = df["epu_us"].diff()
    if "epu_global" in df.columns:
        df["epu_global_change"] = df["epu_global"].diff()

    for factor_col, factor_label in config.VISUALIZATION_FACTORS.items():
        if factor_col not in df.columns:
            continue

        # Dual-axis chart
        save_dual = str(out / f"gold_vs_{factor_col}.html")
        plot_gold_vs_factor(
            df,
            gold_col="gold_price",
            factor_col=factor_col,
            factor_label=factor_label,
            save_path=save_dual,
        )

        # Scatter with regression
        x_col = scatter_x_map.get(factor_col, factor_col)
        if x_col not in df.columns:
            continue
        save_scatter = str(out / f"scatter_{factor_col}_vs_gold_return.html")
        plot_scatter_with_regression(
            df,
            x_col=x_col,
            y_col="gold_log_return",
            title=f"Gold Log Return vs {factor_label} (Change)",
            save_path=save_scatter,
        )


def plot_dual_axis(
    gold_series: pd.Series,
    factor_series: pd.Series,
    title: str = "",
    output_path: Optional[str] = None,
) -> go.Figure:
    """Dual-axis visualization of gold vs factor. Use plot_gold_vs_factor for full features."""
    df = pd.DataFrame({"gold_price": gold_series, "factor": factor_series}).dropna()
    if df.empty:
        return go.Figure()
    return plot_gold_vs_factor(
        df,
        gold_col="gold_price",
        factor_col="factor",
        factor_label="Factor",
        save_path=output_path,
    )


def run_full_sample_ols(
    y: pd.Series,
    x: pd.Series,
) -> dict:
    """Full-sample OLS regression of gold returns on factor.

    Args:
        y: Gold log returns.
        x: Factor (single series).

    Returns:
        Dict with keys: coefficients, rsquared, pvalues, residuals.
    """
    ...


def run_rolling_regression(
    y: pd.Series,
    x: pd.Series,
    window: int = 36,
) -> pd.DataFrame:
    """Rolling OLS regression over expanding/rolling window.

    Args:
        y: Gold log returns.
        x: Factor series.
        window: Rolling window in months (36 or 60).

    Returns:
        pd.DataFrame with rolling beta, rsquared, pvalue.
    """
    ...


def run_subsample_analysis(
    y: pd.Series,
    x: pd.Series,
    break_dates: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Subsample OLS with pre/post break comparison.

    Args:
        y: Gold log returns.
        x: Factor series.
        break_dates: List of break dates (YYYY-MM). If None, use Chow test.

    Returns:
        pd.DataFrame with subsample betas, rsquared, n_obs.
    """
    ...


def cointegration_test(
    gold_levels: pd.Series,
    factor_levels: pd.Series,
) -> dict:
    """Cointegration test on levels (Engle-Granger or similar).

    Args:
        gold_levels: Gold price levels.
        factor_levels: Factor levels.

    Returns:
        Dict with test statistic, pvalue, critical_values.
    """
    ...


def build_factor_summary_table(
    factor_results: dict[str, dict],
) -> pd.DataFrame:
    """Build summary table rating each factor across regimes.

    Args:
        factor_results: Dict mapping factor name to analysis results.

    Returns:
        pd.DataFrame summary table.
    """
    ...
