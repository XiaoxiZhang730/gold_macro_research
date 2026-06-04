"""Central bank gold reserves by region: reserve asset identity analysis."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from plotly.subplots import make_subplots
from scipy.stats import pearsonr
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import acf, adfuller

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config
from data.commodity_loader import load_wgc_supply_demand
from data.data_manager import DataManager
from data.reserve_asset_loader import (
    _imf_region_column,
    compute_gold_share,
    compute_net_purchases,
    load_imf_gold_reserves,
    load_imf_reserves_total,
    load_imf_total_reserves_usd,
    load_wgc_country_reserves,
)
from .monetary_asset import _fmt_cell, _save_styled_plotly_table

logger = logging.getLogger(__name__)

OUTPUT_DIR = str(config.CHART_OUTPUT_DIR / "reserve_asset")

RESERVE_ASSET_KEY_EVENTS: dict[str, str] = {
    "1999-09": "CBGA Signed",
    "2008-09": "GFC",
    "2014-03": "Crimea Annexation",
    "2022-02": "Russia-Ukraine",
}

PBOC_SPIKE_MONTHS = [
    pd.Timestamp("2001-12-31", tz="UTC"),
    pd.Timestamp("2002-12-31", tz="UTC"),
    pd.Timestamp("2009-04-30", tz="UTC"),
    pd.Timestamp("2015-06-30", tz="UTC"),
]
PBOC_SPIKE_DATES = PBOC_SPIKE_MONTHS

PBOC_SPIKE_YEARS = [2001, 2002, 2009, 2015]


def _add_pboc_dummy(df: pd.DataFrame) -> pd.DataFrame:
    """Add a binary dummy column marking PBOC bulk disclosure months."""
    df = df.copy()
    df["pboc_spike"] = df.index.isin(PBOC_SPIKE_DATES).astype(int)
    return df


_FLOW_THREE: tuple[str, ...] = ("dm", "em_asia", "em_europe")
_SNAPSHOT_COL_LABELS: dict[str, str] = {
    "dm": "DM",
    "em_asia": "EM Asia",
    "em_europe": "EM Europe",
    "em_total": "EM Total",
}
_STOCK_LINES: tuple[tuple[str, str], ...] = (
    ("dm", "DM"),
    ("em_asia", "EM Asia"),
    ("em_europe", "EM Europe"),
    ("em_total", "EM Total"),
)


def _snapshot_stock_columns(stock_df: pd.DataFrame) -> list[str]:
    """Ordered stock columns present in ``stock_df`` (excludes unknown keys)."""
    order = ("dm", "em_asia", "em_europe", "em_total")
    return [c for c in order if c in stock_df.columns]


def _em_numerator_and_share_title(stock_df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """EM tonnes for share ratio and chart title; ``None`` if not computable."""
    if stock_df.empty or "dm" not in stock_df.columns:
        return None
    if "em_total" in stock_df.columns:
        return (
            stock_df["em_total"].astype(float),
            "EM Share of Global (EM+DM) Gold Reserves",
        )
    em_parts = [c for c in ("em_asia", "em_europe") if c in stock_df.columns]
    if not em_parts:
        return None
    num = stock_df[em_parts].sum(axis=1, min_count=1).astype(float)
    return (
        num,
        "EM (Asia+Europe) Share of (Asia+Europe+DM) Gold Reserves",
    )


def _partial_corr_two_vars(
    x: pd.Series, y: pd.Series, z: pd.Series,
) -> float:
    """Pearson partial correlation of ``x`` and ``y`` controlling for ``z`` (const + z)."""
    d = pd.concat([x, y, z], axis=1)
    d.columns = ["x", "y", "z"]
    d = d.dropna()
    if len(d) < 5:
        return float("nan")
    z_mat = np.column_stack([np.ones(len(d)), d["z"].values.astype(float)])
    xi = d["x"].values.astype(float)
    yi = d["y"].values.astype(float)
    try:
        bx = np.linalg.lstsq(z_mat, xi, rcond=None)[0]
        by = np.linalg.lstsq(z_mat, yi, rcond=None)[0]
    except np.linalg.LinAlgError:
        return float("nan")
    rx = xi - z_mat @ bx
    ry = yi - z_mat @ by
    if np.std(rx) < 1e-15 or np.std(ry) < 1e-15:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _partial_corr_matrix_control_pboc(flow_df: pd.DataFrame) -> pd.DataFrame:
    """3x3 partial Pearson correlations of regional flows controlling for ``pboc_spike``."""
    cols = [c for c in _FLOW_THREE if c in flow_df.columns]
    if len(cols) < 2:
        return pd.DataFrame()
    w = _add_pboc_dummy(flow_df)
    w = w[cols + ["pboc_spike"]].dropna()
    if len(w) < 5:
        return pd.DataFrame(np.nan, index=cols, columns=cols)
    n = len(cols)
    p = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            r = _partial_corr_two_vars(w[cols[i]], w[cols[j]], w["pboc_spike"])
            p[i, j] = p[j, i] = r
    return pd.DataFrame(p, index=cols, columns=cols)


def _rolling_partial_corr_em_asia_europe(
    flow_df: pd.DataFrame,
    window: int,
    min_periods: int,
) -> pd.Series:
    """Rolling partial correlation EM Asia vs EM Europe controlling for ``pboc_spike``."""
    w = _add_pboc_dummy(flow_df)
    if not all(c in w.columns for c in ("em_asia", "em_europe", "pboc_spike")):
        return pd.Series(dtype=float, index=flow_df.index)
    w = w[["em_asia", "em_europe", "pboc_spike"]]
    out = np.full(len(w), np.nan)
    for i in range(len(w)):
        if i < window - 1:
            continue
        chunk = w.iloc[i - window + 1 : i + 1].dropna()
        if len(chunk) < min_periods or len(chunk) < 5:
            continue
        out[i] = _partial_corr_two_vars(
            chunk["em_asia"], chunk["em_europe"], chunk["pboc_spike"]
        )
    return pd.Series(out, index=w.index)


def ols_em_asia_flow_with_pboc(
    flow_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> Any:
    """OLS: ``em_asia`` ~ ``dm`` + ``em_europe`` + ``pboc_spike`` (monthly net purchases).

    Args:
        flow_df: Regional flow columns.
        save_path: If set, writes ``statsmodels`` HTML summary next to ``.html``.

    Returns:
        Fitted ``statsmodels`` OLS results, or ``None`` if data are insufficient.
    """
    w = _add_pboc_dummy(flow_df)
    exog_cols = [c for c in ("dm", "em_europe", "pboc_spike") if c in w.columns]
    if "em_asia" not in w.columns or not exog_cols:
        return None
    data = w[["em_asia"] + exog_cols].dropna()
    if len(data) < len(exog_cols) + 5:
        return None
    y = data["em_asia"].astype(float)
    X = sm.add_constant(data[exog_cols].astype(float))
    res = sm.OLS(y, X).fit()
    if save_path is not None:
        p = Path(save_path)
        if p.suffix.lower() != ".html":
            p = p.with_suffix(".html")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(res.summary().as_html())
    return res


def _ensure_output_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_plotly_html_png(
    fig: go.Figure,
    save_path: str | Path,
    width: int = 1200,
    height: int = 600,
) -> None:
    p = Path(save_path)
    if p.suffix.lower() != ".html":
        p = p.with_suffix(".html")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(p))
    fig.write_image(str(p.with_suffix(".png")), width=width, height=height, scale=2)


def _add_event_vlines(fig: go.Figure, df: pd.DataFrame | None = None) -> None:
    """Add dashed vertical lines at reserve-asset key event dates."""
    del df  # reserved for future x-range filtering
    for date_str in RESERVE_ASSET_KEY_EVENTS:
        fig.add_vline(
            x=pd.Timestamp(date_str, tz="UTC"),
            line=dict(color="rgba(80,80,80,0.5)", width=1, dash="dash"),
        )


def _region_colors() -> dict[str, str]:
    return {
        "dm": "#1f77b4",
        "em_asia": "#ff7f0e",
        "em_europe": "#2ca02c",
        "em_total": "#d62728",
    }


def _gold_share_line_colors() -> dict[str, str]:
    return {
        "Advanced Economies": "#1f77b4",
        "Emerging and Developing Asia": "#ff7f0e",
        "Emerging and Developing Europe": "#2ca02c",
        "World": "#d62728",
    }


def plot_stock_time_series(
    stock_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Plot regional gold reserve stocks (tonnes) with key events."""
    colors = _region_colors()
    fig = go.Figure()
    stock_df = stock_df[stock_df.index.year >= 1957]
    for col, label in _STOCK_LINES:
        if col not in stock_df.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=stock_df.index,
                y=stock_df[col],
                mode="lines",
                name=label,
                line=dict(width=2, color=colors.get(col)),
            )
        )
    _add_event_vlines(fig, stock_df)
    xaxis_kw: dict[str, Any] = {"title": ""}
    if not stock_df.empty and len(stock_df.index) > 0:
        xaxis_kw["range"] = [stock_df.index.min(), stock_df.index.max()]
    fig.update_layout(
        title="Central Bank Gold Reserves by Region (tonnes)",
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        xaxis=xaxis_kw,
        yaxis=dict(title="Tonnes"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    _write_plotly_html_png(fig, save_path, height=640)
    return fig


def _snapshot_row_for_year(stock_df: pd.DataFrame, year: int) -> pd.Series | None:
    """December of ``year``, or last month in that year, or last month on/before year-end."""
    if stock_df.empty:
        return None
    dec = stock_df[(stock_df.index.year == year) & (stock_df.index.month == 12)]
    if len(dec) > 0:
        return dec.iloc[-1]
    same_year = stock_df[stock_df.index.year == year]
    if len(same_year) > 0:
        return same_year.iloc[-1]
    before = stock_df[stock_df.index.year <= year]
    if len(before) > 0:
        return before.iloc[-1]
    return None


def snapshot_comparison_table(
    stock_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Tabulate holdings at benchmark years and changes from 2000 baseline."""
    years = [1957, 1980, 2000, 2008, 2015, 2020, 2025]
    cols = _snapshot_stock_columns(stock_df)
    rows: list[dict[str, Any]] = []
    for y in years:
        row_data: dict[str, Any] = {"Year": str(y)}
        snap = _snapshot_row_for_year(stock_df, y)
        if snap is None:
            for c in cols:
                row_data[_SNAPSHOT_COL_LABELS[c]] = np.nan
        else:
            for c in cols:
                v = snap[c] if c in snap.index else np.nan
                row_data[_SNAPSHOT_COL_LABELS[c]] = round(float(v), 2) if pd.notna(v) else np.nan
        rows.append(row_data)

    levels_df = pd.DataFrame(rows)
    base = _snapshot_row_for_year(stock_df, 2000)
    change_rows: list[dict[str, Any]] = []
    if base is not None:
        for y in years:
            snap = _snapshot_row_for_year(stock_df, y)
            cr: dict[str, Any] = {"Year": str(y)}
            if snap is None:
                for c in cols:
                    lab = _SNAPSHOT_COL_LABELS[c]
                    cr[f"Δ {lab} (t)"] = np.nan
                    cr[f"Δ {lab} (%)"] = np.nan
            else:
                for c in cols:
                    lab = _SNAPSHOT_COL_LABELS[c]
                    b = base[c] if c in base.index else np.nan
                    v = snap[c] if c in snap.index else np.nan
                    if pd.notna(b) and pd.notna(v) and b != 0:
                        cr[f"Δ {lab} (t)"] = round(float(v - b), 2)
                        cr[f"Δ {lab} (%)"] = round(float(100.0 * (v - b) / b), 2)
                    elif pd.notna(v) and pd.notna(b):
                        cr[f"Δ {lab} (t)"] = round(float(v - b), 2)
                        cr[f"Δ {lab} (%)"] = np.nan
                    else:
                        cr[f"Δ {lab} (t)"] = np.nan
                        cr[f"Δ {lab} (%)"] = np.nan
            change_rows.append(cr)
    changes_df = pd.DataFrame(change_rows)

    base_path = Path(save_path)
    if base_path.suffix.lower() in {".html", ".png"}:
        base_path = base_path.with_suffix("")
    _ensure_output_dir(base_path.parent)

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.45, 0.55],
        vertical_spacing=0.12,
        subplot_titles=(
            "Gold holdings at benchmark dates (tonnes, Dec or closest)",
            "Change from 2000 baseline",
        ),
        specs=[[{"type": "table"}], [{"type": "table"}]],
    )
    fig.add_trace(
        go.Table(
            header=dict(
                values=list(levels_df.columns),
                fill_color="#f0f0f0",
                align="left",
                font=dict(size=11, family="Open Sans, sans-serif"),
            ),
            cells=dict(
                values=[levels_df[c].tolist() for c in levels_df.columns],
                align="left",
                font=dict(size=10, family="Open Sans, sans-serif"),
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Table(
            header=dict(
                values=list(changes_df.columns),
                fill_color="#f0f0f0",
                align="left",
                font=dict(size=10, family="Open Sans, sans-serif"),
            ),
            cells=dict(
                values=[changes_df[c].tolist() for c in changes_df.columns],
                align="left",
                font=dict(size=9, family="Open Sans, sans-serif"),
            ),
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        title=dict(text="Reserve snapshot comparison", font=dict(size=16)),
        template="plotly_white",
        height=900,
        margin=dict(l=20, r=20, t=80, b=20),
    )
    _write_plotly_html_png(fig, str(base_path.with_suffix(".html")), height=900, width=1400)
    return fig


def plot_cumulative_change(
    stock_df: pd.DataFrame,
    base_year: int = 2000,
    save_path: str | Path | None = None,
) -> go.Figure:
    """Cumulative tonnes vs base-year stock for each region."""
    base = _snapshot_row_for_year(stock_df, base_year)
    if base is None:
        fig = go.Figure()
        if save_path:
            _write_plotly_html_png(fig, save_path, height=500)
        return fig

    sub = stock_df[stock_df.index.year >= base_year].copy()
    colors = _region_colors()
    fig = go.Figure()
    for col, label in _STOCK_LINES:
        if col not in sub.columns or col not in base.index:
            continue
        b = float(base[col]) if pd.notna(base[col]) else np.nan
        if pd.isna(b):
            continue
        fig.add_trace(
            go.Scatter(
                x=sub.index,
                y=sub[col] - b,
                mode="lines",
                name=label,
                line=dict(width=2, color=colors.get(col)),
            )
        )
    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1)
    _add_event_vlines(fig, sub)
    fig.update_layout(
        title=f"Cumulative Gold Reserve Change Since {base_year}",
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        xaxis=dict(title=""),
        yaxis=dict(title="Cumulative change (tonnes)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    if save_path is not None:
        _write_plotly_html_png(fig, save_path, height=640)
    return fig


def plot_em_share(stock_df: pd.DataFrame, save_path: str | Path) -> go.Figure:
    """EM share of EM+DM gold reserves (%).

    Uses ``em_total`` when present; otherwise sums ``em_asia`` and ``em_europe`` as a
    partial-EM numerator (title reflects which).
    """
    em_title = _em_numerator_and_share_title(stock_df)
    if em_title is None:
        fig = go.Figure()
        _write_plotly_html_png(fig, save_path, height=500)
        return fig
    num, title = em_title
    den = (num + stock_df["dm"].astype(float)).astype(float)
    share = np.where(den > 0, 100.0 * num / den, np.nan)
    fig = go.Figure(
        data=[
            go.Scatter(
                x=stock_df.index,
                y=share,
                mode="lines",
                name="EM share",
                line=dict(width=2, color="#9467bd"),
            )
        ]
    )
    _add_event_vlines(fig, stock_df)
    fig.update_layout(
        title=title,
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        xaxis=dict(title=""),
        yaxis=dict(title="Percent", range=[0, 100]),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    _write_plotly_html_png(fig, save_path, height=640)
    return fig


def plot_monthly_net_purchases(
    flow_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Three subplots: monthly net purchases for DM, EM Asia, EM Europe."""
    flow_df = flow_df[flow_df.index >= pd.Timestamp("2000-01-01", tz="UTC")].copy()

    regions = [("dm", "DM"), ("em_asia", "EM Asia"), ("em_europe", "EM Europe")]
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[r[1] for r in regions],
    )
    colors = _region_colors()
    for i, (col, title) in enumerate(regions, start=1):
        if col not in flow_df.columns:
            continue
        fig.add_trace(
            go.Bar(
                x=flow_df.index,
                y=flow_df[col],
                name=title,
                marker_color=colors.get(col),
                showlegend=True,
            ),
            row=i,
            col=1,
        )
        fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1, row=i, col=1)

        s = flow_df[col].dropna()
        if len(s) > 0:
            q01 = float(s.quantile(0.01))
            q99 = float(s.quantile(0.99))
            y_min = max(q01, float(s.min()))
            y_max = q99 * 1.2
            if y_max <= y_min:
                y_max = y_min + 1e-9
            fig.update_yaxes(
                range=[y_min, y_max],
                row=i,
                col=1,
            )

    for date_str in RESERVE_ASSET_KEY_EVENTS:
        x0 = pd.Timestamp(date_str, tz="UTC")
        for r in (1, 2, 3):
            fig.add_vline(
                x=x0,
                line=dict(color="rgba(80,80,80,0.45)", width=1, dash="dash"),
                row=r,
                col=1,
            )

    fig.update_layout(
        title=dict(
            text=(
                "Monthly Net Gold Purchases by Region<br>"
                "<sup style='font-size:11px'>"
                "Note: y-axis clipped at 1st/99th percentile; outlier spikes exist"
                "</sup>"
            ),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        hovermode="x unified",
        height=900,
        margin=dict(l=60, r=40, t=100, b=60),
    )
    fig.update_yaxes(title_text="Tonnes", row=1, col=1)
    fig.update_yaxes(title_text="Tonnes", row=2, col=1)
    fig.update_yaxes(title_text="Tonnes", row=3, col=1)
    _write_plotly_html_png(fig, save_path, width=1200, height=900)
    return fig


def plot_dm_em_monthly(
    flow_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Plot monthly net purchases for DM and EM (Asia + Europe) in two stacked subplots."""
    if not {"dm", "em"}.issubset(flow_df.columns):
        fig = go.Figure()
        _write_plotly_html_png(fig, save_path, height=500)
        return fig

    df = flow_df.copy()
    df = df[df.index.year >= 2000]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("DM", "EM (Asia + Europe)"),
        vertical_spacing=0.08,
    )

    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["dm"],
            name="DM",
            marker_color="#1f77b4",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["em"],
            name="EM (Asia + Europe)",
            marker_color="#ff7f0e",
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title="Monthly Net Gold Purchases: DM vs EM",
        template="plotly_white",
        hovermode="x unified",
        showlegend=False,
        font=dict(family="Open Sans, sans-serif", size=12),
        margin=dict(l=60, r=40, t=80, b=60),
        height=720,
    )
    fig.update_yaxes(title_text="Tonnes", row=1, col=1)
    fig.update_yaxes(title_text="Tonnes", row=2, col=1)
    _write_plotly_html_png(fig, save_path, width=1200, height=720)
    return fig


def plot_em_cumulative_vs_gold(
    flow_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Plot EM cumulative purchases and ln(gold price) on dual y-axis."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if "em" not in flow_df.columns:
        logger.warning("plot_em_cumulative_vs_gold: skip (column em missing)")
        _write_plotly_html_png(fig, save_path, height=560)
        return fig

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    if "gold_price" not in md.columns:
        logger.warning("plot_em_cumulative_vs_gold: skip (gold_price missing)")
        _write_plotly_html_png(fig, save_path, height=560)
        return fig

    df = flow_df[["em"]].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[df.index >= pd.Timestamp("2000-01-01", tz="UTC")]
    if df.empty:
        logger.warning("plot_em_cumulative_vs_gold: no rows on/after 2000-01-01")
        _write_plotly_html_png(fig, save_path, height=560)
        return fig

    df["em_cumulative"] = df["em"].cumsum()
    df["em_cumulative"] -= df["em_cumulative"].iloc[0]

    gold = md[["gold_price"]].reindex(df.index)
    df["ln_gold"] = np.log(gold["gold_price"].astype(float))

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["em_cumulative"],
            name="EM Cumulative Purchases (tonnes)",
            line=dict(color="#ff7f0e", width=2),
        ),
        secondary_y=False,
    )

    pboc_points = df[df.index.isin(PBOC_SPIKE_DATES)]["em_cumulative"]
    fig.add_trace(
        go.Scatter(
            x=pboc_points.index,
            y=pboc_points.values,
            mode="markers",
            marker=dict(color="red", size=10, symbol="circle"),
            name="PBOC bulk disclosure",
            showlegend=True,
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ln_gold"],
            name="ln(Gold Price)",
            line=dict(color="#FFD700", width=2),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="EM Cumulative Gold Purchases vs ln(Gold Price)",
        template="plotly_white",
        hovermode="x unified",
        font=dict(family="Open Sans, sans-serif", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=60, r=60, t=80, b=60),
    )
    fig.update_yaxes(title_text="Cumulative net purchases (tonnes)", secondary_y=False)
    fig.update_yaxes(title_text="ln(Gold Price USD)", secondary_y=True)

    _write_plotly_html_png(fig, save_path)
    return fig


def plot_em_cumulative_excl_pboc_vs_gold(
    flow_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Plot EM cumulative purchases (excluding PBOC spike months) vs ln(gold)."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if "em" not in flow_df.columns:
        logger.warning("plot_em_cumulative_excl_pboc_vs_gold: skip (column em missing)")
        _write_plotly_html_png(fig, save_path, height=560)
        return fig

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    if "gold_price" not in md.columns:
        logger.warning("plot_em_cumulative_excl_pboc_vs_gold: skip (gold_price missing)")
        _write_plotly_html_png(fig, save_path, height=560)
        return fig

    df = flow_df[["em"]].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[df.index >= pd.Timestamp("2000-01-01", tz="UTC")]
    if df.empty:
        logger.warning("plot_em_cumulative_excl_pboc_vs_gold: no rows on/after 2000-01-01")
        _write_plotly_html_png(fig, save_path, height=560)
        return fig

    df["em_excl_pboc"] = df["em"].copy()
    df.loc[df.index.isin(PBOC_SPIKE_DATES), "em_excl_pboc"] = 0

    df["em_cumulative_excl_pboc"] = df["em_excl_pboc"].cumsum()
    df["em_cumulative_excl_pboc"] -= df["em_cumulative_excl_pboc"].iloc[0]

    gold = md[["gold_price"]].reindex(df.index)
    df["ln_gold"] = np.log(gold["gold_price"].astype(float))

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["em_cumulative_excl_pboc"],
            name="EM Cumulative Purchases (excl. PBOC spikes)",
            line=dict(color="#ff7f0e", width=2),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ln_gold"],
            name="ln(Gold Price)",
            line=dict(color="#FFD700", width=2),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title=dict(
            text=(
                "EM Cumulative Gold Purchases vs ln(Gold Price)<br>"
                "<span style='font-size:12px'>PBOC bulk disclosure months "
                "(2001-12, 2002-12, 2009-04, 2015-06) excluded from cumulative</span>"
            ),
        ),
        template="plotly_white",
        hovermode="x unified",
        font=dict(family="Open Sans, sans-serif", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=60, r=60, t=100, b=60),
    )
    fig.update_yaxes(title_text="Cumulative net purchases (tonnes)", secondary_y=False)
    fig.update_yaxes(title_text="ln(Gold Price USD)", secondary_y=True)

    _write_plotly_html_png(fig, save_path)
    return fig


def plot_gold_share(save_path: str | Path) -> go.Figure:
    """Plot gold share of total reserves (%) for IMF regions.

    Saves two charts: from 1957 to ``save_path``, and from 2000-01-01 to
    ``{parent}/gold_share_2000`` (same directory as ``save_path``).
    """
    base = Path(save_path)
    save_from_2000 = base.parent / "gold_share_2000"

    def _empty_fig(msg: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    def _fig_from_share(share: pd.DataFrame, title: str) -> go.Figure:
        fig = go.Figure()
        colors = _gold_share_line_colors()
        for col in share.columns:
            fig.add_trace(
                go.Scatter(
                    x=share.index,
                    y=share[col],
                    mode="lines",
                    name=col,
                    line=dict(color=colors.get(col, "#333333"), width=2),
                )
            )
        fig.update_layout(
            title=title,
            template="plotly_white",
            hovermode="x unified",
            xaxis=dict(title=""),
            yaxis=dict(title="Gold share (%)"),
            font=dict(family="Open Sans, sans-serif", size=12),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
            margin=dict(l=60, r=40, t=80, b=60),
        )
        return fig

    dg, de = load_imf_total_reserves_usd(config.IMF_TOTAL_RESERVES_USD_PATH)
    if dg.empty or de.empty:
        logger.warning("plot_gold_share: missing gold-at-market or excluding-gold panel")
        fe = _empty_fig("Could not load IMF reserves total data")
        _write_plotly_html_png(fe, save_path, height=520)
        _write_plotly_html_png(fe, save_from_2000, height=520)
        return fe

    share_full = compute_gold_share(dg, de)
    if share_full.empty:
        logger.warning("plot_gold_share: no overlapping regions for gold share")
        fe = _empty_fig("No gold share series (check region names in CSV)")
        _write_plotly_html_png(fe, save_path, height=520)
        _write_plotly_html_png(fe, save_from_2000, height=520)
        return fe

    t_1957 = pd.Timestamp("1957-01-01", tz="UTC")
    t_2000 = pd.Timestamp("2000-01-01", tz="UTC")
    share_1957 = share_full.loc[share_full.index >= t_1957]
    share_2000 = share_full.loc[share_full.index >= t_2000]

    fig_main = _fig_from_share(
        share_1957,
        "Gold share of total reserves (%)",
    )
    _write_plotly_html_png(fig_main, save_path, height=600)

    if share_2000.empty:
        fig_2k = _empty_fig("No observations on or after 2000-01-01")
        _write_plotly_html_png(fig_2k, save_from_2000, height=520)
    else:
        fig_2k = _fig_from_share(
            share_2000,
            "Gold share of total reserves (%) — from 2000",
        )
        _write_plotly_html_png(fig_2k, save_from_2000, height=600)

    return fig_main


def plot_world_gold_reserves_volume(save_path: str | Path) -> go.Figure:
    """Line chart: IMF regional central bank gold stocks (tonnes), from 1957."""
    _colors: dict[str, str] = {
        "Advanced Economies": "#1f77b4",
        "Emerging and Developing Asia": "#ff7f0e",
        "Emerging and Developing Europe": "#2ca02c",
        "Emerging Market and Developing Economies": "#9467bd",
        "World": "#d62728",
    }

    def _empty_fig(msg: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    df = load_imf_reserves_total(config.IMF_RESERVES_TOTAL_PATH)
    if df.empty:
        logger.warning("plot_world_gold_reserves_volume: empty IMF gold volume panel")
        fe = _empty_fig("Could not load IMF regional gold reserves (tonnes)")
        _write_plotly_html_png(fe, save_path, height=520)
        return fe

    t_1957 = pd.Timestamp("1957-01-01", tz="UTC")
    sub = df.loc[df.index >= t_1957]

    fig = go.Figure()
    for col in sub.columns:
        if not sub[col].notna().any():
            continue
        fig.add_trace(
            go.Scatter(
                x=sub.index,
                y=sub[col],
                mode="lines",
                name=col,
                line=dict(color=_colors.get(col, "#333333"), width=2),
            )
        )
    fig.update_layout(
        title="Central Bank Gold Reserves by Region (tonnes) - IMF IFS",
        template="plotly_white",
        hovermode="x unified",
        xaxis=dict(title=""),
        yaxis=dict(title="Tonnes"),
        font=dict(family="Open Sans, sans-serif", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    _write_plotly_html_png(fig, save_path, height=600)
    return fig


_WORLD_NET_PURCHASE_SPECS: tuple[tuple[str, str], ...] = (
    ("Advanced Economies", "Advanced Economies"),
    ("Emerging and Developing Asia", "EM Asia"),
    ("Emerging and Developing Europe", "EM Europe"),
    ("Emerging Market and Developing Economies", "Emerging Market & Developing Economies"),
    ("World", "World"),
)

# IMF wide column -> regression table label for Δ net purchase models
_WORLD_NET_PURCHASE_REG_LABELS: tuple[tuple[str, str], ...] = (
    ("Advanced Economies", "Advanced Economies (Δ net purchase)"),
    ("Emerging and Developing Asia", "EM Asia (Δ net purchase)"),
    ("Emerging and Developing Europe", "EM Europe (Δ net purchase)"),
    ("Emerging Market and Developing Economies", "EM Total (Δ net purchase)"),
    ("World", "World (Δ net purchase)"),
)


def plot_world_net_purchases(save_path: str | Path) -> go.Figure:
    """Five stacked subplots: monthly net gold purchases (tonnes) from IMF wide panel."""
    _pos = "#2e7d32"
    _neg = "#c62828"

    def _empty_fig(msg: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    stock = load_imf_reserves_total(config.IMF_RESERVES_TOTAL_PATH)
    if stock.empty:
        logger.warning("plot_world_net_purchases: empty IMF gold volume panel")
        fe = _empty_fig("Could not load IMF regional gold reserves (tonnes)")
        _write_plotly_html_png(fe, save_path, height=520)
        return fe

    flow = stock.diff()
    t_1957 = pd.Timestamp("1957-01-01", tz="UTC")
    sub = flow.loc[flow.index >= t_1957]

    subplot_titles = tuple(s[1] for s in _WORLD_NET_PURCHASE_SPECS)
    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        subplot_titles=subplot_titles,
    )

    em_asia_data_col = "Emerging and Developing Asia"
    for row_i, (data_col, _title) in enumerate(_WORLD_NET_PURCHASE_SPECS, start=1):
        if data_col not in sub.columns:
            continue
        y = sub[data_col]
        x = sub.index
        bar_colors = [
            _pos if (pd.notna(v) and v >= 0) else _neg if pd.notna(v) else "rgba(0,0,0,0)"
            for v in y
        ]
        fig.add_trace(
            go.Bar(
                x=x,
                y=y,
                marker_color=bar_colors,
                showlegend=False,
            ),
            row=row_i,
            col=1,
        )
        if row_i == 2 and data_col == em_asia_data_col:
            pboc_x: list[pd.Timestamp] = []
            pboc_y: list[float] = []
            for ts in PBOC_SPIKE_MONTHS:
                if ts in sub.index:
                    val = sub.loc[ts, em_asia_data_col]
                    if pd.notna(val):
                        pboc_x.append(ts)
                        pboc_y.append(float(val))
            if pboc_x:
                fig.add_trace(
                    go.Scatter(
                        x=pboc_x,
                        y=pboc_y,
                        mode="markers",
                        marker=dict(color="red", size=9, symbol="circle"),
                        showlegend=False,
                    ),
                    row=2,
                    col=1,
                )

    fig.update_layout(
        title=dict(
            text="Monthly Net Gold Purchases by Region (IMF IFS, tonnes)",
            font=dict(size=15),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        showlegend=False,
        margin=dict(l=60, r=40, t=100, b=60),
        height=1650,
    )
    for r in range(1, 6):
        fig.update_yaxes(title_text="Tonnes", row=r, col=1)
    fig.update_xaxes(title_text="", row=5, col=1)

    _write_plotly_html_png(fig, save_path, width=1200, height=1650)
    return fig


_WORLD_QUARTERLY_NET_PURCHASE_SPECS: tuple[tuple[str, str], ...] = (
    ("Advanced Economies", "Advanced Economies"),
    ("Emerging and Developing Asia", "EM Asia"),
    ("Emerging and Developing Europe", "EM Europe"),
    ("Emerging Market and Developing Economies", "EM Total"),
    ("World", "World"),
)


def plot_world_quarterly_net_purchases(save_path: str | Path) -> go.Figure:
    """Five stacked subplots: quarterly net gold purchases (tonnes), 2010-present."""
    _pos = "#2e7d32"
    _neg = "#c62828"

    def _empty_fig(msg: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    stock = load_imf_reserves_total(config.IMF_RESERVES_TOTAL_PATH)
    if stock.empty:
        logger.warning("plot_world_quarterly_net_purchases: empty IMF gold volume panel")
        fe = _empty_fig("Could not load IMF regional gold reserves (tonnes)")
        _write_plotly_html_png(fe, save_path, height=520)
        return fe

    flow = stock.diff()
    flow_q = flow.resample("QE").sum()
    if flow_q.index.tz is None:
        flow_q.index = flow_q.index.tz_localize("UTC")
    else:
        flow_q.index = flow_q.index.tz_convert("UTC")
    flow_q.index = flow_q.index.normalize()

    t_2010 = pd.Timestamp("2010-01-01", tz="UTC")
    sub = flow_q.loc[flow_q.index >= t_2010]

    if sub.empty:
        logger.warning("plot_world_quarterly_net_purchases: no quarterly rows on or after 2010")
        fe = _empty_fig("No quarterly data from 2010-01-01")
        _write_plotly_html_png(fe, save_path, height=520)
        return fe

    x_labels = [f"Q{((d.month - 1) // 3) + 1} {d.year}" for d in sub.index]

    subplot_titles = tuple(s[1] for s in _WORLD_QUARTERLY_NET_PURCHASE_SPECS)
    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        subplot_titles=subplot_titles,
    )

    em_asia_data_col = "Emerging and Developing Asia"
    for row_i, (data_col, _title) in enumerate(_WORLD_QUARTERLY_NET_PURCHASE_SPECS, start=1):
        if data_col not in sub.columns:
            continue
        y = sub[data_col]
        x = x_labels
        bar_colors = [
            _pos if (pd.notna(v) and v >= 0) else _neg if pd.notna(v) else "rgba(0,0,0,0)"
            for v in y
        ]
        fig.add_trace(
            go.Bar(
                x=x,
                y=y,
                marker_color=bar_colors,
                showlegend=False,
            ),
            row=row_i,
            col=1,
        )
        if row_i == 2 and data_col == em_asia_data_col:
            pboc_x: list[str] = []
            pboc_y: list[float] = []
            for ts in PBOC_SPIKE_MONTHS:
                ts_u = pd.Timestamp(ts)
                if ts_u.tzinfo is None:
                    ts_u = ts_u.tz_localize("UTC")
                else:
                    ts_u = ts_u.tz_convert("UTC")
                # Calendar quarter (year, 1..4); avoids Period/tz warnings
                spike_y = ts_u.year
                spike_q = (ts_u.month - 1) // 3 + 1
                for qidx in sub.index:
                    qy = qidx.year
                    qq = (qidx.month - 1) // 3 + 1
                    if qy == spike_y and qq == spike_q:
                        val = sub.loc[qidx, em_asia_data_col]
                        if pd.notna(val):
                            pboc_x.append(
                                f"Q{((qidx.month - 1) // 3) + 1} {qidx.year}"
                            )
                            pboc_y.append(float(val))
                        break
            if pboc_x:
                fig.add_trace(
                    go.Scatter(
                        x=pboc_x,
                        y=pboc_y,
                        mode="markers",
                        marker=dict(color="red", size=9, symbol="circle"),
                        showlegend=False,
                    ),
                    row=2,
                    col=1,
                )

    fig.update_layout(
        title=dict(
            text="Quarterly Net Gold Purchases by Region (2010-present, tonnes)",
            font=dict(size=15),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        showlegend=False,
        margin=dict(l=60, r=40, t=100, b=60),
        height=1650,
    )
    for r in range(1, 6):
        fig.update_yaxes(title_text="Tonnes", row=r, col=1)
    fig.update_xaxes(title_text="", row=5, col=1)

    _write_plotly_html_png(fig, save_path, width=1200, height=1650)
    return fig


def plot_annual_cb_purchases_vs_gold_price(
    monthly_df: pd.DataFrame | None = None,
    save_path: str | Path | None = None,
    *,
    year_lo: int = 2003,
    year_hi: int = 2025,
) -> go.Figure:
    """Dual-axis chart: IMF World annual CB net purchases (tonnes) vs year-end gold price.

    Sources: monthly ``stock["World"].diff()`` from :func:`~data.reserve_asset_loader.load_imf_reserves_total`
    summed by calendar year; ``gold_price`` from :class:`~data.data_manager.DataManager` December rows.

    Args:
        monthly_df: Monthly panel with ``gold_price``; loads via :class:`~data.data_manager.DataManager`
            when ``None``.
        save_path: HTML output path; default ``reserve_asset/annual_cb_purchases_vs_gold_price.html``.
        year_lo: First calendar year (inclusive).
        year_hi: Last calendar year (inclusive).

    Returns:
        The Plotly figure. Prints year table, pre/post-2022 means, Pearson correlation.

    Saves:
        ``outputs/charts/reserve_asset/annual_cb_purchases_vs_gold_price.html``.
    """

    _pos = "#2ca02c"
    _neg = "#d62728"
    shift_year = 2022

    def _empty_fig(msg: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family="Open Sans, sans-serif", size=12),
        )
        return fig

    out_path = (
        Path(save_path)
        if save_path is not None
        else Path(OUTPUT_DIR) / "annual_cb_purchases_vs_gold_price.html"
    )

    stock = load_imf_reserves_total(config.IMF_RESERVES_TOTAL_PATH)
    if stock.empty or "World" not in stock.columns:
        logger.warning(
            "plot_annual_cb_purchases_vs_gold_price: empty IMF reserves or missing World column",
        )
        fe = _empty_fig("Could not load IMF World gold reserves.")
        outp = Path(out_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        fe.write_html(
            str(outp),
            include_plotlyjs="cdn",
            full_html=True,
            config={"responsive": True},
        )
        return fe

    world_m = stock["World"].diff()
    annual_net_raw = world_m.groupby(world_m.index.year, sort=True).sum()

    if monthly_df is None:
        monthly_df = DataManager().load_monthly_dataset()
    md = monthly_df
    if "gold_price" not in md.columns:
        logger.error("plot_annual_cb_purchases_vs_gold_price: gold_price missing in monthly_df")
        fe = _empty_fig("Monthly panel missing gold_price.")
        outp = Path(out_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        fe.write_html(
            str(outp),
            include_plotlyjs="cdn",
            full_html=True,
            config={"responsive": True},
        )
        return fe

    mdx = md.copy()
    if mdx.index.tz is None:
        mdx.index = mdx.index.tz_localize("UTC")
    else:
        mdx.index = mdx.index.tz_convert("UTC")
    gp = mdx["gold_price"].astype(float).dropna()
    dec_gp = gp[gp.index.month == 12]
    gold_yearend_raw = dec_gp.groupby(dec_gp.index.year).last()

    data_hi = max(
        year_lo,
        int(annual_net_raw.index.max()) if len(annual_net_raw) else year_lo,
        int(gold_yearend_raw.index.max()) if len(gold_yearend_raw) else year_lo,
    )
    yr_last = min(year_hi, data_hi)
    years = list(range(year_lo, yr_last + 1))

    net_r = annual_net_raw.reindex(years)
    gp_r = gold_yearend_raw.reindex(years)

    table = pd.DataFrame(
        {
            "year": years,
            "net_purchase_tonnes": net_r.values.astype(float),
            "gold_price_yearend": gp_r.values.astype(float),
        }
    )

    print("\n=== Annual IMF World CB net purchases vs year-end gold (DataManager — December)\n")
    tbl_disp = table.copy()
    for c in ("net_purchase_tonnes", "gold_price_yearend"):
        tbl_disp[c] = tbl_disp[c].map(lambda v: f"{v:.2f}" if np.isfinite(v) else "—")
    print(tbl_disp.to_string(index=False))

    net_valid = net_r.dropna()
    pre = net_valid[net_valid.index < shift_year]
    post = net_valid[net_valid.index >= shift_year]
    mean_pre = float(pre.mean()) if len(pre) else float("nan")
    mean_post = float(post.mean()) if len(post) else float("nan")
    print(
        f"\nMean annual net purchases (IMF World, tonnes/year): "
        f"pre-{shift_year} = {mean_pre:.2f} | {shift_year}+ = {mean_post:.2f}",
        flush=True,
    )

    corr_mask = np.isfinite(net_r.values.astype(float)) & np.isfinite(
        gp_r.values.astype(float),
    )
    xv = net_r.values.astype(float)[corr_mask]
    yv = gp_r.values.astype(float)[corr_mask]
    if len(xv) >= 3 and np.nanstd(xv) > 0 and np.nanstd(yv) > 0:
        r_cc, _p_cc = pearsonr(xv, yv)
        print(
            f"Pearson corr(annual net purchases, Dec gold price): {r_cc:.4f}",
            flush=True,
        )
    elif len(xv) < 3:
        print(
            "Pearson corr(annual net purchases, Dec gold price): insufficient paired years.",
            flush=True,
        )
    else:
        print(
            "Pearson corr(annual net purchases, Dec gold price): undefined (constant series).",
            flush=True,
        )

    colors = [
        (_pos if (np.isfinite(v) and v >= 0) else _neg)
        if np.isfinite(v)
        else "rgba(0,0,0,0)"
        for v in net_r.values.astype(float).tolist()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=years,
            y=net_r.values.astype(float).tolist(),
            marker_color=colors,
            name="World net purchases",
            showlegend=False,
            hovertemplate="%{x}: %{y:,.1f} t<extra></extra>",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=gp_r.values.astype(float).tolist(),
            mode="lines+markers",
            name="Gold price (Dec)",
            showlegend=False,
            line=dict(color="#daa520", width=2.5),
            marker=dict(size=8, color="#daa520"),
            yaxis="y2",
            hovertemplate="%{x}: $%{y:,.2f}/oz<extra></extra>",
        ),
    )

    fig.update_layout(
        title=dict(
            text=(
                "Central Bank Annual Net Gold Purchases vs Gold Price (2003-2025)"
            ),
            font=dict(family="Open Sans, sans-serif", size=16),
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        height=600,
        margin=dict(l=72, r=72, t=92, b=110),
        yaxis=dict(
            title=dict(
                text="Central Bank Net Purchases (tonnes/year)",
                font=dict(family="Open Sans, sans-serif", size=12),
            ),
        ),
        yaxis2=dict(
            title=dict(
                text="Gold Price (USD/oz, year-end)",
                font=dict(family="Open Sans, sans-serif", size=12),
            ),
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        xaxis=dict(
            title="Year",
            tickmode="linear",
            dtick=1,
            tickangle=-35,
        ),
        hovermode="x unified",
    )

    fig.add_vline(
        x=shift_year,
        line_width=2,
        line_dash="dash",
        line_color="darkred",
        annotation_text="Structural shift",
        annotation_position="top",
        annotation=dict(font=dict(color="darkred", family="Open Sans, sans-serif", size=12)),
    )
    fig.add_annotation(
        text=(
            "Vertical dashed line at 2022 marks the structural shift in "
            "central bank behavior following Russia sanctions and USD reserve weaponization."
        ),
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.15,
        xanchor="center",
        yanchor="top",
        showarrow=False,
        font=dict(family="Open Sans, sans-serif", size=11, color="#333333"),
        align="center",
    )

    outp = Path(out_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(outp),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    logger.info("Wrote %s", outp)
    print(f"Saved: {outp.resolve()}\n", flush=True)
    return fig


def plot_cb_purchases_comparison(save_path: str | Path) -> go.Figure:
    """Two-panel comparison: IMF World quarterly net purchases vs WGC CB level (quarterly)."""
    _pos = "#2e7d32"
    _neg = "#c62828"

    def _empty_fig(msg: str) -> go.Figure:
        fig = go.Figure()
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        return fig

    stock = load_imf_reserves_total(config.IMF_RESERVES_TOTAL_PATH)
    if stock.empty or "World" not in stock.columns:
        logger.warning("plot_cb_purchases_comparison: missing IMF World column")
        fe = _empty_fig("Could not load IMF World gold reserves")
        _write_plotly_html_png(fe, save_path, height=520)
        return fe

    world_q = stock["World"].diff().resample("QE").sum()
    if world_q.index.tz is None:
        world_q.index = world_q.index.tz_localize("UTC")
    else:
        world_q.index = world_q.index.tz_convert("UTC")
    world_q.index = world_q.index.normalize()

    wgc = load_wgc_supply_demand()
    if wgc.empty or "central_bank_demand" not in wgc.columns:
        logger.warning(
            "plot_cb_purchases_comparison: missing WGC supply/demand or central_bank_demand"
        )
        fe = _empty_fig("Could not load WGC central bank demand")
        _write_plotly_html_png(fe, save_path, height=520)
        return fe

    cb_q = wgc["central_bank_demand"].astype(float).resample("QE").sum()
    if cb_q.index.tz is None:
        cb_q.index = cb_q.index.tz_localize("UTC")
    else:
        cb_q.index = cb_q.index.tz_convert("UTC")
    cb_q.index = cb_q.index.normalize()

    t0 = pd.Timestamp("2010-01-01", tz="UTC")
    world_q = world_q.loc[world_q.index >= t0]
    cb_q = cb_q.loc[cb_q.index >= t0]

    common = world_q.index.intersection(cb_q.index).sort_values()
    if len(common) == 0:
        logger.warning("plot_cb_purchases_comparison: no overlapping quarterly index")
        fe = _empty_fig("No overlapping quarters (IMF vs WGC) from 2010-01-01")
        _write_plotly_html_png(fe, save_path, height=520)
        return fe

    y_imf = world_q.reindex(common)
    y_wgc = cb_q.reindex(common)
    x_labels = [f"Q{((d.month - 1) // 3) + 1} {d.year}" for d in common]

    def _bar_colors(y: pd.Series) -> list[str]:
        return [
            _pos if (pd.notna(v) and v >= 0) else _neg if pd.notna(v) else "rgba(0,0,0,0)"
            for v in y
        ]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=(
            "IMF IFS: World Gold Net Purchases (quarterly)",
            "WGC: Central Bank & Other Institutions (quarterly sum)",
        ),
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=y_imf,
            marker_color=_bar_colors(y_imf),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=y_wgc,
            marker_color=_bar_colors(y_wgc),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=dict(
            text="Central Bank Gold Purchases: IMF vs WGC Comparison",
            font=dict(size=15),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        showlegend=False,
        margin=dict(l=60, r=40, t=100, b=60),
        height=900,
    )
    fig.update_yaxes(title_text="Tonnes", row=1, col=1)
    fig.update_yaxes(title_text="Tonnes", row=2, col=1)
    fig.update_xaxes(title_text="", row=2, col=1)

    _write_plotly_html_png(fig, save_path, width=1200, height=900)
    return fig


# IMF wide column names -> annual net purchases table column labels
_IMF_WIDE_ANNUAL_TABLE_COLS: dict[str, str] = {
    "Advanced Economies": "Advanced Economies",
    "Emerging and Developing Asia": "EM Asia",
    "Emerging and Developing Europe": "EM Europe",
    "Emerging Market and Developing Economies": "EM Total",
    "World": "World",
}

_IMF_ANNUAL_TABLE_COL_ORDER: tuple[str, ...] = (
    "Advanced Economies",
    "EM Asia",
    "EM Europe",
    "EM Total",
    "World",
)


def export_annual_net_purchases_table(output_dir: str | Path) -> pd.DataFrame:
    """Export annual summed net purchases (IMF wide panel) as a styled Plotly table."""
    table_title = (
        "Annual Central Bank Gold Net Purchases by Region (tonnes, IMF IFS)"
    )
    stem = Path(output_dir) / "annual_net_purchases_table"

    stock = load_imf_reserves_total(config.IMF_RESERVES_TOTAL_PATH)
    if stock.empty:
        logger.warning("export_annual_net_purchases_table: empty IMF reserves total panel")
        display = pd.DataFrame(
            [
                {
                    "Year": "—",
                    "Advanced Economies": "—",
                    "EM Asia": "—",
                    "EM Europe": "—",
                    "EM Total": "—",
                    "World": "—",
                }
            ]
        )
        _save_styled_plotly_table(display, table_title, stem, height=200)
        return pd.DataFrame()

    flow = stock.diff()
    flow_annual = flow.resample("YE").sum()
    flow_annual.index = pd.Index(flow_annual.index.year, name="Year")

    tbl = flow_annual.rename(columns=_IMF_WIDE_ANNUAL_TABLE_COLS)
    present = [c for c in _IMF_ANNUAL_TABLE_COL_ORDER if c in tbl.columns]
    tbl = tbl[present].round(1)
    display = tbl.reset_index()

    height = min(800, 80 + 28 * max(len(display), 1))
    _save_styled_plotly_table(display, table_title, stem, height=height)

    print("\n=== Annual net purchases table (IMF IFS wide panel) ===\n")
    print(display.to_string(index=False))
    print()

    return display


def load_global_direction_monthly() -> pd.Series:
    """Ternary monthly factor from WGC country-level net flows (breadth).

    +1 if the number of net-buying countries exceeds net-selling countries among
    active observations (non-NaN flows), -1 if sellers exceed buyers, 0 if counts
    tie or there are no active countries. Equivalent to buyer share among active
    countries being above, below, or exactly 50% when the active count is positive.

    Uses :func:`~data.reserve_asset_loader.load_wgc_country_reserves`, the same
    source as :func:`run_country_breadth_analysis` (WGC panel, not IMF regional
    aggregates).

    Returns:
        Series named ``global_direction`` with values ``-1``, ``0``, or ``1``,
        UTC month-end index. Empty if the WGC panel cannot be loaded.
    """
    df = load_wgc_country_reserves(config.WGC_GOLD_RESERVES_PATH)
    if df.empty:
        logger.warning("load_global_direction_monthly: empty WGC country reserves")
        return pd.Series(dtype=np.int8, name="global_direction")
    n_buyers = (df > 0).sum(axis=1)
    n_sellers = (df < 0).sum(axis=1)
    direction = np.where(
        n_buyers > n_sellers,
        1,
        np.where(n_buyers < n_sellers, -1, 0),
    ).astype(np.int8)
    return pd.Series(direction, index=df.index, name="global_direction")


def load_buyer_ratio_monthly() -> pd.Series:
    """Share of net-buying countries among active buyers + sellers (WGC country panel).

    ``n_buyers / (n_buyers + n_sellers)`` when that sum is positive; otherwise NaN.
    Matches the ``buyer_ratio`` series in :func:`run_country_breadth_analysis`.

    Returns:
        Series ``buyer_ratio`` with the same month-end UTC index as the WGC panel.
    """
    df = load_wgc_country_reserves(config.WGC_GOLD_RESERVES_PATH)
    if df.empty:
        logger.warning("load_buyer_ratio_monthly: empty WGC country reserves")
        return pd.Series(dtype=float, name="buyer_ratio")
    n_buyers = (df > 0).sum(axis=1)
    n_sellers = (df < 0).sum(axis=1)
    denom = n_buyers + n_sellers
    ratio = (n_buyers / denom).mask(denom == 0)
    return ratio.astype(float).rename("buyer_ratio")


def _prepare_five_factor_style_inputs() -> dict[str, Any]:
    """Match :func:`analysis.joint_regression._prepare_five_factor_inputs` (complete-case panel)."""
    dm = DataManager()
    monthly = dm.load_monthly_dataset()

    need_monthly = [
        "gold_log_return",
        "tips_change",
        "dxy_log_return",
        "etf_demand_change",
    ]
    miss_m = [c for c in need_monthly if c not in monthly.columns]
    if miss_m:
        raise ValueError(f"Monthly dataset missing columns: {miss_m}")

    etf = monthly["etf_demand_change"].astype(float)
    etf_mu = float(etf.mean())
    etf_sig = float(etf.std(ddof=1))
    if not np.isfinite(etf_sig) or etf_sig == 0.0:
        raise ValueError("etf_demand_change has zero or invalid std for z-scoring")

    if "em_aaa_spread_change" not in monthly.columns:
        raise ValueError("Monthly dataset needs em_aaa_spread_change")
    em_aaa_d = monthly["em_aaa_spread_change"].astype(float)

    gdir = load_global_direction_monthly()
    if gdir.empty:
        raise ValueError(
            "global_direction is empty — check WGC country reserves file "
            f"({config.WGC_GOLD_RESERVES_PATH})"
        )

    etf_z = (etf - etf_mu) / etf_sig
    etf_z.name = "etf_flow_zscore"

    return {
        "monthly": monthly,
        "gdir": gdir,
        "etf_z": etf_z,
        "em_aaa_d": em_aaa_d,
    }


def _build_five_factor_style_merged_panel(
    p: dict[str, Any],
    dropna: bool = True,
) -> pd.DataFrame:
    """Match :func:`analysis.joint_regression._build_merged_panel`."""
    monthly = p["monthly"]
    work = pd.DataFrame(
        {
            "gold_log_return": monthly["gold_log_return"].astype(float),
            "tips_change": monthly["tips_change"].astype(float),
            "dxy_log_return": monthly["dxy_log_return"].astype(float),
            "etf_flow_zscore": p["etf_z"].astype(float),
            "em_aaa_spread_change": p["em_aaa_d"].astype(float),
        }
    )
    work = work.join(p["gdir"].astype(float), how="inner")
    if dropna:
        work = work.dropna()
    return work


def five_factor_complete_cases_panel() -> pd.DataFrame:
    """Same complete-case monthly rows as :func:`analysis.joint_regression.run_five_factor_ols`."""
    p = _prepare_five_factor_style_inputs()
    work = _build_five_factor_style_merged_panel(p, dropna=True)
    if len(work) < 20:
        raise ValueError(f"Insufficient rows after inner join and dropna: N={len(work)}")
    return work


def global_direction_regression_panel() -> pd.DataFrame:
    """``gold_log_return`` and ``global_direction`` for the joint-regression sample."""
    w = five_factor_complete_cases_panel()
    return w[["gold_log_return", "global_direction"]].copy()


def diagnose_global_direction(output_dir: str | Path | None = None) -> None:
    """Console + rolling-mean chart for ``global_direction`` (reserve asset outputs)."""
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    work = global_direction_regression_panel()
    g = work["global_direction"].astype(float)
    n = len(work)

    print("\n" + "=" * 72)
    print("DIAGNOSTIC: global_direction (full regression sample)")
    print("=" * 72)
    print(f"N = {n}  |  {work.index.min()}  to  {work.index.max()}\n")

    print("1) value_counts (-1 / 0 / +1) and fractions:")
    for val, label in [(-1.0, "-1"), (0.0, "0"), (1.0, "+1")]:
        cnt = int((g == val).sum())
        frac = cnt / n if n else 0.0
        print(f"   {label:>3s}:  count = {cnt:4d}   fraction = {frac:.4f}")
    gm = float(g.mean())
    gs = float(g.std(ddof=1))
    print(f"   global_direction mean = {gm:.6f}   std = {gs:.6f}\n")

    print("2) Augmented Dickey–Fuller test on global_direction:")
    adf_out = adfuller(g.values, autolag="AIC")
    print(f"   ADF statistic = {float(adf_out[0]):.6f}")
    print(f"   p-value       = {float(adf_out[1]):.6g}")
    print(f"   used lag      = {int(adf_out[2])}")
    print(f"   nobs          = {int(adf_out[3])}")
    print(f"   critical vals = {adf_out[4]}")
    print(
        "   (Bounded {-1,0,+1} series; ADF often indicates stationarity by construction.)\n"
    )

    cutoff = pd.Timestamp("2010-01-01", tz="UTC")
    if work.index.tz is None:
        idx = work.index.tz_localize("UTC")
    else:
        idx = work.index
    pre_mask = idx < cutoff
    post_mask = idx >= cutoff
    pre = work.loc[pre_mask]
    post = work.loc[post_mask]

    print("3) Split-sample diagnostic (split at 2010-01-01):")
    for name, half in [("Pre-2010", pre), ("Post-2010 (incl.)", post)]:
        gh = half["global_direction"].astype(float)
        yh = half["gold_log_return"].astype(float)
        nh = len(half)
        p0 = half.index.min() if nh else None
        p1 = half.index.max() if nh else None
        print(f"\n   --- {name} ---")
        if nh == 0:
            print("   (no rows)")
            continue
        print(f"   period: {p0} to {p1}   N = {nh}", flush=True)
        print("   value_counts:")
        print(gh.value_counts().sort_index().to_string(), flush=True)
        print(
            f"   global_direction mean = {float(gh.mean()):.6f}   "
            f"std = {float(gh.std(ddof=1)):.6f}",
            flush=True,
        )
        print(f"   mean gold_log_return    = {float(yh.mean()):.6f}", flush=True)

    roll = g.rolling(window=24, min_periods=24).mean()
    roll_valid = roll.dropna()
    print("\n4) Rolling 24-month mean of global_direction:")
    if roll_valid.empty:
        print("   (no complete windows)\n")
    else:
        print(
            f"   min = {float(roll_valid.min()):.6f}   "
            f"max = {float(roll_valid.max()):.6f}   "
            f"mean = {float(roll_valid.mean()):.6f}\n",
            flush=True,
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=work.index,
            y=roll.values,
            mode="lines",
            name="24m rolling mean",
            line=dict(width=2, color="#1f77b4"),
        )
    )
    for yref, color in [(-1.0, "#d62728"), (0.0, "#7f7f7f"), (1.0, "#2ca02c")]:
        fig.add_hline(
            y=yref,
            line_dash="dash",
            line_color=color,
            opacity=0.7,
        )
    fig.update_layout(
        title="Rolling 24-month mean of global_direction — detecting regime shift",
        xaxis_title="Date",
        yaxis_title="Rolling mean",
        template="plotly_white",
        hovermode="x unified",
        yaxis=dict(range=[-1.15, 1.15]),
        height=520,
        margin=dict(l=60, r=60, t=80, b=60),
    )
    roll_stem = out / "global_direction_rolling_mean"
    _write_plotly_html_png(fig, roll_stem, width=1200, height=520)
    logger.info("Wrote rolling-mean chart: %s", roll_stem.with_suffix(".html"))
    print(f"   Chart saved: {roll_stem.with_suffix('.html')}\n")

    mean_pre = (
        float(pre["global_direction"].astype(float).mean()) if len(pre) else float("nan")
    )
    mean_post = (
        float(post["global_direction"].astype(float).mean()) if len(post) else float("nan")
    )
    print(
        "5) Regime-shift interpretation "
        "(|mean_post − mean_pre| of global_direction across 2010 split):"
    )
    if not (np.isfinite(mean_pre) and np.isfinite(mean_post)):
        print("   (insufficient data in one sub-sample)\n")
    elif abs(mean_post - mean_pre) > 0.5:
        print(
            '   WARNING: global_direction has a regime shift — the single-factor '
            "coefficient is partially capturing a pre/post-2010 level shift in "
            "gold returns, not monthly signal.\n"
        )
    else:
        print(
            "   OK: global_direction has consistent variation across sub-samples.\n"
        )

    print("=" * 72 + "\n")


def run_global_direction_single_factor(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Univariate OLS: ``gold_log_return`` ~ ``global_direction`` (HAC SE, lag 4)."""
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    work = global_direction_regression_panel()
    t0 = work.index.min()
    t1 = work.index.max()
    period_str = f"{t0.strftime('%Y-%m-%d')} to {t1.strftime('%Y-%m-%d')}"

    print("\n" + "=" * 72)
    print("Single-factor OLS: gold_log_return ~ global_direction (HAC / NW, maxlags=4)")
    print("=" * 72)
    print(
        f"Sample (same as five-factor merged panel): {period_str}  |  N = {len(work)}",
        flush=True,
    )
    print()

    y = work["gold_log_return"].astype(float)
    X = sm.add_constant(work[["global_direction"]].astype(float), prepend=True)
    results = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})

    print(results.summary())
    print()

    g = work["global_direction"].astype(float)
    print("global_direction — value_counts (sample):")
    print(g.value_counts().sort_index().to_string(), flush=True)
    print()

    gl = work["gold_log_return"].astype(float)
    for label, val in [("+1", 1.0), ("-1", -1.0), ("0", 0.0)]:
        mask = g == val
        if mask.any():
            print(
                f"mean gold_log_return when global_direction == {label}: "
                f"{float(gl.loc[mask].mean()):.6f}",
                flush=True,
            )
    print()

    ci = results.conf_int(alpha=0.05)
    dash = "—"
    table_rows: list[dict[str, str]] = []
    for name in results.params.index:
        disp_name = "Intercept" if str(name) == "const" else str(name)
        lo, hi = float(ci.loc[name, 0]), float(ci.loc[name, 1])
        pval = float(results.pvalues[name])
        table_rows.append(
            {
                "Variable": disp_name,
                "Coefficient": f"{float(results.params[name]):.6f}",
                "Std Error (HAC)": f"{float(results.bse[name]):.6f}",
                "t-stat": f"{float(results.tvalues[name]):.4f}",
                "p-value": f"{pval:.6g}",
                "95% CI Lower": f"{lo:.6f}",
                "95% CI Upper": f"{hi:.6f}",
                "Significant?": "Yes" if pval < 0.05 else "No",
            }
        )

    f_stat = float(results.fvalue) if results.fvalue is not None else float("nan")
    f_p = float(results.f_pvalue) if results.f_pvalue is not None else float("nan")

    footer = [
        {
            "Variable": "N",
            "Coefficient": str(int(results.nobs)),
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
        {
            "Variable": "R²",
            "Coefficient": f"{float(results.rsquared):.6f}",
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
        {
            "Variable": "Adj R²",
            "Coefficient": f"{float(results.rsquared_adj):.6f}",
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
        {
            "Variable": "F-statistic",
            "Coefficient": f"{f_stat:.4f}" if np.isfinite(f_stat) else dash,
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
        {
            "Variable": "F p-value",
            "Coefficient": f"{f_p:.6g}" if np.isfinite(f_p) else dash,
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
        {
            "Variable": "Sample period",
            "Coefficient": period_str,
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
    ]
    display_df = pd.DataFrame(
        table_rows + footer,
        columns=[
            "Variable",
            "Coefficient",
            "Std Error (HAC)",
            "t-stat",
            "p-value",
            "95% CI Lower",
            "95% CI Upper",
            "Significant?",
        ],
    )

    stem = out / "global_direction_single_factor"
    table_title = (
        "Single-Factor OLS: gold_log_return ~ global_direction (HAC SE, lag 4)"
    )
    th = min(900, 80 + 28 * len(display_df))
    _save_styled_plotly_table(display_df, table_title, stem, height=th)
    logger.info("Wrote global direction single-factor table: %s", stem.with_suffix(".html"))

    return {
        "results": results,
        "panel": work,
        "paths": {"html": stem.with_suffix(".html")},
    }


def _hac_univariate_regression(
    y: pd.Series,
    x: pd.Series,
    x_col: str,
) -> tuple[Any, pd.DataFrame]:
    """OLS(y ~ x) with HAC cov, ``x_col`` name for the slope parameter."""
    d = pd.concat([y.rename("gold_log_return"), x.rename(x_col)], axis=1).dropna()
    yv = d["gold_log_return"].astype(float)
    X = sm.add_constant(d[[x_col]].astype(float), prepend=True)
    res = sm.OLS(yv, X).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    return res, d


def run_global_direction_three_versions(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Three HAC univariate specs for ``gold_log_return`` vs reserve direction / break."""
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    panel = five_factor_complete_cases_panel()
    cutoff = pd.Timestamp("2010-01-01", tz="UTC")
    idx = panel.index
    if idx.tz is None:
        idx_u = idx.tz_localize("UTC")
    else:
        idx_u = idx.tz_convert("UTC")
    post_2010 = pd.Series(
        (idx_u >= cutoff).astype(float),
        index=panel.index,
        name="post_2010",
    )

    versions: list[dict[str, Any]] = [
        {
            "id": "A",
            "version_label": "Regime level (±1/0)",
            "regressor_label": "global_direction",
            "interpretation": (
                "Captures the average return difference between net-buying regimes "
                "and net-selling regimes — mostly a pre/post-2010 level shift."
            ),
            "x": panel["global_direction"].astype(float),
            "x_col": "global_direction",
        },
        {
            "id": "B",
            "version_label": "Monthly Δ direction",
            "regressor_label": "Monthly Δ direction",
            "interpretation": (
                "Captures month-over-month flips in central bank direction — cleaner "
                "monthly signal but noisier, expected to be weak."
            ),
            "x": panel["global_direction"].astype(float).diff(),
            "x_col": "g_diff",
        },
        {
            "id": "C",
            "version_label": "Post-2010 dummy",
            "regressor_label": "post_2010",
            "interpretation": (
                "Explicitly models the pre-2010 vs post-2010 regime shift as a "
                "structural break, no reserve asset signal."
            ),
            "x": post_2010.astype(float),
            "x_col": "post_2010",
        },
    ]

    dash = "—"
    table_rows: list[dict[str, str]] = []
    all_results: dict[str, Any] = {}

    print("\n" + "=" * 72)
    print("Three univariate specs: gold_log_return ~ direction (HAC, maxlags=4)")
    print("=" * 72)

    for spec in versions:
        vid = spec["id"]
        res, d = _hac_univariate_regression(
            panel["gold_log_return"].astype(float),
            spec["x"],
            spec["x_col"],
        )
        all_results[vid] = res
        xc = spec["x_col"]
        beta = float(res.params[xc])
        bse = float(res.bse[xc])
        tv = float(res.tvalues[xc])
        pv = float(res.pvalues[xc])
        ci = res.conf_int(alpha=0.05).loc[xc]
        lo, hi = float(ci[0]), float(ci[1])
        ci_str = f"[{lo:.6f}, {hi:.6f}]"
        xsample = d[xc].astype(float)
        xm = float(xsample.mean())
        xs = float(xsample.std(ddof=1))

        t0 = d.index.min()
        t1 = d.index.max()
        period_str = f"{t0.strftime('%Y-%m-%d')} to {t1.strftime('%Y-%m-%d')}"
        nobs = int(res.nobs)

        print(f"\n--- Version {vid}: {spec['version_label']} ---")
        print(f"    {spec['interpretation']}")
        print(f"    Sample: {period_str}  |  N = {nobs}")
        print(
            f"    β = {beta:.6f}  HAC SE = {bse:.6f}  t = {tv:.4f}  p = {pv:.6g}  "
            f"95% CI = {ci_str}",
            flush=True,
        )
        print(
            f"    R² = {float(res.rsquared):.6f}  Adj R² = {float(res.rsquared_adj):.6f}",
            flush=True,
        )
        print(
            f"    Regressor mean = {xm:.6f}  std = {xs:.6f}",
            flush=True,
        )

        table_rows.append(
            {
                "Version": f"{vid}: {spec['version_label']}",
                "Regressor": spec["regressor_label"],
                "β": f"{beta:.6f}",
                "HAC SE": f"{bse:.6f}",
                "t-stat": f"{tv:.4f}",
                "p-value": f"{pv:.6g}",
                "95% CI": ci_str,
                "Significant?": "Yes" if pv < 0.05 else "No",
                "R²": f"{float(res.rsquared):.6f}",
                "N": str(nobs),
            }
        )

    interpret_lines = [
        "Version A captures time-averaged regime premium, not monthly signal.",
        "Version B captures monthly signal but is expected noisy.",
        "Version C isolates the structural break cleanly.",
        "If A's coefficient ≈ C's coefficient × (post-2010 mean − pre-2010 mean of "
        "global_direction), then A is mechanically equivalent to C — meaning reserve "
        "asset identity shows up in monthly regression only as a regime-level shift, "
        "not as a persistent monthly driver.",
    ]
    for line in interpret_lines:
        table_rows.append(
            {
                "Version": "—",
                "Regressor": line,
                "β": dash,
                "HAC SE": dash,
                "t-stat": dash,
                "p-value": dash,
                "95% CI": dash,
                "Significant?": dash,
                "R²": dash,
                "N": dash,
            }
        )

    display_df = pd.DataFrame(
        table_rows,
        columns=[
            "Version",
            "Regressor",
            "β",
            "HAC SE",
            "t-stat",
            "p-value",
            "95% CI",
            "Significant?",
            "R²",
            "N",
        ],
    )
    stem = out / "global_direction_three_versions"
    table_title = (
        "gold_log_return ~ Central Bank Direction: Three Specifications (HAC SE, lag 4)"
    )
    th = min(1000, 120 + 28 * len(display_df))
    _save_styled_plotly_table(display_df, table_title, stem, height=th)
    logger.info("Wrote three-version table: %s", stem.with_suffix(".html"))
    print(f"\nSaved table: {stem.with_suffix('.html')}\n")

    return {"results": all_results, "paths": {"html": stem.with_suffix(".html")}}


def run_country_breadth_analysis(output_dir: str | Path) -> dict[str, pd.DataFrame]:
    """WGC country-level panel: breadth (buyers vs sellers), total net, chart + table.

    Loads monthly net purchase (or net change) per country from
    :func:`~data.reserve_asset_loader.load_wgc_country_reserves`. For each month,
    counts countries with positive, negative, or zero values (NaNs excluded from
    counts) and sums net purchases across countries.

    Args:
        output_dir: Directory for ``country_breadth_chart``,
            ``country_breadth_table``, ``buy_sell_breakdown_chart``,
            ``country_sentiment_chart``,
            ``buyer_ratio_analysis`` (combined ADF + ``gold_log_return ~ buyer_ratio``
            OLS tables) stem (HTML + PNG).

    Returns:
        Dict with ``monthly`` and ``annual`` summary DataFrames (empty if no data).
    """
    out = Path(output_dir)
    chart_stem = out / "country_breadth_chart"
    sentiment_stem = out / "country_sentiment_chart"
    table_stem = out / "country_breadth_table"
    table_title = "Annual Central Bank Gold Purchase Breadth (WGC)"
    chart_title = "Global Central Bank Gold Purchases: Country Breadth"

    df = load_wgc_country_reserves(config.WGC_GOLD_RESERVES_PATH)
    if df.empty:
        logger.warning("run_country_breadth_analysis: empty WGC country reserves")
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="Could not load WGC country reserves",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        _write_plotly_html_png(empty_fig, chart_stem, height=400)
        _write_plotly_html_png(empty_fig, out / "buy_sell_breakdown_chart", height=400)
        _write_plotly_html_png(empty_fig, sentiment_stem, height=400)
        placeholder = pd.DataFrame(
            [
                {
                    "Year": "—",
                    "Avg buyers": "—",
                    "Avg sellers": "—",
                    "Total net purchase": "—",
                }
            ]
        )
        _save_styled_plotly_table(placeholder, table_title, table_stem, height=200)
        _ph = pd.DataFrame([{"Test": "—", "Value": "—"}])
        _ph_reg = pd.DataFrame(
            [
                {
                    "": "—",
                    "coef": "—",
                    "std err": "—",
                    "t-stat": "—",
                    "p-value": "—",
                }
            ]
        )
        _save_buyer_ratio_combined_analysis(_ph, _ph_reg, out / "buyer_ratio_analysis")
        return {"monthly": pd.DataFrame(), "annual": pd.DataFrame()}

    n_buyers = (df > 0).sum(axis=1)
    n_sellers = (df < 0).sum(axis=1)
    n_neutral = (df == 0).sum(axis=1)
    total_buy = df.where(df > 0).sum(axis=1)
    total_sell = df.where(df < 0).sum(axis=1)
    total = df.sum(axis=1, skipna=True)

    monthly = pd.DataFrame(
        {
            "n_buyers": n_buyers,
            "n_sellers": n_sellers,
            "n_neutral": n_neutral,
            "total_buy": total_buy,
            "total_sell": total_sell,
            "total": total,
        }
    )

    denom = monthly["n_buyers"] + monthly["n_sellers"]
    monthly["buyer_ratio"] = (monthly["n_buyers"] / denom).mask(denom == 0)
    monthly["direction"] = np.where(
        monthly["n_buyers"] > monthly["n_sellers"], 1, -1
    ).astype(np.int8)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.52, 0.48],
    )
    fig.add_trace(
        go.Bar(
            x=monthly.index,
            y=monthly["n_buyers"],
            name="Buyers",
            marker_color="#2e7d32",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=monthly.index,
            y=monthly["n_sellers"],
            name="Sellers",
            marker_color="#c62828",
        ),
        row=1,
        col=1,
    )
    bar_colors = [
        "#2e7d32"
        if (pd.notna(v) and v >= 0)
        else "#c62828"
        if pd.notna(v)
        else "rgba(0,0,0,0)"
        for v in monthly["total"]
    ]
    fig.add_trace(
        go.Bar(
            x=monthly.index,
            y=monthly["total"],
            marker_color=bar_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        title=dict(text=chart_title, font=dict(size=15)),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        barmode="stack",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=100, b=60),
        height=720,
    )
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_yaxes(title_text="Tonnes", row=2, col=1)
    fig.update_xaxes(title_text="", row=2, col=1)
    _write_plotly_html_png(fig, chart_stem, width=1200, height=720)

    breakdown_stem = out / "buy_sell_breakdown_chart"
    breakdown_title = (
        "Monthly Central Bank Gold Purchases: Buy vs Sell Breakdown"
    )
    fig_bs = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=(
            "Total Net Purchase (tonnes)",
            "Total Buy Amount (tonnes)",
            "Total Sell Amount (tonnes)",
        ),
        vertical_spacing=0.06,
    )
    net_colors_bs = [
        "#2e7d32"
        if (pd.notna(v) and v >= 0)
        else "#c62828"
        if pd.notna(v)
        else "rgba(0,0,0,0)"
        for v in monthly["total"]
    ]
    fig_bs.add_trace(
        go.Bar(
            x=monthly.index,
            y=monthly["total"],
            marker_color=net_colors_bs,
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig_bs.add_trace(
        go.Bar(
            x=monthly.index,
            y=monthly["total_buy"],
            marker_color="#2e7d32",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig_bs.add_trace(
        go.Bar(
            x=monthly.index,
            y=monthly["total_sell"],
            marker_color="#c62828",
            showlegend=False,
        ),
        row=3,
        col=1,
    )
    fig_bs.update_layout(
        title=dict(text=breakdown_title, font=dict(size=15)),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        margin=dict(l=60, r=40, t=120, b=60),
        height=960,
        showlegend=False,
    )
    for r in range(1, 4):
        fig_bs.update_yaxes(title_text="Tonnes", row=r, col=1)
    fig_bs.update_xaxes(title_text="", row=3, col=1)
    _write_plotly_html_png(fig_bs, breakdown_stem, width=1200, height=960)

    total_countries = len(df.columns)

    # Sentiment: buyer ratio (active countries only) + global direction
    x_sent = monthly.index
    n_m = len(x_sent)
    half = np.full(n_m, 0.5)
    ones = np.ones(n_m)
    zeros = np.zeros(n_m)
    fig_s = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.55, 0.45],
        subplot_titles=(
            "Buyer Ratio = Buyers / (Active Countries)",
            "Global Direction (buyers > sellers?)",
        ),
    )
    fig_s.add_trace(
        go.Scatter(
            x=x_sent,
            y=zeros,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig_s.add_trace(
        go.Scatter(
            x=x_sent,
            y=half,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(239, 154, 154, 0.35)",
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig_s.add_trace(
        go.Scatter(
            x=x_sent,
            y=half,
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig_s.add_trace(
        go.Scatter(
            x=x_sent,
            y=ones,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(165, 214, 167, 0.45)",
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig_s.add_trace(
        go.Scatter(
            x=x_sent,
            y=half,
            mode="lines",
            line=dict(color="rgba(80,80,80,0.7)", width=1, dash="dash"),
            name="50%",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig_s.add_trace(
        go.Scatter(
            x=x_sent,
            y=monthly["buyer_ratio"],
            mode="lines",
            line=dict(color="#1565c0", width=2),
            name="Buyer ratio",
        ),
        row=1,
        col=1,
    )
    dir_colors = [
        "#2e7d32" if d == 1 else "#c62828" for d in monthly["direction"]
    ]
    fig_s.add_trace(
        go.Bar(
            x=x_sent,
            y=monthly["direction"],
            marker_color=dir_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    sentiment_title = (
        f"Central Bank Gold Purchase Sentiment Indicators<br>"
        f"(based on {total_countries} countries, WGC data)"
    )
    sentiment_note = (
        "Note: Active Countries = countries with non-zero, non-NaN net purchases in that month. "
        f"Total dataset covers {total_countries} countries."
    )
    fig_s.update_layout(
        title=dict(
            text=sentiment_title,
            font=dict(size=15),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        margin=dict(l=60, r=40, t=100, b=80),
        height=800,
    )
    fig_s.add_annotation(
        text=sentiment_note,
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.08,
        showarrow=False,
        font=dict(size=10),
        align="center",
    )
    fig_s.update_yaxes(
        range=[0, 1],
        tickformat=".0%",
        title_text="",
        row=1,
        col=1,
    )
    fig_s.update_yaxes(
        tickvals=[-1, 1],
        ticktext=["Net selling", "Net buying"],
        title_text="",
        row=2,
        col=1,
    )
    fig_s.update_xaxes(title_text="", row=2, col=1)
    _write_plotly_html_png(fig_s, sentiment_stem, width=1200, height=800)

    _reg_ph = pd.DataFrame(
        [
            {
                "": "—",
                "coef": "—",
                "std err": "—",
                "t-stat": "—",
                "p-value": "—",
            }
        ]
    )

    buyer_ratio_series = monthly["buyer_ratio"].dropna()
    if len(buyer_ratio_series) < 5:
        logger.warning(
            "run_country_breadth_analysis: insufficient buyer_ratio for ADF (n=%s)",
            len(buyer_ratio_series),
        )
        pretest_df = pd.DataFrame(
            [{"Test": "—", "Value": "Insufficient observations"}]
        )
    else:
        try:
            adf_stat, adf_pval, lags, _, _, _ = adfuller(
                buyer_ratio_series.astype(float),
                autolag="AIC",
            )
            pretest_df = pd.DataFrame(
                [
                    {"Test": "ADF Statistic", "Value": round(float(adf_stat), 4)},
                    {"Test": "ADF p-value", "Value": round(float(adf_pval), 6)},
                    {
                        "Test": "Stationary?",
                        "Value": "Yes" if adf_pval < 0.05 else "No",
                    },
                    {"Test": "Lags Used", "Value": int(lags)},
                ]
            )
        except Exception as e:
            logger.warning("run_country_breadth_analysis: ADF failed: %s", e)
            pretest_df = pd.DataFrame(
                [{"Test": "—", "Value": f"ADF error: {e}"}]
            )

    dm = DataManager()
    monthly_df = dm.load_monthly_dataset()
    if "gold_log_return" not in monthly_df.columns:
        logger.error(
            "run_country_breadth_analysis: monthly_df missing gold_log_return"
        )
        reg_display = _reg_ph.copy()
    else:
        md = monthly_df.copy()
        if md.index.tz is None:
            md.index = md.index.tz_localize("UTC")
        else:
            md.index = md.index.tz_convert("UTC")
        t_start = pd.Timestamp("2002-01-01", tz="UTC")
        panel = monthly[["buyer_ratio"]].join(
            md[["gold_log_return"]],
            how="inner",
        )
        panel = panel.loc[panel.index >= t_start].dropna()
        if len(panel) < 10:
            logger.warning(
                "run_country_breadth_analysis: insufficient rows for OLS (n=%s)",
                len(panel),
            )
            reg_display = _reg_ph.copy()
        elif float(panel["buyer_ratio"].astype(float).std(ddof=1) or 0.0) == 0.0:
            logger.warning(
                "run_country_breadth_analysis: buyer_ratio has zero variance"
            )
            reg_display = _reg_ph.copy()
        else:
            y = panel["gold_log_return"].astype(float)
            X = sm.add_constant(panel["buyer_ratio"].astype(float))
            ols_res = sm.OLS(y, X).fit()
            reg_display = _buyer_ratio_ols_display_table(ols_res)

    _save_buyer_ratio_combined_analysis(
        pretest_df,
        reg_display,
        out / "buyer_ratio_analysis",
    )

    print("\n=== ADF: buyer_ratio (WGC breadth) ===\n")
    print(pretest_df.to_string(index=False))
    print()
    print("\n=== OLS: gold_log_return ~ buyer_ratio (WGC) ===\n")
    print(reg_display.to_string(index=False))
    print()

    avg_buyers = monthly["n_buyers"].resample("YE").mean()
    avg_sellers = monthly["n_sellers"].resample("YE").mean()
    total_net = monthly["total"].resample("YE").sum()
    annual_display = pd.DataFrame(
        {
            "Year": avg_buyers.index.year,
            "Avg buyers": np.round(avg_buyers.values, 1),
            "Avg sellers": np.round(avg_sellers.values, 1),
            "Total net purchase": np.round(total_net.values, 1),
        }
    )
    th = min(800, 80 + 28 * max(len(annual_display), 1))
    _save_styled_plotly_table(annual_display, table_title, table_stem, height=th)

    print("\n=== Country breadth (WGC) — annual summary ===\n")
    print(annual_display.to_string(index=False))
    print()

    return {"monthly": monthly, "annual": annual_display}


def plot_annual_net_purchases(
    flow_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Grouped bars: annual net purchases by region (DM, EM Asia, EM Europe)."""
    flow_df = flow_df[flow_df.index.year >= 1957]
    sub = flow_df[[c for c in _FLOW_THREE if c in flow_df.columns]]
    if sub.empty:
        fig = go.Figure()
        _write_plotly_html_png(fig, save_path, height=500)
        return fig
    annual = sub.resample("YE").sum()
    years = annual.index.year
    colors = _region_colors()
    labels = {"dm": "DM", "em_asia": "EM Asia", "em_europe": "EM Europe"}
    fig = go.Figure()
    for col in sub.columns:
        fig.add_trace(
            go.Bar(
                x=years,
                y=annual[col],
                name=labels.get(col, col),
                marker_color=colors.get(col),
            )
        )
    if "em_asia" in annual.columns:
        pboc_annual = annual[annual.index.year.isin(PBOC_SPIKE_YEARS)]
        if not pboc_annual.empty:
            fig.add_trace(
                go.Scatter(
                    x=pboc_annual.index.year,
                    y=pboc_annual["em_asia"],
                    mode="markers",
                    marker=dict(color="red", size=10, symbol="circle"),
                    name="PBOC disclosure",
                    showlegend=True,
                )
            )

    fig.update_layout(
        title="Annual Net Gold Purchases by Region",
        template="plotly_white",
        barmode="group",
        font=dict(family="Open Sans, sans-serif", size=12),
        xaxis=dict(title="Year", type="category"),
        yaxis=dict(title="Annual net purchases (tonnes)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=80, b=60),
        height=640,
    )
    _write_plotly_html_png(fig, save_path, height=640)
    return fig


def plot_annual_net_purchases_subplots(
    flow_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Three stacked subplots: annual net purchases for DM, EM Asia, EM Europe.

    EM Asia panel adds red markers for PBOC disclosure years (2001, 2002, 2009, 2015).
    """
    flow_df = flow_df[flow_df.index.year >= 1957].copy()
    sub = flow_df[[c for c in _FLOW_THREE if c in flow_df.columns]]
    if sub.empty:
        fig = go.Figure()
        _write_plotly_html_png(fig, save_path, height=500)
        return fig

    annual = sub.resample("YE").sum()
    years = annual.index.year
    colors = _region_colors()
    subplot_titles = ("DM", "EM Asia", "EM Europe")

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=subplot_titles,
    )

    for i, col in enumerate(_FLOW_THREE, start=1):
        if col not in annual.columns:
            continue
        yvals = annual[col]
        fig.add_trace(
            go.Bar(
                x=years,
                y=yvals,
                marker_color=colors.get(col, "#333333"),
                showlegend=False,
            ),
            row=i,
            col=1,
        )
        if col == "em_asia":
            pboc_annual = annual[annual.index.year.isin(PBOC_SPIKE_YEARS)]
            if not pboc_annual.empty and "em_asia" in pboc_annual.columns:
                fig.add_trace(
                    go.Scatter(
                        x=pboc_annual.index.year,
                        y=pboc_annual["em_asia"],
                        mode="markers",
                        marker=dict(color="red", size=10, symbol="circle"),
                        showlegend=False,
                    ),
                    row=2,
                    col=1,
                )

    fig.update_layout(
        title=dict(
            text="Annual Net Gold Purchases by Region",
            font=dict(size=15),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        showlegend=False,
        margin=dict(l=60, r=40, t=90, b=60),
        height=900,
    )
    fig.update_xaxes(title_text="Year", type="category", row=3, col=1)
    fig.update_yaxes(title_text="Tonnes", row=1, col=1)
    fig.update_yaxes(title_text="Tonnes", row=2, col=1)
    fig.update_yaxes(title_text="Tonnes", row=3, col=1)

    _write_plotly_html_png(fig, save_path, width=1200, height=900)
    return fig


def plot_stacked_annual_flows(
    flow_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Stacked annual net purchases (composition by region)."""
    sub = flow_df[[c for c in _FLOW_THREE if c in flow_df.columns]]
    if sub.empty:
        fig = go.Figure()
        _write_plotly_html_png(fig, save_path, height=500)
        return fig
    annual = sub.resample("YE").sum()
    years = annual.index.year.astype(str)
    colors = _region_colors()
    labels = {"dm": "DM", "em_asia": "EM Asia", "em_europe": "EM Europe"}
    fig = go.Figure()
    for col in sub.columns:
        fig.add_trace(
            go.Bar(
                x=years,
                y=annual[col],
                name=labels.get(col, col),
                marker_color=colors.get(col),
            )
        )
    fig.update_layout(
        title="Annual Net Gold Purchases: Composition by Region",
        template="plotly_white",
        barmode="relative",
        font=dict(family="Open Sans, sans-serif", size=12),
        xaxis=dict(title="Year", type="category"),
        yaxis=dict(title="Annual net purchases (tonnes)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=80, b=60),
        height=640,
    )
    year_cats = set(years.tolist())
    for date_str in RESERVE_ASSET_KEY_EVENTS:
        ycat = str(pd.Timestamp(date_str).year)
        if ycat in year_cats:
            fig.add_vline(
                x=ycat,
                line=dict(color="rgba(80,80,80,0.45)", width=1, dash="dash"),
            )
    _write_plotly_html_png(fig, save_path, height=640)
    return fig


def plot_rolling_5y_purchases(
    flow_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """60-month rolling sum of net purchases."""
    sub = flow_df[[c for c in _FLOW_THREE if c in flow_df.columns]]
    if sub.empty:
        fig = go.Figure()
        _write_plotly_html_png(fig, save_path, height=500)
        return fig
    roll = sub.rolling(60, min_periods=12).sum()
    colors = _region_colors()
    labels = {"dm": "DM", "em_asia": "EM Asia", "em_europe": "EM Europe"}
    fig = go.Figure()
    for col in sub.columns:
        fig.add_trace(
            go.Scatter(
                x=roll.index,
                y=roll[col],
                mode="lines",
                name=labels.get(col, col),
                line=dict(width=2, color=colors.get(col)),
            )
        )
    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1)
    _add_event_vlines(fig, roll.dropna(how="all"))
    fig.update_layout(
        title="5-Year Rolling Cumulative Net Gold Purchases",
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        xaxis=dict(title=""),
        yaxis=dict(title="Rolling 60m sum (tonnes)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    _write_plotly_html_png(fig, save_path, height=640)
    return fig


def compute_full_sample_correlation(
    flow_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """3x3 partial Pearson correlation heatmap (DM, EM Asia, EM Europe), controlling for PBOC months."""
    labels_short = {"dm": "DM", "em_asia": "EM Asia", "em_europe": "EM Europe"}
    cm = _partial_corr_matrix_control_pboc(flow_df)
    if cm.empty or len(cm) < 2:
        fig = go.Figure()
        _write_plotly_html_png(fig, save_path, height=400)
        return fig
    text = cm.round(3).astype(str).values
    fig = go.Figure(
        data=go.Heatmap(
            z=cm.values,
            x=[labels_short.get(c, c) for c in cm.columns],
            y=[labels_short.get(c, c) for c in cm.index],
            text=text,
            texttemplate="%{text}",
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
            colorbar=dict(title="ρ"),
        )
    )
    fig.update_layout(
        title="Full-sample partial correlation (controlling for PBOC disclosure months)",
        template="plotly_white",
        height=520,
        width=640,
        margin=dict(l=80, r=40, t=60, b=60),
    )
    _write_plotly_html_png(fig, save_path, width=640, height=520)
    return fig


def plot_rolling_em_correlation(
    flow_df: pd.DataFrame,
    window: int = 36,
    save_path: str | Path | None = None,
) -> go.Figure:
    """Rolling partial correlation between EM Asia and EM Europe net purchases (PBOC-controlled)."""
    need = ["em_asia", "em_europe"]
    if not all(c in flow_df.columns for c in need):
        fig = go.Figure()
        if save_path:
            _write_plotly_html_png(fig, save_path, height=400)
        return fig
    min_periods = max(6, window // 4)
    roll = _rolling_partial_corr_em_asia_europe(flow_df, window, min_periods)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=roll.index,
            y=roll,
            mode="lines",
            name="Rolling ρ",
            line=dict(width=2, color="#17becf"),
        )
    )
    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1)
    post22 = pd.Timestamp("2022-02-01", tz="UTC")
    if len(roll) and roll.index.max() >= post22:
        fig.add_vrect(
            x0=post22,
            x1=roll.index.max(),
            fillcolor="rgba(100,100,200,0.12)",
            layer="below",
            line_width=0,
        )
    _add_event_vlines(fig, flow_df)
    fig.update_layout(
        title=(
            f"EM Asia vs EM Europe: {window}-month Rolling Partial Correlation "
            "(controlling for PBOC disclosure months)"
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        yaxis=dict(range=[-1, 1], title="Correlation"),
        xaxis=dict(title=""),
        margin=dict(l=60, r=40, t=80, b=60),
    )
    if save_path is not None:
        _write_plotly_html_png(fig, save_path, height=640)
    return fig


def subsample_correlation_comparison(
    flow_df: pd.DataFrame,
    save_path: str | Path,
) -> go.Figure:
    """Four 3x3 correlation heatmaps for subsamples."""
    sub = flow_df[[c for c in _FLOW_THREE if c in flow_df.columns]]
    labels_short = {"dm": "DM", "em_asia": "EM Asia", "em_europe": "EM Europe"}
    periods: list[tuple[str, pd.Timestamp, pd.Timestamp | None]] = [
        ("Pre-2000", pd.Timestamp("1950-01-01", tz="UTC"), pd.Timestamp("1999-12-31", tz="UTC")),
        ("2000–2008", pd.Timestamp("2000-01-01", tz="UTC"), pd.Timestamp("2008-12-31", tz="UTC")),
        ("2009–2021", pd.Timestamp("2009-01-01", tz="UTC"), pd.Timestamp("2021-12-31", tz="UTC")),
        ("2022–present", pd.Timestamp("2022-01-01", tz="UTC"), None),
    ]
    fig = make_subplots(
        rows=1,
        cols=4,
        subplot_titles=[p[0] for p in periods],
        horizontal_spacing=0.06,
    )
    for i, (_name, t0, t1) in enumerate(periods, start=1):
        chunk = sub.loc[t0:]
        if t1 is not None:
            chunk = chunk.loc[:t1]
        chunk = chunk.dropna()
        if len(chunk) < 3:
            z = np.eye(3) * np.nan
            ann = [[""] * 3] * 3
        else:
            cm = _partial_corr_matrix_control_pboc(chunk)
            if cm.empty:
                z = np.eye(3) * np.nan
                ann = [[""] * 3] * 3
            else:
                z = cm.values
                ann = cm.round(3).astype(str).values
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=[labels_short.get(c, c) for c in sub.columns],
                y=[labels_short.get(c, c) for c in sub.columns],
                text=ann,
                texttemplate="%{text}",
                colorscale="RdBu",
                zmid=0,
                zmin=-1,
                zmax=1,
                showscale=(i == 4),
                colorbar=dict(title="ρ", len=0.8, y=0.5) if i == 4 else None,
            ),
            row=1,
            col=i,
        )
    fig.update_layout(
        title="Partial correlation of monthly net purchases by subsample (controlling for PBOC)",
        template="plotly_white",
        height=480,
        width=1400,
        margin=dict(l=40, r=40, t=100, b=40),
    )
    _write_plotly_html_png(fig, save_path, width=1400, height=480)
    return fig


def compute_lead_lag_correlation(
    flow_df: pd.DataFrame,
    max_lag: int = 6,
    save_path: str | Path | None = None,
) -> go.Figure:
    """Cross-correlation of EM Asia vs EM Europe at lags ``-max_lag`` … ``max_lag``."""
    need = ["em_asia", "em_europe"]
    if not all(c in flow_df.columns for c in need):
        fig = go.Figure()
        if save_path:
            _write_plotly_html_png(fig, save_path, height=400)
        return fig
    w = _add_pboc_dummy(flow_df)
    asia = w["em_asia"].astype(float)
    europe = w["em_europe"].astype(float)
    pboc = w["pboc_spike"].astype(float)
    lags = list(range(-max_lag, max_lag + 1))
    corrs: list[float] = []
    ns: list[int] = []
    for k in lags:
        if k >= 0:
            a = asia.shift(k)
            e = europe
        else:
            a = asia
            e = europe.shift(-k)
        z = pboc
        pair = pd.concat([a, e, z], axis=1)
        pair.columns = ["a", "e", "z"]
        pair = pair.dropna()
        if len(pair) < 5:
            corrs.append(float("nan"))
            ns.append(0)
            continue
        corrs.append(_partial_corr_two_vars(pair["a"], pair["e"], pair["z"]))
        ns.append(len(pair))

    n_ref = max(n for n in ns if n > 0) if ns else 0
    se = 1.96 / np.sqrt(n_ref) if n_ref > 0 else 0.1
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=lags,
            y=corrs,
            marker_color="#7f7f7f",
            name="ρ(lag)",
        )
    )
    fig.add_hline(y=se, line_dash="dash", line_color="red", opacity=0.6)
    fig.add_hline(y=-se, line_dash="dash", line_color="red", opacity=0.6)
    fig.update_layout(
        title="Lead-Lag: EM Asia vs EM Europe Net Purchases (partial ρ, controlling for PBOC)",
        template="plotly_white",
        xaxis=dict(
            title="Lag (months, negative = EM Europe leads)",
            tickmode="linear",
            dtick=1,
        ),
        yaxis=dict(title="Pearson correlation", range=[-1, 1]),
        margin=dict(l=60, r=40, t=80, b=60),
        showlegend=False,
    )
    if save_path is not None:
        _write_plotly_html_png(fig, save_path, height=560)
    return fig


def _reserve_asset_ols_summary_table(res: Any) -> pd.DataFrame:
    """OLS coefficients + std err + fit stats as a flat table (monetary_asset-style).

    Columns: Variable, Coef, Std err, t-stat, p-value; footer rows for R², Adj R², N, DW.
    """
    dash = "—"
    rows: list[dict[str, str]] = []
    for name in res.params.index:
        rows.append(
            {
                "Variable": str(name),
                "Coef": _fmt_cell(float(res.params[name]), 6),
                "Std err": _fmt_cell(float(res.bse[name]), 6),
                "t-stat": _fmt_cell(float(res.tvalues[name]), 4),
                "p-value": _fmt_cell(float(res.pvalues[name]), 6),
            }
        )
    rows.append(
        {
            "Variable": dash,
            "Coef": dash,
            "Std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    rows.append(
        {
            "Variable": "R²",
            "Coef": _fmt_cell(float(res.rsquared), 4),
            "Std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    rows.append(
        {
            "Variable": "Adj R²",
            "Coef": _fmt_cell(float(res.rsquared_adj), 4),
            "Std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    rows.append(
        {
            "Variable": "N",
            "Coef": str(int(res.nobs)),
            "Std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    dw = float(durbin_watson(res.resid))
    rows.append(
        {
            "Variable": "Durbin-Watson",
            "Coef": _fmt_cell(dw, 4),
            "Std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    return pd.DataFrame(
        rows,
        columns=["Variable", "Coef", "Std err", "t-stat", "p-value"],
    )


def _buyer_ratio_ols_display_table(res: Any) -> pd.DataFrame:
    """OLS summary with columns ``, coef, std err, t-stat, p-value; footer R², Adj R², N, DW."""
    dash = "—"
    rows: list[dict[str, str]] = []
    for name in res.params.index:
        label = "const" if name == "const" else str(name)
        rows.append(
            {
                "": label,
                "coef": _fmt_cell(float(res.params[name]), 6),
                "std err": _fmt_cell(float(res.bse[name]), 6),
                "t-stat": _fmt_cell(float(res.tvalues[name]), 4),
                "p-value": _fmt_cell(float(res.pvalues[name]), 6),
            }
        )
    rows.append(
        {
            "": "R²",
            "coef": _fmt_cell(float(res.rsquared), 4),
            "std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    rows.append(
        {
            "": "Adj R²",
            "coef": _fmt_cell(float(res.rsquared_adj), 4),
            "std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    rows.append(
        {
            "": "N",
            "coef": str(int(res.nobs)),
            "std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    dw = float(durbin_watson(res.resid))
    rows.append(
        {
            "": "DW",
            "coef": _fmt_cell(dw, 4),
            "std err": dash,
            "t-stat": dash,
            "p-value": dash,
        }
    )
    return pd.DataFrame(
        rows,
        columns=["", "coef", "std err", "t-stat", "p-value"],
    )


def _plotly_table_trace_from_df(table_df: pd.DataFrame) -> go.Table:
    """Single Plotly ``Table`` trace matching ``_save_styled_plotly_table`` styling."""
    return go.Table(
        header=dict(
            values=list(table_df.columns),
            fill_color="#f0f0f0",
            align="left",
            font=dict(size=12, family="Open Sans, sans-serif"),
        ),
        cells=dict(
            values=[table_df[c].tolist() for c in table_df.columns],
            align="left",
            font=dict(size=11, family="Open Sans, sans-serif"),
        ),
    )


def _unlink_legacy_buyer_ratio_outputs(output_dir: Path) -> None:
    """Remove standalone buyer_ratio pretest/regression HTML/PNG if present."""
    for stem in ("buyer_ratio_pretest", "buyer_ratio_regression"):
        for ext in (".html", ".png"):
            (output_dir / f"{stem}{ext}").unlink(missing_ok=True)


def _save_buyer_ratio_combined_analysis(
    pretest_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    stem: str | Path,
) -> None:
    """Write ADF pretest and OLS tables in one figure (HTML + PNG)."""
    base = Path(stem)
    if base.suffix.lower() in {".html", ".png"}:
        base = base.with_suffix("")
    _ensure_output_dir(base.parent)
    n1, n2 = len(pretest_df), len(reg_df)
    h1 = min(380, 80 + 28 * max(n1, 1))
    h2 = min(720, 80 + 28 * max(n2, 1))
    total_h = int(min(1400, h1 + h2 + 180))
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "ADF Stationarity Test: Buyer Ratio",
            "OLS: gold_log_return ~ Buyer Ratio",
        ),
        specs=[[{"type": "table"}], [{"type": "table"}]],
        vertical_spacing=0.1,
    )
    fig.add_trace(_plotly_table_trace_from_df(pretest_df), row=1, col=1)
    fig.add_trace(_plotly_table_trace_from_df(reg_df), row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=140, b=40),
        height=total_h,
        font=dict(family="Open Sans, sans-serif", size=11),
    )
    _write_plotly_html_png(fig, base.with_suffix(".html"), width=1200, height=total_h)
    _unlink_legacy_buyer_ratio_outputs(base.parent)


def _ols_factor_comparison_row(res: Any, row_label: str, factor_col: str) -> dict[str, str]:
    """One row for Factor | N | β | t-stat | p-value | R² | Adj R² | DW (slope on ``factor_col``)."""
    beta = float(res.params[factor_col])
    tstat = float(res.tvalues[factor_col])
    pval = float(res.pvalues[factor_col])
    dw = float(durbin_watson(res.resid))
    return {
        "Factor": row_label,
        "N": str(int(res.nobs)),
        "β": _fmt_cell(beta, 6),
        "t-stat": _fmt_cell(tstat, 4),
        "p-value": _fmt_cell(pval, 6),
        "R²": _fmt_cell(float(res.rsquared), 4),
        "Adj R²": _fmt_cell(float(res.rsquared_adj), 4),
        "DW": _fmt_cell(dw, 4),
    }


def _regime_model_a_row(res: Any, regime_name: str) -> dict[str, str]:
    """Regime | N | β (em) | t-stat | p-value | R² | Adj R² for Model A."""
    c = "em"
    return {
        "Regime": regime_name,
        "N": str(int(res.nobs)),
        "β (em)": _fmt_cell(float(res.params[c]), 6),
        "t-stat": _fmt_cell(float(res.tvalues[c]), 4),
        "p-value": _fmt_cell(float(res.pvalues[c]), 6),
        "R²": _fmt_cell(float(res.rsquared), 4),
        "Adj R²": _fmt_cell(float(res.rsquared_adj), 4),
    }


def _regime_model_b_row(res: Any, regime_name: str) -> dict[str, str]:
    """Regime | N | β (em_cumulative) | t-stat | p-value | R² | Adj R² | DW for Model B."""
    c = "em_cumulative"
    dw = float(durbin_watson(res.resid))
    return {
        "Regime": regime_name,
        "N": str(int(res.nobs)),
        "β (em_cumulative)": _fmt_cell(float(res.params[c]), 6),
        "t-stat": _fmt_cell(float(res.tvalues[c]), 4),
        "p-value": _fmt_cell(float(res.pvalues[c]), 6),
        "R²": _fmt_cell(float(res.rsquared), 4),
        "Adj R²": _fmt_cell(float(res.rsquared_adj), 4),
        "DW": _fmt_cell(dw, 4),
    }


def _empty_regime_row_model_a(regime_name: str) -> dict[str, str]:
    dash = "—"
    return {
        "Regime": regime_name,
        "N": dash,
        "β (em)": dash,
        "t-stat": dash,
        "p-value": dash,
        "R²": dash,
        "Adj R²": dash,
    }


def _empty_regime_row_model_b(regime_name: str) -> dict[str, str]:
    dash = "—"
    return {
        "Regime": regime_name,
        "N": dash,
        "β (em_cumulative)": dash,
        "t-stat": dash,
        "p-value": dash,
        "R²": dash,
        "Adj R²": dash,
        "DW": dash,
    }


def run_reserve_asset_regressions(
    flow_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    save_path: str | Path,
) -> dict[str, Any]:
    """Pre-tests + OLS for monthly and quarterly EM flows vs ``gold_log_return``.

    Monthly: ADF + Pearson on ``em_asia``, ``em_europe``, ``em``; OLS
    ``gold_log_return ~ flow + pboc_spike`` (one combined comparison table).
    Adds ``ln_gold`` and ``em_cumulative``; regime subsamples run Model A
    (flow + PBOC) and Model B (``ln_gold ~ em_cumulative``), each saved as one table.

    Quarterly: flows summed per quarter; ``gold_log_return`` summed within quarter;
    ``pboc_spike`` = max within quarter. Same pre-tests; OLS comparison in one table.

    Writes HTML + PNG via ``_save_styled_plotly_table``, matching :mod:`monetary_asset`.

    Args:
        flow_df: Regional monthly flows (``pboc_spike`` added if missing).
        monthly_df: DataManager monthly panel with ``gold_log_return``.
        save_path: Output directory for tables (created with ``_ensure_output_dir``).

    Returns:
        Dict with ``pretests``, ``pretests_quarterly``, and ``regressions`` (name -> OLS results).
    """
    factors = ["em_asia", "em_europe", "em"]
    save_path = _ensure_output_dir(save_path)
    # Clean old outputs
    for f in save_path.glob("*"):
        f.unlink()
    save_dir = save_path

    _PRETEST_COLS = [
        "Factor",
        "ADF Statistic",
        "ADF p-value",
        "Stationary?",
        "Pearson r",
        "Pearson p-value",
        "Significant?",
    ]

    if "gold_log_return" not in monthly_df.columns:
        logger.error("monthly_df missing gold_log_return")
        return {"pretests": [], "pretests_quarterly": [], "regressions": {}}

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    fd = flow_df.copy()
    fd.index = pd.to_datetime(fd.index, utc=True)

    join_cols = ["gold_log_return"]
    if "gold_price" in md.columns:
        join_cols.append("gold_price")
    df = fd.join(md[join_cols], how="inner")
    df = df.dropna(subset=["gold_log_return"])
    df = df[df.index >= pd.Timestamp("2000-01-01", tz="UTC")]

    if "pboc_spike" not in df.columns:
        df["pboc_spike"] = df.index.isin(PBOC_SPIKE_DATES).astype(int)

    # ln(Gold): log level of gold price
    if "gold_price" in md.columns:
        df["ln_gold"] = np.log(md["gold_price"].reindex(df.index).astype(float))
    else:
        logger.warning(
            "run_reserve_asset_regressions: monthly_df missing gold_price; ln_gold set NaN, Model B regimes skipped"
        )
        df["ln_gold"] = np.nan

    # EM cumulative: cumulative sum of em monthly flow from first available date, base = 0
    if "em" in df.columns:
        df["em_cumulative"] = df["em"].cumsum()
        df["em_cumulative"] -= df["em_cumulative"].iloc[0]
    else:
        df["em_cumulative"] = np.nan

    pretest_rows: list[dict[str, Any]] = []
    regression_results: dict[str, Any] = {}
    monthly_comparison_rows: list[dict[str, str]] = []

    for col in factors:
        if col not in df.columns:
            logger.warning("run_reserve_asset_regressions: skip %s (column missing)", col)
            continue

        series = df[col].dropna()
        if len(series) < 10:
            logger.warning("run_reserve_asset_regressions: skip %s (insufficient flow data)", col)
            continue

        try:
            adf_out = adfuller(series.astype(float), autolag="AIC")
            adf_stat = float(adf_out[0])
            adf_pval = float(adf_out[1])
        except Exception as e:
            logger.warning("ADF failed for %s: %s", col, e)
            adf_stat, adf_pval = float("nan"), float("nan")

        aligned = df[[col, "gold_log_return"]].dropna()
        if len(aligned) < 5:
            corr, p_corr = float("nan"), float("nan")
        else:
            corr, p_corr = pearsonr(
                aligned[col].astype(float), aligned["gold_log_return"].astype(float)
            )

        pretest_rows.append(
            {
                "Factor": col,
                "ADF Statistic": round(adf_stat, 4) if np.isfinite(adf_stat) else "—",
                "ADF p-value": round(adf_pval, 6) if np.isfinite(adf_pval) else "—",
                "Stationary?": "Yes" if np.isfinite(adf_pval) and adf_pval < 0.05 else "No",
                "Pearson r": round(float(corr), 4) if np.isfinite(corr) else "—",
                "Pearson p-value": round(float(p_corr), 6) if np.isfinite(p_corr) else "—",
                "Significant?": "Yes" if np.isfinite(p_corr) and p_corr < 0.05 else "No",
            }
        )

        reg_data = df[[col, "pboc_spike", "gold_log_return"]].dropna()
        if len(reg_data) < 10:
            logger.warning("run_reserve_asset_regressions: skip OLS for %s (insufficient rows)", col)
            continue

        y = reg_data["gold_log_return"].astype(float)
        X = sm.add_constant(reg_data[[col, "pboc_spike"]].astype(float))
        res = sm.OLS(y, X).fit()
        regression_results[col] = res

        print(f"\n=== OLS: gold_log_return ~ {col} + pboc_spike ===")
        print(res.summary())

        monthly_comparison_rows.append(_ols_factor_comparison_row(res, col, col))

    _MONTHLY_COMP_COLS = [
        "Factor",
        "N",
        "β",
        "t-stat",
        "p-value",
        "R²",
        "Adj R²",
        "DW",
    ]
    if monthly_comparison_rows:
        comp_monthly_df = pd.DataFrame(monthly_comparison_rows, columns=_MONTHLY_COMP_COLS)
        n_m = len(comp_monthly_df)
        _save_styled_plotly_table(
            comp_monthly_df,
            "OLS comparison (monthly): gold_log_return ~ factor + pboc_spike",
            save_dir / "regression_monthly_comparison",
            height=min(800, 80 + 28 * max(n_m, 1)),
        )

    # --- Regime regressions: Model A (flow) and Model B (level), one table each
    regimes = [
        ("Pre-2008", pd.Timestamp("2000-01-01", tz="UTC"), pd.Timestamp("2007-12-31", tz="UTC")),
        ("2008-2020", pd.Timestamp("2008-01-01", tz="UTC"), pd.Timestamp("2019-12-31", tz="UTC")),
        ("Post-2020", pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2026-12-31", tz="UTC")),
    ]
    _REGIME_A_COLS = ["Regime", "N", "β (em)", "t-stat", "p-value", "R²", "Adj R²"]
    _REGIME_B_COLS = [
        "Regime",
        "N",
        "β (em_cumulative)",
        "t-stat",
        "p-value",
        "R²",
        "Adj R²",
        "DW",
    ]

    regime_a_rows: list[dict[str, str]] = []
    regime_b_rows: list[dict[str, str]] = []
    model_b_residuals: list[tuple[str, pd.Series]] = []
    if "em" not in df.columns:
        logger.warning("run_reserve_asset_regressions: skip regime OLS (column em missing)")
        for rn, _, _ in regimes:
            regime_a_rows.append(_empty_regime_row_model_a(rn))
            regime_b_rows.append(_empty_regime_row_model_b(rn))
    else:
        for regime_name, t0, t1 in regimes:
            d_r = df.loc[(df.index >= t0) & (df.index <= t1)]

            reg_a = d_r[["em", "pboc_spike", "gold_log_return"]].dropna()
            if len(reg_a) >= 10:
                y_a = reg_a["gold_log_return"].astype(float)
                X_a = sm.add_constant(reg_a[["em", "pboc_spike"]].astype(float))
                res_a = sm.OLS(y_a, X_a).fit()
                regression_results[f"em_regime_{regime_name}_model_a"] = res_a
                print(f"\n=== Regime [{regime_name}] Model A: gold_log_return ~ em + pboc_spike ===")
                print(res_a.summary())
                regime_a_rows.append(_regime_model_a_row(res_a, regime_name))
            else:
                logger.warning(
                    "run_reserve_asset_regressions: regime %s Model A skipped (rows: %s)",
                    regime_name,
                    len(reg_a),
                )
                regime_a_rows.append(_empty_regime_row_model_a(regime_name))

            if (
                "em_cumulative" in d_r.columns
                and "ln_gold" in d_r.columns
                and d_r["ln_gold"].notna().any()
            ):
                reg_b = d_r[["em_cumulative", "ln_gold"]].dropna()
                if len(reg_b) >= 10:
                    y_b = reg_b["ln_gold"].astype(float)
                    X_b = sm.add_constant(reg_b[["em_cumulative"]].astype(float))
                    res_b = sm.OLS(y_b, X_b).fit()
                    regression_results[f"em_regime_{regime_name}_model_b"] = res_b
                    print(f"\n=== Regime [{regime_name}] Model B: ln_gold ~ em_cumulative ===")
                    print(res_b.summary())
                    regime_b_rows.append(_regime_model_b_row(res_b, regime_name))
                    u_hat = np.asarray(y_b, dtype=float) - np.asarray(
                        res_b.predict(X_b), dtype=float
                    ).ravel()
                    model_b_residuals.append(
                        (regime_name, pd.Series(u_hat, index=reg_b.index))
                    )
                else:
                    logger.warning(
                        "run_reserve_asset_regressions: regime %s Model B skipped (rows: %s)",
                        regime_name,
                        len(reg_b),
                    )
                    regime_b_rows.append(_empty_regime_row_model_b(regime_name))
            else:
                logger.warning(
                    "run_reserve_asset_regressions: regime %s Model B skipped (ln_gold / em_cumulative)",
                    regime_name,
                )
                regime_b_rows.append(_empty_regime_row_model_b(regime_name))

    if regime_a_rows:
        comp_ra = pd.DataFrame(regime_a_rows, columns=_REGIME_A_COLS)
        n_ra = len(comp_ra)
        _save_styled_plotly_table(
            comp_ra,
            "Regime comparison Model A: gold_log_return ~ em + pboc_spike",
            save_dir / "regime_comparison_model_a",
            height=min(800, 80 + 28 * max(n_ra, 1)),
        )
        print("\n=== Regime comparison Model A ===\n")
        print(comp_ra.to_string(index=False))
        print()

    if regime_b_rows:
        comp_rb = pd.DataFrame(regime_b_rows, columns=_REGIME_B_COLS)
        n_rb = len(comp_rb)
        _save_styled_plotly_table(
            comp_rb,
            "Regime comparison Model B: ln_gold ~ em_cumulative",
            save_dir / "regime_comparison_model_b",
            height=min(800, 80 + 28 * max(n_rb, 1)),
        )
        print("\n=== Regime comparison Model B ===\n")
        print(comp_rb.to_string(index=False))
        print()

    if model_b_residuals:
        fig_mb_res = go.Figure()
        _regime_b_resid_colors = {
            "Pre-2008": "#1f77b4",
            "2008-2020": "#ff7f0e",
            "Post-2020": "#2ca02c",
        }
        for regime_name, resid_s in model_b_residuals:
            fig_mb_res.add_trace(
                go.Scatter(
                    x=resid_s.index,
                    y=resid_s.values,
                    mode="lines",
                    name=regime_name,
                    line=dict(
                        color=_regime_b_resid_colors.get(regime_name, "#333333"),
                        width=2,
                    ),
                )
            )
        fig_mb_res.add_hline(
            y=0,
            line_dash="dash",
            line_color="grey",
            line_width=1,
        )
        fig_mb_res.update_layout(
            title=(
                "Model B Residuals by Regime: u_t = ln(Gold) - α - β×EM_cumulative"
            ),
            template="plotly_white",
            hovermode="x unified",
            xaxis=dict(title=""),
            yaxis=dict(title="Residual"),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
            font=dict(family="Open Sans, sans-serif", size=12),
            margin=dict(l=60, r=40, t=80, b=60),
        )
        _write_plotly_html_png(fig_mb_res, save_dir / "regime_model_b_residuals")

    if pretest_rows:
        pretest_df = pd.DataFrame(pretest_rows, columns=_PRETEST_COLS)
        n_pre = len(pretest_df)
        _save_styled_plotly_table(
            pretest_df,
            "Reserve asset: ADF and Pearson correlation (EM flows vs gold log return)",
            save_dir / "pretests",
            height=min(800, 80 + 28 * max(n_pre, 1)),
        )

    # --- Quarterly aggregation (monthly flows summed; gold log returns summed per quarter)
    fd_for_q = flow_df.copy()
    fd_for_q.index = pd.to_datetime(fd_for_q.index, utc=True)
    if "pboc_spike" not in fd_for_q.columns:
        fd_for_q["pboc_spike"] = fd_for_q.index.isin(PBOC_SPIKE_DATES).astype(int)

    q_flow_cols = [c for c in ("em_asia", "em_europe", "em", "pboc_spike") if c in fd_for_q.columns]
    if not q_flow_cols:
        logger.warning("run_reserve_asset_regressions: no columns for quarterly flow aggregation")
        pretest_quarterly_rows: list[dict[str, Any]] = []
    else:
        agg_spec: dict[str, str] = {}
        for c in ("em_asia", "em_europe", "em"):
            if c in fd_for_q.columns:
                agg_spec[c] = "sum"
        if "pboc_spike" in fd_for_q.columns:
            agg_spec["pboc_spike"] = "max"
        flow_q = fd_for_q[list(agg_spec.keys())].resample("QE").agg(agg_spec)

        gold_q_src = md[["gold_log_return"]].copy()
        gold_q = gold_q_src.resample("QE").sum()

        df_q = flow_q.join(gold_q, how="inner").dropna()
        df_q = df_q[df_q.index >= pd.Timestamp("2000-01-01", tz="UTC")]

        pretest_quarterly_rows: list[dict[str, Any]] = []
        for col in factors:
            if col not in df_q.columns:
                logger.warning(
                    "run_reserve_asset_regressions: skip quarterly pretest %s (column missing)",
                    col,
                )
                continue

            q_label = f"{col}_quarterly"
            series = df_q[col].dropna()
            if len(series) < 8:
                logger.warning(
                    "run_reserve_asset_regressions: skip quarterly pretest %s (insufficient data)",
                    q_label,
                )
                continue

            try:
                adf_out = adfuller(series.astype(float), autolag="AIC")
                adf_stat = float(adf_out[0])
                adf_pval = float(adf_out[1])
            except Exception as e:
                logger.warning("ADF failed for %s: %s", q_label, e)
                adf_stat, adf_pval = float("nan"), float("nan")

            aligned = df_q[[col, "gold_log_return"]].dropna()
            if len(aligned) < 4:
                corr, p_corr = float("nan"), float("nan")
            else:
                corr, p_corr = pearsonr(
                    aligned[col].astype(float),
                    aligned["gold_log_return"].astype(float),
                )

            pretest_quarterly_rows.append(
                {
                    "Factor": q_label,
                    "ADF Statistic": round(adf_stat, 4) if np.isfinite(adf_stat) else "—",
                    "ADF p-value": round(adf_pval, 6) if np.isfinite(adf_pval) else "—",
                    "Stationary?": "Yes" if np.isfinite(adf_pval) and adf_pval < 0.05 else "No",
                    "Pearson r": round(float(corr), 4) if np.isfinite(corr) else "—",
                    "Pearson p-value": round(float(p_corr), 6) if np.isfinite(p_corr) else "—",
                    "Significant?": "Yes" if np.isfinite(p_corr) and p_corr < 0.05 else "No",
                }
            )

        if pretest_quarterly_rows:
            pretest_q_df = pd.DataFrame(pretest_quarterly_rows, columns=_PRETEST_COLS)
            n_pq = len(pretest_q_df)
            _save_styled_plotly_table(
                pretest_q_df,
                "Reserve asset: ADF and Pearson (quarterly EM flows vs quarterly gold log return)",
                save_dir / "pretests_quarterly",
                height=min(800, 80 + 28 * max(n_pq, 1)),
            )

        quarterly_comparison_rows: list[dict[str, str]] = []
        for col in factors:
            if col not in df_q.columns:
                continue
            reg_data = df_q[[col, "pboc_spike", "gold_log_return"]].dropna()
            if len(reg_data) < 8:
                logger.warning(
                    "run_reserve_asset_regressions: skip quarterly OLS for %s (insufficient rows)",
                    col,
                )
                continue

            y = reg_data["gold_log_return"].astype(float)
            X = sm.add_constant(reg_data[[col, "pboc_spike"]].astype(float))
            res = sm.OLS(y, X).fit()
            q_key = f"{col}_quarterly"
            regression_results[q_key] = res

            print(f"\n=== OLS (quarterly): gold_log_return ~ {col} + pboc_spike ===")
            print(res.summary())

            quarterly_comparison_rows.append(_ols_factor_comparison_row(res, col, col))

        if quarterly_comparison_rows:
            comp_q_df = pd.DataFrame(quarterly_comparison_rows, columns=_MONTHLY_COMP_COLS)
            n_qc = len(comp_q_df)
            _save_styled_plotly_table(
                comp_q_df,
                "OLS comparison (quarterly): gold_log_return ~ factor + pboc_spike",
                save_dir / "regression_quarterly_comparison",
                height=min(800, 80 + 28 * max(n_qc, 1)),
            )

    return {
        "pretests": pretest_rows,
        "pretests_quarterly": pretest_quarterly_rows,
        "regressions": regression_results,
    }


def run_long_horizon_prediction(
    flow_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    save_path: str | Path,
) -> dict[str, Any]:
    """Long-horizon return prediction: forward cumulative gold return vs trailing 12m EM flow.

    For horizons ``k`` in (12, 24, 36) months, estimates::

        ln(P_{t+k}) - ln(P_t) = α + β × (sum of EM flow over prior 12 months at t) + ε

    Sample starts 2000-01 (UTC). Saves one comparison table (HTML + PNG) under ``save_path``.

    Args:
        flow_df: Monthly EM net purchases (``em`` column).
        monthly_df: Panel with ``gold_price`` aligned to flow dates.
        save_path: Output directory for ``long_horizon_comparison`` table stem.

    Returns:
        Dict with ``regressions`` (``k`` -> OLS result or ``None``) and ``comparison`` (DataFrame).
    """
    dash = "—"
    if "em" not in flow_df.columns:
        logger.warning("run_long_horizon_prediction: skip (column em missing)")
        return {"regressions": {}, "comparison": pd.DataFrame()}

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    if "gold_price" not in md.columns:
        logger.warning("run_long_horizon_prediction: skip (gold_price missing)")
        return {"regressions": {}, "comparison": pd.DataFrame()}

    df = flow_df[["em"]].copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[df.index >= pd.Timestamp("2000-01-01", tz="UTC")]
    if df.empty:
        logger.warning("run_long_horizon_prediction: no rows on/after 2000-01-01")
        return {"regressions": {}, "comparison": pd.DataFrame()}

    gold = md[["gold_price"]].reindex(df.index)
    df["gold_price"] = gold["gold_price"].astype(float)

    df["em_trailing_12m"] = df["em"].rolling(12, min_periods=12).sum()

    horizons = [12, 24, 36]
    results_rows: list[dict[str, Any]] = []
    regression_by_k: dict[int, Any] = {}

    for k in horizons:
        col_fwd = f"gold_fwd_{k}m"
        df[col_fwd] = np.log(df["gold_price"]).shift(-k) - np.log(df["gold_price"])

        reg_data = df[["em_trailing_12m", col_fwd]].dropna()
        if len(reg_data) < 10:
            logger.warning(
                "run_long_horizon_prediction: skip k=%s (insufficient rows: %s)",
                k,
                len(reg_data),
            )
            results_rows.append(
                {
                    "Horizon": f"{k}m forward",
                    "N": dash,
                    "β (em_trailing_12m)": dash,
                    "t-stat": dash,
                    "p-value": dash,
                    "R²": dash,
                    "Adj R²": dash,
                    "DW": dash,
                }
            )
            regression_by_k[k] = None
            continue

        y = reg_data[col_fwd].astype(float)
        X = sm.add_constant(reg_data["em_trailing_12m"].astype(float))
        res = sm.OLS(y, X).fit()
        dw = float(durbin_watson(res.resid))
        regression_by_k[k] = res

        print(f"\n=== Long-horizon OLS: {col_fwd} ~ em_trailing_12m ===")
        print(res.summary())

        results_rows.append(
            {
                "Horizon": f"{k}m forward",
                "N": int(res.nobs),
                "β (em_trailing_12m)": round(float(res.params["em_trailing_12m"]), 6),
                "t-stat": round(float(res.tvalues["em_trailing_12m"]), 4),
                "p-value": round(float(res.pvalues["em_trailing_12m"]), 6),
                "R²": round(float(res.rsquared), 4),
                "Adj R²": round(float(res.rsquared_adj), 4),
                "DW": round(dw, 4),
            }
        )

    results_df = pd.DataFrame(results_rows)
    out = _ensure_output_dir(save_path)
    n_r = len(results_df)
    _save_styled_plotly_table(
        results_df,
        "Long-Horizon Return Prediction: gold_fwd_k ~ em_trailing_12m",
        out / "long_horizon_comparison",
        height=min(800, 80 + 28 * max(n_r, 1)),
    )

    return {"regressions": regression_by_k, "comparison": results_df}


def run_autocorrelation_analysis(
    flow_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    save_path: str | Path,
) -> dict[str, Any]:
    """Autocorrelation diagnostics for gold monthly log return and EM monthly flow (from 2000-01).

    Uses Δ ln(Gold) (monthly log return) and ``em`` net purchases (tonnes) on the
    same month index. Tabulates ACF at lags 1–24 with 95% confidence intervals for
    both series, and runs Ljung–Box tests at lags 12 and 24; saves results as
    Plotly tables (HTML + PNG).

    Args:
        flow_df: Monthly regional flows with ``em``.
        monthly_df: Monthly panel with ``gold_price``.
        save_path: Output directory (created via ``_ensure_output_dir``).

    Returns:
        Dict with ACF and Ljung–Box table DataFrames.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    out = _ensure_output_dir(Path(save_path))
    out_empty: dict[str, Any] = {"acf_table": pd.DataFrame(), "ljung_box": pd.DataFrame()}

    if "em" not in flow_df.columns:
        logger.warning("run_autocorrelation_analysis: skip (em missing)")
        return out_empty

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    if "gold_price" not in md.columns:
        logger.warning("run_autocorrelation_analysis: skip (gold_price missing)")
        return out_empty

    fd = flow_df.copy()
    fd.index = pd.to_datetime(fd.index, utc=True)
    df = fd[["em"]].join(md[["gold_price"]], how="inner")
    df = df[df.index >= pd.Timestamp("2000-01-01", tz="UTC")]
    if df.empty:
        logger.warning("run_autocorrelation_analysis: no rows on/after 2000-01-01")
        return out_empty

    df["gold_price"] = df["gold_price"].astype(float)
    df["ln_gold"] = np.log(df["gold_price"])
    df["delta_ln_gold"] = df["ln_gold"].diff()

    panel = df[["delta_ln_gold", "em"]].dropna()
    if len(panel) < 30:
        logger.warning(
            "run_autocorrelation_analysis: insufficient observations (%s)",
            len(panel),
        )
        return out_empty

    s_gold = panel["delta_ln_gold"].astype(float)
    s_em = panel["em"].astype(float)

    acf_gold, conf_gold = acf(s_gold, nlags=24, alpha=0.05, fft=True)
    acf_em, conf_em = acf(s_em, nlags=24, alpha=0.05, fft=True)

    acf_rows: list[dict[str, str]] = []
    for lag in range(1, 25):
        ag = float(acf_gold[lag])
        lo_g, hi_g = float(conf_gold[lag, 0]), float(conf_gold[lag, 1])
        # Significant if 95% CI excludes 0 (statsmodels acf with alpha=0.05)
        sig_g = "Yes" if (lo_g > 0 or hi_g < 0) else "No"

        ae = float(acf_em[lag])
        lo_e, hi_e = float(conf_em[lag, 0]), float(conf_em[lag, 1])
        sig_e = "Yes" if (lo_e > 0 or hi_e < 0) else "No"

        acf_rows.append(
            {
                "Lag": str(lag),
                "ACF Δln(Gold)": _fmt_cell(ag, 6),
                "95% CI Δln(Gold)": f"[{_fmt_cell(lo_g, 6)}, {_fmt_cell(hi_g, 6)}]",
                "Significant? Δln(Gold)": sig_g,
                "ACF EM Flow": _fmt_cell(ae, 6),
                "95% CI EM Flow": f"[{_fmt_cell(lo_e, 6)}, {_fmt_cell(hi_e, 6)}]",
                "Significant? EM Flow": sig_e,
            }
        )

    acf_df = pd.DataFrame(acf_rows)
    n_acf = len(acf_df)
    _acf_cols = [
        "Lag",
        "ACF Δln(Gold)",
        "95% CI Δln(Gold)",
        "Significant? Δln(Gold)",
        "ACF EM Flow",
        "95% CI EM Flow",
        "Significant? EM Flow",
    ]
    acf_df = acf_df[_acf_cols]
    _save_styled_plotly_table(
        acf_df,
        "ACF (lags 1–24) with 95% CI: Δln(Gold) and EM monthly flow",
        out / "acf_table",
        height=min(800, 80 + 28 * max(n_acf, 1)),
    )

    print("\n=== ACF table (lags 1–24), 95% CI ===\n")
    print(acf_df.to_string(index=False))
    print()

    ljung_rows: list[dict[str, Any]] = []
    for label, s in (
        ("Gold monthly log return", s_gold),
        ("EM Monthly Flow", s_em),
    ):
        lb = acorr_ljungbox(s, lags=[12, 24], return_df=True)
        for lag in lb.index:
            row = lb.loc[lag]
            ljung_rows.append(
                {
                    "Series": label,
                    "Lag": int(lag),
                    "LB statistic": _fmt_cell(float(row["lb_stat"]), 4),
                    "p-value": _fmt_cell(float(row["lb_pvalue"]), 6),
                }
            )

    lb_df = pd.DataFrame(ljung_rows)
    n_lb = len(lb_df)
    _save_styled_plotly_table(
        lb_df,
        "Ljung–Box tests (lags 12 and 24): gold monthly log return and EM monthly flow",
        out / "ljung_box",
        height=min(800, 80 + 28 * max(n_lb, 1)),
    )

    print("\n=== Ljung–Box (gold monthly log return, EM monthly flow), lags 12 & 24 ===\n")
    print(lb_df.to_string(index=False))
    print()

    return {
        "acf_table": acf_df,
        "ljung_box": lb_df,
    }


_GOLD_SHARE_REGRESSION_REGIONS: tuple[str, ...] = (
    "Advanced Economies",
    "Emerging and Developing Asia",
    "Emerging and Developing Europe",
    "World",
)

# IMF gold stock (tonnes): dm / em_asia / em_europe only. World volume ≈ sum of the three.
_GOLD_STOCK_VOLUME_COL: dict[str, str] = {
    "Advanced Economies": "dm",
    "Emerging and Developing Asia": "em_asia",
    "Emerging and Developing Europe": "em_europe",
}


def run_gold_share_regressions(
    flow_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """OLS: ``gold_log_return`` on Δ gold share by region; GEPU + VIX uncertainty table.

    Loads IMF total reserves, builds gold share and monthly change, aligns with
    ``monthly_df`` from 2000-01. Loads GEPU from cached parquet (offline FRED).
    Runs ``gold_log_return ~ vix`` using ``monthly_df["vix"]``.

    Writes two tables under ``output_dir/regressions/``:

    - ``gold_share_regression_comparison``: Δ gold share vs ``gold_log_return``
      for Advanced Economies, Emerging and Developing Asia,
      Emerging and Developing Europe, and **World** (four rows when data allow).
    - ``gepu_regression``: ``gold_log_return ~ GEPU`` and ``gold_log_return ~ VIX``
      (two rows when both succeed; either may be omitted if data are insufficient).
    - ``clean_delta_share_regression``: ``gold_log_return ~ clean_Δ_share`` by region
      (gold volume vs total-reserves growth; World uses
      ``dm + em_asia + em_europe`` as approximate global gold tonnes).

    Args:
        flow_df: Reserved so call sites match other reserve-asset runners (unused).
        monthly_df: Monthly panel with ``gold_log_return`` and ``vix`` (for VIX row).
        output_dir: Chart root (e.g. ``outputs/charts/reserve_asset``).

    Returns:
        Dict with ``regression_results`` (name -> OLS), ``comparison`` (gold-share
        table), ``gepu_comparison`` (GEPU/VIX), and ``clean_delta_comparison``.
    """
    _COMP_COLS = [
        "Factor",
        "N",
        "β",
        "t-stat",
        "p-value",
        "R²",
        "Adj R²",
        "DW",
    ]

    out_base = Path(output_dir)
    reg_dir = out_base / "regressions"
    for _ext in (".html", ".png"):
        _legacy = reg_dir / f"gold_share_gepu_comparison{_ext}"
        if _legacy.exists():
            _legacy.unlink()

    stem_gold_share = reg_dir / "gold_share_regression_comparison"
    stem_gepu = reg_dir / "gepu_regression"
    stem_clean = reg_dir / "clean_delta_share_regression"
    regression_results: dict[str, Any] = {}
    gold_share_rows: list[dict[str, str]] = []
    gepu_rows: list[dict[str, str]] = []
    clean_delta_rows: list[dict[str, str]] = []

    if "gold_log_return" not in monthly_df.columns:
        logger.error("run_gold_share_regressions: monthly_df missing gold_log_return")
        return {
            "regression_results": {},
            "comparison": pd.DataFrame(),
            "gepu_comparison": pd.DataFrame(),
            "clean_delta_comparison": pd.DataFrame(),
        }

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    dg, de = load_imf_total_reserves_usd(config.IMF_TOTAL_RESERVES_USD_PATH)
    stock_df = load_imf_gold_reserves(config.IMF_GOLD_RESERVES_PATH)
    share = compute_gold_share(dg, de)
    if share.empty:
        logger.warning("run_gold_share_regressions: empty gold share panel")
    else:
        share_change = share.diff()
        panel = md[["gold_log_return"]].join(share_change, how="inner")
        panel = panel[panel.index >= pd.Timestamp("2000-01-01", tz="UTC")]

        for region in _GOLD_SHARE_REGRESSION_REGIONS:
            if region not in panel.columns:
                logger.warning(
                    "run_gold_share_regressions: skip %s (column missing)", region
                )
                continue
            reg_data = panel[["gold_log_return", region]].dropna()
            reg_data = reg_data.rename(columns={region: "gold_share_change"})
            if len(reg_data) < 10:
                logger.warning(
                    "run_gold_share_regressions: skip %s (rows: %s)",
                    region,
                    len(reg_data),
                )
                continue
            y = reg_data["gold_log_return"].astype(float)
            X = sm.add_constant(reg_data["gold_share_change"].astype(float))
            res = sm.OLS(y, X).fit()
            key = f"gold_share_change_{region}"
            regression_results[key] = res
            gold_share_rows.append(
                _ols_factor_comparison_row(
                    res,
                    f"Δ gold share ({region})",
                    "gold_share_change",
                )
            )

    # clean_Δ share: volume-driven change in gold share (vs total reserves growth)
    if stock_df.empty or dg.empty or de.empty:
        logger.warning(
            "run_gold_share_regressions: skip clean_delta_share (missing stock or reserves)"
        )
    else:
        idx_cd = stock_df.index.intersection(dg.index).intersection(de.index)
        if len(idx_cd) == 0:
            logger.warning(
                "run_gold_share_regressions: clean_delta_share no index overlap"
            )
        else:
            stock_a = stock_df.loc[idx_cd]
            dg_a = dg.loc[idx_cd]
            de_a = de.loc[idx_cd]
            print(
                "\n[clean_delta_share] stock_df columns:",
                list(stock_df.columns),
            )
            print(
                "[clean_delta_share] total_df (gold at market) columns:",
                list(dg.columns),
            )
            print(
                "[clean_delta_share] excl_df (reserves excl. gold) columns:",
                list(de.columns),
            )
            for region in _GOLD_SHARE_REGRESSION_REGIONS:
                if region == "World":
                    _need_vol = ("dm", "em_asia", "em_europe")
                    if not all(c in stock_a.columns for c in _need_vol):
                        logger.warning(
                            "run_gold_share_regressions: skip clean_delta World "
                            "(need dm, em_asia, em_europe; have %s)",
                            list(stock_a.columns),
                        )
                        continue
                    volume = (
                        stock_a["dm"].apply(pd.to_numeric, errors="coerce").astype(float)
                        + stock_a["em_asia"]
                        .apply(pd.to_numeric, errors="coerce")
                        .astype(float)
                        + stock_a["em_europe"]
                        .apply(pd.to_numeric, errors="coerce")
                        .astype(float)
                    )
                else:
                    vol_col = _GOLD_STOCK_VOLUME_COL[region]
                    if vol_col not in stock_a.columns:
                        logger.warning(
                            "run_gold_share_regressions: skip clean_delta %s "
                            "(no gold volume column %s)",
                            region,
                            vol_col,
                        )
                        continue
                    volume = stock_a[vol_col].apply(
                        pd.to_numeric, errors="coerce"
                    ).astype(float)
                cg = _imf_region_column(region, dg_a)
                ce = _imf_region_column(region, de_a)
                if cg is None or ce is None:
                    logger.warning(
                        "run_gold_share_regressions: skip clean_delta %s "
                        "(reserves total columns)",
                        region,
                    )
                    continue
                total_g = dg_a[cg].apply(pd.to_numeric, errors="coerce").astype(float)
                excl = de_a[ce].apply(pd.to_numeric, errors="coerce").astype(float)
                total_reserves = total_g + excl
                denom_ok = total_reserves.abs() > 1e-12
                share = (total_g / total_reserves).where(denom_ok)
                dln_volume = np.log(volume / volume.shift(1))
                dln_reserves = np.log(total_reserves / total_reserves.shift(1))
                clean_delta_share = share.shift(1) * (dln_volume - dln_reserves)
                cjoined = md[["gold_log_return"]].join(
                    pd.DataFrame({"clean_delta_share": clean_delta_share}),
                    how="inner",
                )
                cjoined = cjoined[
                    cjoined.index >= pd.Timestamp("2000-01-01", tz="UTC")
                ]
                cjoined = cjoined.dropna()
                if len(cjoined) < 10:
                    logger.warning(
                        "run_gold_share_regressions: skip clean_delta %s (rows: %s)",
                        region,
                        len(cjoined),
                    )
                    continue
                y_c = cjoined["gold_log_return"].astype(float)
                X_c = sm.add_constant(cjoined["clean_delta_share"].astype(float))
                res_c = sm.OLS(y_c, X_c).fit()
                regression_results[f"clean_delta_share_{region}"] = res_c
                clean_delta_rows.append(
                    _ols_factor_comparison_row(
                        res_c,
                        f"clean Δ share ({region})",
                        "clean_delta_share",
                    )
                )

    gepu_path = config.PROJECT_ROOT / "data_cache" / "fred_GEPUCURRENT.parquet"
    if not gepu_path.exists():
        logger.warning("run_gold_share_regressions: GEPU parquet not found: %s", gepu_path)
    else:
        try:
            gepu = pd.read_parquet(gepu_path)
            gepu.columns = ["gepu"]
            if gepu.index.tz is None:
                gepu.index = gepu.index.tz_localize("UTC")
            else:
                gepu.index = gepu.index.tz_convert("UTC")
            gepu = gepu.resample("ME").last()
            gpanel = md[["gold_log_return"]].join(gepu, how="inner")
            gpanel = gpanel[gpanel.index >= pd.Timestamp("2000-01-01", tz="UTC")]
            gpanel = gpanel.dropna()
            if len(gpanel) < 10:
                logger.warning(
                    "run_gold_share_regressions: skip GEPU (rows: %s)", len(gpanel)
                )
            else:
                y_g = gpanel["gold_log_return"].astype(float)
                X_g = sm.add_constant(gpanel["gepu"].astype(float))
                res_g = sm.OLS(y_g, X_g).fit()
                regression_results["gepu"] = res_g
                gepu_rows.append(
                    _ols_factor_comparison_row(res_g, "GEPU", "gepu")
                )
        except Exception as e:
            logger.warning("run_gold_share_regressions: GEPU load/regression failed: %s", e)

    # VIX: gold_log_return ~ vix (levels from monthly panel)
    if "vix" not in md.columns:
        logger.warning("run_gold_share_regressions: skip VIX (column vix missing in monthly_df)")
    else:
        vpanel = md[["gold_log_return", "vix"]].copy()
        vpanel = vpanel[vpanel.index >= pd.Timestamp("2000-01-01", tz="UTC")]
        vpanel = vpanel.dropna()
        if len(vpanel) < 10:
            logger.warning(
                "run_gold_share_regressions: skip VIX (rows: %s)", len(vpanel)
            )
        else:
            y_v = vpanel["gold_log_return"].astype(float)
            X_v = sm.add_constant(vpanel["vix"].astype(float))
            res_v = sm.OLS(y_v, X_v).fit()
            regression_results["vix"] = res_v
            gepu_rows.append(_ols_factor_comparison_row(res_v, "VIX", "vix"))

    _ensure_output_dir(reg_dir)

    comp_gold = pd.DataFrame(gold_share_rows, columns=_COMP_COLS)
    comp_gepu = pd.DataFrame(gepu_rows, columns=_COMP_COLS)
    comp_clean = pd.DataFrame(clean_delta_rows, columns=_COMP_COLS)

    if not gold_share_rows:
        logger.warning("run_gold_share_regressions: no gold-share region models estimated")
    else:
        _save_styled_plotly_table(
            comp_gold,
            "OLS: gold_log_return ~ Δ gold share (by region)",
            stem_gold_share,
            height=100 + len(comp_gold) * 50,
        )

    if gepu_rows:
        _save_styled_plotly_table(
            comp_gepu,
            "OLS: gold_log_return ~ Economic Uncertainty Indicators",
            stem_gepu,
            height=100 + len(comp_gepu) * 50,
        )

    if clean_delta_rows:
        _save_styled_plotly_table(
            comp_clean,
            "OLS: gold_log_return ~ clean_Δ_share (volume-driven, excl. price effect)",
            stem_clean,
            height=100 + len(comp_clean) * 50,
        )

    if not gold_share_rows and not gepu_rows and not clean_delta_rows:
        logger.warning("run_gold_share_regressions: no models estimated")
        return {
            "regression_results": {},
            "comparison": pd.DataFrame(),
            "gepu_comparison": pd.DataFrame(),
            "clean_delta_comparison": pd.DataFrame(),
        }

    print("\n=== Gold share regressions (gold_log_return ~ Δ gold share) ===\n")
    if not comp_gold.empty:
        print(comp_gold.to_string(index=False))
    else:
        print("(no gold-share rows)")
    print()
    print(
        "=== Economic uncertainty indicators (gold_log_return ~ GEPU, VIX) ===\n"
    )
    if not comp_gepu.empty:
        print(comp_gepu.to_string(index=False))
    else:
        print("(no GEPU/VIX rows)")
    print()
    print(
        "=== clean Δ share (volume-driven) vs gold_log_return ===\n"
    )
    if not comp_clean.empty:
        print(comp_clean.to_string(index=False))
    else:
        print("(no clean_delta_share rows)")
    print()

    return {
        "regression_results": regression_results,
        "comparison": comp_gold,
        "gepu_comparison": comp_gepu,
        "clean_delta_comparison": comp_clean,
    }


def run_total_reserves_regression(
    monthly_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """OLS: monthly Δln(total reserves) on Δln(gold price) by IMF region.

    For each region, ``total_reserves = gold_at_market + reserves_excluding_gold``
    (USD millions), then ``dln_total_reserves = log(TR_t / TR_{t-1})``.
    The regressor is ``dln_gold_price``, identical to ``monthly_df["gold_log_return"]``.

    Table title: ``OLS: Δln(Total Reserves) ~ Δln(Gold Price) by Region`` where
    Δln(Gold Price) denotes ``gold_log_return``.

    Args:
        monthly_df: Monthly panel with ``gold_log_return`` (= Δln gold price).
        output_dir: Chart root; writes ``regressions/total_reserves_gold_price_regression``.

    Returns:
        Dict with ``regression_results`` (name -> OLS) and ``comparison`` DataFrame.
    """
    _COMP_COLS = [
        "Factor",
        "N",
        "β",
        "t-stat",
        "p-value",
        "R²",
        "Adj R²",
        "DW",
    ]
    out_base = Path(output_dir)
    reg_dir = out_base / "regressions"
    stem = reg_dir / "total_reserves_gold_price_regression"
    rows: list[dict[str, str]] = []
    regression_results: dict[str, Any] = {}

    if "gold_log_return" not in monthly_df.columns:
        logger.error("run_total_reserves_regression: monthly_df missing gold_log_return")
        return {"regression_results": {}, "comparison": pd.DataFrame()}

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    dg, de = load_imf_total_reserves_usd(config.IMF_TOTAL_RESERVES_USD_PATH)
    if dg.empty or de.empty:
        logger.warning("run_total_reserves_regression: empty IMF reserves panels")
        return {"regression_results": {}, "comparison": pd.DataFrame()}

    idx_all = dg.index.intersection(de.index).intersection(md.index)
    if len(idx_all) == 0:
        logger.warning("run_total_reserves_regression: no overlapping index")
        return {"regression_results": {}, "comparison": pd.DataFrame()}

    dg_a = dg.loc[idx_all]
    de_a = de.loc[idx_all]
    glr = md["gold_log_return"].reindex(idx_all)

    for region in _GOLD_SHARE_REGRESSION_REGIONS:
        cg = _imf_region_column(region, dg_a)
        ce = _imf_region_column(region, de_a)
        if cg is None or ce is None:
            logger.warning(
                "run_total_reserves_regression: skip %s (reserves columns)", region
            )
            continue
        total_g = dg_a[cg].apply(pd.to_numeric, errors="coerce").astype(float)
        excl = de_a[ce].apply(pd.to_numeric, errors="coerce").astype(float)
        total_reserves = total_g + excl
        dln_total_reserves = np.log(total_reserves / total_reserves.shift(1))
        # dln_gold_price ≡ gold_log_return (Δln gold price); label matches table/title
        dln_gold_price = glr
        panel = pd.DataFrame(
            {
                "dln_total_reserves": dln_total_reserves,
                "dln_gold_price": dln_gold_price,
            },
            index=idx_all,
        )
        panel = panel[panel.index >= pd.Timestamp("2000-01-01", tz="UTC")]
        panel = panel.dropna()
        if len(panel) < 10:
            logger.warning(
                "run_total_reserves_regression: skip %s (rows: %s)", region, len(panel)
            )
            continue
        y = panel["dln_total_reserves"].astype(float)
        X = sm.add_constant(panel["dln_gold_price"].astype(float))
        res = sm.OLS(y, X).fit()
        regression_results[f"total_reserves_{region}"] = res
        factor_label = f"Δln(Gold Price) → Δln(Total Reserves) [{region}]"
        rows.append(
            _ols_factor_comparison_row(
                res,
                factor_label,
                "dln_gold_price",
            )
        )

    comp = pd.DataFrame(rows, columns=_COMP_COLS)
    _ensure_output_dir(reg_dir)
    if rows:
        _save_styled_plotly_table(
            comp,
            "OLS: Δln(Total Reserves) ~ Δln(Gold Price) by Region",
            stem,
            height=100 + len(comp) * 50,
        )
        print(
            "\n=== OLS: Δln(Total Reserves) ~ Δln(Gold Price) by Region "
            "(Δln(Gold Price) = gold_log_return) ===\n"
        )
        print(comp.to_string(index=False))
        print()
    else:
        logger.warning("run_total_reserves_regression: no regional models estimated")

    return {"regression_results": regression_results, "comparison": comp}


def run_volume_regressions(
    monthly_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """OLS: ``gold_log_return`` on lagged-share-weighted volume growth and on Δln(volume).

    For each IMF region, builds gold volume (tonnes), ``dln_volume``, gold USD share
    of total reserves, then ``weighted_volume = S_{t-1} × Δln(Volume)`` with
    ``S_{t-1} = share.shift(1)``, aligns with ``gold_log_return`` from 2000-01-01.

    Writes ``regressions/weighted_volume_regression`` and ``regressions/volume_regression``.

    Args:
        monthly_df: Monthly panel with ``gold_log_return``.
        output_dir: Chart root.

    Returns:
        Dict with ``regression_results``, ``weighted_volume_comparison``, and
        ``volume_comparison`` DataFrames.
    """
    _COMP_COLS = [
        "Factor",
        "N",
        "β",
        "t-stat",
        "p-value",
        "R²",
        "Adj R²",
        "DW",
    ]
    out_base = Path(output_dir)
    reg_dir = out_base / "regressions"
    stem_w = reg_dir / "weighted_volume_regression"
    stem_v = reg_dir / "volume_regression"
    rows_w: list[dict[str, str]] = []
    rows_v: list[dict[str, str]] = []
    regression_results: dict[str, Any] = {}
    empty_ret: dict[str, Any] = {
        "regression_results": {},
        "weighted_volume_comparison": pd.DataFrame(),
        "volume_comparison": pd.DataFrame(),
    }

    if "gold_log_return" not in monthly_df.columns:
        logger.error("run_volume_regressions: monthly_df missing gold_log_return")
        return empty_ret

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    stock_df = load_imf_gold_reserves(config.IMF_GOLD_RESERVES_PATH)
    dg, de = load_imf_total_reserves_usd(config.IMF_TOTAL_RESERVES_USD_PATH)
    if stock_df.empty or dg.empty or de.empty:
        logger.warning(
            "run_volume_regressions: skip (missing stock or IMF reserves total)"
        )
        return empty_ret

    idx = stock_df.index.intersection(dg.index).intersection(de.index).intersection(
        md.index
    )
    if len(idx) == 0:
        logger.warning("run_volume_regressions: no overlapping index")
        return empty_ret

    stock_a = stock_df.loc[idx]
    dg_a = dg.loc[idx]
    de_a = de.loc[idx]
    glr = md["gold_log_return"].reindex(idx)

    for region in _GOLD_SHARE_REGRESSION_REGIONS:
        if region == "World":
            _need = ("dm", "em_asia", "em_europe")
            if not all(c in stock_a.columns for c in _need):
                logger.warning(
                    "run_volume_regressions: skip %s (need dm, em_asia, em_europe)",
                    region,
                )
                continue
            volume = (
                stock_a["dm"].apply(pd.to_numeric, errors="coerce").astype(float)
                + stock_a["em_asia"]
                .apply(pd.to_numeric, errors="coerce")
                .astype(float)
                + stock_a["em_europe"]
                .apply(pd.to_numeric, errors="coerce")
                .astype(float)
            )
        else:
            vol_col = _GOLD_STOCK_VOLUME_COL[region]
            if vol_col not in stock_a.columns:
                logger.warning(
                    "run_volume_regressions: skip %s (no volume column %s)",
                    region,
                    vol_col,
                )
                continue
            volume = stock_a[vol_col].apply(pd.to_numeric, errors="coerce").astype(
                float
            )

        cg = _imf_region_column(region, dg_a)
        ce = _imf_region_column(region, de_a)
        if cg is None or ce is None:
            logger.warning(
                "run_volume_regressions: skip %s (reserves columns)", region
            )
            continue
        total_g = dg_a[cg].apply(pd.to_numeric, errors="coerce").astype(float)
        excl = de_a[ce].apply(pd.to_numeric, errors="coerce").astype(float)
        denom = total_g + excl
        share = (total_g / denom).where(denom.abs() > 1e-12)
        dln_volume = np.log(volume / volume.shift(1))
        s_lag = share.shift(1)
        weighted_volume = s_lag * dln_volume

        panel = pd.DataFrame(
            {
                "gold_log_return": glr,
                "dln_volume": dln_volume,
                "weighted_volume": weighted_volume,
            },
            index=idx,
        )
        panel = panel[panel.index >= pd.Timestamp("2000-01-01", tz="UTC")]
        panel = panel.dropna()
        if len(panel) < 10:
            logger.warning(
                "run_volume_regressions: skip %s (rows: %s)", region, len(panel)
            )
            continue

        y = panel["gold_log_return"].astype(float)
        X_w = sm.add_constant(panel["weighted_volume"].astype(float))
        res_w = sm.OLS(y, X_w).fit()
        regression_results[f"weighted_volume_{region}"] = res_w
        rows_w.append(
            _ols_factor_comparison_row(
                res_w,
                rf"S_{{t-1}} × Δln(Volume) [{region}]",
                "weighted_volume",
            )
        )

        X_v = sm.add_constant(panel["dln_volume"].astype(float))
        res_v = sm.OLS(y, X_v).fit()
        regression_results[f"dln_volume_{region}"] = res_v
        rows_v.append(
            _ols_factor_comparison_row(
                res_v,
                f"Δln(Volume) [{region}]",
                "dln_volume",
            )
        )

    comp_w = pd.DataFrame(rows_w, columns=_COMP_COLS)
    comp_v = pd.DataFrame(rows_v, columns=_COMP_COLS)
    _ensure_output_dir(reg_dir)
    if rows_w:
        _save_styled_plotly_table(
            comp_w,
            r"OLS: gold_log_return ~ S_{t-1} × Δln(Volume) by Region",
            stem_w,
            height=100 + len(comp_w) * 50,
        )
    if rows_v:
        _save_styled_plotly_table(
            comp_v,
            "OLS: gold_log_return ~ Δln(Volume) by Region",
            stem_v,
            height=100 + len(comp_v) * 50,
        )
    if rows_w:
        print(
            "\n=== OLS: gold_log_return ~ S_{t-1} × Δln(Volume) by Region ===\n"
        )
        print(comp_w.to_string(index=False))
        print()
    if rows_v:
        print("\n=== OLS: gold_log_return ~ Δln(Volume) by Region ===\n")
        print(comp_v.to_string(index=False))
        print()
    if not rows_w and not rows_v:
        logger.warning("run_volume_regressions: no regional models estimated")

    return {
        "regression_results": regression_results,
        "weighted_volume_comparison": comp_w,
        "volume_comparison": comp_v,
    }


def run_world_net_purchase_regression(
    monthly_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """OLS: monthly ``gold_log_return`` on change in IMF regional net purchases (tonnes).

    Loads :func:`~data.reserve_asset_loader.load_imf_reserves_total`, builds monthly
    net purchases ``diff()`` then ``net_purchase_change = net_purchase.diff()`` per
    region, aligns with ``monthly_df["gold_log_return"]``, keeps ``index >= 2000-01-01``,
    ``dropna`` per regression.

    Writes ``regressions/world_net_purchase_change_regression`` (HTML + PNG).

    Args:
        monthly_df: Monthly panel with ``gold_log_return``.
        output_dir: Chart root (e.g. ``.../reserve_asset``).

    Returns:
        Dict with ``regression_results`` (name -> OLS) and ``comparison`` DataFrame.
    """
    _COMP_COLS = [
        "Factor",
        "N",
        "β",
        "t-stat",
        "p-value",
        "R²",
        "Adj R²",
        "DW",
    ]
    _X_COL = "net_purchase_change"
    table_title = "OLS: gold_log_return ~ Δ Net Purchase by Region (IMF IFS)"

    out_base = Path(output_dir)
    reg_dir = out_base / "regressions"
    stem = reg_dir / "world_net_purchase_change_regression"
    regression_results: dict[str, Any] = {}
    rows: list[dict[str, str]] = []

    if "gold_log_return" not in monthly_df.columns:
        logger.error(
            "run_world_net_purchase_regression: monthly_df missing gold_log_return"
        )
        return {"regression_results": {}, "comparison": pd.DataFrame()}

    stock = load_imf_reserves_total(config.IMF_RESERVES_TOTAL_PATH)
    if stock.empty:
        logger.warning(
            "run_world_net_purchase_regression: empty IMF reserves total panel"
        )
        return {"regression_results": {}, "comparison": pd.DataFrame()}

    net_purchase = stock.diff()
    net_purchase_change = net_purchase.diff()

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    glr = md["gold_log_return"].astype(float)
    t0 = pd.Timestamp("2000-01-01", tz="UTC")

    for data_col, factor_label in _WORLD_NET_PURCHASE_REG_LABELS:
        if data_col not in net_purchase_change.columns:
            logger.warning(
                "run_world_net_purchase_regression: skip %s (column missing)",
                data_col,
            )
            continue
        idx = net_purchase_change.index.intersection(glr.index)
        panel = pd.DataFrame(
            {
                "gold_log_return": glr.reindex(idx),
                _X_COL: net_purchase_change[data_col].reindex(idx),
            },
            index=idx,
        )
        panel = panel.loc[panel.index >= t0]
        panel = panel.dropna()
        if len(panel) < 10:
            logger.warning(
                "run_world_net_purchase_regression: skip %s (rows: %s)",
                data_col,
                len(panel),
            )
            continue
        y = panel["gold_log_return"].astype(float)
        if float(panel[_X_COL].astype(float).std(ddof=1)) == 0.0:
            logger.warning(
                "run_world_net_purchase_regression: skip %s (zero variance)",
                data_col,
            )
            continue
        X = sm.add_constant(panel[_X_COL].astype(float))
        res = sm.OLS(y, X).fit()
        regression_results[f"net_purchase_change_{data_col}"] = res
        rows.append(_ols_factor_comparison_row(res, factor_label, _X_COL))

    comp = pd.DataFrame(rows, columns=_COMP_COLS)
    _ensure_output_dir(reg_dir)
    if rows:
        _save_styled_plotly_table(
            comp,
            table_title,
            stem,
            height=100 + len(comp) * 50,
        )
        print(
            "\n=== OLS: gold_log_return ~ Δ Net Purchase by Region (IMF IFS) ===\n"
        )
        print(comp.to_string(index=False))
        print()
    else:
        logger.warning(
            "run_world_net_purchase_regression: no regional models estimated"
        )

    return {"regression_results": regression_results, "comparison": comp}


def run_ccf_analysis(
    monthly_df: pd.DataFrame,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Cross-correlation of monthly Δln(volume) with gold log return at lags −12…12.

    For each region, ``CCF(k) = corr(dln_volume_t, dln_gold_{t+k})`` where
    ``dln_gold`` is ``gold_log_return``. Positive ``k`` pairs volume at ``t``
    with gold at ``t+k``.

    Saves HTML + PNG under ``output_dir / "ccf_volume_gold"``.

    Args:
        monthly_df: Monthly panel with ``gold_log_return``.
        output_dir: Chart root (e.g. ``outputs/charts/reserve_asset``).

    Returns:
        Dict with ``figure`` (Plotly figure) and ``ccf_by_region`` (lag -> ρ).
    """
    out_path = Path(output_dir) / "ccf_volume_gold"
    lags = list(range(-12, 13))
    ccf_by_region: dict[str, list[float]] = {}

    if "gold_log_return" not in monthly_df.columns:
        logger.error("run_ccf_analysis: monthly_df missing gold_log_return")
        fig_empty = go.Figure()
        _write_plotly_html_png(fig_empty, out_path, height=400)
        return {"figure": fig_empty, "ccf_by_region": {}}

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC")
    else:
        md.index = md.index.tz_convert("UTC")

    stock_df = load_imf_gold_reserves(config.IMF_GOLD_RESERVES_PATH)
    if stock_df.empty:
        logger.warning("run_ccf_analysis: empty gold stock panel")
        fig_empty = go.Figure()
        _write_plotly_html_png(fig_empty, out_path, height=400)
        return {"figure": fig_empty, "ccf_by_region": {}}

    idx = stock_df.index.intersection(md.index)
    if len(idx) == 0:
        logger.warning("run_ccf_analysis: no overlapping index")
        fig_empty = go.Figure()
        _write_plotly_html_png(fig_empty, out_path, height=400)
        return {"figure": fig_empty, "ccf_by_region": {}}

    stock_a = stock_df.loc[idx]
    dln_gold_all = md["gold_log_return"].reindex(idx)

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=list(_GOLD_SHARE_REGRESSION_REGIONS),
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
    )

    for i, region in enumerate(_GOLD_SHARE_REGRESSION_REGIONS):
        row = i // 2 + 1
        col = i % 2 + 1
        if region == "World":
            _need = ("dm", "em_asia", "em_europe")
            if not all(c in stock_a.columns for c in _need):
                corrs = [float("nan")] * len(lags)
                ccf_by_region[region] = corrs
                fig.add_annotation(
                    text="Missing dm / em_asia / em_europe",
                    xref="x domain",
                    yref="y domain",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    row=row,
                    col=col,
                )
                continue
            volume = (
                stock_a["dm"].apply(pd.to_numeric, errors="coerce").astype(float)
                + stock_a["em_asia"]
                .apply(pd.to_numeric, errors="coerce")
                .astype(float)
                + stock_a["em_europe"]
                .apply(pd.to_numeric, errors="coerce")
                .astype(float)
            )
        else:
            vol_col = _GOLD_STOCK_VOLUME_COL[region]
            if vol_col not in stock_a.columns:
                corrs = [float("nan")] * len(lags)
                ccf_by_region[region] = corrs
                fig.add_annotation(
                    text=f"No column {vol_col}",
                    xref="x domain",
                    yref="y domain",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    row=row,
                    col=col,
                )
                continue
            volume = stock_a[vol_col].apply(pd.to_numeric, errors="coerce").astype(
                float
            )

        dln_volume = np.log(volume / volume.shift(1))
        panel = pd.DataFrame(
            {"dln_volume": dln_volume, "dln_gold": dln_gold_all},
            index=idx,
        )
        panel = panel[panel.index >= pd.Timestamp("2000-01-01", tz="UTC")]
        panel = panel.dropna()
        if len(panel) < 5:
            logger.warning(
                "run_ccf_analysis: skip %s (rows: %s)", region, len(panel)
            )
            corrs = [float("nan")] * len(lags)
            ccf_by_region[region] = corrs
            fig.add_annotation(
                text="Insufficient overlapping data",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                row=row,
                col=col,
            )
            continue

        n_ref = len(panel)
        se = 1.96 / np.sqrt(n_ref) if n_ref > 0 else 0.1

        corrs = []
        a = panel["dln_volume"].astype(float)
        b = panel["dln_gold"].astype(float)
        for k in lags:
            pair = pd.DataFrame({"a": a, "b": b.shift(-k)}).dropna()
            if len(pair) < 5:
                corrs.append(float("nan"))
                continue
            try:
                r, _ = pearsonr(pair["a"].values, pair["b"].values)
                corrs.append(float(r))
            except (ValueError, FloatingPointError):
                corrs.append(float("nan"))

        ccf_by_region[region] = corrs

        fig.add_trace(
            go.Bar(
                x=lags,
                y=corrs,
                marker_color="#1f77b4",
                showlegend=False,
            ),
            row=row,
            col=col,
        )
        fig.add_hline(
            y=se,
            line_dash="dash",
            line_color="rgba(60,60,60,0.75)",
            row=row,
            col=col,
        )
        fig.add_hline(
            y=-se,
            line_dash="dash",
            line_color="rgba(60,60,60,0.75)",
            row=row,
            col=col,
        )

    fig.update_layout(
        title=dict(
            text=(
                "Cross-Correlation: Δln(Volume) vs Δln(Gold Price) by Region"
            ),
            font=dict(size=15),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        margin=dict(l=60, r=40, t=90, b=60),
        height=720,
    )
    fig.update_xaxes(title_text="Lag (months)", tickmode="linear", dtick=3)
    fig.update_yaxes(title_text="correlation", range=[-1.05, 1.05])

    _ensure_output_dir(Path(output_dir))
    _write_plotly_html_png(fig, out_path, width=1200, height=720)

    return {"figure": fig, "ccf_by_region": ccf_by_region}


_QNP_REGRESSION_COLS: tuple[str, ...] = ("dm", "em_asia", "em_europe", "em")
_QNP_REGRESSION_LABELS: dict[str, str] = {
    "dm": "DM net purchases (quarterly)",
    "em_asia": "EM Asia net purchases (quarterly)",
    "em_europe": "EM Europe net purchases (quarterly)",
    "em": "EM net purchases (quarterly)",
}
_MIN_OBS_QUARTERLY_NET_PURCHASE = 8


def run_quarterly_net_purchase_regression(
    flow_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    output_dir: str | Path,
) -> pd.DataFrame:
    """OLS: quarterly gold log return ~ summed regional net purchases (flows).

    ``flow_q`` = sum of monthly flows per quarter for dm, em_asia, em_europe, em;
    ``gold_log_return_q`` from quarter-end gold price. Sample from 2000-01-01, aligned
    and ``dropna``.

    Args:
        flow_df: Monthly regional net purchases.
        monthly_df: Monthly panel with ``gold_price``.
        output_dir: Parent directory (typically ``.../regressions``); writes
            ``net_purchase_quarterly_regression`` stem (HTML + PNG).

    Returns:
        DataFrame with one row per region; empty if data are insufficient.
    """
    save_dir = _ensure_output_dir(Path(output_dir))
    stem = save_dir / "net_purchase_quarterly_regression"
    table_title = "OLS: Quarterly Gold Return ~ Regional Net Purchases (quarterly)"

    if not all(c in flow_df.columns for c in _QNP_REGRESSION_COLS):
        logger.warning(
            "run_quarterly_net_purchase_regression: missing flow columns (need %s)",
            _QNP_REGRESSION_COLS,
        )
        _save_styled_plotly_table(
            pd.DataFrame(
                [{"Factor": "—", "N": "—", "β": "—", "t-stat": "—", "p-value": "—", "R²": "—", "Adj R²": "—", "DW": "—"}]
            ),
            table_title,
            stem,
            height=200,
        )
        return pd.DataFrame(
            columns=["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]
        )

    if "gold_price" not in monthly_df.columns:
        logger.warning("run_quarterly_net_purchase_regression: monthly_df missing gold_price")
        _save_styled_plotly_table(
            pd.DataFrame(
                [{"Factor": "—", "N": "—", "β": "—", "t-stat": "—", "p-value": "—", "R²": "—", "Adj R²": "—", "DW": "—"}]
            ),
            table_title,
            stem,
            height=200,
        )
        return pd.DataFrame(
            columns=["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]
        )

    fd = flow_df[list(_QNP_REGRESSION_COLS)].copy()
    fd.index = pd.to_datetime(fd.index, utc=True)
    flow_q = fd.resample("QE").sum()
    flow_q.index = flow_q.index.normalize()

    md = monthly_df.copy()
    if md.index.tz is None:
        md.index = md.index.tz_localize("UTC", ambiguous="infer")
    else:
        md.index = md.index.tz_convert("UTC")

    gold_q = md["gold_price"].astype(float).resample("QE").last()
    gold_log_return_q = np.log(gold_q / gold_q.shift(1))
    gold_log_return_q.name = "gold_log_return_q"
    gold_log_return_q.index = gold_log_return_q.index.normalize()

    comb = flow_q.join(gold_log_return_q.to_frame(), how="inner")
    comb = comb[comb.index >= pd.Timestamp("2000-01-01", tz="UTC")]
    comb = comb.dropna()

    rows: list[dict[str, Any]] = []
    for col in _QNP_REGRESSION_COLS:
        if col not in comb.columns:
            continue
        label = _QNP_REGRESSION_LABELS[col]
        sub = comb[["gold_log_return_q", col]].astype(float).dropna()
        if len(sub) < _MIN_OBS_QUARTERLY_NET_PURCHASE:
            logger.warning(
                "run_quarterly_net_purchase_regression: skip %s (N=%s)",
                col,
                len(sub),
            )
            continue
        y = sub["gold_log_return_q"]
        x = sub[col]
        if float(x.std(ddof=1)) == 0.0:
            continue
        X = sm.add_constant(x)
        res = sm.OLS(y, X).fit()
        dw = float(durbin_watson(res.resid))
        rows.append(
            {
                "Factor": label,
                "N": int(res.nobs),
                "β": float(res.params[col]),
                "t-stat": float(res.tvalues[col]),
                "p-value": float(res.pvalues[col]),
                "R²": float(res.rsquared),
                "Adj R²": float(res.rsquared_adj),
                "DW": dw,
            }
        )

    if not rows:
        _save_styled_plotly_table(
            pd.DataFrame(
                [{"Factor": "—", "N": "—", "β": "—", "t-stat": "—", "p-value": "—", "R²": "—", "Adj R²": "—", "DW": "—"}]
            ),
            table_title,
            stem,
            height=200,
        )
        return pd.DataFrame(
            columns=["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]
        )

    out_df = pd.DataFrame(rows)
    display_df = out_df.copy()
    display_df["β"] = display_df["β"].map(lambda v: f"{float(v):.6f}")
    display_df["t-stat"] = display_df["t-stat"].map(lambda v: f"{float(v):.4f}")
    display_df["p-value"] = display_df["p-value"].map(lambda v: f"{float(v):.6g}")
    display_df["R²"] = display_df["R²"].map(lambda v: f"{float(v):.4f}")
    display_df["Adj R²"] = display_df["Adj R²"].map(lambda v: f"{float(v):.4f}")
    display_df["DW"] = display_df["DW"].map(lambda v: f"{float(v):.4f}")

    table_height = 120 + len(display_df) * 55
    _save_styled_plotly_table(
        display_df,
        table_title,
        stem,
        height=table_height,
    )

    print("\n=== Quarterly net purchase vs gold log return (OLS) ===")
    print(display_df.to_string(index=False))
    print()

    return out_df


def run_reserve_asset_analysis(
    filepath: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load IMF gold reserves, compute flows, EM aggregate, PBOC dummy, charts, and regressions.

    Args:
        filepath: CSV path (default: ``config.IMF_GOLD_RESERVES_PATH``).
        output_dir: Chart directory (default: ``outputs/charts/reserve_asset/``).

    Returns:
        Dict with keys ``stock_df``, ``flow_df``, ``output_dir``, and ``ok`` (bool).
    """
    path = filepath or config.IMF_GOLD_RESERVES_PATH
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("RESERVE ASSET ANALYSIS (IMF gold by region)")
    print("=" * 60)

    stock_df = load_imf_gold_reserves(path)
    if stock_df.empty:
        logger.error("No stock data loaded from %s", path)
        print(f"ERROR: No data loaded from {path}")
        return {"stock_df": stock_df, "flow_df": pd.DataFrame(), "output_dir": str(out), "ok": False}

    flow_df = compute_net_purchases(stock_df)

    stock_df["em"] = stock_df["em_asia"] + stock_df["em_europe"]
    flow_df["em"] = flow_df["em_asia"] + flow_df["em_europe"]
    flow_df["pboc_spike"] = flow_df.index.isin(PBOC_SPIKE_DATES).astype(int)

    plot_stock_time_series(stock_df, out / "stock_time_series")
    plot_annual_net_purchases(flow_df, out / "annual_net_purchases")
    plot_annual_net_purchases_subplots(flow_df, out / "annual_net_purchases_subplots")
    plot_monthly_net_purchases(flow_df, out / "monthly_net_purchases")
    plot_dm_em_monthly(flow_df, out / "dm_em_monthly")
    plot_gold_share(out / "gold_share")
    plot_world_gold_reserves_volume(out / "world_gold_reserves_volume")
    plot_world_net_purchases(out / "world_net_purchases_subplots")
    plot_world_quarterly_net_purchases(out / "world_quarterly_net_purchases")
    plot_cb_purchases_comparison(out / "cb_purchases_imf_vs_wgc")
    export_annual_net_purchases_table(out)
    run_country_breadth_analysis(out)

    dm = DataManager()
    monthly_df = dm.load_monthly_dataset()
    plot_em_cumulative_vs_gold(flow_df, monthly_df, out / "em_cumulative_vs_gold")
    plot_em_cumulative_excl_pboc_vs_gold(
        flow_df,
        monthly_df,
        out / "em_cumulative_excl_pboc_vs_gold",
    )
    run_long_horizon_prediction(flow_df, monthly_df, out / "long_horizon")
    run_autocorrelation_analysis(flow_df, monthly_df, out / "autocorrelation")
    run_reserve_asset_regressions(
        flow_df=flow_df,
        monthly_df=monthly_df,
        save_path=out / "regressions",
    )
    run_quarterly_net_purchase_regression(flow_df, monthly_df, out / "regressions")
    run_gold_share_regressions(flow_df, monthly_df, out)
    run_total_reserves_regression(monthly_df, out)
    run_volume_regressions(monthly_df, out)
    run_world_net_purchase_regression(monthly_df, out)
    run_ccf_analysis(monthly_df, out)

    diagnose_global_direction(out)
    run_global_direction_single_factor(out)
    run_global_direction_three_versions(out)

    print(f"\nOutputs written to: {out.resolve()}\n")
    return {
        "stock_df": stock_df,
        "flow_df": flow_df,
        "output_dir": str(out.resolve()),
        "ok": True,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    plot_annual_cb_purchases_vs_gold_price()
