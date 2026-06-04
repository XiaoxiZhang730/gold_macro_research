"""Gold price dynamics: realized volatility and related charts (not identity-specific)."""

from __future__ import annotations

import json
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import percentileofscore

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config
from data.data_manager import DataManager
from data.fred_loader import (
    _read_yfinance_cache_parquet,
    _try_yfinance_download,
    fetch_fred_series,
    load_gold_price_long_term,
)

from .monetary_asset import _ensure_output_dir, _save_styled_plotly_table, _write_plotly_html_png
from .single_factor import _load_combined_gold_price_longterm

logger = logging.getLogger(__name__)

OUTPUT_DIR = config.CHART_OUTPUT_DIR / "price_dynamics"

ICE_DXY_YFINANCE_TICKER: str = "DX-Y.NYB"
DXY_DTWEXBGS_OVERLAP_START: str = config.DXY_FRED_FALLBACK_START  # 2006-01-01


def _fetch_lbma_gold_usd_pm() -> pd.Series:
    """Load LBMA Gold PM fix in USD/oz from the public JSON API.

    Each record has ``v = [usd, gbp, eur?]``; USD is ``v[0]``.

    Returns:
        Monthly UTC series ``gold_price`` (USD/oz), month-end index. Empty if fetch/parsing fails.
    """
    url = config.LBMA_GOLD_PM_JSON_URL
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gold-macro-research/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        logger.warning("LBMA gold USD fetch failed: %s", e)
        return pd.Series(dtype=float, name="gold_price")

    if not isinstance(raw, list):
        return pd.Series(dtype=float, name="gold_price")

    rows: list[tuple[pd.Timestamp, float]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        d_str = item.get("d")
        v = item.get("v")
        if not d_str or not isinstance(v, (list, tuple)) or len(v) < 1:
            continue
        try:
            ts = pd.Timestamp(d_str)
            usd = float(v[0])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(usd) or usd <= 0:
            continue
        rows.append((ts, usd))

    if not rows:
        return pd.Series(dtype=float, name="gold_price")

    s = pd.Series(
        [r[1] for r in rows],
        index=pd.DatetimeIndex([r[0] for r in rows]),
        name="gold_price",
    )
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC", ambiguous="infer")
    else:
        s.index = s.index.tz_convert("UTC")
    s = s.resample("ME").last().dropna()
    logger.info(
        "LBMA gold USD: %d months from %s to %s",
        len(s),
        s.index.min(),
        s.index.max(),
    )
    return s


def _select_gold_price_series(
    dm: DataManager,
    monthly_df: pd.DataFrame | None = None,
) -> pd.Series:
    """Prefer LBMA (or long-term CSV+yf) when DataManager gold starts later.

    Args:
        dm: Data manager for monthly panel.
        monthly_df: Pre-loaded monthly panel; if ``None``, calls ``load_monthly_dataset()``.

    Returns:
        Monthly gold price USD/oz, UTC month-end index.
    """
    raw = _fetch_lbma_gold_usd_pm()
    if raw.empty:
        try:
            raw = load_gold_price_long_term()
        except Exception as e:
            logger.warning("Long-term gold fallback unavailable: %s", e)
            raw = pd.Series(dtype=float, name="gold_price")

    df_m = monthly_df if monthly_df is not None else dm.load_monthly_dataset()
    if "gold_price" not in df_m.columns:
        if raw.empty:
            raise ValueError("No gold_price in DataManager and no LBMA/long-term series.")
        return raw.astype(float).sort_index()

    dm_gold = df_m["gold_price"].dropna().astype(float).sort_index()
    if raw.empty:
        logger.info("Using DataManager gold only (no LBMA/long-term).")
        return dm_gold

    if dm_gold.index.min() > raw.index.min():
        logger.info(
            "Using LBMA/longer raw gold (starts %s vs DataManager %s)",
            raw.index.min(),
            dm_gold.index.min(),
        )
        return raw.astype(float).sort_index()

    logger.info("Using DataManager gold_price (starts %s).", dm_gold.index.min())
    return dm_gold


def _annualized_rolling_vol(log_ret: pd.Series, window: int) -> pd.Series:
    """Rolling std of monthly log returns, annualized (× sqrt(12)), as decimal."""
    return log_ret.rolling(window=window, min_periods=window).std() * np.sqrt(12)


def _vol_summary_table(
    vol_12: pd.Series,
    vol_36: pd.Series,
    vol_60: pd.Series,
) -> pd.DataFrame:
    """Build summary statistics table (volatilities as annualized %)."""
    def col_stats(s: pd.Series) -> dict[str, Any]:
        v = s.dropna()
        if v.empty:
            return {
                "mean": np.nan,
                "median": np.nan,
                "min": np.nan,
                "min_dt": "—",
                "max": np.nan,
                "max_dt": "—",
            }
        imin = v.idxmin()
        imax = v.idxmax()
        return {
            "mean": float(v.mean()) * 100.0,
            "median": float(v.median()) * 100.0,
            "min": float(v.loc[imin]) * 100.0,
            "min_dt": imin.strftime("%Y-%m-%d"),
            "max": float(v.loc[imax]) * 100.0,
            "max_dt": imax.strftime("%Y-%m-%d"),
        }

    st12, st36, st60 = col_stats(vol_12), col_stats(vol_36), col_stats(vol_60)

    rows = [
        {
            "Metric": "Mean ann. vol (%)",
            "12m": f"{st12['mean']:.2f}" if np.isfinite(st12["mean"]) else "—",
            "36m": f"{st36['mean']:.2f}" if np.isfinite(st36["mean"]) else "—",
            "60m": f"{st60['mean']:.2f}" if np.isfinite(st60["mean"]) else "—",
        },
        {
            "Metric": "Median ann. vol (%)",
            "12m": f"{st12['median']:.2f}" if np.isfinite(st12["median"]) else "—",
            "36m": f"{st36['median']:.2f}" if np.isfinite(st36["median"]) else "—",
            "60m": f"{st60['median']:.2f}" if np.isfinite(st60["median"]) else "—",
        },
        {
            "Metric": "Min ann. vol (%)",
            "12m": f"{st12['min']:.2f}" if np.isfinite(st12["min"]) else "—",
            "36m": f"{st36['min']:.2f}" if np.isfinite(st36["min"]) else "—",
            "60m": f"{st60['min']:.2f}" if np.isfinite(st60["min"]) else "—",
        },
        {
            "Metric": "Date of min",
            "12m": st12["min_dt"],
            "36m": st36["min_dt"],
            "60m": st60["min_dt"],
        },
        {
            "Metric": "Max ann. vol (%)",
            "12m": f"{st12['max']:.2f}" if np.isfinite(st12["max"]) else "—",
            "36m": f"{st36['max']:.2f}" if np.isfinite(st36["max"]) else "—",
            "60m": f"{st60['max']:.2f}" if np.isfinite(st60["max"]) else "—",
        },
        {
            "Metric": "Date of max",
            "12m": st12["max_dt"],
            "36m": st36["max_dt"],
            "60m": st60["max_dt"],
        },
    ]

    v12 = vol_12.dropna()
    if len(v12) >= 2:
        current = float(v12.iloc[-1]) * 100.0
        past = v12.iloc[:-1].astype(float).values * 100.0
        pct = float(percentileofscore(past, current, kind="weak"))
        rows.append(
            {
                "Metric": "Current 12m ann. vol (%)",
                "12m": f"{current:.2f}",
                "36m": "—",
                "60m": "—",
            }
        )
        rows.append(
            {
                "Metric": "Percentile of current 12m vs history",
                "12m": f"{pct:.1f}",
                "36m": "—",
                "60m": "—",
            }
        )
    else:
        rows.append(
            {
                "Metric": "Current 12m ann. vol (%)",
                "12m": "—",
                "36m": "—",
                "60m": "—",
            }
        )
        rows.append(
            {
                "Metric": "Percentile of current 12m vs history",
                "12m": "—",
                "36m": "—",
                "60m": "—",
            }
        )

    return pd.DataFrame(rows, columns=["Metric", "12m", "36m", "60m"])


def _write_table_html(table_df: pd.DataFrame, title: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = go.Figure(
        data=[
            go.Table(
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
        ]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20),
        height=min(800, 80 + 28 * max(len(table_df), 1)),
    )
    fig.write_html(str(path))


def run_gold_volatility_analysis(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Compute rolling realized gold volatility and write charts + summary HTML.

    Loads gold from DataManager when it starts no later than LBMA/long-term;
    otherwise uses LBMA USD PM (or Macrotrends+yfinance fallback).

    Args:
        output_dir: Directory for outputs. Default: ``outputs/charts/price_dynamics``.

    Returns:
        Dict with ``gold`` (price Series), ``vol_12``, ``vol_36``, ``vol_60`` (decimals),
        ``summary`` DataFrame, and ``paths`` to written files.
    """
    out = Path(output_dir or OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    dm = DataManager()
    monthly_panel = dm.load_monthly_dataset()
    gold = _select_gold_price_series(dm, monthly_panel)
    gold = gold.sort_index()
    gold = gold[gold > 0].dropna()

    log_ret = np.log(gold / gold.shift(1))
    vol_12 = _annualized_rolling_vol(log_ret, 12)
    vol_36 = _annualized_rolling_vol(log_ret, 36)
    vol_60 = _annualized_rolling_vol(log_ret, 60)

    vol_12_pct = vol_12 * 100.0
    vol_36_pct = vol_36 * 100.0
    vol_60_pct = vol_60 * 100.0

    mean_12_line = float(vol_12_pct.dropna().mean()) if vol_12_pct.notna().any() else np.nan

    fig_v = go.Figure()
    fig_v.add_trace(
        go.Scatter(
            x=vol_12_pct.index,
            y=vol_12_pct,
            mode="lines",
            name="12m rolling",
            line=dict(color="#1f77b4", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
        )
    )
    fig_v.add_trace(
        go.Scatter(
            x=vol_36_pct.index,
            y=vol_36_pct,
            mode="lines",
            name="36m rolling",
            line=dict(color="#ff7f0e", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
        )
    )
    fig_v.add_trace(
        go.Scatter(
            x=vol_60_pct.index,
            y=vol_60_pct,
            mode="lines",
            name="60m rolling",
            line=dict(color="#2ca02c", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
        )
    )
    if np.isfinite(mean_12_line):
        fig_v.add_hline(
            y=mean_12_line,
            line_dash="dash",
            line_color="gray",
            annotation_text="Full-sample mean (12m)",
            annotation_position="right",
        )

    fig_v.update_layout(
        title="Gold Annualized Realized Volatility (Rolling Windows)",
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Annualized volatility (%)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=80, b=60),
        height=520,
    )
    p_vol = out / "gold_volatility.html"
    fig_v.write_html(str(p_vol))

    summary_df = _vol_summary_table(vol_12, vol_36, vol_60)
    p_sum = out / "gold_volatility_summary.html"
    _write_table_html(
        summary_df,
        "Gold realized volatility — summary statistics (annualized %)",
        p_sum,
    )

    fig_pv = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.55, 0.45],
        subplot_titles=("Gold price (USD/oz, log scale)", "12m annualized volatility (%)"),
    )
    fig_pv.add_trace(
        go.Scatter(
            x=gold.index,
            y=gold,
            mode="lines",
            name="Gold",
            line=dict(color="#b8860b", width=1.5),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.2f} USD/oz<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig_pv.add_trace(
        go.Scatter(
            x=vol_12_pct.index,
            y=vol_12_pct,
            mode="lines",
            name="12m vol",
            line=dict(color="#1f77b4", width=2),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig_pv.update_yaxes(type="log", title_text="USD/oz", row=1, col=1)
    fig_pv.update_yaxes(title_text="Vol (%)", row=2, col=1)
    fig_pv.update_xaxes(title_text="", row=2, col=1)
    fig_pv.update_layout(
        title="Gold Price and 12-Month Realized Volatility",
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        height=700,
        margin=dict(l=60, r=40, t=100, b=60),
        showlegend=False,
    )
    p_pv = out / "gold_price_and_vol.html"
    fig_pv.write_html(str(p_pv))

    logger.info("Gold volatility analysis written under %s", out.resolve())
    print(f"\nGold volatility outputs: {out.resolve()}\n")

    return {
        "gold": gold,
        "vol_12": vol_12,
        "vol_36": vol_36,
        "vol_60": vol_60,
        "summary": summary_df,
        "paths": {
            "volatility": p_vol,
            "summary": p_sum,
            "price_and_vol": p_pv,
        },
    }


def compute_gold_annual_returns(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Calendar-year gold returns from month-end ``gold_price`` (simple compounding of monthly r).

    Prices are the long series from :func:`_load_combined_gold_price_longterm` (Macrotrends
    + yfinance), not :class:`~data.data_manager.DataManager` monthly data.

    Monthly return is ``P_t / P_{t-1} - 1``. Each calendar year uses
    ``prod(1 + r_m) - 1`` over months in that year. Years with fewer than six return
    months are omitted (partial years at the end may be excluded).

    Writes:

    * ``gold_annual_returns_table.html`` — styled table + summary row.
    * ``gold_annual_returns_chart.html`` — bar chart with mean line and zero line.
    * ``gold_annual_returns.csv`` — same columns as the main data rows (no summary row),
      including per-year **Avg monthly return (%)** (arithmetic mean of monthly
      simple returns in that year).

    Args:
        output_dir: Directory (default: :const:`OUTPUT_DIR`).

    Returns:
        Dict with ``monthly_return`` series, ``annual_by_year`` DataFrame, ``summary`` stats,
        and output ``paths``.
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    long_df = _load_combined_gold_price_longterm()
    if long_df is None or long_df.empty:
        raise ValueError(
            "Long-term gold series not available. Ensure Macrotrends CSV and "
            "yf_GC=F_longterm.parquet exist (see _load_combined_gold_price_longterm)."
        )
    gold = long_df["gold_price"].dropna().astype(float).sort_index()
    if gold.index.tz is None:
        gold.index = gold.index.tz_localize("UTC", ambiguous="infer", nonexistent="shift_forward")
    else:
        gold.index = gold.index.tz_convert("UTC")
    gold = gold.resample("ME").last().dropna()
    win_start = pd.Timestamp(config.GOLD_ANNUAL_RETURNS_WINDOW_START, tz="UTC")
    gold = gold[gold.index >= win_start]
    if len(gold) < 2:
        raise ValueError("Insufficient gold_price rows for return calculation")
    data_start: pd.Timestamp = gold.index.min()
    data_end: pd.Timestamp = gold.index.max()

    m_ret = gold / gold.shift(1) - 1.0
    m_ret = m_ret.dropna()
    m_ret.name = "monthly_simple_return"

    rows: list[dict[str, Any]] = []
    for year, grp in m_ret.groupby(m_ret.index.year):
        r = grp.values.astype(float)
        n = int(len(r))
        if n < 6:
            continue
        ann = float(np.prod(1.0 + r) - 1.0)
        avg_m = float(np.mean(r))
        best_m = float(r.max() * 100.0)
        worst_m = float(r.min() * 100.0)
        n_pos = int((r > 0).sum())
        n_neg = int((r < 0).sum())
        rows.append(
            {
                "Year": int(year),
                "annual_dec": ann,
                "avg_monthly_dec": avg_m,
                "N months": n,
                "n_pos": n_pos,
                "n_neg": n_neg,
                "best_m_pct": best_m,
                "worst_m_pct": worst_m,
            }
        )
    if not rows:
        raise ValueError("No calendar year had >= 6 months of return data")
    by_year = pd.DataFrame(rows).sort_values("Year").reset_index(drop=True)
    ann_values = by_year["annual_dec"].to_numpy()
    n_years = int(len(by_year))
    years_list = by_year["Year"].tolist()
    print(
        f"[compute_gold_annual_returns] source: {_load_combined_gold_price_longterm.__name__}()\n"
        f"  price index: {data_start:%Y-%m-%d} to {data_end:%Y-%m-%d}\n"
        f"  annual return rows: {n_years} years ({years_list[0]}–{years_list[-1]})\n",
        flush=True,
    )
    mean_ann = float(np.mean(ann_values))
    med_ann = float(np.median(ann_values))
    std_ann = float(np.std(ann_values, ddof=1)) if n_years > 1 else 0.0
    i_max = int(np.argmax(ann_values))
    i_min = int(np.argmin(ann_values))
    best_y = int(years_list[i_max])
    worst_y = int(years_list[i_min])
    best_ann = float(ann_values[i_max])
    worst_ann = float(ann_values[i_min])
    n_years_pos = int((ann_values > 0).sum())
    pct_years_pos = 100.0 * n_years_pos / n_years
    mean_avg_monthly = float(by_year["avg_monthly_dec"].mean())

    def _fmt_pct(dec: float) -> str:
        s = f"{100.0 * dec:+.2f}%"
        return s

    def _fmt_m_pct(x: float) -> str:
        return f"{x:+.2f}%"

    table_data: list[dict[str, str]] = []
    for _, r in by_year.iterrows():
        a = float(r["annual_dec"])
        ar_cell = f"{100.0 * a:+.2f}%"
        table_data.append(
            {
                "Year": str(int(r["Year"])),
                "Annual Return (%)": ar_cell,
                "Avg monthly return (%)": _fmt_pct(float(r["avg_monthly_dec"])),
                "N months": str(int(r["N months"])),
                "# Positive months": str(int(r["n_pos"])),
                "# Negative months": str(int(r["n_neg"])),
                "Best month (%)": _fmt_m_pct(float(r["best_m_pct"])),
                "Worst month (%)": _fmt_m_pct(float(r["worst_m_pct"])),
            }
        )
    table_data.append(
        {
            "Year": "Summary",
            "Annual Return (%)": (
                f"Mean {100.0 * mean_ann:.2f}%, med {100.0 * med_ann:.2f}%, "
                f"std {100.0 * std_ann:.2f}%"
            ),
            "Avg monthly return (%)": f"Mean {100.0 * mean_avg_monthly:+.2f}% (across years)",
            "N months": "—",
            "# Positive months": f"{n_years_pos} / {n_years} years up",
            "# Negative months": f"{n_years - n_years_pos} / {n_years} years down",
            "Best month (%)": f"Best year {best_y} ({100.0 * best_ann:+.2f}%)",
            "Worst month (%)": f"Worst year {worst_y} ({100.0 * worst_ann:+.2f}%)",
        }
    )
    table_df = pd.DataFrame(table_data)
    annual_df = by_year
    n_rows = len(annual_df)
    # Plotly Table viewport: ~28px per row + room for title/header (same pattern as
    # regime_month_lists). Do not cap height — a 1000px cap hid rows past ~2015.
    table_height = max(600, len(table_df) * 28 + 150)
    print(
        f"[gold_annual_returns_table] len(annual_df)={n_rows}  "
        f"first year={int(annual_df['Year'].iloc[0])}  "
        f"last year={int(annual_df['Year'].iloc[-1])}  "
        f"rows in HTML table (data + summary)={len(table_df)}  height_px={table_height}\n",
        flush=True,
    )
    col_sty = ["left", "right", "right", "right", "right", "right", "right", "right"]
    p_tbl = out / "gold_annual_returns_table"
    _save_styled_plotly_table(
        table_df,
        "Gold Annual Returns (Calendar Year, Simple Compounding) — 1971 to Present",
        p_tbl,
        height=table_height,
        column_align=col_sty,
        write_png=False,
    )
    # HTML uses cdn + responsive (see _save_styled_plotly_table write_html)
    print(f"Saved: {p_tbl.with_suffix('.html')}\n", flush=True)

    csv_path = out / "gold_annual_returns.csv"
    csv_df = by_year.copy()
    csv_df["Annual Return (%)"] = (csv_df["annual_dec"] * 100.0).round(2)
    csv_df["Avg monthly return (%)"] = (csv_df["avg_monthly_dec"] * 100.0).round(2)
    csv_df["# Positive months"] = csv_df["n_pos"].astype(int)
    csv_df["# Negative months"] = csv_df["n_neg"].astype(int)
    csv_df["Best month (%)"] = csv_df["best_m_pct"].round(2)
    csv_df["Worst month (%)"] = csv_df["worst_m_pct"].round(2)
    csv_out = csv_df[
        [
            "Year",
            "Annual Return (%)",
            "Avg monthly return (%)",
            "N months",
            "# Positive months",
            "# Negative months",
            "Best month (%)",
            "Worst month (%)",
        ]
    ]
    csv_out.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}\n", flush=True)

    y_pct = 100.0 * ann_values
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in y_pct]
    text_lab = [f"{v:+.1f}%" for v in y_pct]
    fig = go.Figure(
        go.Bar(
            x=years_list,
            y=y_pct,
            marker=dict(color=colors, line=dict(width=0)),
            text=text_lab,
            textposition="outside",
            name="Annual return",
            customdata=np.column_stack(
                [by_year["N months"], by_year["n_pos"]]
            ),
            hovertemplate=(
                "Year: %{x}<br>"
                "Annual return: %{y:.2f}%<br>"
                "N months: %{customdata[0]}<br>"
                "# positive months: %{customdata[1]}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="gray", line_width=1)
    fig.add_hline(
        y=100.0 * mean_ann,
        line_dash="dot",
        line_color="rgba(0,0,0,0.45)",
        line_width=1,
        annotation_text=f"Mean annual = {100.0 * mean_ann:.2f}%",
        annotation_position="right",
    )
    fig.update_layout(
        title="Gold Annual Returns (Calendar Year, Simple Compounding) — 1971 to Present",
        template="plotly_white",
        xaxis=dict(
            title="Year",
            type="linear",
            tickmode="linear",
            dtick=5,
            range=[float(years_list[0]) - 0.5, float(years_list[-1]) + 0.5],
        ),
        yaxis=dict(title="Annual return (%)"),
        font=dict(family="Open Sans, sans-serif", size=12),
        height=520,
        margin=dict(l=60, r=40, t=80, b=60),
    )
    p_ch = out / "gold_annual_returns_chart"
    _write_plotly_html_png(fig, p_ch, width=1000, height=520)
    print(f"Saved: {p_ch.with_suffix('.html')}\n", flush=True)

    print("\n" + "=" * 72)
    print(
        "Gold — calendar-year returns (long Macrotrends+yf month-end, simple r) "
        f"[_load_combined_gold_price_longterm; {data_start:%Y-%m}–{data_end:%Y-%m}, "
        f"{n_years} return years]"
    )
    print("=" * 72)
    disp = by_year.copy()
    disp["Annual %"] = (disp["annual_dec"] * 100.0).round(2)
    disp["Avg mo %"] = (disp["avg_monthly_dec"] * 100.0).round(2)
    print(
        disp[
            [
                "Year",
                "Annual %",
                "Avg mo %",
                "N months",
                "n_pos",
                "n_neg",
                "best_m_pct",
                "worst_m_pct",
            ]
        ]
        .to_string(index=False),
        flush=True,
    )
    print(
        f"\nMean annual return: {100.0 * mean_ann:.2f}%\n"
        f"Mean of yearly avg monthly returns: {100.0 * mean_avg_monthly:+.2f}%\n"
        f"Median: {100.0 * med_ann:.2f}%\n"
        f"Std (across years): {100.0 * std_ann:.2f}%\n"
        f"Best year: {best_y} ({100.0 * best_ann:+.2f}%)\n"
        f"Worst year: {worst_y} ({100.0 * worst_ann:+.2f}%)\n"
        f"Share of years with positive return: {pct_years_pos:.1f}% "
        f"({n_years_pos} of {n_years} years)\n",
        flush=True,
    )

    return {
        "monthly_return": m_ret,
        "annual_by_year": by_year,
        "summary": {
            "mean_annual": mean_ann,
            "mean_of_yearly_avg_monthly": mean_avg_monthly,
            "median_annual": med_ann,
            "std_annual": std_ann,
            "best_year": best_y,
            "worst_year": worst_y,
            "pct_years_positive": pct_years_pos,
            "n_years": n_years,
        },
        "paths": {
            "table": p_tbl.with_suffix(".html"),
            "chart": p_ch.with_suffix(".html"),
            "csv": csv_path,
        },
    }


def _load_ice_dxy_monthly(
    start: str = DXY_DTWEXBGS_OVERLAP_START,
    end: str | None = None,
) -> pd.Series:
    """ICE U.S. Dollar Index (6 currencies) from yfinance, month-end UTC."""
    fresh = _try_yfinance_download([ICE_DXY_YFINANCE_TICKER], start, end)
    if fresh is not None and not fresh.empty and fresh.notna().any():
        out = fresh.copy()
        out.name = "ice_dxy"
        return out

    cache_path = config.DATA_CACHE_DIR / f"yf_{ICE_DXY_YFINANCE_TICKER}_from_{start}.parquet"
    stale = _read_yfinance_cache_parquet(cache_path, start, end, "ice_dxy")
    if stale is not None:
        logger.warning("ICE DXY: using cached yfinance data from %s", cache_path.name)
        return stale

    logger.warning("ICE DXY (%s): no yfinance data or cache", ICE_DXY_YFINANCE_TICKER)
    return pd.Series(dtype=float, name="ice_dxy")


def _load_dtwexbgs_monthly(
    start: str = DXY_DTWEXBGS_OVERLAP_START,
    end: str | None = None,
) -> pd.Series:
    """FRED broad trade-weighted USD index (26 countries), month-end UTC."""
    raw = fetch_fred_series(config.DXY_FRED_FALLBACK, start=start, end=end)
    if raw is None or raw.empty or not raw.notna().any():
        logger.warning("DTWEXBGS: FRED series empty")
        return pd.Series(dtype=float, name="dtwexbgs")
    series = raw.resample("ME").last().dropna()
    series.name = "dtwexbgs"
    if series.index.tz is None:
        series.index = series.index.tz_localize("UTC", ambiguous="infer")
    else:
        series.index = series.index.tz_convert("UTC")
    return series


def _monthly_log_return(levels: pd.Series) -> pd.Series:
    """Log return ``log(P_t / P_{t-1})`` on a level series."""
    lr = np.log(levels / levels.shift(1))
    lr.name = f"{levels.name}_log_return" if levels.name else "log_return"
    return lr.dropna()


def plot_dxy_vs_dtwexbgs(
    output_dir: str | Path | None = None,
    *,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare ICE DXY (6 currencies) vs FRED DTWEXBGS (26 countries) from 2006 onward.

    Top panel: index levels on dual y-axes. Bottom panel: monthly log returns on one axis.

    Args:
        output_dir: Directory for ``dxy_vs_dtwexbgs.html`` (default: ``OUTPUT_DIR``).
        save_path: Optional explicit HTML path (overrides ``output_dir`` stem).

    Returns:
        Dict with aligned level/return series and output ``path``.
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    start = DXY_DTWEXBGS_OVERLAP_START

    ice = _load_ice_dxy_monthly(start=start, end=config.SAMPLE_END)
    dtw = _load_dtwexbgs_monthly(start=start, end=config.SAMPLE_END)

    if ice.empty and dtw.empty:
        raise ValueError("Both ICE DXY and DTWEXBGS are empty; cannot plot comparison.")

    levels = pd.DataFrame({"ice_dxy": ice, "dtwexbgs": dtw}).dropna(how="any")
    if levels.empty:
        raise ValueError("No overlapping months with both ICE DXY and DTWEXBGS.")

    ice_lr = _monthly_log_return(levels["ice_dxy"].rename("ice_dxy"))
    dtw_lr = _monthly_log_return(levels["dtwexbgs"].rename("dtwexbgs"))
    returns = pd.DataFrame({"ice_dxy": ice_lr, "dtwexbgs": dtw_lr}).dropna(how="any")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        row_heights=[0.55, 0.45],
        specs=[[{"secondary_y": True}], [{}]],
        subplot_titles=(
            "Index levels",
            "Monthly log returns",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=levels.index,
            y=levels["ice_dxy"],
            name="ICE DXY (6 currencies)",
            mode="lines",
            line=dict(color="#1f77b4", width=2),
            hovertemplate="%{x|%Y-%m}<br>ICE DXY: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=levels.index,
            y=levels["dtwexbgs"],
            name="DTWEXBGS (26 countries)",
            mode="lines",
            line=dict(color="#ff7f0e", width=2),
            hovertemplate="%{x|%Y-%m}<br>DTWEXBGS: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    fig.add_trace(
        go.Scatter(
            x=returns.index,
            y=returns["ice_dxy"],
            name="ICE DXY log return",
            mode="lines",
            line=dict(color="#1f77b4", width=1.5),
            showlegend=False,
            hovertemplate="%{x|%Y-%m}<br>ICE DXY: %{y:.4f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=returns.index,
            y=returns["dtwexbgs"],
            name="DTWEXBGS log return",
            mode="lines",
            line=dict(color="#ff7f0e", width=1.5),
            showlegend=False,
            hovertemplate="%{x|%Y-%m}<br>DTWEXBGS: %{y:.4f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="gray",
        line_width=1,
        row=2,
        col=1,
    )

    t0, t1 = levels.index.min(), levels.index.max()
    fig.update_layout(
        title=dict(
            text="ICE DXY (6 currencies) vs DTWEXBGS (26 countries)",
            font=dict(size=16, family="Open Sans, sans-serif"),
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        height=720,
        margin=dict(l=70, r=70, t=110, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(
        title_text="ICE DXY (6 currencies)",
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="DTWEXBGS (26 countries)",
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.update_xaxes(title_text="", row=1, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)
    fig.update_yaxes(title_text="Log return", row=2, col=1)

    p_out = Path(save_path) if save_path is not None else out / "dxy_vs_dtwexbgs.html"
    _ensure_output_dir(p_out.parent)
    _write_plotly_html_png(fig, p_out.with_suffix(""), width=1100, height=720)

    corr_lvl = float(levels["ice_dxy"].corr(levels["dtwexbgs"]))
    corr_ret = float(returns["ice_dxy"].corr(returns["dtwexbgs"])) if len(returns) > 2 else np.nan
    print(
        "\n" + "=" * 72
        + "\nICE DXY vs DTWEXBGS\n"
        f"  Period: {t0:%Y-%m} to {t1:%Y-%m}  (N = {len(levels)} months)\n"
        f"  Level correlation: {corr_lvl:.4f}\n"
        f"  Log-return correlation: {corr_ret:.4f}\n"
        f"  Saved: {p_out.with_suffix('.html')}\n"
        + "=" * 72
        + "\n",
        flush=True,
    )

    return {
        "levels": levels,
        "log_returns": returns,
        "correlation_levels": corr_lvl,
        "correlation_log_returns": corr_ret,
        "path": p_out.with_suffix(".html"),
    }


def plot_gold_monthly_simple_returns(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Bar chart of month-end gold simple returns for the regression sample (DataManager).

    Uses :meth:`DataManager.load_monthly_dataset` ``gold_price`` only (not the long
    1971+ series). Monthly return is prior month ratio minus one; the first month is
    NaN and dropped. Sample matches the cleaned regression panel (from
    :const:`config.SAMPLE_START`, 2003, through latest).

    Args:
        output_dir: Directory for ``gold_monthly_simple_returns.html`` (default: ``OUTPUT_DIR``).

    Returns:
        Dict with ``monthly_simple_return`` series, ``gold_level`` (aligned month-end
        price), ``summary`` stats, and output ``path``.
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    dm = DataManager()
    monthly = dm.load_monthly_dataset()
    if "gold_price" not in monthly.columns:
        raise ValueError("load_monthly_dataset() must include gold_price")
    gold = monthly["gold_price"].dropna().astype(float).sort_index()
    m_ret = gold / gold.shift(1) - 1.0
    m_ret = m_ret.dropna()
    m_ret.name = "monthly_simple_return"
    if m_ret.empty:
        raise ValueError("No gold monthly returns after dropna()")

    t_min: pd.Timestamp = m_ret.index.min()
    t_max: pd.Timestamp = m_ret.index.max()
    n_m = int(len(m_ret))
    gold_at_t = gold.reindex(m_ret.index).astype(float)
    y_pct = 100.0 * m_ret.to_numpy(dtype=float)
    mean_r = float(m_ret.mean())
    med_r = float(m_ret.median())
    std_r = float(m_ret.std(ddof=1)) if n_m > 1 else 0.0
    i_best = int(np.argmax(m_ret.values))
    i_worst = int(np.argmin(m_ret.values))
    t_best: pd.Timestamp = m_ret.index[i_best]
    t_worst: pd.Timestamp = m_ret.index[i_worst]
    v_best = float(m_ret.iloc[i_best])
    v_worst = float(m_ret.iloc[i_worst])
    n_pos = int((m_ret > 0).sum())
    n_neg = int((m_ret < 0).sum())
    pct_pos = 100.0 * n_pos / n_m
    colors = np.where(m_ret.values > 0, "#2ca02c", "#d62728")

    fig = go.Figure(
        go.Bar(
            x=m_ret.index,
            y=y_pct,
            marker=dict(color=colors, line=dict(width=0)),
            name="Monthly return",
            customdata=gold_at_t.to_numpy().reshape(-1, 1),
            hovertemplate=(
                "Date: %{x|%Y-%m-%d}<br>"
                "Return: %{y:.2f}%<br>"
                "Gold (USD/oz): %{customdata[0]:,.2f}"
                "<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="gray", line_width=1)
    fig.add_hline(
        y=100.0 * mean_r,
        line_dash="dot",
        line_color="rgba(0,0,0,0.5)",
        line_width=1,
        annotation_text=f"Mean = {100.0 * mean_r:+.2f}%",
        annotation_position="right",
    )
    fig.update_layout(
        title="Gold Monthly Simple Returns (2003-Present)",
        template="plotly_white",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Monthly return (%)"),
        font=dict(family="Open Sans, sans-serif", size=12),
        height=520,
        margin=dict(l=60, r=40, t=80, b=60),
        showlegend=False,
    )

    p_out = out / "gold_monthly_simple_returns.html"
    _ensure_output_dir(p_out.parent)
    fig.write_html(
        str(p_out),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    print(
        "\n" + "=" * 72
        + f"\nGold monthly simple returns (DataManager sample)\n"
        f"  Period: {t_min:%Y-%m-%d} to {t_max:%Y-%m-%d}  (N = {n_m} months)\n"
        f"  Mean: {100.0 * mean_r:+.2f}%   Median: {100.0 * med_r:+.2f}%   "
        f"Std: {100.0 * std_r:.2f}%\n"
        f"  Best:  {t_best:%Y-%m-%d}  ({100.0 * v_best:+.2f}%)\n"
        f"  Worst: {t_worst:%Y-%m-%d}  ({100.0 * v_worst:+.2f}%)\n"
        f"  Positive months: {n_pos}   Negative: {n_neg}   "
        f"% months positive: {pct_pos:.1f}%\n"
        f"  Saved: {p_out}\n"
        + "=" * 72
        + "\n",
        flush=True,
    )

    return {
        "monthly_simple_return": m_ret,
        "gold_level": gold_at_t,
        "summary": {
            "n_months": n_m,
            "start": t_min,
            "end": t_max,
            "mean": mean_r,
            "median": med_r,
            "std": std_r,
            "best_date": t_best,
            "best_return": v_best,
            "worst_date": t_worst,
            "worst_return": v_worst,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "pct_positive": pct_pos,
        },
        "path": p_out,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_gold_volatility_analysis()
    compute_gold_annual_returns()
    plot_gold_monthly_simple_returns()
    plot_dxy_vs_dtwexbgs()
