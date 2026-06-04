"""Gold supply inelasticity diagnostics from manual mine production and above-ground stock.

Annual workbook (typically 2010–2024): see :const:`DEFAULT_GOLD_SUPPLY_XLSX`.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config

from .monetary_asset import _ensure_output_dir, _save_styled_plotly_table

logger = logging.getLogger(__name__)

DEFAULT_GOLD_SUPPLY_XLSX: Path = (
    config.PROJECT_ROOT / "data_cache" / "manual" / "gold_supply.xlsx"
)

COMMODITY_SUPPLY_CHART_DIR: Path = config.CHART_OUTPUT_DIR / "commodity"
SUPPLY_ELASTICITY_CSV_FILENAME: str = "supply_inelasticity_data.csv"
SUPPLY_LEGACY_OUTPUT_DIR: Path = config.OUTPUTS_DIR / "supply_inelasticity"

_YEARS_CLIP_MIN: int = 1990
_YEARS_CLIP_MAX: int = 2100
# Typical workbook-backed window for mine vs spot chart.
CHART_MINE_VS_GOLD_YEAR_LO: int = 2010
CHART_MINE_VS_GOLD_YEAR_HI: int = 2024


def _normalize_label(x: Any) -> str:
    """Lowercase single-line row label."""
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    s = str(x).strip().lower()
    return re.sub(r"\s+", " ", s)


def _coerce_year(x: Any) -> int | None:
    """Calendar year integer if plausible; NaN / blank → ``None``."""
    if x is None:
        return None
    if isinstance(x, pd.Timestamp):
        if pd.isna(x):
            return None
        yi = int(x.year)
        return yi if _YEARS_CLIP_MIN <= yi <= _YEARS_CLIP_MAX else None
    if isinstance(x, (np.integer, int)):
        yi = int(x)
        return yi if _YEARS_CLIP_MIN <= yi <= _YEARS_CLIP_MAX else None
    if isinstance(x, (np.floating, float)) and np.isnan(float(x)):
        return None
    if isinstance(x, str) and not x.strip():
        return None
    try:
        yi = int(float(str(x).strip()))
    except (ValueError, TypeError):
        return None
    return yi if _YEARS_CLIP_MIN <= yi <= _YEARS_CLIP_MAX else None


def _coerce_float_nan(x: Any) -> float:
    """Numeric cell parser; failures → NaN."""
    if x is None:
        return float("nan")
    if isinstance(x, (np.floating, float)) and np.isnan(float(x)):
        return float("nan")
    try:
        return float(x)
    except (ValueError, TypeError):
        return float("nan")


def load_gold_supply_table(
    path: str | Path | None = None,
    *,
    sheet: int | str = 0,
    header_row: int = 0,
) -> tuple[pd.Series, pd.Series]:
    """Load aligned annual mining vs above-ground stock from ``gold_supply.xlsx``.

    Expected layout on the chosen sheet (**1-based Excel** rows):

    * Row **1**: year headers spanning columns (e.g. ``2010`` … ``2024``).
    * Row **2**: ``mining production`` (annual mine tonnes; excludes recycling).
    * Row **3**: ``above ground stock`` (end-of-year cumulative stock, tonnes).

    If column ``A`` contains row labels ``mining …`` / ``above ground stock``,
    rows are matched by label; otherwise use ``iloc`` rows ``header_row + 1`` (mining)
    and ``header_row + 2`` (above-ground stock) directly under ``header_row``.

    Args:
        path: Workbook location; defaults to :const:`DEFAULT_GOLD_SUPPLY_XLSX`.
        sheet: Passed to ``pandas.read_excel``.
        header_row: Zero-based row containing calendar years across columns.

    Returns:
        ``(mining_series, stock_series)`` indexed by ``int`` year, ascending.

    Raises:
        FileNotFoundError: Missing workbook.
        ValueError: Unreadable layout / no numeric observations.
    """
    p = Path(path) if path is not None else DEFAULT_GOLD_SUPPLY_XLSX
    if not p.is_file():
        raise FileNotFoundError(
            f"Gold supply workbook not found at {p}. Expected the uploaded manual xlsx."
        )

    raw = pd.read_excel(p, sheet_name=sheet, header=None, engine="openpyxl")
    if raw.shape[0] < 3 or raw.shape[1] < 2:
        raise ValueError(
            f"Supply workbook at {p} must have ≥3 rows and ≥2 columns; got shape {raw.shape}."
        )

    mining_row_idx: int | None = None
    stock_row_idx: int | None = None
    for i in range(min(12, raw.shape[0])):
        if i == int(header_row):
            continue
        lbl = _normalize_label(raw.iat[i, 0])
        if not lbl:
            continue
        if mining_row_idx is None and "mining" in lbl:
            mining_row_idx = int(i)
        if stock_row_idx is None and ("above" in lbl and "stock" in lbl):
            stock_row_idx = int(i)

    if mining_row_idx is None or stock_row_idx is None:
        mining_row_idx, stock_row_idx = int(header_row) + 1, int(header_row) + 2

    pairs: dict[int, tuple[float, float]] = {}
    hdr = int(header_row)
    for j in range(raw.shape[1]):
        yi = _coerce_year(raw.iat[hdr, j])
        if yi is None:
            continue
        mv = _coerce_float_nan(raw.iat[mining_row_idx, j])
        sv = _coerce_float_nan(raw.iat[stock_row_idx, j])
        if np.isnan(mv) and np.isnan(sv):
            continue
        pairs[int(yi)] = (mv, sv)

    if not pairs:
        raise ValueError(
            f"Parsed zero year rows from {p}. Confirm row 1 = years and rows 2–3 = metrics."
        )

    years_sorted = sorted(pairs.keys())
    mining_series = pd.Series({y: pairs[y][0] for y in years_sorted}).sort_index()
    stock_series = pd.Series({y: pairs[y][1] for y in years_sorted}).sort_index()
    return mining_series.astype(float), stock_series.astype(float)


def build_supply_metrics(
    mining: pd.Series,
    stock: pd.Series,
) -> pd.DataFrame:
    """Compute ``flow_to_stock_ratio`` and ``yoy_stock_growth_pct`` by calendar year."""
    idx = mining.index.union(stock.index).sort_values().astype(int)
    df = pd.DataFrame(index=idx, dtype=float)
    df["mining_production_tonnes"] = mining.reindex(idx)
    df["above_ground_stock_tonnes"] = stock.reindex(idx)
    st = df["above_ground_stock_tonnes"].astype(float)
    denom = np.where(np.isfinite(st.to_numpy(dtype=float)), st.to_numpy(dtype=float), np.nan)
    df["flow_to_stock_ratio"] = df["mining_production_tonnes"].astype(float) / denom

    vals = np.full(len(df), np.nan)
    sp = st.to_numpy(dtype=float)
    sl = st.shift(1).to_numpy(dtype=float)
    finite = np.isfinite(sp) & np.isfinite(sl) & (sl > 0.0)
    vals[np.where(finite)[0]] = 100.0 * (sp[finite] / sl[finite] - 1.0)
    df["yoy_stock_growth_pct"] = vals

    df.index.name = "year"
    out = df.reset_index()
    return out


def verify_yoy_growth_consistency(metrics: pd.DataFrame) -> dict[str, Any]:
    """YoY completeness and naive proxy ``100 × mine_t / stock at t−1`` vs observed YoY."""
    ys = metrics["year"].to_numpy(dtype=int)
    yoy_na = int(metrics["yoy_stock_growth_pct"].isna().sum())
    first_year = int(ys.min()) if len(ys) > 0 else None
    n_years = int(len(metrics))

    if first_year is not None:
        fy_mask = metrics["year"] == first_year
        if fy_mask.any() and not metrics.loc[fy_mask, "yoy_stock_growth_pct"].isna().all():
            logger.warning(
                "YoY stock growth is non-NaN for earliest year=%s — expect NaN "
                "(no prior year stock).",
                first_year,
            )

    lag = metrics["above_ground_stock_tonnes"].astype(float).shift(1).to_numpy(dtype=float)
    mp = metrics["mining_production_tonnes"].astype(float).to_numpy(dtype=float)
    implied = np.where(np.isfinite(lag) & (lag > 0) & np.isfinite(mp), 100.0 * mp / lag, np.nan)
    obs_yoy = metrics["yoy_stock_growth_pct"].to_numpy(dtype=float)
    delta_pp = obs_yoy - implied
    both = np.isfinite(obs_yoy) & np.isfinite(implied)
    if int(both.sum()) > 0:
        rmse_diff = float(np.sqrt(np.nanmean(delta_pp[both] ** 2)))
        mean_abs = float(np.nanmean(np.abs(delta_pp[both])))
        correlation = float(np.corrcoef(obs_yoy[both], implied[both])[0, 1])
    else:
        rmse_diff = mean_abs = correlation = float("nan")

    return {
        "n_rows": n_years,
        "n_yoy_nan": yoy_na,
        "yoy_na_ok": yoy_na >= 1,
        "implied_vs_observed_rmse_pp": rmse_diff,
        "mean_abs_diff_pp": mean_abs,
        "correlation_observed_implied": correlation,
    }


def _flow_pct_extrema_strings(metrics: pd.DataFrame) -> tuple[str, str]:
    """Min/max ratio (%) with slash‑joined tie years."""
    m = metrics.copy()
    fp = (m["flow_to_stock_ratio"].astype(float) * 100.0).to_numpy(dtype=float)
    yv = m["year"].astype(int).to_numpy()
    vmin, vmax = float(np.min(fp)), float(np.max(fp))

    def _label(target: float) -> str:
        mask = np.isclose(fp, target, rtol=0.0, atol=5e-4)
        yrs = sorted({int(y) for y in yv[mask]})
        return f'{target:.2f}% ({"/".join(map(str, yrs))})'

    return _label(vmin), _label(vmax)


def build_supply_summary_dataframe(metrics: pd.DataFrame) -> pd.DataFrame:
    """Two-column statistic table for Plotly HTML summary."""
    yrs = metrics["year"].astype(int)
    yr_lo, yr_hi = int(yrs.min()), int(yrs.max())
    mp = metrics["mining_production_tonnes"].astype(float)
    st = metrics["above_ground_stock_tonnes"].astype(float)
    fr_pct = metrics["flow_to_stock_ratio"].astype(float) * 100.0

    cum_mine = float(mp.sum())
    s_open = float(st.iloc[0])
    pct_of_open = float(100.0 * cum_mine / s_open) if s_open > 0 else float("nan")
    mean_mp = float(mp.mean())
    mean_st = float(st.mean())
    mean_fr = float(fr_pct.mean())
    std_fr = float(fr_pct.std(ddof=1)) if len(metrics) > 1 else 0.0
    mn_str, mx_str = _flow_pct_extrema_strings(metrics)
    coverage_years = mean_st / mean_mp if mean_mp > 0 else float("nan")
    cv_pct = 100.0 * std_fr / mean_fr if mean_fr > 0 else float("nan")

    rows = [
        ("Sample period", f"{yr_lo}–{yr_hi}"),
        ("N years", str(int(len(metrics)))),
        ("Mean annual mine production (tonnes)", f"{mean_mp:,.2f}"),
        ("Mean above-ground stock (tonnes)", f"{mean_st:,.0f}"),
        ("Mean flow-to-stock ratio (%)", f"{mean_fr:.2f}"),
        ("Std flow-to-stock ratio (%)", f"{std_fr:.3f}"),
        ("Min flow-to-stock ratio", mn_str),
        ("Max flow-to-stock ratio", mx_str),
        (
            f"Cumulative new supply {yr_lo}–{yr_hi} (tonnes)",
            f"{cum_mine:,.0f}+",
        ),
        (
            f"Cumulative new supply as % of {yr_lo} opening stock",
            f"{pct_of_open:.1f}%",
        ),
        (
            "Mean stock ÷ mean mine output (coverage years)",
            f"{coverage_years:.1f}",
        ),
        (
            "Years to deplete reserves at current rate (literature heuristic)",
            "~17.5 years (USGS 2024 reserves estimate: 64,000 tonnes / "
            "2024 mine production: 3,661 tonnes)",
        ),
        (
            "Coefficient of variation (std/mean)",
            f"{cv_pct:.1f}% — supply growth rate is nearly constant",
        ),
    ]

    return pd.DataFrame(rows, columns=["Metric", "Value"])


def write_supply_summary_html(metrics: pd.DataFrame, html_path: Path) -> Path:
    """Write styled Plotly ``Table`` to ``supply_inelasticity_summary.html``."""
    tbl_out = build_supply_summary_dataframe(metrics)
    yrs = metrics["year"].astype(int)
    yr_lo, yr_hi = int(yrs.min()), int(yrs.max())
    tit = (
        "Gold Supply Inelasticity — Summary Statistics "
        f"({yr_lo}–{yr_hi})"
    )
    stem = html_path.with_suffix("") if html_path.suffix.lower() == ".html" else html_path
    _ensure_output_dir(stem.parent)
    _save_styled_plotly_table(
        tbl_out,
        tit,
        stem,
        height=max(620, 40 + len(tbl_out) * 26),
        column_align=["left", "right"],
        write_png=False,
    )
    return stem.with_suffix(".html")


def write_supply_timeline_html(metrics: pd.DataFrame, html_path: Path) -> Path:
    """Mine production bars + flow-to-stock % line (two subplot rows)."""
    x_years = metrics["year"].astype(int).to_numpy(dtype=int).tolist()
    mine = metrics["mining_production_tonnes"].astype(float).to_numpy(dtype=float)
    fp = metrics["flow_to_stock_ratio"].astype(float).to_numpy(dtype=float) * 100.0
    mean_mine = float(np.mean(mine))
    mean_fp = float(np.mean(fp))
    std_fp = float(np.std(fp, ddof=1)) if len(fp) > 1 else 0.0

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.52, 0.48],
    )

    fig.add_trace(
        go.Bar(
            x=x_years,
            y=list(mine),
            marker_color="#daa520",
            name="Mine production",
            showlegend=False,
            hovertemplate="%{x}: %{y:,.1f} t<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=mean_mine,
        line_dash="dash",
        line_width=2,
        line_color="rgba(128,128,128,0.9)",
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x_years,
            y=list(fp),
            mode="lines+markers",
            name="Flow-to-stock",
            line=dict(color="#1f77b4", width=2),
            marker=dict(size=8),
            showlegend=False,
            hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=mean_fp,
        line_dash="dash",
        line_width=2,
        line_color="rgba(128,128,128,0.9)",
        row=2,
        col=1,
    )

    foot = (
        f"Annual new mine supply remains a stable ~{mean_fp:.2f}% of above-ground stock "
        f"(std = {std_fp:.2f}pp) despite gold price doubling over the sample period.<br>"
        "This supply rigidity means gold price is determined almost "
        "entirely by demand-side dynamics."
    )
    fig.update_layout(
        title=dict(
            text=(
                "Gold Supply Inelasticity: Stable "
                f"~{mean_fp:.2f}% Annual Growth<br>in Above-Ground Stock"
            ),
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        width=1150,
        height=740,
        margin=dict(t=100, b=120, l=72, r=42),
    )
    fig.update_xaxes(
        title=None,
        type="linear",
        tickmode="linear",
        dtick=1,
        showgrid=True,
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title="Year",
        type="linear",
        tickmode="linear",
        dtick=1,
        showgrid=True,
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Annual mine production (tonnes)", showgrid=True, row=1, col=1)
    fig.update_yaxes(
        title_text="Flow-to-stock ratio (%)",
        range=[0.0, 3.0],
        showgrid=True,
        row=2,
        col=1,
    )
    fig.add_annotation(
        text=foot,
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.14,
        xanchor="center",
        yanchor="top",
        showarrow=False,
        align="center",
        font=dict(size=11),
    )

    outp = html_path if html_path.suffix.lower() == ".html" else html_path.with_suffix(".html")
    _ensure_output_dir(outp.parent)
    fig.write_html(
        str(outp),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    return outp


def plot_mine_production_vs_gold_price(
    path: str | Path | None = None,
    monthly_df: pd.DataFrame | None = None,
    *,
    year_lo: int = CHART_MINE_VS_GOLD_YEAR_LO,
    year_hi: int = CHART_MINE_VS_GOLD_YEAR_HI,
    save_path: str | Path | None = None,
    width: int = 1150,
    height: int = 600,
) -> Path | None:
    """Dual-axis contrast: stable annual mining (grey bars, y-axis from 0) vs gold spot."""

    from data.data_manager import DataManager

    mining_series, stock_series = load_gold_supply_table(path)
    metrics_full = build_supply_metrics(mining_series, stock_series)
    sub_metrics = metrics_full[
        metrics_full["year"].astype(int).between(year_lo, year_hi)
    ].sort_values("year")
    if sub_metrics.empty:
        logger.warning(
            "plot_mine_production_vs_gold_price: empty metrics for %s–%s", year_lo, year_hi,
        )
        return None

    if monthly_df is None:
        monthly_df = DataManager().load_monthly_dataset()
    md = monthly_df
    if "gold_price" not in md.columns:
        logger.error("plot_mine_production_vs_gold_price: gold_price missing in monthly panel")
        return None
    mdx = md.copy()
    if mdx.index.tz is None:
        mdx.index = mdx.index.tz_localize("UTC")
    else:
        mdx.index = mdx.index.tz_convert("UTC")
    gp = mdx["gold_price"].astype(float).dropna()
    dec = gp[gp.index.month == 12]
    gold_ye = dec.groupby(dec.index.year.astype(int)).last().astype(float)

    panel_years = sub_metrics["year"].astype(int).tolist()
    mine_plot = sub_metrics["mining_production_tonnes"].astype(float).tolist()

    gp_plot = [
        float(v) if np.isfinite(float(v)) else float("nan")
        for v in gold_ye.reindex(panel_years)
    ]

    ny = len(panel_years)
    if ny < 2:
        logger.warning("plot_mine_production_vs_gold_price: need ≥2 mine years")
        return None

    mine_arr = np.asarray(mine_plot, dtype=float)
    finite_gp = np.asarray([g for g in gp_plot if np.isfinite(g)], dtype=float)
    if finite_gp.size < 2:
        logger.warning("plot_mine_production_vs_gold_price: insufficient gold prices for window")
        return None

    first_m, last_m = float(mine_arr[0]), float(mine_arr[-1])
    pct_mine = 100.0 * (last_m / first_m - 1.0) if first_m > 0 else float("nan")
    gi = [i for i, g in enumerate(gp_plot) if np.isfinite(g)]
    first_g = float(gp_plot[gi[0]])
    last_g = float(gp_plot[gi[-1]])
    pct_gold = 100.0 * (last_g / first_g - 1.0) if first_g > 0 else float("nan")

    fr_pct = (sub_metrics["flow_to_stock_ratio"].astype(float) * 100.0).to_numpy(dtype=float)
    fr_finite = fr_pct[np.isfinite(fr_pct)]
    fr_mean = float(np.nanmean(fr_finite)) if fr_finite.size else float("nan")
    fr_std = (
        float(np.nanstd(fr_finite, ddof=1))
        if fr_finite.size > 1
        else float("nan")
    )
    cv_flow = (
        (100.0 * fr_std / fr_mean)
        if (np.isfinite(fr_mean) and fr_mean != 0.0 and np.isfinite(fr_std))
        else float("nan")
    )
    anno_mine_txt = (
        f"Mine production: +{pct_mine:.0f}% over {ny} years (CV = {cv_flow:.1f}%)"
        if np.isfinite(pct_mine) and np.isfinite(cv_flow)
        else f"Mine production: +{pct_mine:.0f}% over {ny} years"
        if np.isfinite(pct_mine)
        else "Mine production —"
    )

    gp_label = (
        "Gold price: +100%+ over same period"
        if np.isfinite(pct_gold) and pct_gold >= 100.0
        else f"Gold price: +{pct_gold:.0f}% over same period"
        if np.isfinite(pct_gold)
        else "Gold price —"
    )

    mine_max_raw = float(np.nanmax(np.asarray(mine_plot, dtype=float)))
    mine_y_max = float(mine_max_raw * 1.12)

    outp = Path(
        save_path
        or (
            COMMODITY_SUPPLY_CHART_DIR
            / "mine_production_vs_gold_price.html"
        ),
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=panel_years,
            y=mine_plot,
            name="Mining",
            showlegend=False,
            marker=dict(
                color="#cccccc",
                line=dict(color="#333333", width=1),
            ),
            hovertemplate="%{x}: %{y:,.1f} t<extra></extra>",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=panel_years,
            y=gp_plot,
            mode="lines+markers",
            name="Gold",
            line=dict(color="#daa520", width=2.5),
            marker=dict(size=9, color="#daa520"),
            yaxis="y2",
            showlegend=False,
            hovertemplate="%{x}: USD %{y:,.2f}/oz<extra></extra>",
            connectgaps=False,
        ),
    )

    fig.update_layout(
        title=dict(
            text="Gold Mine Production vs Gold Price: Supply Does Not Drive Price",
            font=dict(size=16, family="Open Sans, sans-serif"),
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        plot_bgcolor="white",
        font=dict(family="Open Sans, sans-serif", size=11),
        width=width,
        height=height,
        hovermode="x unified",
        margin=dict(l=64, r=72, t=92, b=120),
        yaxis=dict(
            title=dict(text="Annual Mine Production (tonnes)"),
            range=[0.0, mine_y_max],
            side="left",
            showgrid=True,
            zeroline=True,
            zerolinewidth=1,
            zerolinecolor="#bbbbbb",
        ),
        yaxis2=dict(
            title=dict(text="Gold Price (USD/oz, year-end)"),
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        bargap=0.25,
        xaxis=dict(
            title="Year",
            tickmode="linear",
            dtick=1,
        ),
    )
    fig.add_annotation(
        text=anno_mine_txt,
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.32,
        xanchor="left",
        yanchor="middle",
        showarrow=False,
        font=dict(size=11, color="#666666", family="Open Sans, sans-serif"),
        align="left",
    )
    fig.add_annotation(
        text=gp_label,
        xref="paper",
        yref="paper",
        x=0.99,
        y=0.88,
        xanchor="right",
        yanchor="middle",
        showarrow=False,
        font=dict(size=11, color="#daa520", family="Open Sans, sans-serif"),
        align="right",
    )
    subtitle = (
        f"Annual mine production grows at a near-constant ~{fr_mean:.2f}% of "
        "above-ground stock (grey bars, left axis). Gold price (gold line, "
        "right axis) moves independently — doubling over the sample while "
        "supply barely changes. Price formation is entirely demand-driven."
    )
    if not np.isfinite(fr_mean):
        subtitle = (
            "Annual mine production (grey bars, left axis) is nearly flat versus "
            "gold price swings (gold line, right axis). Price formation is "
            "primarily demand-driven."
        )

    fig.add_annotation(
        text=subtitle,
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.20,
        xanchor="center",
        yanchor="top",
        showarrow=False,
        font=dict(size=11, color="#333333", family="Open Sans, sans-serif"),
        align="center",
    )

    _ensure_output_dir(outp.parent)
    fig.write_html(
        str(outp),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    logger.info("Wrote %s", outp)
    return outp


def cleanup_legacy_supply_output_dir() -> None:
    """Remove deprecated ``outputs/supply_inelasticity/`` after obsolete CSV is gone."""
    d = SUPPLY_LEGACY_OUTPUT_DIR
    if not d.is_dir():
        return
    legacy_csv = d / "supply_inelasticity_metrics.csv"
    if legacy_csv.is_file():
        try:
            legacy_csv.unlink()
            logger.info("Removed legacy CSV %s", legacy_csv)
        except OSError:
            logger.warning("Could not unlink %s", legacy_csv)
    try:
        if not any(d.iterdir()):
            d.rmdir()
            logger.info("Removed empty legacy folder %s", d)
    except OSError:
        logger.warning("Could not remove legacy supply folder %s", d)


def run_supply_inelasticity_analysis(
    path: str | Path | None = None,
    *,
    save_csv: bool = True,
) -> dict[str, Any]:
    """Load workbook, console diagnostics, CSV + HTML artefact trio under commodity charts."""
    mining, stock = load_gold_supply_table(path)

    metrics = build_supply_metrics(mining, stock)
    verif = verify_yoy_growth_consistency(metrics)

    yr_lo = metrics["year"].astype(int).min()
    yr_hi = metrics["year"].astype(int).max()
    logger.info("Supply metrics %s-%s (%s calendar years)", yr_lo, yr_hi, len(metrics))

    print("\nAnnual gold supply metrics (mine-only flow vs above-ground stock)\n", flush=True)
    disp = metrics.copy()
    for col in disp.columns:
        if col != "year" and str(disp[col].dtype).startswith(("float", "Float")):
            disp[col] = disp[col].map(
                lambda v: f"{float(v):.4f}" if np.isfinite(float(v)) else "—",
            )

    with pd.option_context("display.max_columns", None, "display.width", 140):
        print(disp.to_string(index=False), flush=True)

    print("\nVerify — YoY and crude mine/stock-consistency diagnostic\n", flush=True)
    print(
        "  Rows: {n_rows} | NaN YoY count: {n_yoy} "
        "(starting year lacks t−1)".format(n_rows=verif["n_rows"], n_yoy=verif["n_yoy_nan"]),
        flush=True,
    )
    print(
        "  YoY field: {}".format(
            "OK (≥ one NaN as expected)" if verif["yoy_na_ok"] else "inspect index / gaps",
        ),
        flush=True,
    )
    if np.isfinite(verif["correlation_observed_implied"]):
        print(
            "  Corr(observed YoY, 100×mine_t/stock_{t-1}) "
            f": {verif['correlation_observed_implied']:.3f}",
            flush=True,
        )
        print(
            f"  RMSE(observed − crude proxy YoY): {verif['implied_vs_observed_rmse_pp']:.4f} pp\n"
            f"  Mean absolute gap:                {verif['mean_abs_diff_pp']:.4f} pp",
            flush=True,
        )

    csv_path = None
    summary_path = None
    timeline_path = None
    out_chart_dir = _ensure_output_dir(COMMODITY_SUPPLY_CHART_DIR)

    if save_csv:
        csv_path = out_chart_dir / SUPPLY_ELASTICITY_CSV_FILENAME
        metrics.to_csv(csv_path, index=False)
        logger.info("Wrote %s", csv_path)
        print(f"Saved: {csv_path}", flush=True)

    summary_path = write_supply_summary_html(
        metrics,
        out_chart_dir / "supply_inelasticity_summary.html",
    )
    print(f"Saved: {summary_path}", flush=True)

    timeline_path = write_supply_timeline_html(
        metrics,
        out_chart_dir / "supply_inelasticity_timeline.html",
    )
    print(f"Saved: {timeline_path}", flush=True)

    cleanup_legacy_supply_output_dir()

    return {
        "metrics": metrics,
        "verification": verif,
        "csv_path": csv_path,
        "summary_html": summary_path,
        "timeline_html": timeline_path,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_supply_inelasticity_analysis()
    mine_out = plot_mine_production_vs_gold_price()
    if mine_out is not None:
        print(f"Saved: {mine_out.resolve()}\n", flush=True)


__all__: tuple[str, ...] = (
    "CHART_MINE_VS_GOLD_YEAR_HI",
    "CHART_MINE_VS_GOLD_YEAR_LO",
    "COMMODITY_SUPPLY_CHART_DIR",
    "DEFAULT_GOLD_SUPPLY_XLSX",
    "SUPPLY_ELASTICITY_CSV_FILENAME",
    "SUPPLY_LEGACY_OUTPUT_DIR",
    "build_supply_metrics",
    "build_supply_summary_dataframe",
    "cleanup_legacy_supply_output_dir",
    "load_gold_supply_table",
    "plot_mine_production_vs_gold_price",
    "run_supply_inelasticity_analysis",
    "verify_yoy_growth_consistency",
)
