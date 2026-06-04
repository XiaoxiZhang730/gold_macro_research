"""Commodity-side drivers vs gold (e.g. ETF physical demand)."""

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
from scipy import stats as scipy_stats
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

logger = logging.getLogger(__name__)

_MIN_OBS = 10
_MIN_OBS_QUARTERLY = 8
# Minimum observations for ADF (autolag needs sufficient sample size)
_MIN_ADF_OBS = 20

# WGC supply/demand factor keys -> table labels (quarter-over-quarter flow change)
_SUPPLY_DEMAND_LABELS: dict[str, str] = {
    "total_supply": "Total supply (flow change)",
    "jewellery_fabrication": "Jewellery fabrication (flow change)",
    "technology": "Technology (flow change)",
    "total_bar_coin": "Total bar and coin (flow change)",
    "etf_demand_wgc": "ETFs and similar products (flow change)",
    "central_bank_demand": "Central bank & other institutions (flow change)",
    "otc_other": "OTC and other (flow change)",
    "retail_demand": "Retail demand (Jewellery + Bar & Coin) (flow change)",
}

# WGC factor keys -> short table labels (levels in flow regressions)
_SUPPLY_DEMAND_LEVEL_LABELS: dict[str, str] = {
    "total_supply": "Total supply",
    "jewellery_fabrication": "Jewellery fabrication",
    "technology": "Technology",
    "total_bar_coin": "Total bar and coin",
    "etf_demand_wgc": "ETFs and similar products",
    "central_bank_demand": "Central bank & other institutions",
    "otc_other": "OTC and other",
    "retail_demand": "Retail demand (Jewellery + Bar & Coin)",
}

# Monthly event markers (yyyy-mm) as dashed vertical lines (ETF vs gold chart).
_ETF_HOLDINGS_PRICE_EVENTS: tuple[tuple[str, str], ...] = (
    ("2008-09", "GFC"),
    ("2013-05", "Taper Tantrum"),
    ("2020-03", "COVID"),
    ("2022-02", "Russia-Ukraine"),
)


def _yyyymm_event_to_utc_month_end(yyyymm: str) -> pd.Timestamp:
    """Map ``yyyy-mm`` to UTC month-end so it aligns with DataManager indices."""
    me = pd.Timestamp(f"{yyyymm}-01") + pd.offsets.MonthEnd(0)
    return me.tz_localize("UTC")


def plot_etf_holdings_vs_gold_price(
    df: pd.DataFrame | None = None,
    save_path: str | Path | None = None,
    *,
    width: int = 1150,
    height: int = 600,
) -> go.Figure | None:
    """Dual-axis monthly series: ETF total holdings vs gold spot (USD/oz).

    Uses ``etf_demand`` (tonnes levels) with area fill (#1f77b4 @ 40% opacity) and
    ``gold_price`` (line, #daa520) from :meth:`~data.data_manager.DataManager.load_monthly_dataset`.

    Adds grey dashed vertical lines at key macro dates (full sample from panel).

    Args:
        df: Monthly panel with ``etf_demand`` and ``gold_price``. If ``None``,
            loads from :class:`~data.data_manager.DataManager`.
        save_path: ``.html`` output path under ``charts/commodity/`` when default.
        width: Plot width (pixels).
        height: Plot height (pixels).

    Returns:
        ``Figure`` when both series exist after coercion, else ``None``.
    """
    from data.data_manager import DataManager

    if df is None:
        df = DataManager().load_monthly_dataset()

    outp = Path(
        save_path
        or (
            config.CHART_OUTPUT_DIR
            / "commodity"
            / "etf_holdings_vs_gold_price.html"
        ),
    )

    req = frozenset({"etf_demand", "gold_price"})
    if not req.issubset(df.columns):
        logger.warning(
            "plot_etf_holdings_vs_gold_price: missing columns %s",
            sorted(req - set(df.columns)),
        )
        return None

    w = df.copy()
    if w.index.tz is None:
        w.index = w.index.tz_localize("UTC")
    else:
        w.index = w.index.tz_convert("UTC")

    sub = pd.DataFrame(
        {
            "etf_demand": pd.to_numeric(w["etf_demand"], errors="coerce"),
            "gold_price": pd.to_numeric(w["gold_price"], errors="coerce"),
        },
        index=w.index,
    ).sort_index()

    ix = sub.index
    x_plot = ix.to_pydatetime()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=sub["etf_demand"].astype(float),
            mode="lines",
            name="ETF holdings",
            fill="tozeroy",
            fillcolor="rgba(31,119,180,0.4)",
            line=dict(width=0.5, color="rgba(31,119,180,0.55)"),
            showlegend=False,
            hovertemplate="%{x|%Y-%m}<br>ETF %{y:,.1f} t<extra></extra>",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=x_plot,
            y=sub["gold_price"].astype(float),
            mode="lines",
            name="Gold price",
            line=dict(color="#daa520", width=2.5),
            yaxis="y2",
            showlegend=False,
            hovertemplate="%{x|%Y-%m}<br>Gold USD %{y:,.2f}/oz<extra></extra>",
        ),
    )

    x_min_ix = ix.min()
    x_max_ix = ix.max()
    shapes_ev: list[dict[str, Any]] = []
    ann_ev: list[dict[str, Any]] = []
    for yyyymm, ev_label in _ETF_HOLDINGS_PRICE_EVENTS:
        v_ts = _yyyymm_event_to_utc_month_end(yyyymm)
        if v_ts < x_min_ix or v_ts > x_max_ix:
            continue
        v_py = v_ts.to_pydatetime()
        shapes_ev.append(
            {
                "type": "line",
                "xref": "x",
                "yref": "paper",
                "x0": v_py,
                "x1": v_py,
                "y0": 0,
                "y1": 1,
                "layer": "below",
                "line": dict(color="#888888", width=1, dash="dash"),
            },
        )
        ann_ev.append(
            {
                "x": v_py,
                "xref": "x",
                "yref": "paper",
                "y": 1.01,
                "yanchor": "bottom",
                "text": ev_label,
                "showarrow": False,
                "font": dict(size=10, color="#555555"),
            },
        )

    fig.update_layout(
        title=dict(
            text="Gold ETF Total Holdings vs Gold Price (2003-2026)",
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
        margin=dict(l=64, r=64, t=104, b=56),
        yaxis=dict(title=dict(text="ETF Total Holdings (tonnes)")),
        yaxis2=dict(
            title=dict(text="Gold Price (USD/oz)"),
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        shapes=shapes_ev,
        annotations=ann_ev,
    )
    fig.update_xaxes(title_text="Date")

    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(outp),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    logger.info("Wrote %s", outp)
    return fig


def _plotly_table_trace_df(table_df: pd.DataFrame) -> go.Table:
    """Plotly ``Table`` trace matching monetary-asset styled tables."""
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


def _etf_demand_adf_row(series: pd.Series, variable_label: str) -> dict[str, Any]:
    """One ADF summary row for the ETF demand regression report."""
    dash = "—"
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) < _MIN_ADF_OBS:
        return {
            "Variable": variable_label,
            "ADF Statistic": dash,
            "p-value": dash,
            "Stationary?": dash,
        }
    if float(s.std(ddof=0)) == 0.0:
        return {
            "Variable": variable_label,
            "ADF Statistic": dash,
            "p-value": dash,
            "Stationary?": dash,
        }
    try:
        adf_stat, pval, _, _, _, _ = adfuller(s.astype(float), autolag="AIC")
        return {
            "Variable": variable_label,
            "ADF Statistic": round(float(adf_stat), 4),
            "p-value": round(float(pval), 6),
            "Stationary?": "Yes" if float(pval) < 0.05 else "No",
        }
    except Exception:
        return {
            "Variable": variable_label,
            "ADF Statistic": dash,
            "p-value": dash,
            "Stationary?": dash,
        }


def _save_etf_demand_regression_combined_html(
    adf_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    html_path: Path,
) -> None:
    """Write ADF + OLS tables to a single HTML file; drop stale PNG if present."""
    n1, n2 = len(adf_df), len(reg_df)
    total_h = int(min(900, 120 + 32 * max(n1, 1) + 32 * max(n2, 1) + 100))
    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("ADF Stationarity Tests", "OLS: gold_log_return ~ ETF Demand"),
        specs=[[{"type": "table"}], [{"type": "table"}]],
        vertical_spacing=0.12,
    )
    fig.add_trace(_plotly_table_trace_df(adf_df), row=1, col=1)
    fig.add_trace(_plotly_table_trace_df(reg_df), row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        margin=dict(l=40, r=40, t=120, b=60),
        height=total_h,
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(html_path))
    html_path.with_suffix(".png").unlink(missing_ok=True)


def run_etf_demand_regression(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """OLS of ``gold_log_return`` on ETF flow, stock, and change in flow.

    **Model A:** ``gold_log_return = α + β × etf_demand_change + ε`` (flow)

    **Model B:** ``gold_log_return = α + β × etf_demand + ε`` (stock)

    **Model C:** ``gold_log_return = α + β × Δ(etf_demand_change) + ε`` (flow change)

    **Model D:** ``gold_log_return = α + β × etf_log_return + ε`` where
    ``etf_log_return = Δln(etf_demand)``.

    Runs ADF tests on ``etf_demand``, ``etf_demand_change``,
    ``etf_demand_change.diff()`` (flow change), and ``etf_log_return``, then writes
    one HTML with stacked tables (ADF + regression) to
    ``commodity/etf_demand_regression.html``.

    Args:
        df: Monthly panel with ``gold_log_return``, ``etf_demand``,
            ``etf_demand_change`` (from :class:`~data.data_manager.DataManager`).
        output_dir: Directory for ``etf_demand_regression`` stem. Default:
            ``CHART_OUTPUT_DIR / "commodity"``.

    Returns:
        DataFrame with one row per estimated model (numeric β, etc.); empty if
        insufficient data or missing columns.
    """
    out = Path(output_dir or (config.CHART_OUTPUT_DIR / "commodity"))
    out.mkdir(parents=True, exist_ok=True)
    html_path = out / "etf_demand_regression.html"

    stock_s = (
        df["etf_demand"].astype(float)
        if "etf_demand" in df.columns
        else pd.Series(dtype=float)
    )
    flow_s = (
        df["etf_demand_change"].astype(float)
        if "etf_demand_change" in df.columns
        else pd.Series(dtype=float)
    )
    flow_chg_s = flow_s.diff() if "etf_demand_change" in df.columns else pd.Series(
        dtype=float
    )
    if "etf_demand" in df.columns:
        etf_log_return_s = np.log(
            df["etf_demand"].astype(float) / df["etf_demand"].astype(float).shift(1)
        ).replace([np.inf, -np.inf], np.nan)
    else:
        etf_log_return_s = pd.Series(dtype=float)
    adf_df = pd.DataFrame(
        [
            _etf_demand_adf_row(stock_s, "ETF demand (stock)"),
            _etf_demand_adf_row(flow_s, "ETF demand (flow)"),
            _etf_demand_adf_row(flow_chg_s, "ETF demand (flow change)"),
            _etf_demand_adf_row(etf_log_return_s, "ETF demand (log return)"),
        ],
        columns=["Variable", "ADF Statistic", "p-value", "Stationary?"],
    )

    specs: list[tuple[str, str]] = [
        ("etf_demand_change", "ETF demand (flow)"),
        ("etf_demand", "ETF demand (stock)"),
    ]
    _ETF_FLOW_CHANGE = "etf_flow_change"

    rows: list[dict[str, Any]] = []
    for col, label in specs:
        need = {"gold_log_return", col}
        if not need.issubset(df.columns):
            logger.warning("run_etf_demand_regression: missing column %s", col)
            continue
        sub = df[list(need)].dropna().astype(float)
        if len(sub) < _MIN_OBS:
            print(
                f"  [SKIP] ETF demand regression ({col}): N={len(sub)} < {_MIN_OBS}"
            )
            continue
        y = sub["gold_log_return"]
        x = sub[col]
        if float(x.std(ddof=1)) == 0.0:
            print(f"  [SKIP] ETF demand regression ({col}): zero variance")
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

    if {"gold_log_return", "etf_demand_change"}.issubset(df.columns):
        tmp = df[["gold_log_return", "etf_demand_change"]].copy()
        tmp[_ETF_FLOW_CHANGE] = tmp["etf_demand_change"].astype(float).diff()
        sub_fc = tmp[["gold_log_return", _ETF_FLOW_CHANGE]].dropna().astype(float)
        if len(sub_fc) < _MIN_OBS:
            print(
                f"  [SKIP] ETF demand regression ({_ETF_FLOW_CHANGE}): "
                f"N={len(sub_fc)} < {_MIN_OBS}"
            )
        elif float(sub_fc[_ETF_FLOW_CHANGE].std(ddof=1)) == 0.0:
            print(
                f"  [SKIP] ETF demand regression ({_ETF_FLOW_CHANGE}): zero variance"
            )
        else:
            y = sub_fc["gold_log_return"]
            x = sub_fc[_ETF_FLOW_CHANGE]
            X = sm.add_constant(x)
            res = sm.OLS(y, X).fit()
            dw = float(durbin_watson(res.resid))
            rows.append(
                {
                    "Factor": "ETF demand (flow change)",
                    "N": int(res.nobs),
                    "β": float(res.params[_ETF_FLOW_CHANGE]),
                    "t-stat": float(res.tvalues[_ETF_FLOW_CHANGE]),
                    "p-value": float(res.pvalues[_ETF_FLOW_CHANGE]),
                    "R²": float(res.rsquared),
                    "Adj R²": float(res.rsquared_adj),
                    "DW": dw,
                }
            )

    _ETF_LOG_RETURN = "etf_log_return"
    if {"gold_log_return", "etf_demand"}.issubset(df.columns):
        tmp_lr = df[["gold_log_return", "etf_demand"]].copy()
        tmp_lr[_ETF_LOG_RETURN] = np.log(
            tmp_lr["etf_demand"].astype(float)
            / tmp_lr["etf_demand"].astype(float).shift(1)
        )
        sub_lr = tmp_lr[["gold_log_return", _ETF_LOG_RETURN]].replace(
            [np.inf, -np.inf], np.nan
        ).dropna().astype(float)
        if len(sub_lr) < _MIN_OBS:
            print(
                f"  [SKIP] ETF demand regression ({_ETF_LOG_RETURN}): "
                f"N={len(sub_lr)} < {_MIN_OBS}"
            )
        elif float(sub_lr[_ETF_LOG_RETURN].std(ddof=1)) == 0.0:
            print(
                f"  [SKIP] ETF demand regression ({_ETF_LOG_RETURN}): zero variance"
            )
        else:
            y = sub_lr["gold_log_return"]
            x = sub_lr[_ETF_LOG_RETURN]
            X = sm.add_constant(x)
            res = sm.OLS(y, X).fit()
            dw = float(durbin_watson(res.resid))
            rows.append(
                {
                    "Factor": "ETF demand (log return)",
                    "N": int(res.nobs),
                    "β": float(res.params[_ETF_LOG_RETURN]),
                    "t-stat": float(res.tvalues[_ETF_LOG_RETURN]),
                    "p-value": float(res.pvalues[_ETF_LOG_RETURN]),
                    "R²": float(res.rsquared),
                    "Adj R²": float(res.rsquared_adj),
                    "DW": dw,
                }
            )

    if not rows:
        print("\n=== ETF demand regression: no models estimated ===\n")
        display = pd.DataFrame(
            [
                {
                    "Factor": "—",
                    "N": "—",
                    "β": "—",
                    "t-stat": "—",
                    "p-value": "—",
                    "R²": "—",
                    "Adj R²": "—",
                    "DW": "—",
                }
            ]
        )
        _save_etf_demand_regression_combined_html(adf_df, display, html_path)
        print("\n=== ETF demand: ADF (stock / flow / flow change / log return) ===\n")
        print(adf_df.to_string(index=False))
        print("\n=== ETF demand regression: no models estimated ===\n")
        print(display.to_string(index=False))
        print()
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

    _save_etf_demand_regression_combined_html(adf_df, display_df, html_path)

    print("\n=== ETF demand: ADF (stock / flow / flow change / log return) ===\n")
    print(adf_df.to_string(index=False))
    print("\n=== ETF demand: gold_log_return ~ factor ===\n")
    print(display_df.to_string(index=False))
    print()

    return out_df


def run_stationarity_tests(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """ADF stationarity tests on ETF (monthly) and WGC supply/demand (quarterly sum).

    Runs ``adfuller(series, autolag="AIC")`` on each series. Monthly series come from
    ``df``; WGC columns are loaded via :func:`~data.commodity_loader.load_wgc_supply_demand`,
    ``retail_demand`` = jewellery + bar & coin, then each series is ``resample("QE").sum()``.

    Args:
        df: Monthly panel with ``etf_demand`` and ``etf_demand_change`` when available.
        output_dir: Directory for ``stationarity_tests`` stem. Default:
            ``CHART_OUTPUT_DIR / "commodity"``.

    Returns:
        DataFrame with columns Series, Frequency, ADF Statistic, p-value, Stationary?,
        Lags Used (strings for display). Empty if no tests run.
    """
    from .monetary_asset import _save_styled_plotly_table

    try:
        from ..data.commodity_loader import WGC_SUPPLY_DEMAND_COLUMNS, load_wgc_supply_demand
    except ImportError:
        from data.commodity_loader import WGC_SUPPLY_DEMAND_COLUMNS, load_wgc_supply_demand

    out = Path(output_dir or (config.CHART_OUTPUT_DIR / "commodity"))
    out.mkdir(parents=True, exist_ok=True)
    stem = out / "stationarity_tests"
    table_title = "ADF Stationarity Tests: Commodity Flow Factors"
    _COLS = [
        "Series",
        "Frequency",
        "ADF Statistic",
        "p-value",
        "Stationary?",
        "Lags Used",
    ]

    def _adf_table_row(
        series_label: str,
        frequency: str,
        series: pd.Series,
    ) -> dict[str, str] | None:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if len(s) < _MIN_ADF_OBS:
            logger.warning(
                "run_stationarity_tests: skip %s (N=%s < %s)",
                series_label,
                len(s),
                _MIN_ADF_OBS,
            )
            return None
        if float(s.std(ddof=0)) == 0.0:
            logger.warning(
                "run_stationarity_tests: skip %s (zero variance)", series_label
            )
            return None
        try:
            adf_res = adfuller(s, autolag="AIC")
        except Exception as e:
            logger.warning("run_stationarity_tests: ADF failed for %s: %s", series_label, e)
            return None
        adf_stat, pval = adf_res[0], adf_res[1]
        usedlag = int(adf_res[2])
        stationary = "Yes" if pval < 0.05 else "No"
        return {
            "Series": series_label,
            "Frequency": frequency,
            "ADF Statistic": f"{adf_stat:.6f}",
            "p-value": f"{pval:.6g}",
            "Stationary?": stationary,
            "Lags Used": str(usedlag),
        }

    rows: list[dict[str, str]] = []

    _monthly_specs: tuple[tuple[str, str], ...] = (
        ("etf_demand", "ETF demand (stock)"),
        ("etf_demand_change", "ETF demand (flow)"),
    )
    for col, label in _monthly_specs:
        if col not in df.columns:
            logger.warning("run_stationarity_tests: missing column %s", col)
            continue
        r = _adf_table_row(label, "Monthly", df[col])
        if r is not None:
            rows.append(r)

    if "etf_demand_change" in df.columns:
        flow_chg = df["etf_demand_change"].astype(float).diff()
        r = _adf_table_row("ETF demand (flow change)", "Monthly", flow_chg)
        if r is not None:
            rows.append(r)

    wgc = load_wgc_supply_demand()
    if not wgc.empty:
        wgc = wgc.copy()
        if wgc.index.tz is None:
            wgc.index = wgc.index.tz_localize("UTC")
        else:
            wgc.index = wgc.index.tz_convert("UTC")
        wgc.index = wgc.index.normalize()

        if "jewellery_fabrication" in wgc.columns and "total_bar_coin" in wgc.columns:
            wgc["retail_demand"] = wgc["jewellery_fabrication"].astype(float) + wgc[
                "total_bar_coin"
            ].astype(float)
        else:
            logger.warning(
                "run_stationarity_tests: cannot build retail_demand (missing columns)"
            )

        q_order: tuple[str, ...] = (*WGC_SUPPLY_DEMAND_COLUMNS, "retail_demand")
        for col in q_order:
            if col not in wgc.columns:
                continue
            ser = wgc[col].astype(float).resample("QE").sum()
            disp = _SUPPLY_DEMAND_LEVEL_LABELS.get(col, col.replace("_", " ").title())
            r = _adf_table_row(disp, "Quarterly", ser)
            if r is not None:
                rows.append(r)

    if not rows:
        display = pd.DataFrame(
            [
                {
                    "Series": "—",
                    "Frequency": "—",
                    "ADF Statistic": "—",
                    "p-value": "—",
                    "Stationary?": "—",
                    "Lags Used": "—",
                }
            ]
        )
        _save_styled_plotly_table(display, table_title, stem, height=200)
        print("\n=== ADF stationarity tests: no series estimated ===\n")
        return pd.DataFrame(columns=_COLS)

    out_df = pd.DataFrame(rows, columns=_COLS)
    table_height = min(800, 80 + 28 * len(out_df))
    _save_styled_plotly_table(out_df, table_title, stem, height=table_height)

    print("\n=== ADF stationarity tests: commodity flow factors ===\n")
    print(out_df.to_string(index=False))
    print()

    return out_df


def run_dxy_etf_regression(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """OLS: ``etf_demand_change = α + β × dxy_log_return + ε`` with ADF/Pearson pre-tests.

    Saves one HTML/PNG figure with two tables (pre-tests, then OLS coefficients and
    fit stats) under ``commodity/dxy_etf_regression``.

    Args:
        df: Monthly panel with ``etf_demand_change`` and ``dxy_log_return``.
        output_dir: Directory for ``dxy_etf_regression`` stem. Default:
            ``CHART_OUTPUT_DIR / "commodity"``.

    Returns:
        Dict with keys ``pretest_adf``, ``pearson``, ``model`` (``statsmodels`` results
        or ``None``), or empty metadata if skipped.
    """
    from .monetary_asset import _write_plotly_html_png

    out = Path(output_dir or (config.CHART_OUTPUT_DIR / "commodity"))
    out.mkdir(parents=True, exist_ok=True)
    stem = out / "dxy_etf_regression"
    title_main = "OLS: Δ ETF Demand ~ DXY log return"

    need = {"etf_demand_change", "dxy_log_return"}
    if not need.issubset(df.columns):
        logger.warning(
            "run_dxy_etf_regression: missing columns %s",
            sorted(need - set(df.columns)),
        )
        _placeholder_dxy_etf(stem, title_main)
        return {}

    work = df[list(need)].dropna().astype(float)
    if len(work) < _MIN_OBS:
        print(
            f"\n=== DXY vs ETF demand regression: skipped (N={len(work)} < {_MIN_OBS}) ===\n"
        )
        _placeholder_dxy_etf(stem, title_main)
        return {}

    y_ser = work["etf_demand_change"]
    x_ser = work["dxy_log_return"]
    if float(x_ser.std(ddof=1)) == 0.0 or float(y_ser.std(ddof=1)) == 0.0:
        print("\n=== DXY vs ETF demand regression: skipped (zero variance) ===\n")
        _placeholder_dxy_etf(stem, title_main)
        return {}

    adf_y = adfuller(y_ser, autolag="AIC")
    adf_x = adfuller(x_ser, autolag="AIC")
    pr, pr_p = scipy_stats.pearsonr(y_ser.values, x_ser.values)

    X = sm.add_constant(x_ser)
    res = sm.OLS(y_ser, X).fit()
    dw = float(durbin_watson(res.resid))

    pretest_df = pd.DataFrame(
        [
            {
                "Test": "ADF",
                "Series": "etf_demand_change",
                "Statistic": f"{adf_y[0]:.4f}",
                "p-value": f"{adf_y[1]:.6f}",
                "Stationary @ 5%": "Yes" if adf_y[1] < 0.05 else "No",
            },
            {
                "Test": "ADF",
                "Series": "dxy_log_return",
                "Statistic": f"{adf_x[0]:.4f}",
                "p-value": f"{adf_x[1]:.6f}",
                "Stationary @ 5%": "Yes" if adf_x[1] < 0.05 else "No",
            },
            {
                "Test": "Pearson",
                "Series": "etf_demand_change vs dxy_log_return",
                "Statistic": f"{pr:.6f}",
                "p-value": f"{pr_p:.6g}",
                "Stationary @ 5%": "—",
            },
        ]
    )

    reg_rows = [
        {
            "": "const",
            "coef": round(res.params["const"], 6),
            "std err": round(res.bse["const"], 6),
            "t-stat": round(res.tvalues["const"], 4),
            "p-value": round(res.pvalues["const"], 6),
        },
        {
            "": "dxy_log_return",
            "coef": round(res.params["dxy_log_return"], 6),
            "std err": round(res.bse["dxy_log_return"], 6),
            "t-stat": round(res.tvalues["dxy_log_return"], 4),
            "p-value": round(res.pvalues["dxy_log_return"], 6),
        },
        {
            "": "R²",
            "coef": round(res.rsquared, 4),
            "std err": "",
            "t-stat": "",
            "p-value": "",
        },
        {
            "": "Adj R²",
            "coef": round(res.rsquared_adj, 4),
            "std err": "",
            "t-stat": "",
            "p-value": "",
        },
        {
            "": "N",
            "coef": int(res.nobs),
            "std err": "",
            "t-stat": "",
            "p-value": "",
        },
        {
            "": "DW",
            "coef": round(dw, 4),
            "std err": "",
            "t-stat": "",
            "p-value": "",
        },
    ]
    reg_df = pd.DataFrame(reg_rows)

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.36, 0.64],
        vertical_spacing=0.06,
        specs=[[{"type": "table"}], [{"type": "table"}]],
        subplot_titles=("Pre-tests (ADF & Pearson)", "OLS: etf_demand_change ~ dxy_log_return"),
    )
    fig.add_trace(
        go.Table(
            header=dict(
                values=list(pretest_df.columns),
                fill_color="#f0f0f0",
                align="left",
                font=dict(size=12, family="Open Sans, sans-serif"),
            ),
            cells=dict(
                values=[pretest_df[c].tolist() for c in pretest_df.columns],
                align="left",
                font=dict(size=11, family="Open Sans, sans-serif"),
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Table(
            header=dict(
                values=list(reg_df.columns),
                fill_color="#f0f0f0",
                align="left",
                font=dict(size=12, family="Open Sans, sans-serif"),
            ),
            cells=dict(
                values=[reg_df[c].tolist() for c in reg_df.columns],
                align="left",
                font=dict(size=11, family="Open Sans, sans-serif"),
            ),
        ),
        row=2,
        col=1,
    )
    fig_h = 720
    fig.update_layout(
        title=dict(text=title_main, font=dict(size=16)),
        template="plotly_white",
        height=fig_h,
        margin=dict(l=20, r=20, t=100, b=40),
        font=dict(family="Open Sans, sans-serif", size=11),
    )

    _write_plotly_html_png(fig, str(stem), width=1200, height=fig_h)

    print("\n=== OLS: etf_demand_change ~ dxy_log_return ===")
    print(res.summary())
    print(f"Pearson r={pr:.6f}, p={pr_p:.6g}\n")

    return {
        "pretest_adf": {"etf_demand_change": adf_y, "dxy_log_return": adf_x},
        "pearson": {"r": float(pr), "p_value": float(pr_p)},
        "model": res,
        "durbin_watson": dw,
    }


def run_supply_demand_regression(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Quarterly OLS: ``gold_log_return_q ~ Δ(supply/demand factor)`` for each WGC series.

    Loads WGC supply & demand via :func:`~data.commodity_loader.load_wgc_supply_demand`,
    builds quarterly gold log returns from monthly ``gold_price``, first-diffs WGC
    level series (including ``retail_demand`` = jewellery + bar & coin), and runs one
    regression per factor (seven series plus combined retail demand).

    Args:
        df: Monthly panel with ``gold_price`` (DatetimeIndex, UTC).
        output_dir: Directory for ``supply_demand_regression`` stem. Default:
            ``CHART_OUTPUT_DIR / "commodity"``.

    Returns:
        DataFrame with one row per estimated factor; empty if data are unavailable.
    """
    from .monetary_asset import _save_styled_plotly_table

    try:
        from ..data.commodity_loader import WGC_SUPPLY_DEMAND_COLUMNS, load_wgc_supply_demand
    except ImportError:
        from data.commodity_loader import WGC_SUPPLY_DEMAND_COLUMNS, load_wgc_supply_demand

    out = Path(output_dir or (config.CHART_OUTPUT_DIR / "commodity"))
    out.mkdir(parents=True, exist_ok=True)

    wgc = load_wgc_supply_demand()
    if wgc.empty:
        print("\n=== WGC supply/demand regression: skipped (no WGC table) ===\n")
        _empty_supply_table(out)
        return pd.DataFrame(
            columns=["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]
        )

    if "gold_price" not in df.columns:
        logger.warning("run_supply_demand_regression: gold_price missing")
        _empty_supply_table(out)
        return pd.DataFrame(
            columns=["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]
        )

    gp = df["gold_price"].astype(float)
    if gp.index.tz is None:
        gp.index = gp.index.tz_localize("UTC", ambiguous="infer")
    else:
        gp.index = gp.index.tz_convert("UTC")

    gold_q = gp.resample("QE").last()
    gold_log_return_q = np.log(gold_q / gold_q.shift(1))
    gold_log_return_q.name = "gold_log_return_q"
    gold_log_return_q.index = gold_log_return_q.index.normalize()
    wgc = wgc.copy()
    wgc.index = wgc.index.normalize()

    if "jewellery_fabrication" in wgc.columns and "total_bar_coin" in wgc.columns:
        wgc["retail_demand"] = wgc["jewellery_fabrication"].astype(float) + wgc[
            "total_bar_coin"
        ].astype(float)
    else:
        logger.warning(
            "run_supply_demand_regression: cannot build retail_demand (missing "
            "jewellery_fabrication or total_bar_coin)"
        )

    factor_chg = wgc.diff()
    comb = factor_chg.join(gold_log_return_q, how="inner")

    factor_order: tuple[str, ...] = (*WGC_SUPPLY_DEMAND_COLUMNS, "retail_demand")
    rows: list[dict[str, Any]] = []
    for col in factor_order:
        if col not in comb.columns:
            print(f"  [SKIP] Supply/demand: column {col} missing after join")
            continue
        label = _SUPPLY_DEMAND_LABELS.get(col, f"{col} (flow change)")
        sub = comb[["gold_log_return_q", col]].dropna().astype(float)
        if len(sub) < _MIN_OBS_QUARTERLY:
            print(
                f"  [SKIP] Supply/demand {col}: N={len(sub)} < {_MIN_OBS_QUARTERLY}"
            )
            continue
        y = sub["gold_log_return_q"]
        x = sub[col]
        if float(x.std(ddof=1)) == 0.0:
            print(f"  [SKIP] Supply/demand {col}: zero variance in flow change")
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
        print("\n=== WGC supply/demand regression: no models estimated ===\n")
        _empty_supply_table(out)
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
        "OLS: Quarterly Gold Return ~ Supply & Demand Flow Change Factors (WGC)",
        out / "supply_demand_regression",
        height=table_height,
    )

    print("\n=== WGC supply/demand: quarterly gold return ~ flow change ===")
    print(display_df.to_string(index=False))
    print()

    return out_df


def run_supply_demand_level_regression(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Quarterly OLS: ``gold_log_return_q ~ factor`` for each WGC level series (2010+).

    Same quarterly gold log return construction as :func:`run_supply_demand_regression`.
    Uses WGC levels (not first differences), aligns on common quarter-end dates with
    ``gold_log_return_q``, restricts to ``index >= 2010-01-01`` (UTC), then per-factor
    ``dropna``. Includes ``retail_demand`` = jewellery + bar & coin when available.

    Args:
        df: Monthly panel with ``gold_price`` (DatetimeIndex, UTC).
        output_dir: Directory for ``supply_demand_level_regression`` stem. Default:
            ``CHART_OUTPUT_DIR / "commodity"``.

    Returns:
        DataFrame with one row per estimated factor (up to eight); empty if unavailable.
    """
    from .monetary_asset import _save_styled_plotly_table

    try:
        from ..data.commodity_loader import WGC_SUPPLY_DEMAND_COLUMNS, load_wgc_supply_demand
    except ImportError:
        from data.commodity_loader import WGC_SUPPLY_DEMAND_COLUMNS, load_wgc_supply_demand

    out = Path(output_dir or (config.CHART_OUTPUT_DIR / "commodity"))
    out.mkdir(parents=True, exist_ok=True)
    table_title = "OLS: Quarterly Gold Return ~ Supply & Demand Flow Factors (WGC)"
    _COMP_COLS = ["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]

    wgc = load_wgc_supply_demand()
    if wgc.empty:
        print("\n=== WGC supply/demand level regression: skipped (no WGC table) ===\n")
        _empty_supply_level_table(out)
        return pd.DataFrame(columns=_COMP_COLS)

    if "gold_price" not in df.columns:
        logger.warning("run_supply_demand_level_regression: gold_price missing")
        _empty_supply_level_table(out)
        return pd.DataFrame(columns=_COMP_COLS)

    gp = df["gold_price"].astype(float)
    if gp.index.tz is None:
        gp.index = gp.index.tz_localize("UTC", ambiguous="infer")
    else:
        gp.index = gp.index.tz_convert("UTC")

    gold_q = gp.resample("QE").last()
    gold_log_return_q = np.log(gold_q / gold_q.shift(1))
    gold_log_return_q.name = "gold_log_return_q"
    gold_log_return_q.index = gold_log_return_q.index.normalize()

    wgc = wgc.copy()
    wgc.index = wgc.index.normalize()

    if "jewellery_fabrication" in wgc.columns and "total_bar_coin" in wgc.columns:
        wgc["retail_demand"] = wgc["jewellery_fabrication"].astype(float) + wgc[
            "total_bar_coin"
        ].astype(float)
    else:
        logger.warning(
            "run_supply_demand_level_regression: cannot build retail_demand (missing "
            "jewellery_fabrication or total_bar_coin)"
        )

    comb = wgc.join(gold_log_return_q.to_frame(), how="inner")
    t0 = pd.Timestamp("2010-01-01", tz="UTC")
    comb = comb.loc[comb.index >= t0]

    factor_order: tuple[str, ...] = (*WGC_SUPPLY_DEMAND_COLUMNS, "retail_demand")
    rows: list[dict[str, Any]] = []
    for col in factor_order:
        if col not in comb.columns:
            print(f"  [SKIP] Supply/demand level: column {col} missing after join")
            continue
        label = _SUPPLY_DEMAND_LEVEL_LABELS.get(col, col.replace("_", " ").title())
        sub = comb[["gold_log_return_q", col]].dropna().astype(float)
        if len(sub) < _MIN_OBS_QUARTERLY:
            print(
                f"  [SKIP] Supply/demand level {col}: N={len(sub)} < {_MIN_OBS_QUARTERLY}"
            )
            continue
        y = sub["gold_log_return_q"]
        x = sub[col]
        if float(x.std(ddof=1)) == 0.0:
            print(f"  [SKIP] Supply/demand level {col}: zero variance in level")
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
        print("\n=== WGC supply/demand level regression: no models estimated ===\n")
        _empty_supply_level_table(out)
        return pd.DataFrame(columns=_COMP_COLS)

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
        out / "supply_demand_level_regression",
        height=table_height,
    )

    print("\n=== WGC supply/demand (level): quarterly gold return ~ factor level ===")
    print(display_df.to_string(index=False))
    print()

    return out_df


def run_cb_demand_level_regression(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Quarterly OLS: ``gold_log_return_q ~ central_bank_demand`` (WGC level, 2010+).

    Loads WGC supply & demand, uses ``central_bank_demand`` as a level (not first
    difference). Quarterly gold log return matches :func:`run_supply_demand_regression`.
    Aligns on common quarter-end dates and keeps ``index >= 2010-01-01`` (UTC).

    Args:
        df: Monthly panel with ``gold_price`` (DatetimeIndex, UTC).
        output_dir: Directory for ``cb_demand_level_regression`` stem. Default:
            ``CHART_OUTPUT_DIR / "commodity"``.

    Returns:
        DataFrame with one row (Factor … DW) or empty if data are insufficient.
    """
    from .monetary_asset import _save_styled_plotly_table

    try:
        from ..data.commodity_loader import load_wgc_supply_demand
    except ImportError:
        from data.commodity_loader import load_wgc_supply_demand

    out = Path(output_dir or (config.CHART_OUTPUT_DIR / "commodity"))
    out.mkdir(parents=True, exist_ok=True)
    stem = out / "cb_demand_level_regression"
    table_title = "OLS: Quarterly Gold Return ~ WGC Central Bank Demand (level)"
    _COMP_COLS = ["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]

    def _placeholder() -> None:
        display = pd.DataFrame(
            [
                {
                    "Factor": "—",
                    "N": "—",
                    "β": "—",
                    "t-stat": "—",
                    "p-value": "—",
                    "R²": "—",
                    "Adj R²": "—",
                    "DW": "—",
                }
            ]
        )
        _save_styled_plotly_table(display, table_title, stem, height=200)

    wgc = load_wgc_supply_demand()
    if wgc.empty or "central_bank_demand" not in wgc.columns:
        logger.warning(
            "run_cb_demand_level_regression: missing WGC or central_bank_demand"
        )
        _placeholder()
        return pd.DataFrame(columns=_COMP_COLS)

    if "gold_price" not in df.columns:
        logger.warning("run_cb_demand_level_regression: gold_price missing")
        _placeholder()
        return pd.DataFrame(columns=_COMP_COLS)

    gp = df["gold_price"].astype(float)
    if gp.index.tz is None:
        gp.index = gp.index.tz_localize("UTC", ambiguous="infer")
    else:
        gp.index = gp.index.tz_convert("UTC")

    gold_q = gp.resample("QE").last()
    gold_log_return_q = np.log(gold_q / gold_q.shift(1))
    gold_log_return_q.name = "gold_log_return_q"
    gold_log_return_q.index = gold_log_return_q.index.normalize()

    wgc = wgc.copy()
    wgc.index = wgc.index.normalize()
    cb_level = wgc["central_bank_demand"].astype(float)

    comb = pd.DataFrame({"central_bank_demand": cb_level}).join(
        gold_log_return_q.to_frame(),
        how="inner",
    )
    t0 = pd.Timestamp("2010-01-01", tz="UTC")
    comb = comb.loc[comb.index >= t0]

    sub = comb[["gold_log_return_q", "central_bank_demand"]].dropna().astype(float)
    if len(sub) < _MIN_OBS_QUARTERLY:
        logger.warning(
            "run_cb_demand_level_regression: N=%s < %s",
            len(sub),
            _MIN_OBS_QUARTERLY,
        )
        _placeholder()
        return pd.DataFrame(columns=_COMP_COLS)

    y = sub["gold_log_return_q"]
    x = sub["central_bank_demand"]
    if float(x.std(ddof=1)) == 0.0:
        logger.warning("run_cb_demand_level_regression: zero variance in factor")
        _placeholder()
        return pd.DataFrame(columns=_COMP_COLS)

    X = sm.add_constant(x)
    res = sm.OLS(y, X).fit()
    dw = float(durbin_watson(res.resid))

    factor_label = "Central bank & other institutions (level)"
    row = {
        "Factor": factor_label,
        "N": int(res.nobs),
        "β": float(res.params["central_bank_demand"]),
        "t-stat": float(res.tvalues["central_bank_demand"]),
        "p-value": float(res.pvalues["central_bank_demand"]),
        "R²": float(res.rsquared),
        "Adj R²": float(res.rsquared_adj),
        "DW": dw,
    }
    out_df = pd.DataFrame([row])

    display_df = out_df.copy()
    display_df["β"] = display_df["β"].map(lambda v: f"{float(v):.6f}")
    display_df["t-stat"] = display_df["t-stat"].map(lambda v: f"{float(v):.4f}")
    display_df["p-value"] = display_df["p-value"].map(lambda v: f"{float(v):.6g}")
    display_df["R²"] = display_df["R²"].map(lambda v: f"{float(v):.4f}")
    display_df["Adj R²"] = display_df["Adj R²"].map(lambda v: f"{float(v):.4f}")
    display_df["DW"] = display_df["DW"].map(lambda v: f"{float(v):.4f}")

    _save_styled_plotly_table(
        display_df,
        table_title,
        stem,
        height=200,
    )

    print("\n=== WGC central bank demand (level): quarterly gold return ~ factor ===")
    print(display_df.to_string(index=False))
    print()

    return out_df


def _empty_supply_table(out: Path) -> None:
    """Write placeholder when WGC supply/demand regression cannot run."""
    from .monetary_asset import _save_styled_plotly_table

    display = pd.DataFrame(
        [
            {
                "Factor": "—",
                "N": "—",
                "β": "—",
                "t-stat": "—",
                "p-value": "—",
                "R²": "—",
                "Adj R²": "—",
                "DW": "—",
            }
        ]
    )
    _save_styled_plotly_table(
        display,
        "OLS: Quarterly Gold Return ~ Supply & Demand Flow Change Factors (WGC)",
        out / "supply_demand_regression",
        height=200,
    )


def _empty_supply_level_table(out: Path) -> None:
    """Write placeholder when WGC supply/demand *level* regression cannot run."""
    from .monetary_asset import _save_styled_plotly_table

    display = pd.DataFrame(
        [
            {
                "Factor": "—",
                "N": "—",
                "β": "—",
                "t-stat": "—",
                "p-value": "—",
                "R²": "—",
                "Adj R²": "—",
                "DW": "—",
            }
        ]
    )
    _save_styled_plotly_table(
        display,
        "OLS: Quarterly Gold Return ~ Supply & Demand Flow Factors (WGC)",
        out / "supply_demand_level_regression",
        height=200,
    )


def _placeholder_dxy_etf(stem: Path, title_main: str) -> None:
    """Write minimal placeholder HTML/PNG when regression cannot run."""
    from .monetary_asset import _write_plotly_html_png

    msg = pd.DataFrame([{"Status": "Not estimated (missing data or insufficient overlap)"}])
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(values=list(msg.columns), fill_color="#f0f0f0", align="left"),
                cells=dict(values=[msg[c].tolist() for c in msg.columns], align="left"),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title_main, font=dict(size=16)),
        template="plotly_white",
        height=220,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    _write_plotly_html_png(fig, str(stem), width=1200, height=220)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from data.data_manager import DataManager

    _panel = DataManager().load_monthly_dataset()
    plot_etf_holdings_vs_gold_price(_panel)
    _out_ef = (
        config.CHART_OUTPUT_DIR / "commodity" / "etf_holdings_vs_gold_price.html"
    )
    print(f"Saved: {_out_ef.resolve()}\n", flush=True)
