"""Tail risk indicators vs gold: single-factor OLS comparison."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from plotly.subplots import make_subplots
from statsmodels.stats.stattools import durbin_watson

logger = logging.getLogger(__name__)

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

# Factors in table order (spread levels, spread changes, risk levels, risk monthly Δ).
TAIL_RISK_FACTORS: tuple[str, ...] = (
    "hy_spread",
    "em_corporate_spread",
    "em_aaa_spread",
    "hy_spread_change",
    "em_corporate_spread_change",
    "em_aaa_spread_change",
    "vix",
    "epu_global",
    "epu_us",
    "gpr_index",
    "vix_change",
    "epu_global_change",
    "epu_us_change",
    "gpr_change",
)

TAIL_RISK_LABELS: dict[str, str] = {
    "hy_spread": "HY spread (level)",
    "em_corporate_spread": "EM corporate spread (level)",
    "em_aaa_spread": "EM AAA spread (level)",
    "hy_spread_change": "HY spread (monthly Δ)",
    "em_corporate_spread_change": "EM corporate spread (monthly Δ)",
    "em_aaa_spread_change": "EM AAA spread (monthly Δ)",
    "vix": "VIX",
    "epu_global": "Global EPU",
    "epu_us": "US EPU",
    "gpr_index": "Geopolitical risk (GPR)",
    "vix_change": "VIX (monthly Δ)",
    "epu_global_change": "Global EPU (monthly Δ)",
    "epu_us_change": "US EPU (monthly Δ)",
    "gpr_change": "Geopolitical risk (monthly Δ)",
}

_MIN_OBS = 10


def plot_em_spread_comparison(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
    width: int = 1200,
    height: int = 820,
) -> Optional[go.Figure]:
    """Plot EM corporate vs EM AAA spread levels (dual y-axis) and a change scatter.

    Top panel: time series of ``em_corporate_spread`` (left axis) and
    ``em_aaa_spread`` (right axis). Bottom panel: scatter of monthly changes
    (``em_corporate_spread_change`` vs ``em_aaa_spread_change``), computing
    ``.diff()`` if change columns are absent.

    Args:
        df: Monthly panel with spread level columns.
        save_path: Stem or ``.html`` path under ``tail_risk/``. Default:
            ``CHART_OUTPUT_DIR / "tail_risk" / "em_spread_comparison"``.
        width: Figure width for PNG export.
        height: Total figure height in pixels.

    Returns:
        Plotly ``Figure``, or ``None`` if required level columns are missing.
    """
    from .monetary_asset import _write_plotly_html_png

    out = Path(
        save_path or (config.CHART_OUTPUT_DIR / "tail_risk" / "em_spread_comparison")
    )
    need = {"em_corporate_spread", "em_aaa_spread"}
    if not need.issubset(df.columns):
        logger.warning(
            "plot_em_spread_comparison: missing columns %s",
            sorted(need - set(df.columns)),
        )
        return None

    levels = df[list(need)].apply(pd.to_numeric, errors="coerce")
    if "em_corporate_spread_change" in df.columns:
        d_corp = pd.to_numeric(df["em_corporate_spread_change"], errors="coerce")
    else:
        d_corp = levels["em_corporate_spread"].diff()
    if "em_aaa_spread_change" in df.columns:
        d_aaa = pd.to_numeric(df["em_aaa_spread_change"], errors="coerce")
    else:
        d_aaa = levels["em_aaa_spread"].diff()

    chg = pd.DataFrame(
        {"em_corporate_spread_change": d_corp, "em_aaa_spread_change": d_aaa},
        index=df.index,
    ).dropna()

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.58, 0.42],
        vertical_spacing=0.1,
        specs=[[{"secondary_y": True}], [{}]],
        subplot_titles=(
            "EM corporate vs EM AAA spread (levels)",
            "Monthly spread changes",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=levels.index,
            y=levels["em_corporate_spread"],
            name="EM corporate spread",
            mode="lines",
            line=dict(color="#1f77b4", width=2),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=levels.index,
            y=levels["em_aaa_spread"],
            name="EM AAA spread",
            mode="lines",
            line=dict(color="#d62728", width=2),
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    fig.add_trace(
        go.Scatter(
            x=chg["em_corporate_spread_change"],
            y=chg["em_aaa_spread_change"],
            name="Monthly Δ",
            mode="markers",
            marker=dict(size=6, color="#2ca02c", opacity=0.65),
        ),
        row=2,
        col=1,
    )

    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="lightgray",
        row=2,
        col=1,
    )
    fig.add_vline(
        x=0.0,
        line_dash="dash",
        line_color="lightgray",
        row=2,
        col=1,
    )

    fig.update_layout(
        title=dict(text="EM Corporate vs EM AAA Spreads", font=dict(size=16)),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="closest",
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=60, t=100, b=60),
    )
    fig.update_yaxes(title_text="EM corporate spread", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="EM AAA spread", row=1, col=1, secondary_y=True)
    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_xaxes(
        title_text="EM corporate spread change (monthly Δ)",
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="EM AAA spread change (monthly Δ)",
        row=2,
        col=1,
    )

    _write_plotly_html_png(fig, str(out), width=width, height=height)
    return fig


def plot_em_aaa_spread(
    df: Optional[pd.DataFrame] = None,
    save_path: str | Path | None = None,
    width: int = 1200,
    height: int = 700,
) -> Optional[go.Figure]:
    """Two-panel chart: EM AAA spread level and precomputed monthly change (from DataManager).

    Top: ``em_aaa_spread`` level. Bottom: ``em_aaa_spread_change`` (no recomputation;
    uses the same monthly first difference as the rest of the pipeline). Series are
    restricted from 2003-02 through the last available month.

    Args:
        df: Monthly panel. If ``None``, loads :meth:`DataManager.load_monthly_dataset`.
        save_path: Stem or path without extension. Default:
            ``CHART_OUTPUT_DIR / "tail_risk" / "em_aaa_spread"``.
        width: Export width in pixels.
        height: Total figure height (default 700px).

    Returns:
        ``Figure`` or ``None`` if required columns are missing.
    """
    from data.data_manager import DataManager
    from .monetary_asset import _write_plotly_html_png

    if df is None:
        df = DataManager().load_monthly_dataset()
    out = Path(
        save_path or (config.CHART_OUTPUT_DIR / "tail_risk" / "em_aaa_spread")
    )
    need = {"em_aaa_spread", "em_aaa_spread_change"}
    if not need.issubset(df.columns):
        logger.warning(
            "plot_em_aaa_spread: missing columns %s",
            sorted(need - set(df.columns)),
        )
        return None

    start = pd.Timestamp("2003-02-01")
    if getattr(df.index, "tz", None) is not None:
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
    sub = df.loc[df.index >= start, ["em_aaa_spread", "em_aaa_spread_change"]].copy()
    sub["em_aaa_spread"] = pd.to_numeric(sub["em_aaa_spread"], errors="coerce")
    sub["em_aaa_spread_change"] = pd.to_numeric(
        sub["em_aaa_spread_change"], errors="coerce"
    )
    sub = sub.dropna(subset=["em_aaa_spread"])
    if sub.empty:
        logger.warning("plot_em_aaa_spread: no rows after 2003-02 filter / NaN level")
        return None

    x = sub.index
    y_level = sub["em_aaa_spread"]
    y_chg = sub["em_aaa_spread_change"]

    color_pos = "#c0392b"  # widening / risk-off
    color_neg = "#27ae60"  # tightening / risk-on
    line_color = "#1a5276"  # level line

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.5, 0.5],
        vertical_spacing=0.1,
        shared_xaxes=True,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y_level,
            mode="lines",
            name="EM AAA (level)",
            line=dict(color=line_color, width=1.5),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    valid_ch = y_chg.notna()
    if valid_ch.any():
        xv = x[valid_ch]
        yv = y_chg[valid_ch]
        pos = yv > 0.0
        nonpos = ~pos
        if pos.any():
            fig.add_trace(
                go.Bar(
                    x=xv[pos],
                    y=yv[pos],
                    name="Widening (Δ>0)",
                    marker=dict(color=color_pos),
                    showlegend=True,
                ),
                row=2,
                col=1,
            )
        if nonpos.any():
            fig.add_trace(
                go.Bar(
                    x=xv[nonpos],
                    y=yv[nonpos],
                    name="Tightening (Δ≤0)",
                    marker=dict(color=color_neg),
                    showlegend=True,
                ),
                row=2,
                col=1,
            )
    else:
        logger.warning(
            "plot_em_aaa_spread: em_aaa_spread_change is all NaN in 2003-02+ window"
        )

    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="gray",
        line_width=1,
        row=2,
        col=1,
    )

    fig.update_layout(
        title=dict(
            text=(
                "EM AAA Spread — Level and Monthly Change "
                "(FRED BAMLEM1BRRAAA2ACRPIOAS)"
            )
        ),
        template="plotly_white",
        height=height,
        width=width,
        hovermode="x unified",
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(
        title_text="Date",
        showgrid=True,
        row=2,
        col=1,
    )
    fig.update_xaxes(
        showgrid=True,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="EM AAA Spread (bp or %, match raw unit)",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Monthly Δ (first difference)",
        row=2,
        col=1,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    _write_plotly_html_png(fig, str(out), width=width, height=height)
    return fig


def plot_em_aaa_spread_vs_gold_scatter(
    df: Optional[pd.DataFrame] = None,
    save_path: str | Path | None = None,
    *,
    width: int = 900,
    height: int = 640,
) -> Optional[go.Figure]:
    """Scatter + OLS fit: monthly ``gold_log_return`` vs ``em_aaa_spread_change``.

    Uses the same common sample after ``dropna`` on both columns (typically N ≈ 276).

    Args:
        df: Monthly panel from :class:`~data.data_manager.DataManager`. If ``None``,
            loads :meth:`~data.data_manager.DataManager.load_monthly_dataset`.
        save_path: Destination ``.html``. Default ``tail_risk/scatter_em_aaa_vs_gold_return.html``.
        width: Plot width (pixels).
        height: Plot height (pixels).

    Returns:
        Plotly figure, or ``None`` if required columns are missing.

    Saves:
        ``outputs/charts/tail_risk/scatter_em_aaa_vs_gold_return.html``.
    """
    from data.data_manager import DataManager

    if df is None:
        df = DataManager().load_monthly_dataset()

    out = Path(
        save_path
        or (
            config.CHART_OUTPUT_DIR
            / "tail_risk"
            / "scatter_em_aaa_vs_gold_return.html"
        ),
    )

    req = {"em_aaa_spread_change", "gold_log_return"}
    if not req.issubset(df.columns):
        logger.warning(
            "plot_em_aaa_spread_vs_gold_scatter: missing %s",
            sorted(req - set(df.columns)),
        )
        return None

    panel = df[list(req)].astype(float).dropna()
    if len(panel) < _MIN_OBS:
        logger.warning(
            "plot_em_aaa_spread_vs_gold_scatter: insufficient paired rows (%s)",
            len(panel),
        )
        return None

    x_col = "em_aaa_spread_change"
    y_col = "gold_log_return"

    xv = panel[x_col]
    if float(xv.std(ddof=1)) == 0.0:
        logger.warning(
            "plot_em_aaa_spread_vs_gold_scatter: zero variance in %s", x_col
        )
        return None

    X_mat = sm.add_constant(xv)
    res = sm.OLS(panel[y_col], X_mat).fit()
    beta_x = float(res.params[x_col])
    t_stat = float(res.tvalues[x_col])
    p_val = float(res.pvalues[x_col])
    r_squared = float(res.rsquared)
    n_obs = int(res.nobs)

    x_min_f = float(xv.min())
    x_max_f = float(xv.max())
    xl = np.linspace(x_min_f, x_max_f, 100)
    intercept_f = float(res.params["const"])
    y_line = intercept_f + beta_x * xl

    fig = go.Figure()
    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="gray",
        line_width=1,
        layer="below",
    )
    fig.add_vline(
        x=0.0,
        line_dash="dash",
        line_color="gray",
        line_width=1,
        layer="below",
    )
    fig.add_trace(
        go.Scatter(
            x=xv,
            y=panel[y_col],
            mode="markers",
            marker=dict(color="rgba(31,119,180,0.5)", size=7, line=dict(width=0)),
            name="Observations",
            showlegend=False,
            hovertemplate="ΔEM AAA pp: %{x:.4f}<br>gold r: %{y:.6f}<extra></extra>",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=xl,
            y=y_line,
            mode="lines",
            line=dict(color="red", width=2),
            name="OLS",
            showlegend=False,
            hoverinfo="skip",
        ),
    )

    ann = (
        f"β = {beta_x:.4f}<br>"
        f"t = {t_stat:.2f}<br>"
        f"R² = {100.0 * r_squared:.2f}%<br>"
        f"N = {n_obs}<br>"
        f"p-value = {p_val:.4g}"
    )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0.98,
        y=0.98,
        xanchor="right",
        yanchor="top",
        showarrow=False,
        align="right",
        text=ann,
        font=dict(size=12, family="Open Sans, sans-serif"),
        bordercolor="#cccccc",
        borderwidth=1,
        borderpad=6,
        bgcolor="rgba(255,255,255,0.9)",
    )

    fig.update_layout(
        title=dict(
            text="Gold Log Return vs EM AAA Δspread (Monthly)",
            font=dict(size=16, family="Open Sans, sans-serif"),
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        width=width,
        height=height,
        hovermode="closest",
        plot_bgcolor="white",
        margin=dict(l=64, r=48, t=72, b=56),
    )
    fig.update_xaxes(
        title_text="EM AAA Spread Monthly Change (pp)",
        zeroline=False,
    )
    fig.update_yaxes(
        title_text="Gold Monthly Log Return",
        zeroline=False,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(out),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    logger.info("Wrote %s", out)
    return fig


def run_tail_risk_regressions(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Univariate OLS: ``gold_log_return = α + β × factor + ε`` for each tail-risk factor.

    Builds one comparison table (Factor, N, β, t-stat, p-value, R², Adj R², DW) and
    saves HTML + PNG via :func:`monetary_asset._save_styled_plotly_table`.

    Args:
        df: Monthly panel with ``gold_log_return`` and optional factor columns.
        output_dir: Directory for ``regression_comparison`` stem. Default:
            ``CHART_OUTPUT_DIR / "tail_risk"``.

    Returns:
        DataFrame with one row per successfully estimated factor (numeric columns);
        empty if none.
    """
    from .monetary_asset import _save_styled_plotly_table

    out = Path(output_dir or (config.CHART_OUTPUT_DIR / "tail_risk"))
    out.mkdir(parents=True, exist_ok=True)

    try:
        if "gold_log_return" not in df.columns:
            print("\n=== Tail risk regressions: skipped (no gold_log_return) ===\n")
            empty = pd.DataFrame(
                columns=["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]
            )
            _save_styled_plotly_table(
                empty,
                "OLS: gold_log_return ~ Tail Risk Indicators",
                out / "regression_comparison",
                height=200,
            )
            return empty

        rows: list[dict[str, Any]] = []
        for col in TAIL_RISK_FACTORS:
            label = TAIL_RISK_LABELS.get(col, col)
            if col not in df.columns:
                print(f"  [SKIP] Tail risk: {col} not in dataframe")
                continue
            sub = df[["gold_log_return", col]].dropna().astype(float)
            if len(sub) < _MIN_OBS:
                print(
                    f"  [SKIP] Tail risk {col}: insufficient observations ({len(sub)} < {_MIN_OBS})"
                )
                continue
            y = sub["gold_log_return"]
            x = sub[col]
            if float(x.std(ddof=1)) == 0.0:
                print(f"  [SKIP] Tail risk {col}: zero variance")
                continue
            X = sm.add_constant(x)
            res = sm.OLS(y, X).fit()
            beta = float(res.params[col])
            t_stat = float(res.tvalues[col])
            p_val = float(res.pvalues[col])
            dw = float(durbin_watson(res.resid))
            rows.append(
                {
                    "factor_col": col,
                    "Factor": label,
                    "N": int(res.nobs),
                    "β": beta,
                    "t-stat": t_stat,
                    "p-value": p_val,
                    "R²": float(res.rsquared),
                    "Adj R²": float(res.rsquared_adj),
                    "DW": dw,
                }
            )

        if not rows:
            print("\n=== Tail risk regressions: no models estimated ===\n")
            display = pd.DataFrame(
                [{"Factor": "—", "N": "—", "β": "—", "t-stat": "—", "p-value": "—", "R²": "—", "Adj R²": "—", "DW": "—"}]
            )
            _save_styled_plotly_table(
                display,
                "OLS: gold_log_return ~ Tail Risk Indicators",
                out / "regression_comparison",
                height=200,
            )
            return pd.DataFrame(
                columns=["factor_col", "Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]
            )

        out_df = pd.DataFrame(rows)

        display_df = out_df[
            ["Factor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"]
        ].copy()
        display_df["β"] = display_df["β"].map(lambda v: f"{float(v):.6f}")
        display_df["t-stat"] = display_df["t-stat"].map(lambda v: f"{float(v):.4f}")
        display_df["p-value"] = display_df["p-value"].map(lambda v: f"{float(v):.6g}")
        display_df["R²"] = display_df["R²"].map(lambda v: f"{float(v):.4f}")
        display_df["Adj R²"] = display_df["Adj R²"].map(lambda v: f"{float(v):.4f}")
        display_df["DW"] = display_df["DW"].map(lambda v: f"{float(v):.4f}")

        table_height = min(800, 80 + 28 * len(display_df))
        _save_styled_plotly_table(
            display_df,
            "OLS: gold_log_return ~ Tail Risk Indicators",
            out / "regression_comparison",
            height=table_height,
        )

        print("\n=== Tail risk: gold_log_return ~ single factor (comparison) ===")
        print(display_df.to_string(index=False))
        print()

        return out_df
    finally:
        plot_em_spread_comparison(df, save_path=out / "em_spread_comparison")


if __name__ == "__main__":
    from data.data_manager import DataManager

    logging.basicConfig(level=logging.INFO)
    _monthly = DataManager().load_monthly_dataset()
    run_tail_risk_regressions(_monthly)
    plot_em_aaa_spread_vs_gold_scatter(_monthly)
    scatter_out = (
        config.CHART_OUTPUT_DIR
        / "tail_risk"
        / "scatter_em_aaa_vs_gold_return.html"
    )
    print(f"Saved: {scatter_out.resolve()}\n", flush=True)
    plot_em_aaa_spread(_monthly)
    out_aaa = config.CHART_OUTPUT_DIR / "tail_risk" / "em_aaa_spread.html"
    print(f"Saved: {out_aaa}\n", flush=True)
