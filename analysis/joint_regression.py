"""Cross-identity joint OLS: monetary, reserve, commodity, FX, and tail-risk factors."""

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
from statsmodels.stats.outliers_influence import variance_inflation_factor

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config
from data.data_manager import DataManager

from .monetary_asset import _ensure_output_dir, _save_styled_plotly_table
from .reserve_asset import load_buyer_ratio_monthly, load_global_direction_monthly

logger = logging.getLogger(__name__)

OUTPUT_DIR = config.CHART_OUTPUT_DIR / "joint_regression"

_REGRESSORS: tuple[str, ...] = (
    "tips_change",
    "global_direction",
    "dxy_log_return",
    "etf_flow_zscore",
    "em_aaa_spread_change",
)

HAC_MAXLAGS: int = 4

_SINGLE_FACTOR_SPECS: tuple[tuple[str, str], ...] = (
    ("Monetary Asset", "tips_change"),
    ("Reserve Asset", "buyer_ratio"),
    ("Currency Alt.", "dxy_log_return"),
    ("Commodity", "etf_flow_zscore"),
    ("Tail Risk Hedge", "em_aaa_spread_change"),
)

_JOINT_BUYER_RATIO_REGRESSORS: tuple[str, ...] = (
    "tips_change",
    "buyer_ratio",
    "dxy_log_return",
    "etf_flow_zscore",
    "em_aaa_spread_change",
)

_FACTOR_SUMMARY_TITLE: str = (
    "Gold Factor Model: Single-Factor and Joint Regression "
    "Results (HAC SE, Monthly 2003-2026)"
)


def _prepare_five_factor_inputs() -> dict[str, Any]:
    """Load monthly panel, WGC global direction, ETF z-score, and EM AAA change."""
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


def _build_merged_panel(p: dict[str, Any], dropna: bool = True) -> pd.DataFrame:
    """Inner-join monthly factors with ``global_direction``, optionally drop NaNs."""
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


def _build_buyer_ratio_regression_panel() -> pd.DataFrame:
    """Monthly panel: gold return + five factors (buyer_ratio, GMM-style ETF z-score)."""
    dm = DataManager()
    monthly = dm.load_monthly_dataset()

    need_monthly = [
        "gold_log_return",
        "tips_change",
        "dxy_log_return",
        "etf_demand_change",
        "em_aaa_spread_change",
    ]
    miss_m = [c for c in need_monthly if c not in monthly.columns]
    if miss_m:
        raise ValueError(f"Monthly dataset missing columns: {miss_m}")

    br = load_buyer_ratio_monthly()
    if br.empty:
        raise ValueError(
            "buyer_ratio is empty — check WGC country reserves file "
            f"({config.WGC_GOLD_RESERVES_PATH})"
        )

    etf = monthly["etf_demand_change"].astype(float)
    etf_mu = float(etf.mean())
    etf_sig = float(etf.std(ddof=1))
    if not np.isfinite(etf_sig) or etf_sig == 0.0:
        raise ValueError("etf_demand_change has zero or invalid std for z-scoring")

    work = pd.DataFrame(
        {
            "gold_log_return": monthly["gold_log_return"].astype(float),
            "tips_change": monthly["tips_change"].astype(float),
            "dxy_log_return": monthly["dxy_log_return"].astype(float),
            "etf_flow_zscore": (etf - etf_mu) / etf_sig,
            "em_aaa_spread_change": monthly["em_aaa_spread_change"].astype(float),
        }
    )
    work = work.join(br.astype(float), how="inner").dropna()
    if len(work) < 20:
        raise ValueError(f"Insufficient rows after inner join and dropna: N={len(work)}")
    return work


def _fit_hac_ols(
    y: pd.Series,
    x: pd.DataFrame,
) -> Any:
    """OLS with Newey–West HAC covariance (``HAC_MAXLAGS``)."""
    X = sm.add_constant(x.astype(float), prepend=True, has_constant="add")
    return sm.OLS(y.astype(float), X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": HAC_MAXLAGS},
    )


def _fmt_beta(val: float) -> str:
    return f"{val:.4f}"


def _fmt_tstat(val: float) -> str:
    return f"{val:.2f}"


def _fmt_pval(val: float) -> str:
    return f"{val:.4f}"


def _fmt_r2(val: float) -> str:
    return f"{val:.4f}"


_JOINT_FIT_SEPARATOR: str = "--- model fit ---"


def _vif_multicollinearity_flag(vif: float) -> str:
    """Classify VIF into OK / moderate / severe multicollinearity."""
    if vif < 5.0:
        return "OK"
    if vif < 10.0:
        return "Moderate multicollinearity"
    return "Severe multicollinearity"


def _compute_joint_regressor_vif(joint_results: Any) -> pd.DataFrame:
    """VIF for each joint-regression regressor (design matrix includes intercept)."""
    exog = np.asarray(joint_results.model.exog, dtype=float)
    kc = int(getattr(joint_results.model, "k_constant", 0) or 0)

    rows: list[dict[str, str]] = []
    for i, factor in enumerate(_JOINT_BUYER_RATIO_REGRESSORS):
        col_idx = kc + i
        vif_val = float(variance_inflation_factor(exog, col_idx))
        rows.append(
            {
                "Factor": factor,
                "VIF": f"{vif_val:.2f}",
                "Flag": _vif_multicollinearity_flag(vif_val),
            }
        )
    return pd.DataFrame(rows, columns=["Factor", "VIF", "Flag"])


def _table_cell_fill_colors(df: pd.DataFrame) -> list[list[str]]:
    """Per-column cell background colors; highlight GMM-style separators and fit rows."""
    default = "#ffffff"
    sep_color = "#e0e0e0"
    fit_color = "#f5f5f5"
    fit_labels = frozenset({"N", "R²", "Adj R²", "F p-value"})

    fills: list[list[str]] = []
    factor_col = df["Factor"].tolist() if "Factor" in df.columns else [""] * len(df)
    for _col in df.columns:
        col_colors: list[str] = []
        for fac in factor_col:
            label = str(fac)
            if label.startswith("---"):
                col_colors.append(sep_color)
            elif label in fit_labels:
                col_colors.append(fit_color)
            else:
                col_colors.append(default)
        fills.append(col_colors)
    return fills


def _save_factor_summary_html(
    section1: pd.DataFrame,
    section2: pd.DataFrame,
    section3: pd.DataFrame,
    title: str,
    out_path: Path,
) -> None:
    """Write one HTML page with three stacked Plotly tables."""
    _ensure_output_dir(out_path.parent)
    n1, n2, n3 = len(section1), len(section2), len(section3)
    n_rows = n1 + n2 + n3
    height = max(800, n_rows * 28 + 200)

    # Allocate subplot height by row count (+1 per section for header row).
    sec_heights = [n1 + 1, n2 + 1, n3 + 1]
    height_total = float(sum(sec_heights))
    row_heights = [h / height_total for h in sec_heights]

    fig = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=(
            "Single-Factor Regressions",
            "Five-Factor Joint Regression",
            "Variance Inflation Factors (VIF)",
        ),
        specs=[[{"type": "table"}], [{"type": "table"}], [{"type": "table"}]],
        row_heights=row_heights,
        vertical_spacing=0.08,
    )

    def _add_table(
        df: pd.DataFrame,
        row: int,
        *,
        style_fit_rows: bool = False,
        column_align: list[str] | None = None,
    ) -> None:
        ncols = len(df.columns)
        align = column_align
        if align is None:
            align = ["left", "left"] + ["right"] * max(0, ncols - 2)
        if len(align) != ncols:
            align = ["left"] * ncols

        cells_kw: dict[str, Any] = {
            "values": [df[c].tolist() for c in df.columns],
            "align": align,
            "font": dict(size=11, family="Open Sans, sans-serif"),
        }
        if style_fit_rows and "Factor" in df.columns:
            cells_kw["fill"] = dict(color=_table_cell_fill_colors(df))

        fig.add_trace(
            go.Table(
                header=dict(
                    values=list(df.columns),
                    fill_color="#f0f0f0",
                    align=align,
                    font=dict(size=12, family="Open Sans, sans-serif"),
                ),
                cells=cells_kw,
            ),
            row=row,
            col=1,
        )

    _add_table(section1, 1)
    _add_table(section2, 2, style_fit_rows=True)
    _add_table(section3, 3, column_align=["left", "right", "left"])
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        template="plotly_white",
        margin=dict(l=20, r=20, t=80, b=20),
        height=height,
        autosize=True,
    )
    fig.write_html(
        str(out_path),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )


def run_single_and_multi_factor_summary(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run five univariate and one joint HAC OLS; save combined summary table.

    Uses :class:`~data.data_manager.DataManager` monthly data and
    :func:`~analysis.reserve_asset.load_buyer_ratio_monthly` (same factors as GMM).

    Args:
        output_dir: Directory for ``factor_model_summary`` artifacts.

    Returns:
        Dict with ``panel``, ``single_results``, ``joint_results``, section tables
        (including VIF), and output paths.
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    panel = _build_buyer_ratio_regression_panel()
    y = panel["gold_log_return"]

    t0 = panel.index.min()
    t1 = panel.index.max()
    period_str = f"{t0.strftime('%Y-%m-%d')} to {t1.strftime('%Y-%m-%d')}"

    print("\n" + "=" * 72)
    print(_FACTOR_SUMMARY_TITLE)
    print("=" * 72)
    print(
        f"Sample (inner join + dropna): {period_str}  |  N = {len(panel)}",
        flush=True,
    )
    print(f"HAC / Newey–West maxlags = {HAC_MAXLAGS}", flush=True)

    # ---- Single-factor regressions ----
    single_rows: list[dict[str, str]] = []
    single_results: dict[str, Any] = {}

    print("\n--- Single-Factor Regressions ---", flush=True)
    hdr = f"{'Identity':<18} {'Factor':<22} {'β':>10} {'SE':>10} {'t':>8} {'p':>8} {'R²':>8} {'N':>6}"
    print(hdr)
    print("-" * len(hdr))

    for identity, factor in _SINGLE_FACTOR_SPECS:
        res = _fit_hac_ols(y, panel[[factor]])
        single_results[factor] = res
        beta = float(res.params[factor])
        se = float(res.bse[factor])
        tval = float(res.tvalues[factor])
        pval = float(res.pvalues[factor])
        r2 = float(res.rsquared)
        nobs = int(res.nobs)

        print(
            f"{identity:<18} {factor:<22} {beta:10.4f} {se:10.4f} "
            f"{tval:8.2f} {pval:8.4f} {r2:8.4f} {nobs:6d}",
            flush=True,
        )

        single_rows.append(
            {
                "Identity": identity,
                "Factor": factor,
                "β": _fmt_beta(beta),
                "t-stat": _fmt_tstat(tval),
                "p-value": _fmt_pval(pval),
                "R²": _fmt_r2(r2),
                "N": str(nobs),
            }
        )

    section1 = pd.DataFrame(
        single_rows,
        columns=["Identity", "Factor", "β", "t-stat", "p-value", "R²", "N"],
    )

    # ---- Five-factor joint ----
    Z = panel[list(_JOINT_BUYER_RATIO_REGRESSORS)]
    joint_res = _fit_hac_ols(y, Z)

    print("\n--- Five-Factor Joint Regression ---", flush=True)
    jhdr = f"{'Factor':<22} {'β':>10} {'SE':>10} {'t':>8} {'p':>8}"
    print(jhdr)
    print("-" * len(jhdr))

    joint_rows: list[dict[str, str]] = []
    for name in joint_res.params.index:
        disp = "Intercept" if str(name) == "const" else str(name)
        beta = float(joint_res.params[name])
        se = float(joint_res.bse[name])
        tval = float(joint_res.tvalues[name])
        pval = float(joint_res.pvalues[name])
        print(
            f"{disp:<22} {beta:10.4f} {se:10.4f} {tval:8.2f} {pval:8.4f}",
            flush=True,
        )
        joint_rows.append(
            {
                "Factor": disp,
                "β": _fmt_beta(beta),
                "t-stat": _fmt_tstat(tval),
                "p-value": _fmt_pval(pval),
            }
        )

    f_p = float(joint_res.f_pvalue) if joint_res.f_pvalue is not None else float("nan")
    dash = ""
    joint_rows.append(
        {"Factor": _JOINT_FIT_SEPARATOR, "β": dash, "t-stat": dash, "p-value": dash}
    )
    joint_rows.extend(
        [
            {
                "Factor": "N",
                "β": str(int(joint_res.nobs)),
                "t-stat": dash,
                "p-value": dash,
            },
            {
                "Factor": "R²",
                "β": _fmt_r2(float(joint_res.rsquared)),
                "t-stat": dash,
                "p-value": dash,
            },
            {
                "Factor": "Adj R²",
                "β": _fmt_r2(float(joint_res.rsquared_adj)),
                "t-stat": dash,
                "p-value": dash,
            },
            {
                "Factor": "F p-value",
                "β": _fmt_pval(f_p) if np.isfinite(f_p) else "—",
                "t-stat": dash,
                "p-value": dash,
            },
        ]
    )

    print(f"\n{_JOINT_FIT_SEPARATOR}", flush=True)
    print(f"  N         {int(joint_res.nobs)}", flush=True)
    print(f"  R²        {_fmt_r2(float(joint_res.rsquared))}", flush=True)
    print(f"  Adj R²    {_fmt_r2(float(joint_res.rsquared_adj))}", flush=True)
    print(
        f"  F p-value {_fmt_pval(f_p) if np.isfinite(f_p) else '—'}",
        flush=True,
    )

    section2 = pd.DataFrame(joint_rows, columns=["Factor", "β", "t-stat", "p-value"])

    section3 = _compute_joint_regressor_vif(joint_res)
    print("\n--- Variance Inflation Factors (VIF) ---", flush=True)
    vhdr = f"{'Factor':<22} {'VIF':>8}  Flag"
    print(vhdr)
    print("-" * len(vhdr))
    for _, vrow in section3.iterrows():
        print(
            f"{vrow['Factor']:<22} {vrow['VIF']:>8}  {vrow['Flag']}",
            flush=True,
        )

    html_path = out / "factor_model_summary.html"
    csv_path = out / "factor_model_summary.csv"
    _save_factor_summary_html(
        section1,
        section2,
        section3,
        _FACTOR_SUMMARY_TITLE,
        html_path,
    )

    with csv_path.open("w", encoding="utf-8") as fh:
        fh.write("Single-Factor Regressions\n")
        section1.to_csv(fh, index=False)
        fh.write("\nFive-Factor Joint Regression\n")
        section2.to_csv(fh, index=False)
        fh.write("\nVariance Inflation Factors (VIF)\n")
        section3.to_csv(fh, index=False)

    logger.info("Wrote factor model summary HTML: %s", html_path)
    logger.info("Wrote factor model summary CSV: %s", csv_path)
    print(f"\nSaved: {html_path.resolve()}", flush=True)
    print(f"Saved: {csv_path.resolve()}", flush=True)

    return {
        "panel": panel,
        "single_results": single_results,
        "joint_results": joint_res,
        "section1_table": section1,
        "section2_table": section2,
        "section3_table": section3,
        "vif": section3,
        "paths": {"html": html_path, "csv": csv_path},
    }


def run_five_factor_ols(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Joint OLS of ``gold_log_return`` on five cross-identity factors (HAC SE, lag 4).

    Loads and aligns precomputed series from :class:`~data.data_manager.DataManager`
    and :func:`~analysis.reserve_asset.load_global_direction_monthly`. Does not
    refetch raw data.

    Args:
        output_dir: Directory for ``five_factor_ols`` outputs. Default:
            ``outputs/charts/joint_regression``.

    Returns:
        Dict with ``results`` (``OLSResults``), ``panel`` (regression DataFrame),
        ``vif`` (DataFrame), and ``paths``.
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)

    p = _prepare_five_factor_inputs()
    work = _build_merged_panel(p, dropna=True)
    if len(work) < 20:
        raise ValueError(f"Insufficient rows after inner join and dropna: N={len(work)}")

    t0 = work.index.min()
    t1 = work.index.max()
    period_str = f"{t0.strftime('%Y-%m-%d')} to {t1.strftime('%Y-%m-%d')}"
    print("\n" + "=" * 72)
    print("Five-factor OLS (HAC / Newey–West, maxlags=4)")
    print("=" * 72)
    print(
        f"Sample (after inner join + dropna): {period_str}  |  N = {len(work)}",
        flush=True,
    )
    print()

    y = work["gold_log_return"]
    Z = work[list(_REGRESSORS)].astype(float)
    X = sm.add_constant(Z, prepend=True, has_constant="add")

    model = sm.OLS(y, X)
    results = model.fit(cov_type="HAC", cov_kwds={"maxlags": 4})

    print(results.summary())
    print()

    exog = np.asarray(results.model.exog, dtype=float)
    exog_names = list(results.model.exog_names)
    kc = int(getattr(results.model, "k_constant", 0) or 0)
    start = kc  # skip explicit intercept for VIF
    vif_vals = [
        float(variance_inflation_factor(exog, i))
        for i in range(start, exog.shape[1])
    ]
    vif_df = pd.DataFrame(
        {"Variable": exog_names[start:], "VIF": vif_vals},
    )
    print("Variance inflation factors (5 regressors, non-robust design):")
    print(vif_df.to_string(index=False))
    print()

    print("global_direction — value_counts (merged sample):")
    print(work["global_direction"].value_counts().sort_index().to_string(), flush=True)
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
    note_rows: list[dict[str, str]] = [
        {
            "Variable": "Note",
            "Coefficient": (
                "Note: global_direction is a regime-level indicator (+1 when >50% of "
                "162 central banks are net buyers in month t, -1 when <50%, 0 at "
                "the threshold)."
            ),
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
        {
            "Variable": "",
            "Coefficient": (
                "Its coefficient reflects the average return differential between "
                "central-bank-net-buying regimes and net-selling regimes, not a "
                "monthly predictive signal."
            ),
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
        {
            "Variable": "",
            "Coefficient": (
                "See outputs/charts/reserve_asset/global_direction_three_versions.html "
                "for the three-specification comparison that establishes this "
                "interpretation."
            ),
            "Std Error (HAC)": dash,
            "t-stat": dash,
            "p-value": dash,
            "95% CI Lower": dash,
            "95% CI Upper": dash,
            "Significant?": dash,
        },
    ]
    display_df = pd.DataFrame(
        table_rows + footer + note_rows,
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

    stem = out / "five_factor_ols"
    table_title = (
        "Five-Factor OLS: gold_log_return ~ tips_change + global_direction + "
        "dxy_log_return + etf_flow_zscore + em_aaa_spread_change (HAC SE)"
    )
    th = min(1200, 80 + 28 * len(display_df))
    _save_styled_plotly_table(display_df, table_title, stem, height=th)

    csv_path = out / "five_factor_ols.csv"
    display_df.to_csv(csv_path, index=False)
    logger.info("Wrote joint regression table: %s", stem.with_suffix(".html"))
    logger.info("Wrote CSV: %s", csv_path)

    return {
        "results": results,
        "panel": work,
        "vif": vif_df,
        "paths": {"html": stem.with_suffix(".html"), "csv": csv_path},
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_single_and_multi_factor_summary()
