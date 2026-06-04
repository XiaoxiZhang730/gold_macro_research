"""Gold as monetary asset: yield decomposition, stationarity, and OLS models."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from plotly.subplots import make_subplots
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

from .commodity import (
    run_cb_demand_level_regression,
    run_dxy_etf_regression,
    run_etf_demand_regression,
    run_stationarity_tests,
    run_supply_demand_level_regression,
    run_supply_demand_regression,
)
from .tail_risk import run_tail_risk_regressions

OUTPUT_DIR = str(config.CHART_OUTPUT_DIR / "monetary_asset")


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


def _save_styled_plotly_table(
    table_df: pd.DataFrame,
    title: str,
    base_path: str | Path,
    max_height: int = 20000,
    height: int | None = None,
    column_align: list[str] | None = None,
    write_png: bool = True,
) -> None:
    """Write a Plotly ``Table`` as HTML + PNG (same styling as regression summary).

    If ``height`` is ``None``, height is ``max(600, n_rows * 22 + 100)`` (clipped
    to ``max_height``) so long tables are not squashed into a short viewport, which
    would truncate or hide rows. Pass ``height`` explicitly to override.

    Args:
        max_height: Upper bound for auto height (default 20000px; raise for longer).
        column_align: Optional alignment per column (``\"left\"``, ``\"center\"``,
            ``\"right\"``). Length must match ``table_df.shape[1]``.
        write_png: If False, only ``.html`` is written (e.g. very tall tables).
    """
    base = Path(base_path)
    if base.suffix.lower() in {".html", ".png", ".csv"}:
        base = base.with_suffix("")
    _ensure_output_dir(base.parent)
    nrows = len(table_df)
    if height is None:
        height = max(600, nrows * 22 + 100)
        height = min(max_height, height)
    ncols = len(table_df.columns)
    if column_align is not None and len(column_align) != ncols:
        raise ValueError(
            f"column_align length {len(column_align)} != number of columns {ncols}"
        )
    cell_align = column_align if column_align is not None else ["left"] * ncols
    header_align = cell_align
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=list(table_df.columns),
                    fill_color="#f0f0f0",
                    align=header_align,
                    font=dict(size=12, family="Open Sans, sans-serif"),
                ),
                cells=dict(
                    values=[table_df[c].tolist() for c in table_df.columns],
                    align=cell_align,
                    font=dict(size=11, family="Open Sans, sans-serif"),
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
        height=height,
        autosize=True,
    )
    html_path = base.with_suffix(".html")
    fig.write_html(
        str(html_path),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    if write_png:
        fig.write_image(
            str(html_path.with_suffix(".png")),
            width=1200,
            height=height,
            scale=2,
        )


def sanity_check_yield_decomposition(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify Δ(real yield) + Δ(breakeven) ≈ Δ(nominal yield).

    Computes ``decomposition_error = nominal_yield_change - (tips_change + breakeven_change)``.

    If ``output_dir`` is set, saves ``sanity_check.html`` / ``.png`` (Plotly Table).
    """
    required = {"nominal_yield_change", "tips_change", "breakeven_change"}
    if required - set(df.columns):
        raise ValueError(f"Missing columns for sanity check: {required - set(df.columns)}")

    sub = df[list(required)].dropna()
    if sub.empty:
        raise ValueError("No overlapping rows for yield decomposition.")

    lhs = sub["nominal_yield_change"].astype(float)
    rhs = sub["tips_change"].astype(float) + sub["breakeven_change"].astype(float)
    decomposition_error = lhs - rhs

    mean_err = float(decomposition_error.mean())
    max_abs_err = float(decomposition_error.abs().max())
    corr_lhs_rhs, _ = stats.pearsonr(lhs, rhs)

    print("\n=== Sanity check: nominal ≈ real + breakeven (changes) ===")
    print(f"  N observations: {len(sub)}")
    print(f"  Mean decomposition error: {mean_err:.6f}")
    print(f"  Max |error|: {max_abs_err:.6f}")
    print(f"  Corr(nominal_change, tips_change + breakeven_change): {corr_lhs_rhs:.6f}")
    if abs(mean_err) < 0.01:
        print("  PASS (|mean error| < 0.01)\n")
        status = "PASS"
    else:
        print("  WARNING (|mean error| >= 0.01)\n")
        status = "WARNING"

    out: dict[str, Any] = {
        "n_obs": int(len(sub)),
        "mean_error": mean_err,
        "max_abs_error": max_abs_err,
        "corr_lhs_rhs": float(corr_lhs_rhs),
        "status": status,
        "decomposition_error": decomposition_error,
    }

    if output_dir is not None:
        od = _ensure_output_dir(output_dir)
        sanity_df = pd.DataFrame(
            [
                {"Metric": "Mean error", "Value": f"{mean_err:.6f}"},
                {"Metric": "Max absolute error", "Value": f"{max_abs_err:.6f}"},
                {
                    "Metric": "Correlation (nominal vs tips + breakeven)",
                    "Value": f"{corr_lhs_rhs:.6f}",
                },
                {"Metric": "Assessment", "Value": status},
            ]
        )
        _save_styled_plotly_table(
            sanity_df,
            "Yield decomposition sanity check",
            od / "sanity_check",
        )

    return out


def run_pretests(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """ADF on key series; Pearson corr and VIF for tips_change vs breakeven_change.

    If ``output_dir`` is set, saves ``adf_tests`` and ``multicollinearity`` HTML/PNG tables.
    """
    results: dict[str, Any] = {"adf": {}, "correlation": None, "vif": {}, "multicollinearity_ok": None}

    for name in ("gold_log_return", "tips_change", "breakeven_change"):
        if name not in df.columns:
            print(f"  [SKIP] {name} not in dataframe")
            continue
        s = df[name].dropna().astype(float)
        if len(s) < 10:
            print(f"  [SKIP] {name}: insufficient observations")
            continue
        adf_stat, pval, _, _, crit, _ = adfuller(s, autolag="AIC")
        stationary_5pct = pval < 0.05
        results["adf"][name] = {
            "adf_statistic": float(adf_stat),
            "p_value": float(pval),
            "stationary_5pct": stationary_5pct,
        }

    print("\n=== Augmented Dickey–Fuller (5% stationary if p < 0.05) ===")
    print(f"{'Series':<22} {'ADF':>12} {'p-value':>12} {'Stationary@5%':>15}")
    print("-" * 65)
    for name, row in results["adf"].items():
        print(
            f"{name:<22} {row['adf_statistic']:12.4f} {row['p_value']:12.6f} "
            f"{'Yes' if row['stationary_5pct'] else 'No':>15}"
        )

    pair = df[["tips_change", "breakeven_change"]].dropna()
    if len(pair) >= 3:
        r_pearson, p_pearson = stats.pearsonr(
            pair["tips_change"].astype(float),
            pair["breakeven_change"].astype(float),
        )
        results["correlation"] = {
            "pearson_r": float(r_pearson),
            "p_value": float(p_pearson),
        }
        Xc = sm.add_constant(pair.astype(float))
        vifs: list[float] = []
        for i in range(1, Xc.shape[1]):
            vifs.append(float(variance_inflation_factor(Xc.values, i)))
        results["vif"] = {"tips_change": vifs[0], "breakeven_change": vifs[1]}
        max_vif = max(vifs)
        results["multicollinearity_ok"] = max_vif < 5
        mc = "Multicollinearity OK" if results["multicollinearity_ok"] else "WARNING"
        print("\n=== Correlation & VIF (tips_change vs breakeven_change) ===")
        print(f"  Pearson r: {r_pearson:.4f} (p = {p_pearson:.4g})")
        print(f"  VIF tips_change:      {vifs[0]:.3f}")
        print(f"  VIF breakeven_change: {vifs[1]:.3f}")
        print(f"  {mc} (VIF < 5)\n")
    else:
        print("\n[SKIP] Correlation/VIF: insufficient paired data\n")

    if output_dir is not None:
        od = _ensure_output_dir(output_dir)

        adf_rows: list[dict[str, str]] = []
        for name in ("gold_log_return", "tips_change", "breakeven_change"):
            if name in results["adf"]:
                row = results["adf"][name]
                adf_rows.append(
                    {
                        "Variable": name,
                        "ADF Statistic": f"{row['adf_statistic']:.6f}",
                        "p-value": f"{row['p_value']:.6f}",
                        "Stationary (5%)": "Yes" if row["stationary_5pct"] else "No",
                    }
                )
            else:
                adf_rows.append(
                    {
                        "Variable": name,
                        "ADF Statistic": "—",
                        "p-value": "—",
                        "Stationary (5%)": "—",
                    }
                )
        adf_df = pd.DataFrame(adf_rows)
        _save_styled_plotly_table(
            adf_df,
            "Augmented Dickey–Fuller tests",
            od / "adf_tests",
        )

        mc_rows: list[dict[str, str]] = []
        if results["correlation"] is not None and results["vif"]:
            r_ = results["correlation"]["pearson_r"]
            p_ = results["correlation"]["p_value"]
            v_tips = results["vif"]["tips_change"]
            v_be = results["vif"]["breakeven_change"]
            mc_rows.append(
                {
                    "Test": "Pearson correlation",
                    "Value": f"{r_:.6f}",
                    "Assessment": f"p = {p_:.4g}",
                }
            )
            mc_rows.append(
                {
                    "Test": "VIF (tips_change)",
                    "Value": f"{v_tips:.3f}",
                    "Assessment": "OK" if v_tips < 5 else "WARNING",
                }
            )
            mc_rows.append(
                {
                    "Test": "VIF (breakeven_change)",
                    "Value": f"{v_be:.3f}",
                    "Assessment": "OK" if v_be < 5 else "WARNING",
                }
            )
        else:
            mc_rows.append(
                {
                    "Test": "Pearson / VIF",
                    "Value": "—",
                    "Assessment": "Insufficient paired data",
                }
            )
        mc_df = pd.DataFrame(mc_rows)
        _save_styled_plotly_table(
            mc_df,
            "Multicollinearity (tips_change vs breakeven_change)",
            od / "multicollinearity",
        )

    return results


def _extract_model_stats(res: Any) -> dict[str, Any]:
    """Flatten key OLS results for storage and tables."""
    params = res.params
    bse = res.bse
    tvals = res.tvalues
    pvals = res.pvalues
    coef_rows: dict[str, dict[str, float]] = {}
    for name in params.index:
        coef_rows[str(name)] = {
            "estimate": float(params[name]),
            "std_err": float(bse[name]),
            "t_stat": float(tvals[name]),
            "p_value": float(pvals[name]),
        }
    return {
        "coefficients": coef_rows,
        "rsquared": float(res.rsquared),
        "rsquared_adj": float(res.rsquared_adj),
        "fvalue": float(res.fvalue) if res.fvalue is not None and np.isfinite(res.fvalue) else None,
        "f_pvalue": float(res.f_pvalue) if res.f_pvalue is not None and np.isfinite(res.f_pvalue) else None,
        "durbin_watson": float(durbin_watson(res.resid)),
        "nobs": int(res.nobs),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "result": res,
    }


def run_monetary_asset_regressions(df: pd.DataFrame) -> dict[str, Any]:
    """Estimate three OLS models for gold_log_return; nested F-tests and ΔR²."""
    cols = ["gold_log_return", "tips_change", "breakeven_change"]
    if not set(cols).issubset(df.columns):
        raise ValueError(f"DataFrame must contain {cols}")

    data = df[cols].dropna()
    if len(data) < 20:
        raise ValueError("Insufficient observations for regression.")

    y = data["gold_log_return"].astype(float)
    tc = data["tips_change"].astype(float)
    bc = data["breakeven_change"].astype(float)

    X1 = sm.add_constant(tc, has_constant="add")
    m1 = sm.OLS(y, X1)
    res1 = m1.fit()

    X2 = sm.add_constant(pd.DataFrame({"tips_change": tc, "breakeven_change": bc}))
    m2 = sm.OLS(y, X2)
    res2 = m2.fit()

    inter = tc * bc
    X3 = sm.add_constant(
        pd.DataFrame(
            {
                "tips_change": tc,
                "breakeven_change": bc,
                "tips_x_breakeven": inter,
            }
        )
    )
    m3 = sm.OLS(y, X3)
    res3 = m3.fit()

    out: dict[str, Any] = {
        "model1": _extract_model_stats(res1),
        "model2": _extract_model_stats(res2),
        "model3": _extract_model_stats(res3),
        "delta_r2_1_to_2": float(res2.rsquared - res1.rsquared),
        "delta_r2_2_to_3": float(res3.rsquared - res2.rsquared),
    }

    # Nested F-tests: unrestricted.compare_f_test(restricted)
    f_12 = res2.compare_f_test(res1)
    f_23 = res3.compare_f_test(res2)
    out["f_test_nested_1_vs_2"] = {
        "f_statistic": float(f_12[0]),
        "p_value": float(f_12[1]),
        "df_num": float(f_12[2]),
    }
    out["f_test_nested_2_vs_3"] = {
        "f_statistic": float(f_23[0]),
        "p_value": float(f_23[1]),
        "df_num": float(f_23[2]),
    }

    print("\n=== Model 1: gold_log_return ~ tips_change ===\n")
    print(res1.summary())
    print("\n=== Model 2: + breakeven_change ===\n")
    print(res2.summary())
    print("\n=== Model 3: + interaction ===\n")
    print(res3.summary())
    print(f"\nΔR² (Model 1 → 2): {out['delta_r2_1_to_2']:.6f}")
    print(f"ΔR² (Model 2 → 3): {out['delta_r2_2_to_3']:.6f}")
    print(
        f"Nested F-test (2 vs 1): F={f_12[0]:.4f}, p={f_12[1]:.4g}"
    )
    print(
        f"Nested F-test (3 vs 2): F={f_23[0]:.4f}, p={f_23[1]:.4g}\n"
    )

    return out


def _fmt_cell(v: Any, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "—"
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(v)
    return f"{float(v):.{nd}f}"


# Single-factor extended analysis (macro factors vs gold_log_return)
SINGLE_FACTOR_COLUMNS: tuple[str, ...] = (
    "tips_change",
    "fed_funds_change",
    "m2_growth",
    "breakeven_change",
)

SINGLE_FACTOR_LABELS: dict[str, str] = {
    "tips_change": "tips_change (Δ real yield)",
    "fed_funds_change": "fed_funds_change (Δ fed funds rate)",
    "m2_growth": "m2_growth (M2 log growth)",
    "breakeven_change": "breakeven_change (Δ breakeven inflation)",
}


def run_single_factor_regressions(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """Run univariate OLS for each factor against ``gold_log_return``.

    For each factor: ``gold_log_return = α + β × factor + ε``.

    Factors (when present in ``df``): ``tips_change``, ``fed_funds_change``,
    ``m2_growth``, ``breakeven_change``.

    Records factor label, β, t-stat, p-value, R², N, and 5% significance.
    Returns a table sorted by R² descending (includes ``factor_col`` with the column name).
    Prints the table; if ``save_path`` is set, writes CSV and Plotly Table HTML/PNG.

    Args:
        df: Monthly panel with ``gold_log_return`` and factor columns.
        save_path: Optional stem path (no extension) for CSV/HTML/PNG outputs.

    Returns:
        DataFrame with one row per estimated factor, sorted by ``R²`` descending.
    """
    if "gold_log_return" not in df.columns:
        raise ValueError("DataFrame must contain gold_log_return")

    rows: list[dict[str, Any]] = []
    for col in SINGLE_FACTOR_COLUMNS:
        if col not in df.columns:
            print(f"  [SKIP] Single-factor: {col} not in dataframe")
            continue
        sub = df[["gold_log_return", col]].dropna()
        if len(sub) < 10:
            print(f"  [SKIP] Single-factor {col}: insufficient observations ({len(sub)})")
            continue
        y = sub["gold_log_return"].astype(float)
        x = sub[col].astype(float)
        if float(x.std(ddof=1)) == 0.0:
            print(f"  [SKIP] Single-factor {col}: zero variance")
            continue
        X = sm.add_constant(x, has_constant="add")
        res = sm.OLS(y, X).fit()
        beta = float(res.params[col])
        t_stat = float(res.tvalues[col])
        p_val = float(res.pvalues[col])
        r_sq = float(res.rsquared)
        n_obs = int(res.nobs)
        sig = "Yes" if p_val < 0.05 else "No"
        rows.append(
            {
                "Factor": SINGLE_FACTOR_LABELS.get(col, col),
                "factor_col": col,
                "β": beta,
                "t-stat": t_stat,
                "p-value": p_val,
                "R²": r_sq,
                "N": n_obs,
                "Significant (5%)": sig,
            }
        )

    if not rows:
        empty = pd.DataFrame(
            columns=[
                "Factor",
                "β",
                "t-stat",
                "p-value",
                "R²",
                "N",
                "Significant (5%)",
            ]
        )
        print("\n=== Single-factor regressions (gold_log_return ~ factor) ===\n  No models estimated.\n")
        return empty

    out_df = pd.DataFrame(rows)
    out_df = out_df.sort_values("R²", ascending=False).reset_index(drop=True)

    display_df = out_df[
        ["Factor", "β", "t-stat", "p-value", "R²", "N", "Significant (5%)"]
    ].copy()
    display_df["β"] = display_df["β"].map(lambda v: _fmt_cell(v, 4))
    display_df["t-stat"] = display_df["t-stat"].map(lambda v: _fmt_cell(v, 4))
    display_df["p-value"] = display_df["p-value"].map(lambda v: _fmt_cell(v, 6))
    display_df["R²"] = display_df["R²"].map(lambda v: _fmt_cell(v, 4))
    display_df["N"] = display_df["N"].astype(int)

    print("\n=== Single-factor regressions (gold_log_return ~ factor), sorted by R² ===")
    print(display_df.to_string(index=False))
    print()

    if save_path is not None:
        base = Path(save_path)
        if base.suffix.lower() in {".html", ".png", ".csv"}:
            base = base.with_suffix("")
        _ensure_output_dir(base.parent)
        display_df.to_csv(base.with_suffix(".csv"), index=False)
        table_height = max(400, 100 + len(display_df) * 60)
        _save_styled_plotly_table(
            display_df,
            "Single-factor regressions (gold_log_return ~ factor)",
            base,
            height=table_height,
        )

    return out_df


def run_level_regression(
    df: pd.DataFrame,
    save_path: str | Path,
) -> dict[str, Any]:
    """OLS regression of ln(gold price) on real yield level (not change).

    Model: ``ln(gold_price) = α + β × tips_10y + ε``

    Pre-tests:

    - ADF on ``tips_10y`` (level) — often non-stationary
    - ADF on ``ln_gold`` (level) — often non-stationary
    - Pearson correlation between ``tips_10y`` and ``ln_gold``

    Regression output includes β, t-stat, p-value, R², Adj R², N, and Durbin–Watson.

    Args:
        df: Monthly panel with ``gold_price`` and ``tips_10y``.
        save_path: Output directory; writes ``pretests`` and ``regression`` table stems
            (HTML + PNG) via :func:`_save_styled_plotly_table`.

    Returns:
        Dict with ``model`` (``statsmodels`` OLS results), ``adf_gold``, ``adf_tips``
        (full ``adfuller`` tuples), and ``pearson`` (``r`` and ``p_value``).
    """
    required = {"gold_price", "tips_10y"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise ValueError(f"run_level_regression: missing columns {missing}")

    work = df.copy()
    work["ln_gold"] = np.log(work["gold_price"].astype(float))
    work = work[["ln_gold", "tips_10y"]].dropna()
    if len(work) < 10:
        raise ValueError(
            f"run_level_regression: insufficient overlapping observations ({len(work)} < 10)"
        )

    adf_gold = adfuller(work["ln_gold"].astype(float), autolag="AIC")
    adf_tips = adfuller(work["tips_10y"].astype(float), autolag="AIC")

    corr, p_corr = stats.pearsonr(
        work["tips_10y"].astype(float),
        work["ln_gold"].astype(float),
    )

    y = work["ln_gold"].astype(float)
    X = sm.add_constant(work["tips_10y"].astype(float))
    res = sm.OLS(y, X).fit()

    print("\n=== OLS: ln(gold) ~ tips_10y (level) ===")
    print(res.summary())

    print("\n=== Level regression pretests (ADF on levels, Pearson) ===")
    print(
        f"  ADF ln_gold:   stat={adf_gold[0]:.4f}, p={adf_gold[1]:.6f}  "
        f"({'stationary' if adf_gold[1] < 0.05 else 'non-stationary'} @ 5%)"
    )
    print(
        f"  ADF tips_10y: stat={adf_tips[0]:.4f}, p={adf_tips[1]:.6f}  "
        f"({'stationary' if adf_tips[1] < 0.05 else 'non-stationary'} @ 5%)"
    )
    print(f"  Pearson (tips_10y, ln_gold): r={corr:.6f}, p={p_corr:.6g}\n")

    out = _ensure_output_dir(save_path)

    # Save pretest table
    pretest_rows = [
        {
            "Variable": "ln(gold_price)",
            "ADF Statistic": round(adf_gold[0], 4),
            "ADF p-value": round(adf_gold[1], 6),
            "Stationary?": "Yes" if adf_gold[1] < 0.05 else "No",
        },
        {
            "Variable": "tips_10y",
            "ADF Statistic": round(adf_tips[0], 4),
            "ADF p-value": round(adf_tips[1], 6),
            "Stationary?": "Yes" if adf_tips[1] < 0.05 else "No",
        },
    ]
    pretest_df = pd.DataFrame(pretest_rows)
    _save_styled_plotly_table(
        pretest_df,
        "Level Regression Pre-tests (ADF on levels)",
        out / "pretests",
    )

    # Save regression summary table
    dw = durbin_watson(res.resid)
    reg_rows = [
        {
            "": "const",
            "coef": round(res.params["const"], 4),
            "std err": round(res.bse["const"], 4),
            "t-stat": round(res.tvalues["const"], 4),
            "p-value": round(res.pvalues["const"], 6),
        },
        {
            "": "tips_10y",
            "coef": round(res.params["tips_10y"], 4),
            "std err": round(res.bse["tips_10y"], 4),
            "t-stat": round(res.tvalues["tips_10y"], 4),
            "p-value": round(res.pvalues["tips_10y"], 6),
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
    _save_styled_plotly_table(
        reg_df,
        "OLS: ln(gold_price) ~ tips_10y (level)",
        out / "regression",
    )

    return {
        "model": res,
        "adf_gold": adf_gold,
        "adf_tips": adf_tips,
        "pearson": {"r": float(corr), "p_value": float(p_corr)},
    }


def run_dxy_regression(
    df: pd.DataFrame,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """OLS of gold on DXY: return–return and level–level; ADF + Pearson pretests.

    **Model A (return):** ``gold_log_return = α + β × dxy_log_return + ε``

    **Model B (level):** ``ln(gold_price) = α + β × ln(dxy) + ε``

    For each model: ADF on both regressors (return model: both log returns; level model:
    both log levels), Pearson correlation and p-value on the overlapping sample, then
    OLS with β, t-stat, p-value, R², Adj R², N, and Durbin–Watson.

    Args:
        df: Monthly panel with ``gold_price``, ``gold_log_return``, ``dxy``,
            ``dxy_log_return``.
        output_dir: Directory for ``pretests``, ``regression_return``, ``regression_level``
            table stems (HTML + PNG). Default: ``monetary_asset/dxy_regression`` under
            :data:`config.CHART_OUTPUT_DIR`.

    Returns:
        Dict with keys ``model_return``, ``model_level`` (``statsmodels`` results or
        ``None`` if insufficient data), ``adf_return``, ``adf_level``, ``pearson_return``,
        ``pearson_level``. Missing columns yield empty dict and a printed skip message.
    """
    out = _ensure_output_dir(
        output_dir or (Path(OUTPUT_DIR) / "dxy_regression")
    )

    need = {"gold_price", "gold_log_return", "dxy", "dxy_log_return"}
    if not need.issubset(df.columns):
        missing = need - set(df.columns)
        print(
            f"\n=== DXY regression: skipped (missing columns: {sorted(missing)}) ===\n"
        )
        return {}

    # --- Model A (returns)
    sub_ret = df[["gold_log_return", "dxy_log_return"]].dropna().astype(float)
    if len(sub_ret) < 10:
        print(
            f"\n=== DXY return regression: skipped (N={len(sub_ret)} < 10) ===\n"
        )
        adf_glr = adf_dxy_lr = pr_ret = res_a = None
    else:
        adf_glr = adfuller(sub_ret["gold_log_return"], autolag="AIC")
        adf_dxy_lr = adfuller(sub_ret["dxy_log_return"], autolag="AIC")
        pr_ret = stats.pearsonr(
            sub_ret["gold_log_return"].values,
            sub_ret["dxy_log_return"].values,
        )
        y_a = sub_ret["gold_log_return"]
        X_a = sm.add_constant(sub_ret["dxy_log_return"])
        res_a = sm.OLS(y_a, X_a).fit()
        print("\n=== Model A: gold_log_return ~ dxy_log_return ===\n")
        print(res_a.summary())

    # --- Model B (levels)
    sub_lv = df[["gold_price", "dxy"]].dropna().astype(float)
    sub_lv = sub_lv[(sub_lv["gold_price"] > 0) & (sub_lv["dxy"] > 0)]
    if len(sub_lv) < 10:
        print(f"\n=== DXY level regression: skipped (N={len(sub_lv)} < 10) ===\n")
        adf_ln_g = adf_ln_d = pr_lv = res_b = None
    else:
        sub_lv = sub_lv.copy()
        sub_lv["ln_gold"] = np.log(sub_lv["gold_price"])
        sub_lv["ln_dxy"] = np.log(sub_lv["dxy"])
        adf_ln_g = adfuller(sub_lv["ln_gold"], autolag="AIC")
        adf_ln_d = adfuller(sub_lv["ln_dxy"], autolag="AIC")
        pr_lv = stats.pearsonr(sub_lv["ln_gold"].values, sub_lv["ln_dxy"].values)
        y_b = sub_lv["ln_gold"]
        X_b = sm.add_constant(sub_lv["ln_dxy"])
        res_b = sm.OLS(y_b, X_b).fit()
        print("\n=== Model B: ln(gold_price) ~ ln(dxy) ===\n")
        print(res_b.summary())

    # --- Pretests table (ADF + Pearson for both models)
    pretest_rows: list[dict[str, str]] = []

    def _adf_cells(
        label: str,
        adf_t: tuple[Any, ...] | None,
    ) -> dict[str, str]:
        if adf_t is None:
            return {
                "Model": label,
                "Pretest": "ADF",
                "Variable": "—",
                "ADF statistic": "—",
                "ADF p-value": "—",
                "Stationary @ 5%": "—",
                "Pearson r": "—",
                "Pearson p-value": "—",
            }
        stat, pval = float(adf_t[0]), float(adf_t[1])
        return {
            "Model": label,
            "Pretest": "ADF",
            "Variable": "(see row)",
            "ADF statistic": f"{stat:.4f}",
            "ADF p-value": f"{pval:.6f}",
            "Stationary @ 5%": "Yes" if pval < 0.05 else "No",
            "Pearson r": "—",
            "Pearson p-value": "—",
        }

    if adf_glr is not None:
        r0 = _adf_cells("A (return)", adf_glr)
        r0["Variable"] = "gold_log_return"
        pretest_rows.append(r0)
        r1 = _adf_cells("A (return)", adf_dxy_lr)
        r1["Variable"] = "dxy_log_return"
        pretest_rows.append(r1)
        r2 = {
            "Model": "A (return)",
            "Pretest": "Pearson",
            "Variable": "gold_log_return vs dxy_log_return",
            "ADF statistic": "—",
            "ADF p-value": "—",
            "Stationary @ 5%": "—",
            "Pearson r": f"{pr_ret[0]:.6f}",
            "Pearson p-value": f"{pr_ret[1]:.6g}",
        }
        pretest_rows.append(r2)
    else:
        pretest_rows.append(
            {
                "Model": "A (return)",
                "Pretest": "—",
                "Variable": "insufficient overlap",
                "ADF statistic": "—",
                "ADF p-value": "—",
                "Stationary @ 5%": "—",
                "Pearson r": "—",
                "Pearson p-value": "—",
            }
        )

    if adf_ln_g is not None:
        r0 = _adf_cells("B (level)", adf_ln_g)
        r0["Variable"] = "ln(gold_price)"
        pretest_rows.append(r0)
        r1 = _adf_cells("B (level)", adf_ln_d)
        r1["Variable"] = "ln(dxy)"
        pretest_rows.append(r1)
        r2 = {
            "Model": "B (level)",
            "Pretest": "Pearson",
            "Variable": "ln(gold) vs ln(dxy)",
            "ADF statistic": "—",
            "ADF p-value": "—",
            "Stationary @ 5%": "—",
            "Pearson r": f"{pr_lv[0]:.6f}",
            "Pearson p-value": f"{pr_lv[1]:.6g}",
        }
        pretest_rows.append(r2)
    else:
        pretest_rows.append(
            {
                "Model": "B (level)",
                "Pretest": "—",
                "Variable": "insufficient overlap",
                "ADF statistic": "—",
                "ADF p-value": "—",
                "Stationary @ 5%": "—",
                "Pearson r": "—",
                "Pearson p-value": "—",
            }
        )

    pretest_df = pd.DataFrame(pretest_rows)
    _save_styled_plotly_table(
        pretest_df,
        "DXY regressions: ADF and Pearson (Models A & B)",
        out / "pretests",
        height=min(800, 80 + 28 * len(pretest_df)),
    )

    def _regression_table(
        res: Any,
        x_name: str,
        title: str,
        stem: str,
    ) -> None:
        if res is None:
            placeholder = pd.DataFrame(
                [{"": "Status", "coef": "Not estimated (insufficient data)"}]
            )
            _save_styled_plotly_table(placeholder, title, out / stem, height=200)
            return
        dw = durbin_watson(res.resid)
        reg_rows = [
            {
                "": "const",
                "coef": round(res.params["const"], 4),
                "std err": round(res.bse["const"], 4),
                "t-stat": round(res.tvalues["const"], 4),
                "p-value": round(res.pvalues["const"], 6),
            },
            {
                "": x_name,
                "coef": round(res.params[x_name], 4),
                "std err": round(res.bse[x_name], 4),
                "t-stat": round(res.tvalues[x_name], 4),
                "p-value": round(res.pvalues[x_name], 6),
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
        _save_styled_plotly_table(
            reg_df,
            title,
            out / stem,
        )

    _regression_table(
        res_a,
        "dxy_log_return",
        "OLS: gold_log_return ~ dxy_log_return",
        "regression_return",
    )
    _regression_table(
        res_b,
        "ln_dxy",
        "OLS: ln(gold_price) ~ ln(dxy)",
        "regression_level",
    )

    result: dict[str, Any] = {
        "model_return": res_a,
        "model_level": res_b,
        "adf_return": (
            {"gold_log_return": adf_glr, "dxy_log_return": adf_dxy_lr}
            if adf_glr is not None
            else None
        ),
        "adf_level": (
            {"ln_gold": adf_ln_g, "ln_dxy": adf_ln_d}
            if adf_ln_g is not None
            else None
        ),
        "pearson_return": (
            {"r": float(pr_ret[0]), "p_value": float(pr_ret[1])}
            if pr_ret is not None
            else None
        ),
        "pearson_level": (
            {"r": float(pr_lv[0]), "p_value": float(pr_lv[1])}
            if pr_lv is not None
            else None
        ),
    }
    return result


def create_regression_summary_table(
    results: dict[str, Any],
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """Build comparison table for Models 1–3; optional CSV + Plotly Table HTML/PNG.

    The first data row states each model in compact form: ``g`` = gold log return,
    ``Δy`` = Δ(real yield), ``Δbe`` = Δ(breakeven).
    """
    m1 = results["model1"]["coefficients"]
    m2 = results["model2"]["coefficients"]
    m3 = results["model3"]["coefficients"]

    row_specs: list[tuple[str, str, str]] = [
        ("const", "estimate", "const β"),
        ("tips_change", "estimate", "Δ(real yield) β"),
        ("tips_change", "t_stat", "Δ(real yield) t-stat"),
        ("tips_change", "p_value", "Δ(real yield) p-value"),
        ("breakeven_change", "estimate", "Δ(breakeven) β"),
        ("breakeven_change", "t_stat", "Δ(breakeven) t-stat"),
        ("breakeven_change", "p_value", "Δ(breakeven) p-value"),
        ("tips_x_breakeven", "estimate", "Interaction β"),
        ("tips_x_breakeven", "t_stat", "Interaction t-stat"),
        ("tips_x_breakeven", "p_value", "Interaction p-value"),
    ]

    rows: list[dict[str, str]] = []
    for key, st, display in row_specs:
        r1 = "—" if key not in m1 else _fmt_cell(m1[key][st], 6 if st == "p_value" else 4)
        r2 = "—" if key not in m2 else _fmt_cell(m2[key][st], 6 if st == "p_value" else 4)
        r3 = "—" if key not in m3 else _fmt_cell(m3[key][st], 6 if st == "p_value" else 4)
        rows.append({"Metric": display, "Model 1": r1, "Model 2": r2, "Model 3": r3})
    rows.append(
        {
            "Metric": "R²",
            "Model 1": _fmt_cell(results["model1"]["rsquared"]),
            "Model 2": _fmt_cell(results["model2"]["rsquared"]),
            "Model 3": _fmt_cell(results["model3"]["rsquared"]),
        }
    )
    rows.append(
        {
            "Metric": "Adj R²",
            "Model 1": _fmt_cell(results["model1"]["rsquared_adj"]),
            "Model 2": _fmt_cell(results["model2"]["rsquared_adj"]),
            "Model 3": _fmt_cell(results["model3"]["rsquared_adj"]),
        }
    )
    rows.append(
        {
            "Metric": "ΔR²",
            "Model 1": "—",
            "Model 2": _fmt_cell(results["delta_r2_1_to_2"]),
            "Model 3": _fmt_cell(results["delta_r2_2_to_3"]),
        }
    )
    rows.append(
        {
            "Metric": "F-stat",
            "Model 1": _fmt_cell(results["model1"]["fvalue"]),
            "Model 2": _fmt_cell(results["model2"]["fvalue"]),
            "Model 3": _fmt_cell(results["model3"]["fvalue"]),
        }
    )
    rows.append(
        {
            "Metric": "AIC",
            "Model 1": _fmt_cell(results["model1"]["aic"]),
            "Model 2": _fmt_cell(results["model2"]["aic"]),
            "Model 3": _fmt_cell(results["model3"]["aic"]),
        }
    )
    rows.append(
        {
            "Metric": "BIC",
            "Model 1": _fmt_cell(results["model1"]["bic"]),
            "Model 2": _fmt_cell(results["model2"]["bic"]),
            "Model 3": _fmt_cell(results["model3"]["bic"]),
        }
    )
    rows.append(
        {
            "Metric": "N",
            "Model 1": str(results["model1"]["nobs"]),
            "Model 2": str(results["model2"]["nobs"]),
            "Model 3": str(results["model3"]["nobs"]),
        }
    )

    # First row: compact specifications (g, Δy, Δbe) so each model column is identifiable.
    spec_row: dict[str, str] = {
        "Metric": "Specification",
        "Model 1": "g = α + β₁Δy",
        "Model 2": "g = α + β₁Δy + β₂Δbe",
        "Model 3": "g = α + β₁Δy + β₂Δbe + β₃(Δy×Δbe)",
    }
    rows.insert(0, spec_row)

    table_df = pd.DataFrame(rows)

    if save_path is not None:
        base = Path(save_path)
        if base.suffix.lower() == ".html":
            base = base.with_suffix("")
        elif base.suffix.lower() == ".csv":
            base = base.with_suffix("")
        _ensure_output_dir(base.parent)
        csv_path = base.with_suffix(".csv")
        table_df.to_csv(csv_path, index=False)

        _save_styled_plotly_table(
            table_df,
            "Monetary asset regressions: comparison",
            base,
        )

    return table_df


def plot_model_fitted_vs_actual(
    df: pd.DataFrame,
    results: dict[str, Any],
    save_path: Optional[str] = None,
) -> go.Figure:
    """Model 1: actual vs fitted gold_log_return."""
    cols = ["gold_log_return", "tips_change"]
    data = df[cols].dropna()
    res1 = results["model1"]["result"]
    actual = res1.model.endog
    fitted = res1.fittedvalues
    idx = data.index

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=actual,
            name="Actual",
            line=dict(color="#D4AF37", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=fitted,
            name="Fitted",
            line=dict(color="#1f77b4", width=2),
        )
    )
    r2 = results["model1"]["rsquared"]
    adj_r2 = results["model1"]["rsquared_adj"]
    n = results["model1"]["nobs"]
    fig.add_annotation(
        text=(
            "Model 1: gold_ret = α + β₁×Δ(real yield)<br>"
            f"R² = {r2:.4f}, Adj R² = {adj_r2:.4f}, N = {n}"
        ),
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.08,
        showarrow=False,
        font=dict(size=11, color="grey"),
        xanchor="center",
    )
    fig.update_layout(
        title="Monetary Asset Model: Actual vs Fitted Gold Return",
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(title="Gold log return", showgrid=True, gridcolor="lightgray"),
        margin=dict(l=60, r=40, t=110, b=60),
    )
    if save_path is not None:
        _write_plotly_html_png(fig, save_path, height=600)
    return fig


def plot_model_residuals(
    df: pd.DataFrame,
    results: dict[str, Any],
    save_path: Optional[str] = None,
) -> go.Figure:
    """Model 1 residuals over time; shading after 2022-01."""
    cols = ["gold_log_return", "tips_change"]
    data = df[cols].dropna()
    res1 = results["model1"]["result"]
    resid = res1.resid
    idx = data.index

    fig = go.Figure()
    t2022 = pd.Timestamp("2022-01-01", tz="UTC")
    idx_max = pd.Timestamp(idx.max())
    if idx_max.tzinfo is None:
        idx_max = idx_max.tz_localize("UTC")
    else:
        idx_max = idx_max.tz_convert("UTC")
    if idx_max >= t2022:
        fig.add_vrect(
            x0=t2022,
            x1=idx_max,
            fillcolor="rgba(255, 220, 0, 0.2)",
            layer="below",
            line_width=0,
        )

    fig.add_trace(
        go.Scatter(
            x=idx,
            y=resid,
            name="Residual",
            line=dict(color="#333", width=1.5),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.add_annotation(
        text="Residuals from Model 1: gold_ret = α + β₁×Δ(real yield)",
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.08,
        showarrow=False,
        font=dict(size=11, color="grey"),
        xanchor="center",
    )
    fig.update_layout(
        title="Monetary Asset Model: Residuals Over Time",
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        hovermode="x unified",
        xaxis=dict(title="", showgrid=True, gridcolor="lightgray"),
        yaxis=dict(title="Residual", showgrid=True, gridcolor="lightgray"),
        margin=dict(l=60, r=40, t=110, b=60),
    )
    if save_path is not None:
        _write_plotly_html_png(fig, save_path, height=600)
    return fig


_TIPS_TENOR_SPECS: tuple[tuple[str, str], ...] = (
    ("tips_5y_change", "5Y TIPS"),
    ("tips_change", "10Y TIPS"),
    ("tips_30y_change", "30Y TIPS"),
)


def _monetary_asset_table_trace(table_df: pd.DataFrame) -> go.Table:
    """Plotly ``Table`` trace matching :func:`_save_styled_plotly_table` styling."""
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


def run_tips_tenor_analysis(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """ADF + OLS of ``gold_log_return`` on 5Y/10Y/30Y TIPS monthly changes.

    Writes a single HTML file with two stacked tables (ADF + regression).

    Args:
        df: Monthly panel with ``gold_log_return`` and ``tips_5y_change``,
            ``tips_change``, ``tips_30y_change`` when available.
        save_path: Output ``.html`` path; default ``OUTPUT_DIR/tips_tenor_analysis.html``.

    Returns:
        Dict with ``adf`` and ``regression`` summary DataFrames.
    """
    dash = "—"
    out = Path(save_path) if save_path is not None else Path(OUTPUT_DIR) / "tips_tenor_analysis.html"
    if out.suffix.lower() != ".html":
        out = out.with_suffix(".html")
    _ensure_output_dir(out.parent)

    adf_rows: list[dict[str, Any]] = []
    for col, tenor in _TIPS_TENOR_SPECS:
        if col not in df.columns:
            adf_rows.append(
                {
                    "Tenor": tenor,
                    "ADF Statistic": dash,
                    "p-value": dash,
                    "Stationary?": dash,
                    "Lags": dash,
                }
            )
            continue
        s = df[col].dropna()
        if len(s) < 5:
            adf_rows.append(
                {
                    "Tenor": tenor,
                    "ADF Statistic": dash,
                    "p-value": dash,
                    "Stationary?": dash,
                    "Lags": dash,
                }
            )
            continue
        try:
            adf_stat, pval, lags, _, _, _ = adfuller(
                s.astype(float),
                autolag="AIC",
            )
            adf_rows.append(
                {
                    "Tenor": tenor,
                    "ADF Statistic": round(float(adf_stat), 4),
                    "p-value": round(float(pval), 6),
                    "Stationary?": "Yes" if float(pval) < 0.05 else "No",
                    "Lags": int(lags),
                }
            )
        except Exception:
            adf_rows.append(
                {
                    "Tenor": tenor,
                    "ADF Statistic": dash,
                    "p-value": dash,
                    "Stationary?": dash,
                    "Lags": dash,
                }
            )

    adf_df = pd.DataFrame(
        adf_rows,
        columns=["Tenor", "ADF Statistic", "p-value", "Stationary?", "Lags"],
    )

    reg_rows: list[dict[str, Any]] = []
    if "gold_log_return" not in df.columns:
        for _, tenor in _TIPS_TENOR_SPECS:
            reg_rows.append(
                {
                    "Tenor": tenor,
                    "N": dash,
                    "β": dash,
                    "t-stat": dash,
                    "p-value": dash,
                    "R²": dash,
                    "Adj R²": dash,
                    "DW": dash,
                }
            )
    else:
        for col, tenor in _TIPS_TENOR_SPECS:
            if col not in df.columns:
                reg_rows.append(
                    {
                        "Tenor": tenor,
                        "N": dash,
                        "β": dash,
                        "t-stat": dash,
                        "p-value": dash,
                        "R²": dash,
                        "Adj R²": dash,
                        "DW": dash,
                    }
                )
                continue
            panel = df[["gold_log_return", col]].dropna()
            if len(panel) < 10:
                reg_rows.append(
                    {
                        "Tenor": tenor,
                        "N": str(len(panel)),
                        "β": dash,
                        "t-stat": dash,
                        "p-value": dash,
                        "R²": dash,
                        "Adj R²": dash,
                        "DW": dash,
                    }
                )
                continue
            if float(panel[col].astype(float).std(ddof=1) or 0.0) == 0.0:
                reg_rows.append(
                    {
                        "Tenor": tenor,
                        "N": str(len(panel)),
                        "β": dash,
                        "t-stat": dash,
                        "p-value": dash,
                        "R²": dash,
                        "Adj R²": dash,
                        "DW": dash,
                    }
                )
                continue
            y = panel["gold_log_return"].astype(float)
            X = sm.add_constant(panel[col].astype(float))
            res = sm.OLS(y, X).fit()
            dw = float(durbin_watson(res.resid))
            reg_rows.append(
                {
                    "Tenor": tenor,
                    "N": str(int(res.nobs)),
                    "β": _fmt_cell(float(res.params[col]), 6),
                    "t-stat": _fmt_cell(float(res.tvalues[col]), 4),
                    "p-value": _fmt_cell(float(res.pvalues[col]), 6),
                    "R²": _fmt_cell(float(res.rsquared), 4),
                    "Adj R²": _fmt_cell(float(res.rsquared_adj), 4),
                    "DW": _fmt_cell(dw, 4),
                }
            )

    reg_df = pd.DataFrame(
        reg_rows,
        columns=["Tenor", "N", "β", "t-stat", "p-value", "R²", "Adj R²", "DW"],
    )

    title = (
        "TIPS Real Yield Term Structure: Stationarity & Gold Return Regression"
    )
    n1, n2 = len(adf_df), len(reg_df)
    total_h = int(min(900, 140 + 32 * max(n1, 1) + 32 * max(n2, 1) + 120))
    fig = make_subplots(
        rows=2,
        cols=1,
        specs=[[{"type": "table"}], [{"type": "table"}]],
        vertical_spacing=0.12,
    )
    fig.add_trace(_monetary_asset_table_trace(adf_df), row=1, col=1)
    fig.add_trace(_monetary_asset_table_trace(reg_df), row=2, col=1)
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=11),
        margin=dict(l=40, r=40, t=100, b=60),
        height=total_h,
    )
    fig.write_html(str(out))

    print("\n=== TIPS tenor: ADF + gold_log_return ~ ΔTIPS (5Y / 10Y / 30Y) ===\n")
    print(adf_df.to_string(index=False))
    print()
    print(reg_df.to_string(index=False))
    print(f"\nWrote: {out.resolve()}\n")

    return {"adf": adf_df, "regression": reg_df}


def plot_real_yield_change(
    df: Optional[pd.DataFrame] = None,
    save_path: str | Path | None = None,
    width: int = 1200,
    height: int = 700,
) -> go.Figure:
    """Two-panel chart: 10Y TIPS real-yield level and precomputed monthly change.

    Top: ``tips_10y`` (FRED DFII10) as a line. Bottom: ``tips_change`` (first difference
    of the same level in percentage points) — from :meth:`DataManager.load_monthly_dataset`;
    do not recompute. Aligned to the analysis window from 2003-02 through the last month.

    Args:
        df: Monthly panel. If ``None``, loads :meth:`DataManager.load_monthly_dataset`.
        save_path: Path stem (no ext) or path ending in ``.html``; default
            :const:`OUTPUT_DIR` / ``real_yield_change``.
        width: Figure width for PNG export.
        height: Total figure height (default 700px).

    Returns:
        Plotly ``Figure``.

    Raises:
        ValueError: If required columns are missing or there is no data to plot.
    """
    from data.data_manager import DataManager

    if df is None:
        df = DataManager().load_monthly_dataset()
    need = {"tips_10y", "tips_change"}
    if not need.issubset(df.columns):
        raise ValueError(
            f"plot_real_yield_change: missing columns {sorted(need - set(df.columns))}"
        )
    out = Path(
        save_path
        if save_path is not None
        else (Path(OUTPUT_DIR) / "real_yield_change")
    )
    if out.suffix.lower() == ".html":
        out = out.with_suffix("")

    start = pd.Timestamp("2003-02-01")
    if df.index.tz is not None:
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
    sub = df.loc[df.index >= start, ["tips_10y", "tips_change"]].copy()
    sub["tips_10y"] = pd.to_numeric(sub["tips_10y"], errors="coerce")
    sub["tips_change"] = pd.to_numeric(sub["tips_change"], errors="coerce")
    sub = sub.dropna(subset=["tips_10y"])
    if sub.empty:
        raise ValueError("plot_real_yield_change: no rows after 2003-02 filter / NaN level")

    x = sub.index
    y_level = sub["tips_10y"]
    y_chg = sub["tips_change"]
    dvalid = y_chg.dropna()
    n_delta = int(len(dvalid))
    t_min, t_max = x.min(), x.max()
    if n_delta == 0:
        raise ValueError("plot_real_yield_change: all tips_change are NaN in sample window")
    mean_d = float(dvalid.mean())
    std_d = float(dvalid.std(ddof=1)) if n_delta > 1 else 0.0
    idx_best = dvalid.idxmin()  # largest decline (gold-friendly)
    idx_worst = dvalid.idxmax()  # largest rise
    n_pos = int((dvalid > 0.0).sum())
    n_neg = int((dvalid < 0.0).sum())
    n_zero = int((dvalid == 0.0).sum())
    v_best = float(dvalid.min())
    v_worst = float(dvalid.max())

    line_color = "#0d47a1"  # dark blue
    color_pos = "#d62728"  # real yield up (gold-unfriendly)
    color_neg = "#2ca02c"  # real yield down (gold-friendly)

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
            name="10Y TIPS (level)",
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
        lv = y_level[valid_ch]
        pos = yv > 0.0
        nonpos = yv <= 0.0
        if pos.any():
            fig.add_trace(
                go.Bar(
                    x=xv[pos],
                    y=yv[pos],
                    name="Δ>0 (real yield rising)",
                    marker=dict(color=color_pos, line=dict(width=0)),
                    showlegend=True,
                    customdata=lv[pos].to_numpy().reshape(-1, 1),
                    hovertemplate=(
                        "Date: %{x|%Y-%m-%d}<br>"
                        "Δ real yield: %{y:.3f} pp<br>"
                        "10Y TIPS level: %{customdata[0]:.2f}%"
                        "<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )
        if nonpos.any():
            fig.add_trace(
                go.Bar(
                    x=xv[nonpos],
                    y=yv[nonpos],
                    name="Δ≤0 (real yield flat/down)",
                    marker=dict(color=color_neg, line=dict(width=0)),
                    showlegend=True,
                    customdata=lv[nonpos].to_numpy().reshape(-1, 1),
                    hovertemplate=(
                        "Date: %{x|%Y-%m-%d}<br>"
                        "Δ real yield: %{y:.3f} pp<br>"
                        "10Y TIPS level: %{customdata[0]:.2f}%"
                        "<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )
    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="gray",
        line_width=1,
        row=1,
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
    fig.update_layout(
        title=dict(
            text=(
                "10Y TIPS Real Yield — Level and Monthly Change "
                "(FRED DFII10)"
            )
        ),
        template="plotly_white",
        font=dict(family="Open Sans, sans-serif", size=12),
        height=height,
        width=width,
        hovermode="x unified",
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text="Date", showgrid=True, row=2, col=1)
    fig.update_xaxes(showgrid=True, row=1, col=1)
    fig.update_yaxes(
        title_text="10Y TIPS Yield (%)",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Monthly Δ real yield (pp)",
        row=2,
        col=1,
    )

    p_html = out.with_suffix(".html")
    _ensure_output_dir(p_html.parent)
    _write_plotly_html_png(fig, str(p_html), width=width, height=height)

    print(
        "\n" + "=" * 60
        +         f"\n10Y TIPS real yield — level & monthly Δ (FRED DFII10)\n"
        f"  Sample: {t_min:%Y-%m-%d} to {t_max:%Y-%m-%d}  (N = {n_delta} months w/ non-null "
        f"tips_change)\n"
        f"  Mean Δ: {mean_d:+.3f} pp   Std: {std_d:.3f} pp\n"
        f"  Best (largest decline, gold-friendly):  {idx_best:%Y-%m-%d}  ({v_best:+.3f} pp)\n"
        f"  Worst (largest rise, gold-unfriendly):  {idx_worst:%Y-%m-%d}  ({v_worst:+.3f} pp)\n"
        f"  Months Δ>0: {n_pos}   Months Δ<0: {n_neg}"
        + (f"   (Δ=0: {n_zero})" if n_zero else "")
        + f"\n  Saved: {p_html.resolve()}\n"
        + "=" * 60
        + "\n",
        flush=True,
    )
    return fig


def run_full_monetary_asset_analysis(
    df: pd.DataFrame,
    output_dir: str | Path = OUTPUT_DIR,
) -> None:
    """Run full monetary-asset pipeline and write outputs under ``output_dir``."""
    out = _ensure_output_dir(output_dir)

    print("\n" + "=" * 60)
    print("MONETARY ASSET ANALYSIS")
    print("=" * 60)

    sanity = sanity_check_yield_decomposition(df, output_dir=out)
    pre = run_pretests(df, output_dir=out)
    reg = run_monetary_asset_regressions(df)

    table_path = out / "regression_summary"
    create_regression_summary_table(reg, save_path=str(table_path))

    plot_model_fitted_vs_actual(df, reg, save_path=str(out / "fitted_vs_actual"))
    plot_model_residuals(df, reg, save_path=str(out / "residuals"))

    run_single_factor_regressions(df, save_path=str(out / "single_factor_summary"))

    run_level_regression(df, save_path=out / "level_regression")

    run_dxy_regression(df, output_dir=out / "dxy_regression")

    run_tail_risk_regressions(df)

    run_etf_demand_regression(df)

    run_stationarity_tests(df)

    run_tips_tenor_analysis(df, save_path=out / "tips_tenor_analysis.html")

    plot_real_yield_change(df, save_path=out / "real_yield_change")

    run_dxy_etf_regression(df)

    run_supply_demand_regression(df)

    run_supply_demand_level_regression(df)

    run_cb_demand_level_regression(df)

    print("\n=== Key findings (summary) ===")
    print(f"  Yield decomposition: {sanity['status']} (mean error {sanity['mean_error']:.4f})")
    if pre.get("multicollinearity_ok") is not None:
        print(
            f"  Multicollinearity (VIF): {'OK' if pre['multicollinearity_ok'] else 'WARNING'}"
        )
    print(f"  Model 2 R²: {reg['model2']['rsquared']:.4f}  |  Model 3 R²: {reg['model3']['rsquared']:.4f}")
    print(
        f"  Nested F p-value (2 vs 1): {reg['f_test_nested_1_vs_2']['p_value']:.4g}"
    )
    print(
        f"  Nested F p-value (3 vs 2): {reg['f_test_nested_2_vs_3']['p_value']:.4g}"
    )
    print(f"\nOutputs written to: {out.resolve()}\n")


if __name__ == "__main__":
    from data.data_manager import DataManager

    _panel = DataManager().load_monthly_dataset()
    plot_real_yield_change(_panel)
