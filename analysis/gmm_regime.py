"""Gaussian mixture (GMM) regime detection on five macro / flow factors (no gold in fit)."""

from __future__ import annotations

import glob
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config
from data.data_manager import DataManager
from data.fred_loader import compute_transforms, fetch_all_fred_data, fetch_frozen_plus_fred
from data.other_loaders import load_etf_demand

import joblib

from .monetary_asset import _ensure_output_dir, _save_styled_plotly_table, _write_plotly_html_png
from .reserve_asset import load_buyer_ratio_monthly

logger = logging.getLogger(__name__)

OUTPUT_DIR = config.CHART_OUTPUT_DIR / "gmm_regime"
FACTOR_RAW: tuple[str, ...] = (
    "tips_change",
    "buyer_ratio",
    "dxy_log_return",
    "etf_flow_zscore",
    "em_aaa_spread_change",
)
GMM_K_CANDIDATES: tuple[int, ...] = (2, 3, 4, 5)
# k values to fit in parallel; each writes to ``.../gmm_regime/k<k>/``
GMM_K_RUNS: tuple[int, ...] = (2, 3, 4, 5)
# Original GMM training window (275 month-ends through 2026-02)
GMM_TRAINING_START: str = "2003-04-01"
GMM_TRAINING_END: str = "2026-02-28"
# k values persisted for out-of-sample classification (validated regime framework)
GMM_CLASSIFY_K: tuple[int, ...] = (2, 3, 5)
GMM_MODEL_FILENAME: str = "gmm_model.joblib"
GMM_SCALER_FILENAME: str = "scaler.joblib"
GMM_RANDOM_STATE: int = 42
GMM_N_INIT: int = 10
GMM_MAX_ITER: int = 500

# Anchor months for stable GMM label → economic regime name resolution (never modified).
ANCHOR_MONTHS: dict[str, list[str]] = {
    "Crisis (USD-as-Haven)": ["2008-09", "2008-10", "2020-03"],
    "Steady-State": ["2017-06", "2018-06", "2019-06"],
    "Crisis (Gold-as-Haven)": ["2009-03", "2009-06", "2011-10"],
    "Pre-Crisis Calm": ["2005-06", "2006-06", "2007-03"],
    "De-Dollarization Era": ["2024-06", "2024-09", "2025-06"],
}

CLASSIFY_2026_ANCHOR_FOOTER: str = (
    "Labels resolved via anchor months: Crisis USD (2008-09/10, 2020-03), "
    "Steady-State (2017/18/19-06), Broader Crisis k=3 (2008-09/10, 2009-03, 2020-03), "
    "Pre-Crisis Calm (2005/06/07), De-Dollarization (2024-06/09, 2025-06)."
)

# Per-k anchor sets for classify_2026_with_names (each k has its own mapping).
ANCHOR_MONTHS_K2: dict[str, list[str]] = {
    "Crisis (USD-as-Haven)": ["2008-09", "2008-10", "2020-03"],
    "Steady-State": ["2017-06", "2018-06", "2019-06"],
}
ANCHOR_MONTHS_K3_BROADER_CRISIS: dict[str, list[str]] = {
    "Broader Crisis": ["2008-09", "2008-10", "2009-03", "2020-03"],
}
ANCHOR_MONTHS_K5_STABLE: dict[str, list[str]] = {
    "Pre-Crisis Calm": ["2005-06", "2006-06", "2007-03"],
    "De-Dollarization Era": ["2024-06", "2024-09", "2025-06"],
}
REGIME_CRISIS_USD: str = "Crisis (USD-as-Haven)"
REGIME_STEADY: str = "Steady-State"
REGIME_BROADER_CRISIS: str = "Broader Crisis"
REGIME_PRE_CRISIS: str = "Pre-Crisis Calm"
REGIME_DE_DOLLAR: str = "De-Dollarization Era"
# Seed sensitivity (same order as in :func:`gmm_seed_sensitivity_test`)
GMM_SEED_SENSITIVITY_SEEDS: tuple[int, ...] = (
    0,
    1,
    7,
    42,
    100,
    2023,
    12345,
    88,
    31415,
    271828,
)
# Stacked-probability and timeline: same regime index → same color across all k
REGIME_LINE_COLORS: tuple[str, ...] = (
    "#1f77b4",  # Regime 0 — blue
    "#ff7f0e",  # Regime 1 — orange
    "#2ca02c",  # Regime 2 — green
    "#9467bd",  # Regime 3 — purple
    "#8c564b",  # Regime 4 — brown
)

# Human-readable names for k=5 rows (investment/regime summaries).
K5_REGIME_DETAIL_LABELS: dict[int, str] = {
    0: "Pre-Crisis Calm",
    1: "De-Dollarization Era",
    2: "Dollar Liquidity Crisis",
    3: "Outlier (2 months)",
    4: "Outlier (1 month)",
}

K5_ASSIGNMENTS_FILENAME: Path = Path("k5") / "gmm_regime_assignments.csv"
FULL_SAMPLE_REGIME_ROW_LABEL = "Full Sample (2003-2026)"

# Merged 3-regime view from k=5 hard labels: R0, R1, R2+R3+R4 (Crisis).
MERGED_3_SHARPE_REGIME_NAMES: tuple[str, ...] = (
    "Pre-Crisis Calm",
    "De-Dollarization Era",
    "Crisis",
)
MERGED_3_SOFT_COL_PRE: str = "Pre-Crisis Calm"
MERGED_3_SOFT_COL_DD: str = "De-Dollarization"
MERGED_3_SOFT_COL_CRISIS: str = "Crisis"
MERGED_3_DOMINANT_LABELS: tuple[str, ...] = (
    MERGED_3_SOFT_COL_PRE,
    MERGED_3_SOFT_COL_DD,
    MERGED_3_SOFT_COL_CRISIS,
)


def _hard_k5_to_merged_regime(h: int) -> str:
    """Map k=5 hard label to merged regime name (return / Sharpe table)."""
    if h == 0:
        return MERGED_3_SHARPE_REGIME_NAMES[0]
    if h == 1:
        return MERGED_3_SHARPE_REGIME_NAMES[1]
    if h in (2, 3, 4):
        return MERGED_3_SHARPE_REGIME_NAMES[2]
    raise ValueError(f"Unexpected hard_label for k=5 merge: {h!r}")


def _save_gmm_html_table_with_footer(
    table_df: pd.DataFrame,
    title: str,
    stem: str | Path,
    *,
    footer: str,
    column_align: list[str] | None = None,
    height: int | None = None,
) -> Path:
    """Plotly styled table as HTML only, with footer note beneath the chart."""
    base = Path(stem)
    if base.suffix.lower() in {".html", ".png"}:
        base = base.with_suffix("")
    _ensure_output_dir(base.parent)
    nrows = len(table_df)
    h = height if height is not None else max(480, nrows * 26 + 150)
    ncols = len(table_df.columns)
    align = column_align if column_align is not None else ["left"] * ncols

    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=list(table_df.columns),
                    fill_color="#f0f0f0",
                    align=align,
                    font=dict(size=12, family="Open Sans, sans-serif"),
                ),
                cells=dict(
                    values=[table_df[c].tolist() for c in table_df.columns],
                    align=align,
                    font=dict(size=11, family="Open Sans, sans-serif"),
                ),
            )
        ]
    )
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=16, family="Open Sans, sans-serif"),
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        margin=dict(l=24, r=24, t=76, b=102),
        height=h,
        annotations=[
            dict(
                text=footer,
                xref="paper",
                yref="paper",
                x=0,
                xanchor="left",
                yanchor="top",
                y=-0.14,
                showarrow=False,
                font=dict(size=10, color="#444444", family="Open Sans, sans-serif"),
            ),
        ],
    )
    outp = base.with_suffix(".html")
    fig.write_html(str(outp), include_plotlyjs="cdn", full_html=True, config={"responsive": True})
    logger.info("Wrote %s", outp)
    return outp


def _fmt4(x: float) -> str:
    """Format float to 4 decimal places; non-finite → em dash."""
    if not np.isfinite(x):
        return "—"
    return f"{float(x):.4f}"


def _build_regime_characterization_table_transposed(
    best_k: int,
    hard: np.ndarray,
    raw_panel: pd.DataFrame,
    dom_map: dict[int, str],
) -> pd.DataFrame:
    """Build metrics × regimes table (row labels in ``Metric`` column)."""
    n_total = len(hard)
    regime_cols = [f"Regime {r}" for r in range(best_k)]
    h = np.asarray(hard, dtype=int)
    run_dict = _run_lengths_by_regime(h, best_k)

    def row_dict(metric: str, values: list[str]) -> dict[str, str]:
        d: dict[str, str] = {"Metric": metric}
        for c, v in zip(regime_cols, values, strict=True):
            d[c] = v
        return d

    stats: list[dict[str, Any]] = []
    for r in range(best_k):
        msk = h == r
        sub = raw_panel.loc[msk]
        n_r = int(msk.sum())
        pct = 100.0 * n_r / n_total
        dlist = run_dict.get(r, [])
        mean_dur = float(np.mean(dlist)) if dlist else float("nan")

        def sm(col: str) -> float:
            if len(sub) < 1:
                return float("nan")
            return float(sub[col].mean())

        def ss(col: str) -> float:
            if len(sub) < 2:
                return float("nan")
            return float(sub[col].std(ddof=1))

        stats.append(
            {
                "n": n_r,
                "pct": pct,
                "mean_dur": mean_dur,
                "dom": dom_map[r],
                "m_tips": sm("tips_change"),
                "m_br": sm("buyer_ratio"),
                "m_dxy": sm("dxy_log_return"),
                "m_etf": sm("etf_flow_zscore"),
                "m_aaa": sm("em_aaa_spread_change"),
                "s_tips": ss("tips_change"),
                "s_br": ss("buyer_ratio"),
                "s_dxy": ss("dxy_log_return"),
                "s_etf": ss("etf_flow_zscore"),
                "s_aaa": ss("em_aaa_spread_change"),
                "m_gold": sm("gold_log_return"),
                "s_gold": ss("gold_log_return"),
            }
        )

    em_dash = "—"
    out_rows: list[dict[str, str]] = []
    out_rows.append(
        row_dict("N months", [f"{float(s['n']):.4f}" for s in stats])
    )
    out_rows.append(
        row_dict("% of sample", [_fmt4(s["pct"]) for s in stats])
    )
    out_rows.append(
        row_dict(
            "Avg regime duration (months)",
            [_fmt4(s["mean_dur"]) for s in stats],
        )
    )
    out_rows.append(
        row_dict(
            "Dominant date ranges (rolling 12m share > 50%)",
            [s["dom"] for s in stats],
        )
    )
    out_rows.append(
        row_dict("--- factor means ---", [em_dash] * best_k)
    )
    out_rows.append(
        row_dict("Mean tips_change", [_fmt4(s["m_tips"]) for s in stats])
    )
    out_rows.append(
        row_dict("Mean buyer_ratio", [_fmt4(s["m_br"]) for s in stats])
    )
    out_rows.append(
        row_dict("Mean dxy_log_return", [_fmt4(s["m_dxy"]) for s in stats])
    )
    out_rows.append(
        row_dict("Mean etf_flow_zscore", [_fmt4(s["m_etf"]) for s in stats])
    )
    out_rows.append(
        row_dict(
            "Mean em_aaa_spread_change",
            [_fmt4(s["m_aaa"]) for s in stats],
        )
    )
    out_rows.append(
        row_dict("--- factor stds ---", [em_dash] * best_k)
    )
    out_rows.append(
        row_dict("Std tips_change", [_fmt4(s["s_tips"]) for s in stats])
    )
    out_rows.append(
        row_dict("Std buyer_ratio", [_fmt4(s["s_br"]) for s in stats])
    )
    out_rows.append(
        row_dict("Std dxy_log_return", [_fmt4(s["s_dxy"]) for s in stats])
    )
    out_rows.append(
        row_dict("Std etf_flow_zscore", [_fmt4(s["s_etf"]) for s in stats])
    )
    out_rows.append(
        row_dict(
            "Std em_aaa_spread_change",
            [_fmt4(s["s_aaa"]) for s in stats],
        )
    )
    out_rows.append(
        row_dict("--- outcome (descriptive only) ---", [em_dash] * best_k)
    )
    out_rows.append(
        row_dict("Mean gold_log_return", [_fmt4(s["m_gold"]) for s in stats])
    )
    out_rows.append(
        row_dict("Std gold_log_return", [_fmt4(s["s_gold"]) for s in stats])
    )
    return pd.DataFrame(out_rows)


def _run_lengths_by_regime(hard: np.ndarray, k: int) -> dict[int, list[int]]:
    """Consecutive run lengths, grouped by regime label."""
    if len(hard) == 0:
        return {r: [] for r in range(k)}
    runs: dict[int, list[int]] = {r: [] for r in range(k)}
    cur, start = int(hard[0]), 0
    for i in range(1, len(hard) + 1):
        if i == len(hard) or int(hard[i]) != cur:
            runs[cur].append(i - start)
            if i < len(hard):
                cur, start = int(hard[i]), i
    return runs


def _format_date_ranges(
    index: pd.DatetimeIndex, mask: np.ndarray | pd.Series
) -> str:
    """Merge consecutive True months into 'YYYY-MM — YYYY-MM' strings."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return "—"
    parts: list[str] = []
    i = 0
    n = len(m)
    while i < n:
        if not m[i]:
            i += 1
            continue
        j = i
        while j < n and m[j]:
            j += 1
        t0 = index[i]
        t1 = index[j - 1]
        if hasattr(t0, "strftime"):
            a = t0.strftime("%Y-%m")
            b = t1.strftime("%Y-%m")
        else:
            a, b = str(t0)[:7], str(t1)[:7]
        parts.append(f"{a} – {b}" if a != b else a)
        i = j
    return "; ".join(parts) if parts else "—"


def _rolling_dominance_ranges(
    hard: pd.Series, k: int, window: int = 12, threshold: float = 0.5
) -> dict[int, str]:
    """For each regime, date ranges where rolling-``window`` share exceeds ``threshold``."""
    h = hard.astype(int).values
    idx = hard.index
    out: dict[int, str] = {}
    for r in range(k):
        is_r = pd.Series((h == r).astype(float), index=idx)
        share = is_r.rolling(window=window, min_periods=window).sum() / float(
            window
        )
        mask = (share > threshold).fillna(False)
        out[r] = _format_date_ranges(idx, mask.to_numpy())
    return out


def _assemble_gmm_features() -> pd.DataFrame:
    """Inner-join five factors on month-end index; z-score ``etf_demand_change`` in-sample."""
    dm = DataManager()
    m = dm.load_monthly_dataset()
    need = [
        "tips_change",
        "dxy_log_return",
        "etf_demand_change",
        "em_aaa_spread_change",
        "gold_log_return",
        "gold_price",
    ]
    miss = [c for c in need if c not in m.columns]
    if miss:
        raise ValueError(f"Monthly dataset missing columns: {miss}")
    if "em_aaa_spread_change" not in m.columns:
        raise ValueError("Monthly dataset needs em_aaa_spread_change")

    br = load_buyer_ratio_monthly()
    if br.empty:
        raise ValueError("buyer_ratio could not be loaded (empty WGC panel).")

    df = pd.DataFrame(
        {
            "tips_change": m["tips_change"].astype(float),
            "dxy_log_return": m["dxy_log_return"].astype(float),
            "etf_demand_change": m["etf_demand_change"].astype(float),
            "em_aaa_spread_change": m["em_aaa_spread_change"].astype(float),
            "gold_log_return": m["gold_log_return"].astype(float),
            "gold_price": m["gold_price"].astype(float),
        }
    )
    df = df.join(br, how="inner")
    df = df.dropna()
    if len(df) < 40:
        raise ValueError(f"Insufficient complete rows for GMM: N={len(df)}")

    etf = df["etf_demand_change"]
    etf_mu = float(etf.mean())
    etf_sig = float(etf.std(ddof=1))
    if not np.isfinite(etf_sig) or etf_sig == 0.0:
        raise ValueError("etf_demand_change has zero or invalid std for z-scoring")
    df["etf_flow_zscore"] = (etf - etf_mu) / etf_sig

    out = df[
        [
            "tips_change",
            "buyer_ratio",
            "dxy_log_return",
            "etf_flow_zscore",
            "em_aaa_spread_change",
            "gold_log_return",
            "gold_price",
        ]
    ].copy()
    return out


def _gmm_training_panel(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """GMM feature panel restricted to the fixed training window (2003-04–2026-02)."""
    panel = raw if raw is not None else _assemble_gmm_features()
    start = pd.Timestamp(GMM_TRAINING_START, tz="UTC")
    end = pd.Timestamp(GMM_TRAINING_END, tz="UTC")
    if panel.index.tz is None:
        start = start.tz_localize(None)
        end = end.tz_localize(None)
    sub = panel.loc[(panel.index >= start) & (panel.index <= end)].copy()
    if len(sub) < 40:
        raise ValueError(f"Insufficient GMM training rows: N={len(sub)}")
    return sub


def _gmm_factor_sample_for_correlations() -> pd.DataFrame:
    """Five GMM factors on the 2003-04–2026-02 month-end window (same inner-join as GMM)."""
    sub = _gmm_training_panel()[list(FACTOR_RAW)].copy()
    return sub.dropna()


def compute_factor_correlations(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute Pearson/Spearman correlations, pairwise table, and VIF for the five GMM factors.

    Uses :func:`_assemble_gmm_features` restricted to 2003-04–2026-02 (same sample as GMM).

    Writes:

    * ``factor_correlations.html`` — side-by-side RdBu_r heatmaps.
    * ``factor_correlations_table.html`` — pairs with *p*-values and ``high correlation`` flag.
    * ``factor_vif.html`` — VIF with multicollinearity flags.

    Args:
        output_dir: Directory (default: :const:`OUTPUT_DIR`).

    Returns:
        Dict with correlation DataFrames, tables, ``n_obs``, and paths.
    """
    from scipy import stats
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    X = _gmm_factor_sample_for_correlations()
    labels = list(FACTOR_RAW)
    n = len(labels)
    if len(X) < 30:
        raise ValueError(f"Insufficient rows for correlation / VIF: N={len(X)}")

    pear_r = X.corr(method="pearson")
    pear_p = np.ones((n, n), dtype=float)
    for i in range(n):
        pear_p[i, i] = np.nan
        for j in range(i + 1, n):
            _, p = stats.pearsonr(
                X.iloc[:, i].astype(float), X.iloc[:, j].astype(float)
            )
            pear_p[i, j] = pear_p[j, i] = float(p)

    spear = stats.spearmanr(X.values.astype(float), axis=0, nan_policy="omit")
    spear_r = pd.DataFrame(spear.correlation, index=labels, columns=labels)
    spear_p = pd.DataFrame(spear.pvalue, index=labels, columns=labels)
    np.fill_diagonal(spear_p.values, np.nan)

    # --- Heatmap: Pearson vs Spearman
    z_p = pear_r.values.astype(float)
    z_s = spear_r.values.astype(float)
    txt_p = [[f"{z_p[i, j]:.2f}" for j in range(n)] for i in range(n)]
    txt_s = [[f"{z_s[i, j]:.2f}" for j in range(n)] for i in range(n)]
    fig_h = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Pearson", "Spearman"),
        horizontal_spacing=0.14,
    )
    for col, zmat, tmat in ((1, z_p, txt_p), (2, z_s, txt_s)):
        fig_h.add_trace(
            go.Heatmap(
                z=zmat,
                x=labels,
                y=labels,
                text=tmat,
                texttemplate="%{text}",
                colorscale="RdBu_r",
                zmin=-1.0,
                zmax=1.0,
                showscale=(col == 2),
                colorbar=dict(title="r", len=0.55, y=0.5, x=1.02)
                if col == 2
                else None,
                hovertemplate="%{y} vs %{x}<br>r = %{z:.4f}<extra></extra>",
            ),
            row=1,
            col=col,
        )
    fig_h.update_layout(
        title=dict(
            text="Five-Factor Correlation Matrix — Pearson vs Spearman",
            font=dict(size=16),
        ),
        template="plotly_white",
        height=560,
        width=1280,
        margin=dict(l=80, r=40, t=100, b=100),
    )
    fig_h.update_xaxes(tickangle=-35, side="bottom")
    path_h = out / "factor_correlations"
    _write_plotly_html_png(fig_h, path_h, width=1280, height=560)
    print(f"Saved: {path_h.with_suffix('.html')}\n", flush=True)

    # --- Pair table (sorted by |Pearson r|)
    pair_rows: list[dict[str, str]] = []
    for i in range(n):
        for j in range(i + 1, n):
            pr = float(pear_r.iloc[i, j])
            ppr = float(pear_p[i, j])
            sr = float(spear_r.iloc[i, j])
            psp = float(spear_p.iloc[i, j])
            pair_rows.append(
                {
                    "Pair": f"{labels[i]} | {labels[j]}",
                    "abs_pearson": abs(pr),
                    "Pearson r": f"{pr:.4f}",
                    "Pearson p": f"{ppr:.4g}",
                    "Spearman r": f"{sr:.4f}",
                    "Spearman p": f"{psp:.4g}",
                    "Flag": (
                        "high correlation" if abs(pr) > 0.5 else ""
                    ),
                }
            )
    pair_rows.sort(key=lambda d: -d["abs_pearson"])
    for r in pair_rows:
        del r["abs_pearson"]
    pair_df = pd.DataFrame(pair_rows)
    path_t = out / "factor_correlations_table"
    th = min(900, 120 + 28 * max(len(pair_df), 1))
    _save_styled_plotly_table(
        pair_df,
        "Pairwise correlations (sorted by |Pearson r|)",
        path_t,
        height=th,
        column_align=["left", "right", "right", "right", "right", "left"],
    )
    print(f"Saved: {path_t.with_suffix('.html')}\n", flush=True)

    # --- VIF
    exog = sm.add_constant(X.astype(float), prepend=True)
    vif_rows: list[dict[str, str]] = []
    for i, name in enumerate(labels, start=1):
        try:
            v = float(variance_inflation_factor(exog.values, i))
        except Exception as err:  # noqa: BLE001
            logger.warning("VIF failed for %s: %s", name, err)
            v = float("nan")
        if not np.isfinite(v) or v > 10.0:
            flag = "severe"
        elif v > 5.0:
            flag = "multicollinear"
        else:
            flag = ""
        vif_rows.append(
            {"Factor": name, "VIF": f"{v:.4f}" if np.isfinite(v) else "—", "Flag": flag}
        )
    vif_df = pd.DataFrame(vif_rows)
    path_v = out / "factor_vif"
    _save_styled_plotly_table(
        vif_df,
        "Variance inflation factors (5-factor linear system)",
        path_v,
        height=min(400, 80 + 32 * len(vif_df)),
        column_align=["left", "right", "left"],
    )
    print(f"Saved: {path_v.with_suffix('.html')}\n", flush=True)

    # --- Console
    n_high = sum(1 for i in range(n) for j in range(i + 1, n) if abs(float(pear_r.iloc[i, j])) > 0.5)
    top3 = pair_rows[:3] if len(pair_rows) >= 3 else pair_rows
    print("\n=== Pearson correlation (rounded) ===", flush=True)
    print(pear_r.round(4).to_string(), flush=True)
    print("\n=== Spearman correlation (rounded) ===", flush=True)
    print(spear_r.round(4).to_string(), flush=True)
    print("\n=== VIF ===", flush=True)
    print(vif_df.to_string(index=False), flush=True)
    print("\n=== Top 3 pairs by |Pearson r| ===", flush=True)
    for k, row in enumerate(top3, start=1):
        print(
            f"  {k}. {row['Pair']}: Pearson r = {row['Pearson r']}",
            flush=True,
        )
    print(f"\nPairs with |Pearson r| > 0.5: {n_high} of {n * (n - 1) // 2}\n", flush=True)

    return {
        "n_obs": len(X),
        "pearson_r": pear_r,
        "spearman_r": spear_r,
        "pair_table": pair_df,
        "vif": vif_df,
        "n_high_correlation_pairs": n_high,
        "output_dir": str(out),
    }


def _regime_color(regime_index: int) -> str:
    """Color for a regime index (shared across k for comparability)."""
    return str(REGIME_LINE_COLORS[regime_index % len(REGIME_LINE_COLORS)])


def _save_gmm_artifacts(
    k: int,
    gmm: GaussianMixture,
    scaler: StandardScaler,
    out_subdir: Path,
) -> None:
    """Persist fitted GMM and scaler for out-of-sample classification."""
    _ensure_output_dir(out_subdir)
    model_path = out_subdir / GMM_MODEL_FILENAME
    scaler_path = out_subdir / GMM_SCALER_FILENAME
    joblib.dump(gmm, model_path)
    joblib.dump(scaler, scaler_path)
    logger.info("Saved GMM artifacts k=%s: %s, %s", k, model_path.name, scaler_path.name)


def _load_gmm_artifacts(
    k: int,
    output_dir: Path | None = None,
) -> tuple[GaussianMixture, StandardScaler]:
    """Load persisted GMM and scaler for a given *k*."""
    base = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    model_path = base / f"k{k}" / GMM_MODEL_FILENAME
    scaler_path = base / f"k{k}" / GMM_SCALER_FILENAME
    if not model_path.is_file():
        raise FileNotFoundError(f"GMM model not found: {model_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"GMM scaler not found: {scaler_path}")
    gmm = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return gmm, scaler


def _save_outputs_for_k(
    k: int,
    X_std: np.ndarray,
    raw_panel: pd.DataFrame,
    out_subdir: Path,
    scaler: StandardScaler,
    gmm_fitted: GaussianMixture | None = None,
) -> dict[str, Any]:
    """Fit a *k*-component GMM and write assignments, characterization, timeline to ``out_subdir``."""
    _ensure_output_dir(out_subdir)
    n_samples, _n_feat = X_std.shape
    g = gmm_fitted or GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=GMM_N_INIT,
        random_state=GMM_RANDOM_STATE,
        max_iter=GMM_MAX_ITER,
    )
    if gmm_fitted is None:
        g.fit(X_std)
    _save_gmm_artifacts(k, g, scaler, out_subdir)
    soft = g.predict_proba(X_std)
    hard = g.predict(X_std)
    ll = float(g.score(X_std)) * n_samples
    aic = float(g.aic(X_std))
    bic = float(g.bic(X_std))
    ok = bool(getattr(g, "converged_", True))

    assign = raw_panel[[c for c in raw_panel.columns if c != "gold_price"]].copy()
    for c, s in zip(FACTOR_RAW, X_std.T, strict=True):
        assign[f"{c}_z"] = s
    assign["hard_label"] = hard
    for j in range(k):
        assign[f"soft_prob_{j}"] = soft[:, j]
    if "gold_price" in raw_panel.columns:
        assign["gold_price"] = raw_panel["gold_price"]
    as_path = out_subdir / "gmm_regime_assignments.csv"
    assign_out = assign.reset_index()
    if "index" in assign_out.columns:
        assign_out = assign_out.rename(columns={"index": "date"})
    assign_out["date"] = assign_out["date"].map(
        lambda x: x.isoformat() if hasattr(x, "isoformat") else str(x)
    )
    assign_out.to_csv(as_path, index=False)
    logger.info("Wrote %s", as_path)

    hard_ser = pd.Series(hard, index=raw_panel.index, name="regime")
    dom_map = _rolling_dominance_ranges(
        hard_ser, k, window=12, threshold=0.5
    )
    ch_df = _build_regime_characterization_table_transposed(
        k, hard, raw_panel, dom_map
    )
    stem = out_subdir / "gmm_regime_characterization"
    title = f"GMM Regime Characterization (k={k})"
    nrows = len(ch_df)
    th = min(1200, 80 + 28 * max(nrows, 1))
    col_align = ["left"] + ["right"] * k
    _save_styled_plotly_table(
        ch_df, title, stem, height=th, column_align=col_align
    )

    fig_t = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.45, 0.55],
        subplot_titles=(
            "Regime soft probabilities (stacked)",
            "Gold price (log scale, reference)",
        ),
    )
    for j in range(k):
        color = _regime_color(j)
        fig_t.add_trace(
            go.Scatter(
                x=raw_panel.index,
                y=soft[:, j],
                mode="lines",
                name=f"Regime {j}",
                stackgroup="one",
                line=dict(width=0.5, color=color),
            ),
            row=1,
            col=1,
        )
    fig_t.add_trace(
        go.Scatter(
            x=raw_panel.index,
            y=raw_panel["gold_price"],
            mode="lines",
            name="Gold price (USD/oz)",
            line=dict(color="#b8860b", width=1.5),
        ),
        row=2,
        col=1,
    )
    fig_t.update_yaxes(title_text="Probability", range=[0, 1.02], row=1, col=1)
    fig_t.update_yaxes(type="log", title_text="Gold price (USD/oz)", row=2, col=1)
    fig_t.update_xaxes(title_text="Date", row=2, col=1)
    fig_t.update_layout(
        template="plotly_white",
        height=780,
        hovermode="x unified",
        title_text=f"GMM regime probabilities vs gold (k = {k})",
    )
    tl_path = out_subdir / "gmm_regime_timeline"
    _write_plotly_html_png(fig_t, tl_path, width=1200, height=780)

    regime_sizes: list[int] = [int((hard == j).sum()) for j in range(k)]
    dom_list = [str(dom_map[j]) for j in range(k)]
    return {
        "k": k,
        "log_likelihood": ll,
        "AIC": aic,
        "BIC": bic,
        "converged": ok,
        "regime_sizes": regime_sizes,
        "regime_dominance_ranges": dom_list,
    }


def _print_gmm_k_comparison_summary(
    per_k: list[dict[str, Any]],
) -> None:
    """Log comparison stats after parallel k runs (interpretability)."""
    per_k = sorted(per_k, key=lambda d: d["k"])
    print("\n" + "=" * 72)
    print("GMM comparison (k = 2, 3, 4, 5) — same factors, BIC/IC + sample splits")
    print("=" * 72)
    for d in per_k:
        k = d["k"]
        sizes = d["regime_sizes"]
        dom = d["regime_dominance_ranges"]
        print(
            f"\n--- k = {k}  |  log L = {d['log_likelihood']:.4f}  "
            f"AIC = {d['AIC']:.4f}  BIC = {d['BIC']:.4f}  "
            f"converged = {d['converged']} ---"
        )
        print(f"  N months by regime: {', '.join(str(s) for s in sizes)}", flush=True)
        print("  Dominant date ranges (rolling 12m share > 0.5):", flush=True)
        for r in range(k):
            label = f"  Regime {r}"
            if r < len(dom):
                print(f"{label} — {dom[r]}", flush=True)
    print(flush=True)


def run_gmm_regime_detection(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """GMM-based regime labels on five standardized factors.

    Writes BIC/AIC at ``gmm_regime/gmm_k_selection`` and, for *k* in ``GMM_K_RUNS`` (2–5),
    parallel-fitted results under ``gmm_regime/k<k>/`` (assignments, characterization, timeline).
    The returned best model matches min-BIC *k* from ``GMM_K_CANDIDATES`` (2–5).
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)

    raw_panel = _gmm_training_panel()
    print("\n" + "=" * 72)
    print("GMM regime detection (5 factors, gold excluded from fit)")
    print("=" * 72)
    t0, t1 = raw_panel.index.min(), raw_panel.index.max()
    print(
        f"Training sample: {t0} to {t1}  |  N = {len(raw_panel)}",
        flush=True,
    )
    print(f"Columns (raw + derived): {list(raw_panel.columns)}", flush=True)

    X_raw = raw_panel[list(FACTOR_RAW)].values.astype(float)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_raw)
    std_df = pd.DataFrame(
        X_std,
        index=raw_panel.index,
        columns=[f"{c}_z" for c in FACTOR_RAW],
    )
    fe_path = out / "gmm_features_standardized.csv"
    fe_save = std_df.copy()
    fe_save.insert(0, "date", fe_save.index.map(lambda x: x.isoformat() if hasattr(x, "isoformat") else str(x)))
    fe_save.to_csv(fe_path, index=False)
    scaler_path = out / "gmm_feature_scaler.joblib"
    joblib.dump(
        {
            "scaler": scaler,
            "feature_names": list(FACTOR_RAW),
        },
        scaler_path,
    )
    logger.info("Saved standardized features %s and scaler %s", fe_path, scaler_path)
    print(f"Saved: {fe_path}\nSaved: {scaler_path}\n", flush=True)

    rows: list[dict[str, Any]] = []
    n_samples, _n_features = X_std.shape
    fitted_by_k: dict[int, GaussianMixture] = {}
    for k in GMM_K_RUNS:
        g_k = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=GMM_N_INIT,
            random_state=GMM_RANDOM_STATE,
            max_iter=GMM_MAX_ITER,
        )
        g_k.fit(X_std)
        fitted_by_k[k] = g_k
        _save_gmm_artifacts(k, g_k, scaler, out / f"k{k}")
        if k in GMM_K_CANDIDATES:
            rows.append(
                {
                    "k": k,
                    "log_likelihood": float(g_k.score(X_std)) * n_samples,
                    "AIC": float(g_k.aic(X_std)),
                    "BIC": float(g_k.bic(X_std)),
                    "converged": bool(getattr(g_k, "converged_", True)),
                }
            )

    sel = pd.DataFrame(rows)
    print("Model selection (GaussianMixture, full covariance, n_init=10):")
    print(sel.to_string(index=False), flush=True)
    best_k = int(sel.loc[sel["BIC"].idxmin(), "k"])
    print(f"\nSelected k (min BIC): {best_k}\n", flush=True)

    per_k_summaries: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(GMM_K_RUNS)) as executor:
        future_map = {
            executor.submit(
                _save_outputs_for_k,
                k,
                X_std,
                raw_panel,
                out / f"k{k}",
                scaler,
                fitted_by_k[k],
            ): k
            for k in GMM_K_RUNS
        }
        for fut in as_completed(future_map):
            k_done = future_map[fut]
            per_k_summaries.append(fut.result())
            logger.info("Finished GMM k=%s outputs under %s", k_done, out / f"k{k_done}")
    per_k_summaries = sorted(per_k_summaries, key=lambda d: d["k"])
    for d in per_k_summaries:
        kd = d["k"]
        print(
            f"Saved: {(out / f'k{kd}' / 'gmm_regime_assignments.csv')}\n"
            f"Saved: {(out / f'k{kd}' / 'gmm_regime_characterization.html')}\n"
            f"Saved: {(out / f'k{kd}' / 'gmm_regime_timeline.html')}\n",
            flush=True,
        )
    _print_gmm_k_comparison_summary(per_k_summaries)

    g_best = fitted_by_k[best_k]
    soft = g_best.predict_proba(X_std)
    hard = g_best.predict(X_std)

    assign = raw_panel[[c for c in raw_panel.columns if c != "gold_price"]].copy()
    for c, s in zip(FACTOR_RAW, X_std.T, strict=True):
        assign[f"{c}_z"] = s
    assign["hard_label"] = hard
    for j in range(best_k):
        assign[f"soft_prob_{j}"] = soft[:, j]
    if "gold_price" in raw_panel.columns:
        assign["gold_price"] = raw_panel["gold_price"]

    fig_k = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("BIC vs k", "AIC vs k"),
    )
    fig_k.add_trace(
        go.Scatter(
            x=sel["k"],
            y=sel["BIC"],
            mode="lines+markers",
            name="BIC",
        ),
        row=1,
        col=1,
    )
    fig_k.add_trace(
        go.Scatter(
            x=sel["k"],
            y=sel["AIC"],
            mode="lines+markers",
            name="AIC",
        ),
        row=2,
        col=1,
    )
    for r_i in (1, 2):
        fig_k.add_vline(
            x=best_k,
            line_dash="dash",
            line_color="red",
            annotation_text=(f"k={best_k}" if r_i == 1 else ""),
            row=r_i,
            col=1,
        )
    fig_k.update_xaxes(dtick=1, title_text="k", row=2, col=1)
    fig_k.update_yaxes(title_text="BIC", row=1, col=1)
    fig_k.update_yaxes(title_text="AIC", row=2, col=1)
    fig_k.update_layout(template="plotly_white", height=650, showlegend=True)
    ks_path = out / "gmm_k_selection"
    _write_plotly_html_png(fig_k, ks_path, width=900, height=650)
    print(f"Saved: {ks_path.with_suffix('.html')}\n", flush=True)

    return {
        "best_k": best_k,
        "selection": sel,
        "model": g_best,
        "assignments": assign,
        "per_k_summaries": per_k_summaries,
        "scaler_path": scaler_path,
        "output_dir": str(out),
    }


def _load_assignment_dates_by_regime(
    assignments_path: Path, regime: int
) -> pd.Series:
    """``date`` values for rows with ``hard_label == regime`` (chronological)."""
    df = pd.read_csv(assignments_path)
    if "date" not in df.columns or "hard_label" not in df.columns:
        raise ValueError(
            f"Expected columns date, hard_label in {assignments_path}"
        )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.loc[df["hard_label"].astype(int) == int(regime)]
    return (
        df["date"]
        .dropna()
        .sort_values()
        .reset_index(drop=True)
    )


def _month_key(ts: Any) -> str:
    """``YYYY-MM`` for a ``Timestamp``-like *ts*."""
    t = pd.Timestamp(ts)
    return t.strftime("%Y-%m")


def _gold_return_threshold_symbol(ret: float) -> str:
    """Map monthly log return to label per ±5% / ±10% buckets (as decimals)."""
    if not np.isfinite(ret):
        return ""
    if ret > 0.10:
        return "+++"
    if 0.05 < ret <= 0.10:
        return "++"
    if 0.0 < ret <= 0.05:
        return "+"
    if -0.05 < ret <= 0.0:
        return "-"
    if -0.10 < ret <= -0.05:
        return "--"
    if ret <= -0.10:
        return "---"
    return ""


def _load_gold_log_return_by_month_2003_2026() -> tuple[
    list[str], dict[str, float], dict[str, str]
]:
    """Months (YYYY-MM) and maps for ``gold_log_return`` / threshold label in 2003-04–2026-02.

    Uses :class:`DataManager` month-end index; one row per month in range with data.
    """
    dm = DataManager()
    monthly = dm.load_monthly_dataset()
    if "gold_log_return" not in monthly.columns:
        raise ValueError("list_regime_months: monthly dataset missing gold_log_return")
    start = pd.Timestamp("2003-04-01", tz="UTC")
    end = pd.Timestamp("2026-02-28", tz="UTC")
    if monthly.index.tz is None:
        start = start.tz_localize(None)
        end = end.tz_localize(None)
    gl = monthly["gold_log_return"].sort_index()
    sub = gl.loc[(gl.index >= start) & (gl.index <= end)]
    glr_by_month: dict[str, float] = {}
    label_by_month: dict[str, str] = {}
    for idx, val in sub.items():
        mk = _month_key(idx)
        if pd.notna(val):
            v = float(val)
            glr_by_month[mk] = v
            label_by_month[mk] = _gold_return_threshold_symbol(v)
        else:
            glr_by_month[mk] = float("nan")
            label_by_month[mk] = ""
    all_months_sorted = sorted(glr_by_month.keys())
    return all_months_sorted, glr_by_month, label_by_month


def list_regime_months(
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """List months in selected GMM regimes; gold column is threshold-classified log return.

    Writes ``regime_month_lists.html`` and ``regime_month_lists.csv``. The month axis is
    the full DataManager 2003-04–2026-02 window (all ~275 month-ends with data), not the
    union of multivariate regimes. CSV long format includes ``gold_log_return`` and
    ``gold_return_label`` (``+++``/``++``/…).

    Args:
        output_dir: GMM output root (default: ``OUTPUT_DIR``). Expects
            ``k2/``/``k4/``/``k5/`` ``gmm_regime_assignments.csv`` files.

    Returns:
        Long-format DataFrame written to ``regime_month_lists.csv``.
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    all_months_sorted, glr_by_month, label_by_month = _load_gold_log_return_by_month_2003_2026()
    n_total_months = int(len(all_months_sorted))
    u_min: str = all_months_sorted[0] if all_months_sorted else "—"
    u_max: str = all_months_sorted[-1] if all_months_sorted else "—"
    print(
        f"[regime_month_lists] full month index: len = {n_total_months}  "
        f"min(YYYY-MM) = {u_min}  max(YYYY-MM) = {u_max}",
        flush=True,
    )

    # (GMM k, regime index, column header, human-readable label for CSV/HTML)
    cases: list[tuple[int, int, str, str]] = [
        (2, 0, "k=2 R0", "k=2, Regime 0"),
        (4, 1, "k=4 R1", "k=4, Regime 1"),
        (4, 2, "k=4 R2", "k=4, Regime 2"),
        (4, 3, "k=4 R3", "k=4, Regime 3"),
        (5, 2, "k=5 R2", "k=5, Regime 2"),
    ]
    col_headers = [c[2] for c in cases]
    gold_col = "Gold return"
    month_col = "Date (YYYY-MM)"
    FILL: str = "●"

    long_rows: list[dict[str, Any]] = []
    month_sets: list[set[str]] = []
    n_per_reg: list[int] = []

    for gmm_k, regime, _hdr, r_label in cases:
        path = out / f"k{gmm_k}" / "gmm_regime_assignments.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing assignments file: {path}")
        dates = _load_assignment_dates_by_regime(path, regime)
        n_per_reg.append(int(len(dates)))
        mset: set[str] = set()
        for t in dates:
            ts = pd.Timestamp(t)
            mk = _month_key(ts)
            mset.add(mk)
            gret = glr_by_month.get(mk, float("nan"))
            if mk in label_by_month:
                glab = label_by_month[mk]
            else:
                glab = _gold_return_threshold_symbol(gret) if np.isfinite(gret) else ""
            long_rows.append(
                {
                    "regime_label": r_label,
                    "date": ts.strftime("%Y-%m-%d"),
                    "year": int(ts.year),
                    "month": int(ts.month),
                    "gold_log_return": float(gret) if np.isfinite(gret) else np.nan,
                    "gold_return_label": glab,
                }
            )
        month_sets.append(mset)

    long_df = pd.DataFrame(long_rows)
    csv_path = out / "regime_month_lists.csv"
    long_df.to_csv(csv_path, index=False)
    logger.info("Wrote %s", csv_path)
    print(f"Saved: {csv_path}\n", flush=True)

    ncols = 1 + len(col_headers) + 1
    n_row: dict[str, str] = {
        month_col: "N months",
        **{h: str(n) for h, n in zip(col_headers, n_per_reg, strict=True)},
        gold_col: str(n_total_months),
    }
    table_rows: list[dict[str, str]] = [n_row]
    for m in all_months_sorted:
        gret = glr_by_month.get(m, float("nan"))
        if m in label_by_month:
            sym = label_by_month[m]
        else:
            sym = _gold_return_threshold_symbol(gret) if np.isfinite(gret) else ""
        table_rows.append(
            {
                month_col: m,
                **{
                    h: (FILL if m in month_sets[i] else "")
                    for i, h in enumerate(col_headers)
                },
                gold_col: sym,
            }
        )
    table_df = pd.DataFrame(table_rows)
    stem = out / "regime_month_lists"
    title = (
        "Regime Month Assignments — k=2 R0, k=4 R1/R2/R3, k=5 R2, "
        "Gold Return (thresholds: ±5%, ±10%)"
    )
    nrows_table = int(len(table_df))
    print(
        f"[regime_month_lists] table_df rows (incl. N months header) = {nrows_table}  "
        f"({n_total_months} month rows + 1; expect ~275 for 2003-04–2026-02)",
        flush=True,
    )
    col_align = ["left"] + ["center"] * (ncols - 1)
    _save_styled_plotly_table(
        table_df,
        title,
        stem,
        height=None,
        column_align=col_align,
        write_png=False,
    )
    print(
        f"Saved: {stem.with_suffix('.html')}  (regime_month_lists table: {nrows_table} rows)\n",
        flush=True,
    )
    return long_df


def _load_regime_timeline_date_series(out: Path) -> list[pd.Series]:
    """Chronological ``date`` series for (k2 R0, k4 R1, R2, R3) assignment rows."""
    cases: list[tuple[int, int]] = [
        (2, 0),
        (4, 1),
        (4, 2),
        (4, 3),
    ]
    out_series: list[pd.Series] = []
    for gmm_k, regime in cases:
        path = out / f"k{gmm_k}" / "gmm_regime_assignments.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing assignments file: {path}")
        out_series.append(_load_assignment_dates_by_regime(path, regime))
    return out_series


def save_regime_month_timeline(
    output_dir: str | Path | None = None,
) -> None:
    """Scatter timeline: vlines (k=2 R0) and markers (k=4 R1–R3) on month dates."""
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    d_k2r0, d_r1, d_r2, d_r3 = _load_regime_timeline_date_series(out)
    t_k2 = [pd.Timestamp(t) for t in d_k2r0]
    t_r1 = [pd.Timestamp(t) for t in d_r1]
    t_r2 = [pd.Timestamp(t) for t in d_r2]
    t_r3 = [pd.Timestamp(t) for t in d_r3]
    c_r1, c_r2, c_r3 = "#d62728", "#2ca02c", "#9467bd"

    shapes: list[dict[str, Any]] = [
        {
            "type": "line",
            "x0": tx,
            "x1": tx,
            "xref": "x",
            "y0": -0.3,
            "y1": 3.3,
            "yref": "y",
            "line": {"color": "#000000", "width": 1},
        }
        for tx in t_k2
    ]
    fig = go.Figure()
    # Legend for k=2 R0 (vertical lines) — decoy (hidden from frame via legendonly)
    fig.add_trace(
        go.Scatter(
            x=[pd.Timestamp("2000-12-15", tz="UTC"), pd.Timestamp("2000-12-16", tz="UTC")],
            y=[-1.0, -1.0],
            mode="lines",
            name="k=2 R0",
            line=dict(color="#000000", width=2),
            showlegend=True,
            visible="legendonly",
        )
    )
    if t_r1:
        fig.add_trace(
            go.Scatter(
                x=t_r1,
                y=[1.0] * len(t_r1),
                mode="markers",
                name="k=4 R1",
                marker=dict(size=10, color=c_r1, line=dict(width=0)),
            )
        )
    if t_r2:
        fig.add_trace(
            go.Scatter(
                x=t_r2,
                y=[2.0] * len(t_r2),
                mode="markers",
                name="k=4 R2",
                marker=dict(size=10, color=c_r2, line=dict(width=0)),
            )
        )
    if t_r3:
        fig.add_trace(
            go.Scatter(
                x=t_r3,
                y=[3.0] * len(t_r3),
                mode="markers",
                name="k=4 R3",
                marker=dict(size=10, color=c_r3, line=dict(width=0)),
            )
        )
    x_tickvals = pd.to_datetime(
        [f"{y}-01-01" for y in range(2003, 2027)], utc=True
    )
    sub = (
        "Black vertical lines mark months in k=2 Regime 0 (crisis). Colored dots mark "
        "months in k=4 Regimes 1 (red), 2 (green), 3 (purple). Overlapping months appear "
        "as both a black line and a colored dot."
    )
    title_main = (
        "Regime Month Timeline — k=2 R0 (baseline, black vertical lines) vs "
        "k=4 R1/R2/R3 (colored dots)"
    )
    fig.update_layout(
        title=dict(
            text=f"{title_main}<br><sup>{sub}</sup>",
        ),
        template="plotly_white",
        height=520,
        width=1200,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        shapes=shapes,
    )
    fig.update_xaxes(
        range=[
            pd.Timestamp("2003-01-01", tz="UTC"),
            pd.Timestamp("2026-12-31", tz="UTC"),
        ],
        title="Date",
        tickmode="array",
        tickvals=x_tickvals,
        ticktext=[str(y) for y in range(2003, 2027)],
    )
    fig.update_yaxes(
        range=[-0.45, 3.45],
        tickmode="array",
        tickvals=[0.0, 1.0, 2.0, 3.0],
        ticktext=["k=2 R0", "k=4 R1", "k=4 R2", "k=4 R3"],
        title="",
    )
    tpath = out / "regime_month_timeline"
    _write_plotly_html_png(fig, tpath, width=1200, height=520)
    print(f"Saved: {tpath.with_suffix('.html')}\n", flush=True)


def _gmm_matched_label_agreement_rate(
    y1: np.ndarray, y2: np.ndarray, k: int
) -> float:
    """Fraction of months where hard labels match after an optimal label permutation on *y2*.

    Uses :func:`scipy.optimize.linear_sum_assignment` on the confusion count matrix
    to maximize the number of co-assigned (same true cluster after relabeling *y2*).
    """
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    n = int(len(y1))
    if n == 0 or len(y2) != n:
        return 0.0
    C = np.zeros((k, k), dtype=np.int64)
    for a in range(k):
        for b in range(k):
            C[a, b] = int(((y1 == a) & (y2 == b)).sum())
    row_ind, col_ind = linear_sum_assignment(-C.astype(float))
    return float(C[row_ind, col_ind].sum() / n)


def _gmm_seed_stability_flag(bic_rel_std: float, mean_agr: float) -> str:
    """Classify run-to-run BIC scale noise vs. mean paired label agreement."""
    if bic_rel_std < 0.001 and mean_agr > 0.90:
        return "Robust"
    if bic_rel_std >= 0.01 or mean_agr < 0.75:
        return "Unstable"
    if (0.001 <= bic_rel_std < 0.01) or (0.75 <= mean_agr <= 0.90):
        return "Moderate"
    return "Moderate"


def gmm_seed_sensitivity_test(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Fit GMMs across seeds; summarize BIC stability and hard-label agreement per *k*.

    Uses the same standardized five-factor design matrix as
    :func:`run_gmm_regime_detection` (``_assemble_gmm_features`` + ``StandardScaler``).
    For each *k* and each seed, records log-likelihood, AIC, BIC, and hard labels.
    Paired label agreement uses optimal permutation matching
    :func:`_gmm_matched_label_agreement_rate`.

    Writes:

    * ``seed_sensitivity.html`` — summary table.
    * ``seed_sensitivity_raw.csv`` — one row per (*k*, seed) with metrics and
      comma-separated ``hard_labels``.

    Args:
        output_dir: GMM output root (default: :const:`OUTPUT_DIR`).

    Returns:
        Dict with ``summary`` DataFrame, ``raw`` DataFrame, ``per_k`` detail, and ``paths``.
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    raw_panel = _assemble_gmm_features()
    X_raw = raw_panel[list(FACTOR_RAW)].values.astype(float)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_raw)
    n_samples, _n_feat = X_std.shape

    seeds = list(GMM_SEED_SENSITIVITY_SEEDS)
    ks = [2, 3, 4, 5]
    n_seeds = len(seeds)

    raw_rows: list[dict[str, Any]] = []
    # labels_per_k[k] -> list of (seed, hard_array) in seed order
    labels_per_k: dict[int, list[tuple[int, np.ndarray]]] = {k: [] for k in ks}

    for k in ks:
        for seed in seeds:
            g = GaussianMixture(
                n_components=k,
                covariance_type="full",
                n_init=GMM_N_INIT,
                random_state=seed,
                max_iter=GMM_MAX_ITER,
            )
            g.fit(X_std)
            hard = g.predict(X_std).astype(int)
            ll = float(g.score(X_std)) * n_samples
            aic = float(g.aic(X_std))
            bic = float(g.bic(X_std))
            ok = bool(getattr(g, "converged_", True))
            n_iter = int(getattr(g, "n_iter_", -1) or -1)
            labels_str = ",".join(str(int(x)) for x in hard.tolist())
            raw_rows.append(
                {
                    "k": k,
                    "random_state": seed,
                    "n_samples": n_samples,
                    "log_likelihood": ll,
                    "AIC": aic,
                    "BIC": bic,
                    "converged": ok,
                    "n_iter_": n_iter,
                    "hard_labels": labels_str,
                }
            )
            labels_per_k[k].append((seed, hard))

    raw_df = pd.DataFrame(raw_rows)
    raw_path = out / "seed_sensitivity_raw.csv"
    raw_df.to_csv(raw_path, index=False)
    print(f"Saved: {raw_path}\n", flush=True)

    summary_rows: list[dict[str, Any]] = []
    per_k_detail: dict[str, Any] = {}

    for k in ks:
        sub = raw_df[raw_df["k"] == k]
        bics = sub["BIC"].to_numpy(dtype=float)
        aics = sub["AIC"].to_numpy(dtype=float)
        bic_mean = float(np.mean(bics))
        bic_std = float(np.std(bics, ddof=1)) if n_seeds > 1 else 0.0
        bic_min = float(np.min(bics))
        bic_max = float(np.max(bics))
        aic_mean = float(np.mean(aics))
        aic_std = float(np.std(aics, ddof=1)) if n_seeds > 1 else 0.0
        aic_min = float(np.min(aics))
        aic_max = float(np.max(aics))
        den = max(abs(bic_mean), 1e-12)
        bic_rel_std = float(bic_std / den)

        pairs: list[float] = []
        labs = labels_per_k[k]
        for i in range(n_seeds):
            for j in range(i + 1, n_seeds):
                _, h_i = labs[i]
                _, h_j = labs[j]
                pairs.append(
                    _gmm_matched_label_agreement_rate(h_i, h_j, k)
                )
        mean_agr = float(np.mean(pairs)) if pairs else 0.0
        flag = _gmm_seed_stability_flag(bic_rel_std, mean_agr)

        seed_to_bic = {int(s): float(b) for s, b in zip(sub["random_state"], bics, strict=True)}
        best_seed = int(min(seed_to_bic, key=lambda s: seed_to_bic[s]))
        worst_seed = int(max(seed_to_bic, key=lambda s: seed_to_bic[s]))
        per_k_detail[str(k)] = {
            "BIC_by_seed": seed_to_bic,
            "best_BIC_seed": best_seed,
            "worst_BIC_seed": worst_seed,
            "AIC": {"mean": aic_mean, "std": aic_std, "min": aic_min, "max": aic_max},
            "BIC": {"mean": bic_mean, "std": bic_std, "min": bic_min, "max": bic_max},
            "mean_pairwise_agreement": mean_agr,
        }

        summary_rows.append(
            {
                "k": k,
                "BIC mean": f"{bic_mean:.4f}",
                "BIC std": f"{bic_std:.4f}",
                "BIC range": f"{bic_min:.4f} — {bic_max:.4f}",
                "Mean agreement rate": f"{mean_agr:.4f}",
                "Stability flag": flag,
            }
        )

    display_df = pd.DataFrame(summary_rows)
    path_html = out / "seed_sensitivity"
    _save_styled_plotly_table(
        display_df,
        "GMM seed sensitivity — BIC & hard-label agreement (10 seeds per k)",
        path_html,
        height=max(500, 80 + 28 * (len(display_df) + 3)),
        column_align=["left", "right", "right", "left", "right", "left"],
    )
    print(f"Saved: {path_html.with_suffix('.html')}\n", flush=True)

    print("\n" + "=" * 80)
    print("GMM seed sensitivity — summary (lower BIC is better; agreement = mean pairwise)")
    print("=" * 80)
    print(display_df.to_string(index=False), flush=True)
    print("\nAIC (mean, std, min, max) per k:", flush=True)
    for k in ks:
        a = per_k_detail[str(k)]["AIC"]
        print(
            f"  k={k}  mean={a['mean']:.4f}  std={a['std']:.4f}  "
            f"min={a['min']:.4f}  max={a['max']:.4f}",
            flush=True,
        )
    for k in ks:
        d = per_k_detail[str(k)]
        s_map = d["BIC_by_seed"]
        bvals = "  ".join(f"{s}→{s_map[s]:.2f}" for s in seeds)
        print(
            f"\n--- k = {k}  |  BIC by seed: {bvals}",
            flush=True,
        )
        print(
            f"  Best BIC (min):  seed {d['best_BIC_seed']}  ({s_map[d['best_BIC_seed']]:.4f})",
            flush=True,
        )
        print(
            f"  Worst BIC (max): seed {d['worst_BIC_seed']}  ({s_map[d['worst_BIC_seed']]:.4f})",
            flush=True,
        )
    print("=" * 80 + "\n", flush=True)

    return {
        "summary": display_df,
        "raw": raw_df,
        "per_k": per_k_detail,
        "paths": {
            "html": path_html.with_suffix(".html"),
            "raw_csv": raw_path,
        },
    }


def _align_gmm_labels_hungarian(
    reference: np.ndarray, y: np.ndarray, k: int
) -> np.ndarray:
    """Map *y* cluster ids onto *reference* ids via a Hungarian match on the confusion matrix."""
    C = np.zeros((k, k), dtype=np.int64)
    for i in range(k):
        for j in range(k):
            C[i, j] = int(((reference == i) & (y == j)).sum())
    row_ind, col_ind = linear_sum_assignment(-C.astype(float))
    inv = np.empty(k, dtype=int)
    for t in range(k):
        inv[col_ind[t]] = int(row_ind[t])
    return inv[np.asarray(y, dtype=int)]


def k_per_regime_stability(
    k: int,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """GMM with *k* components: per-seed regime counts after Hungarian alignment to ref (seed=42).

    For each of :data:`GMM_SEED_SENSITIVITY_SEEDS`, fits on the same standardized
    five-factor matrix as the main GMM. Non-reference seeds align to the reference
    labels via :func:`_align_gmm_labels_hungarian`. Writes
    ``k<k>_per_regime_stability.html`` by default.

    Args:
        k: Number of mixture components (must be at least 2).
        output_dir: GMM output root (default: :const:`OUTPUT_DIR`).

    Returns:
        Dict with ``k``, ``table`` DataFrame, ``path`` to HTML, ``reference`` array,
        month ``index``, ``n_ref`` counts, ``stability_pct`` (per-regime 0--100, NaN
        if empty regime), and ``M`` (counts matrix, one row per seed).
    """
    if k < 2:
        raise ValueError("k_per_regime_stability: k must be >= 2")
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    raw_panel = _assemble_gmm_features()
    X_raw = raw_panel[list(FACTOR_RAW)].values.astype(float)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_raw)
    n_samples, _n_feat = X_std.shape
    month_index = raw_panel.index

    seeds = list(GMM_SEED_SENSITIVITY_SEEDS)
    if GMM_RANDOM_STATE not in seeds:
        raise ValueError("k_per_regime_stability: GMM_RANDOM_STATE not in GMM_SEED_SENSITIVITY_SEEDS")
    ref_seed = GMM_RANDOM_STATE
    g_ref = GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=GMM_N_INIT,
        random_state=ref_seed,
        max_iter=GMM_MAX_ITER,
    )
    g_ref.fit(X_std)
    ref = g_ref.predict(X_std).astype(int)

    row_dicts: list[dict[str, str]] = []
    aligned_by_seed: list[tuple[int, np.ndarray]] = []

    for s in seeds:
        if s == ref_seed:
            aligned = ref.copy()
        else:
            g = GaussianMixture(
                n_components=k,
                covariance_type="full",
                n_init=GMM_N_INIT,
                random_state=s,
                max_iter=GMM_MAX_ITER,
            )
            g.fit(X_std)
            y = g.predict(X_std).astype(int)
            aligned = _align_gmm_labels_hungarian(ref, y, k)
        aligned_by_seed.append((s, aligned))
        counts = np.bincount(aligned, minlength=k)[:k].astype(int)
        label = f"seed_{s} (reference)" if s == ref_seed else f"seed_{s}"
        row = {"Seed": label, **{f"Regime {j}": str(int(c)) for j, c in enumerate(counts)}}
        row_dicts.append(row)

    ref_row = next(r for r in row_dicts if "(reference)" in r["Seed"])
    other_rows = [r for r in row_dicts if r is not ref_row]
    row_dicts = [ref_row] + other_rows
    ref_first = [(ref_seed, ref)] + [
        (s, al) for s, al in aligned_by_seed if s != ref_seed
    ]
    aligned_by_seed = ref_first

    M = np.zeros((len(seeds), k), dtype=float)
    for r, (_s, al) in enumerate(aligned_by_seed):
        for j in range(k):
            M[r, j] = float((al == j).sum())

    n_ref = np.bincount(ref, minlength=k)[:k]
    stability_cells: list[str] = []
    stability_pct: np.ndarray = np.full(k, np.nan, dtype=float)
    for r in range(k):
        nr = int(n_ref[r])
        if nr == 0:
            stability_cells.append("—")
            continue
        fracs: list[float] = []
        for s, al in aligned_by_seed:
            if s == ref_seed:
                continue
            hit = int(((ref == r) & (al == r)).sum())
            fracs.append(hit / float(nr))
        spct = 100.0 * float(np.mean(fracs))
        stability_pct[r] = spct
        stability_cells.append(f"{spct:.1f}%")

    mean_row: dict[str, str] = {
        "Seed": "Mean",
        **{f"Regime {j}": f"{float(M[:, j].mean()):.2f}" for j in range(k)},
    }
    if len(seeds) >= 2:
        std_row: dict[str, str] = {
            "Seed": "Std",
            **{f"Regime {j}": f"{float(M[:, j].std(ddof=1)):.2f}" for j in range(k)},
        }
    else:
        std_row = {"Seed": "Std", **{f"Regime {j}": "—" for j in range(k)}}
    st_row = {
        "Seed": "Stability %",
        **{f"Regime {j}": stability_cells[j] for j in range(k)},
    }

    table_rows = row_dicts + [mean_row, std_row, st_row]
    col_order = ["Seed"] + [f"Regime {j}" for j in range(k)]
    table_df = pd.DataFrame(table_rows)[col_order]
    p_stem = out / f"k{k}_per_regime_stability"
    nrows_tbl = int(len(table_df))
    fig_h = min(900, max(450, 88 + 24 * nrows_tbl + 95))
    col_align = ["left"] + ["right"] * k
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=list(table_df.columns),
                    fill_color="#f0f0f0",
                    align=col_align,
                    font=dict(size=12, family="Open Sans, sans-serif"),
                ),
                cells=dict(
                    values=[table_df[c].tolist() for c in table_df.columns],
                    align=col_align,
                    font=dict(size=11, family="Open Sans, sans-serif"),
                ),
            )
        ]
    )
    foot_text = (
        "Months per regime after Hungarian alignment to reference (seed=42).<br>"
        "Stability % = mean over 9 other seeds of the fraction of reference regime r "
        "months that remain in regime r after alignment.<br>"
        "Note: when N_ref is very small (≤ 2), the stability figure may appear high but "
        "reflects only a few outlier months being consistently isolated."
    )
    fig.update_layout(
        title=dict(text=f"k={k} GMM Per-Regime Stability", font=dict(size=16)),
        template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=60),
        height=fig_h,
        autosize=True,
    )
    fig.add_annotation(
        text=foot_text,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.02,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(size=11, family="Open Sans, sans-serif"),
    )
    html_path = p_stem.with_suffix(".html")
    _ensure_output_dir(html_path.parent)
    fig.write_html(
        str(html_path),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    print(
        f"\nSaved: {html_path}\n"
        f"\nk={k} per-regime stability — reference seed {ref_seed}, n={n_samples} months\n",
        flush=True,
    )
    print(table_df.to_string(index=False), flush=True)
    print(flush=True)

    return {
        "k": k,
        "table": table_df,
        "path": html_path,
        "reference": ref,
        "index": month_index,
        "n_ref": n_ref,
        "stability_pct": stability_pct,
        "M": M,
    }


def k5_per_regime_stability(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Backward-compatible alias for :func:`k_per_regime_stability` with *k* = 5."""
    return k_per_regime_stability(5, output_dir=output_dir)


CRISIS_CLUSTER_MERGED_ID: int = 2
"""In the 3-regime merged view, labels 2, 3, 4 from k=5 map to this id (crisis_cluster)."""


def _merge_k5_labels_to_crisis_cluster(y: np.ndarray) -> np.ndarray:
    """Map k=5 hard labels onto 3 regimes: 0→0, 1→1, {2,3,4}→CRISIS_CLUSTER_MERGED_ID."""
    z = np.asarray(y, dtype=int).copy()
    z[np.isin(z, (2, 3, 4))] = CRISIS_CLUSTER_MERGED_ID
    return z


def _per_regime_stability_pct_core(
    ref: np.ndarray,
    aligned_by_seed: list[tuple[int, np.ndarray]],
    ref_seed: int,
    k_regimes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference counts and stability % per regime (mean over non-reference seeds)."""
    ref = np.asarray(ref, dtype=int)
    n_ref = np.bincount(ref, minlength=k_regimes)[:k_regimes].astype(int)
    stability_pct = np.full(k_regimes, np.nan, dtype=float)
    for r in range(k_regimes):
        nr = int(n_ref[r])
        if nr == 0:
            continue
        fracs: list[float] = []
        for s, al in aligned_by_seed:
            if int(s) == int(ref_seed):
                continue
            al = np.asarray(al, dtype=int)
            hit = int(((ref == r) & (al == r)).sum())
            fracs.append(hit / float(nr))
        stability_pct[r] = 100.0 * float(np.mean(fracs))
    return n_ref, stability_pct


def k5_merged_crisis_stability(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """k=5 GMM with R2+R3+R4 merged into one ``crisis_cluster``; stability vs un-merged k=5.

    Reuses the same feature matrix and ten seeds as :func:`k_per_regime_stability`.
    After Hungarian alignment of each seed to reference (seed :data:`GMM_RANDOM_STATE`),
    labels 2–4 are merged to a single regime id (:const:`CRISIS_CLUSTER_MERGED_ID`).

    Writes ``k5_merged_crisis_stability.html`` and returns un-merged / merged metrics and BIC stats.

    Args:
        output_dir: GMM output root (default :const:`OUTPUT_DIR`).

    Returns:
        Dict with ``n_ref_5``, ``stability_pct_5``, ``n_ref_merged``, ``stability_pct_merged``,
        ``bic_mean``, ``bic_std``, ``bic_by_seed``, ``M5``, ``M_merged``, ``path``, etc.
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    k = 5
    k_m = 3
    raw_panel = _assemble_gmm_features()
    X_raw = raw_panel[list(FACTOR_RAW)].values.astype(float)
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X_raw)
    n_samples, _ = X_std.shape

    seeds = list(GMM_SEED_SENSITIVITY_SEEDS)
    ref_seed = GMM_RANDOM_STATE
    if ref_seed not in seeds:
        raise ValueError("k5_merged_crisis_stability: GMM_RANDOM_STATE must be in GMM_SEED_SENSITIVITY_SEEDS")

    g_ref = GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=GMM_N_INIT,
        random_state=ref_seed,
        max_iter=GMM_MAX_ITER,
    )
    g_ref.fit(X_std)
    ref = g_ref.predict(X_std).astype(int)
    bic_vals: dict[int, float] = {ref_seed: float(g_ref.bic(X_std))}

    aligned_by_seed_5: list[tuple[int, np.ndarray]] = []
    for s in seeds:
        if int(s) == int(ref_seed):
            aligned_by_seed_5.append((int(s), ref.copy()))
            continue
        g = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=GMM_N_INIT,
            random_state=int(s),
            max_iter=GMM_MAX_ITER,
        )
        g.fit(X_std)
        bic_vals[int(s)] = float(g.bic(X_std))
        y = g.predict(X_std).astype(int)
        aligned = _align_gmm_labels_hungarian(ref, y, k)
        aligned_by_seed_5.append((int(s), aligned))

    n_seeds = len(seeds)
    M5 = np.zeros((n_seeds, k), dtype=float)
    for r, (_s, al) in enumerate(aligned_by_seed_5):
        for j in range(k):
            M5[r, j] = float((al == j).sum())

    n_ref_5, stability_pct_5 = _per_regime_stability_pct_core(
        ref,
        aligned_by_seed_5,
        ref_seed,
        k,
    )

    aligned_merged: list[tuple[int, np.ndarray]] = [
        (s, _merge_k5_labels_to_crisis_cluster(al)) for s, al in aligned_by_seed_5
    ]
    ref_m = _merge_k5_labels_to_crisis_cluster(ref)

    Mm = np.zeros((n_seeds, k_m), dtype=float)
    for r, (_s, al) in enumerate(aligned_merged):
        for j in range(k_m):
            Mm[r, j] = float((al == j).sum())

    n_ref_m, stability_pct_m = _per_regime_stability_pct_core(
        ref_m,
        aligned_merged,
        ref_seed,
        k_m,
    )

    bic_arr = np.array([bic_vals[int(s)] for s in seeds], dtype=float)
    bic_mean = float(np.mean(bic_arr))
    bic_std = float(np.std(bic_arr, ddof=1)) if n_seeds > 1 else 0.0

    cluster_names_m = ["R0", "R1", "crisis_cluster"]
    rows1: list[dict[str, str]] = []
    for j in range(k_m):
        nr = int(n_ref_m[j])
        st = stability_pct_m[j]
        st_s = "—" if not np.isfinite(st) or nr == 0 else f"{st:.1f}%"
        mn = float(Mm[:, j].mean())
        sd = float(Mm[:, j].std(ddof=1)) if n_seeds > 1 else 0.0
        rows1.append(
            {
                "Cluster": cluster_names_m[j],
                "N (reference)": str(nr) if nr > 0 else "—",
                "Mean N": f"{mn:.2f}",
                "Std N": f"{sd:.2f}",
                "Stability %": st_s,
            }
        )

    df1 = pd.DataFrame(rows1)

    # Section 2: un-merged vs merged
    rows2 = [
        {
            "Regime": "R0",
            "Stability % (un-merged)": f"{stability_pct_5[0]:.1f}%"
            if np.isfinite(stability_pct_5[0])
            else "—",
            "Stability % (merged)": f"{stability_pct_m[0]:.1f}%"
            if np.isfinite(stability_pct_m[0])
            else "—",
        },
        {
            "Regime": "R1",
            "Stability % (un-merged)": f"{stability_pct_5[1]:.1f}%"
            if np.isfinite(stability_pct_5[1])
            else "—",
            "Stability % (merged)": f"{stability_pct_m[1]:.1f}%"
            if np.isfinite(stability_pct_m[1])
            else "—",
        },
        {
            "Regime": "R2",
            "Stability % (un-merged)": f"{stability_pct_5[2]:.1f}%"
            if np.isfinite(stability_pct_5[2])
            else "—",
            "Stability % (merged)": "—",
        },
        {
            "Regime": "R3",
            "Stability % (un-merged)": f"{stability_pct_5[3]:.1f}%"
            if np.isfinite(stability_pct_5[3])
            else "—",
            "Stability % (merged)": "—",
        },
        {
            "Regime": "R4",
            "Stability % (un-merged)": f"{stability_pct_5[4]:.1f}%"
            if np.isfinite(stability_pct_5[4])
            else "—",
            "Stability % (merged)": "—",
        },
        {
            "Regime": "crisis_cluster (R2+R3+R4)",
            "Stability % (un-merged)": "—",
            "Stability % (merged)": f"{stability_pct_m[2]:.1f}%"
            if np.isfinite(stability_pct_m[2])
            else "—",
        },
    ]
    df2 = pd.DataFrame(rows2)

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.44, 0.56],
        vertical_spacing=0.07,
        specs=[[{"type": "table"}], [{"type": "table"}]],
        subplot_titles=(
            "Merged 3-cluster structure (R2+R3+R4 → crisis_cluster)",
            "Comparison with un-merged k=5",
        ),
    )
    col_align_1 = ["left", "right", "right", "right", "right"]
    col_align_2 = ["left", "right", "right"]
    fig.add_trace(
        go.Table(
            header=dict(
                values=list(df1.columns),
                fill_color="#f0f0f0",
                align=col_align_1,
                font=dict(size=12, family="Open Sans, sans-serif"),
            ),
            cells=dict(
                values=[df1[c].tolist() for c in df1.columns],
                align=col_align_1,
                font=dict(size=11, family="Open Sans, sans-serif"),
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Table(
            header=dict(
                values=list(df2.columns),
                fill_color="#f0f0f0",
                align=col_align_2,
                font=dict(size=12, family="Open Sans, sans-serif"),
            ),
            cells=dict(
                values=[df2[c].tolist() for c in df2.columns],
                align=col_align_2,
                font=dict(size=11, family="Open Sans, sans-serif"),
            ),
        ),
        row=2,
        col=1,
    )
    foot = (
        "R3 (2 months) and R4 (1 month) are single-/two-month outliers with extreme factor values that GMM "
        "separates from R2 due to fitting tail behavior. All three regimes occupy high-factor-volatility "
        "regions of factor space and are economically interpretable as crisis-related. Merging them yields "
        "a more stable empirical regime structure."
    )
    bic_note = (
        f"BIC (same k=5 fits, unchanged by merge): "
        f"{bic_mean:.4f} ± {bic_std:.4f} across {n_seeds} seeds"
    )
    fig.update_layout(
        title=dict(
            text=(
                "k=5 Stability with R2+R3+R4 Merged into Single Crisis Cluster<br>"
                f"<sup>{bic_note}</sup>"
            ),
            font=dict(size=16),
        ),
        template="plotly_white",
        margin=dict(l=20, r=20, t=110, b=120),
        height=780,
        autosize=True,
    )
    fig.add_annotation(
        text=foot,
        xref="paper",
        yref="paper",
        x=0,
        y=-0.02,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(size=11, family="Open Sans, sans-serif"),
    )
    html_path = out / "k5_merged_crisis_stability.html"
    _ensure_output_dir(html_path.parent)
    fig.write_html(
        str(html_path),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True},
    )
    print(f"\nSaved: {html_path}\n", flush=True)

    seed_order = list(seeds)
    n_crisis_per_seed = [int(Mm[r, CRISIS_CLUSTER_MERGED_ID]) for r in range(n_seeds)]
    n_tot_crisis_ref = int(np.sum(ref_m == CRISIS_CLUSTER_MERGED_ID))

    print(
        "Per-seed crisis_cluster N (merged, after Hungarian align to ref): "
        + "  ".join(f"{sd}:{nv}" for sd, nv in zip(seed_order, n_crisis_per_seed, strict=True)),
        flush=True,
    )
    print(
        f"Merged crisis_cluster stability: {stability_pct_m[CRISIS_CLUSTER_MERGED_ID]:.1f}%",
        flush=True,
    )
    print(
        f"Comparison — k=5 R2 stability (un-merged): {stability_pct_5[2]:.1f}%  vs  "
        f"crisis_cluster stability (merged): {stability_pct_m[CRISIS_CLUSTER_MERGED_ID]:.1f}%",
        flush=True,
    )
    print(
        f"Reference seed {ref_seed}: total months in crisis_cluster "
        f"(R2+R3+R4) = {n_tot_crisis_ref}",
        flush=True,
    )
    print(
        f"k=5 BIC across {n_seeds} seeds: mean={bic_mean:.4f} ± {bic_std:.4f}\n",
        flush=True,
    )

    return {
        "k": k,
        "bic_by_seed": bic_vals,
        "bic_mean": bic_mean,
        "bic_std": bic_std,
        "n_ref_5": n_ref_5,
        "stability_pct_5": stability_pct_5,
        "n_ref_merged": n_ref_m,
        "stability_pct_merged": stability_pct_m,
        "M5": M5,
        "M_merged": Mm,
        "reference_5": ref,
        "reference_merged": ref_m,
        "n_crisis_per_seed": {
            sd: nv for sd, nv in zip(seed_order, n_crisis_per_seed, strict=True)
        },
        "path": html_path,
        "section1_table": df1,
        "section2_table": df2,
    }


def _per_regime_robustness_flag(
    n_ref: int, stability_pct: float
) -> str:
    """Per-regime flag for the cross-*k* summary table."""
    if n_ref < 10:
        return "Noise (small N)"
    if stability_pct < 70.0:
        return "Unstable"
    if stability_pct >= 90.0:
        return "Robust"
    return "Moderate"


def run_all_k_per_regime_stability(
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run :func:`k_per_regime_stability` for *k* in 2..5, write one HTML per *k* plus a summary.

    Also writes ``per_regime_stability_summary.html`` and prints cross-*k* robust regime
    lines (stability ≥ 90%, N_ref ≥ 10).
    """
    out = _ensure_output_dir(output_dir or OUTPUT_DIR)
    ks: tuple[int, ...] = (2, 3, 4, 5)
    results: dict[int, dict[str, Any]] = {}
    for k in ks:
        results[k] = k_per_regime_stability(k, output_dir=out)

    summary_rows: list[dict[str, Any]] = []
    for k in ks:
        r = results[k]
        n_ref = r["n_ref"]
        st = r["stability_pct"]
        mmat = r["M"]
        for rid in range(k):
            nr = int(n_ref[rid])
            s_pct = st[rid]
            if not np.isfinite(s_pct) or (nr == 0):
                s_display = "—"
                s_sort = -1.0
                n_mean = float("nan")
                n_std = float("nan")
                flag = "Noise (small N)" if nr < 10 else "Unstable"
            else:
                s_display = f"{s_pct:.1f}%"
                s_sort = float(s_pct)
                n_mean = float(mmat[:, rid].mean())
                n_std = float(mmat[:, rid].std(ddof=1)) if mmat.shape[0] > 1 else 0.0
                flag = _per_regime_robustness_flag(nr, float(s_pct))
            summary_rows.append(
                {
                    "k": k,
                    "Regime ID": rid,
                    "N (reference)": nr,
                    "Mean N (across seeds)": n_mean,
                    "Std N": n_std,
                    "Stability %": s_display,
                    "Stability sort": s_sort,
                    "Robustness flag": flag,
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    sum_df = sum_df.sort_values(
        by=["k", "Stability sort"],
        ascending=[True, False],
    ).drop(columns=["Stability sort"])
    display_sum = sum_df.copy()
    display_sum["k"] = display_sum["k"].map(lambda x: str(int(x)))
    display_sum["Regime ID"] = display_sum["Regime ID"].map(lambda x: str(int(x)))
    display_sum["N (reference)"] = display_sum["N (reference)"].map(
        lambda x: str(int(x)) if pd.notna(x) and int(x) >= 0 else "—"
    )
    for col in ("Mean N (across seeds)", "Std N"):
        display_sum[col] = display_sum[col].map(
            lambda v: f"{v:.2f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"
        )
    out_sum = out / "per_regime_stability_summary"
    _save_styled_plotly_table(
        display_sum,
        "Per-regime seed stability (all k, reference = seed 42)",
        out_sum,
        height=max(500, 80 + 28 * (len(display_sum) + 2)),
        column_align=["right", "right", "right", "right", "right", "right", "left"],
    )
    spath = out_sum.with_suffix(".html")
    print(
        f"Saved: {spath}\n",
        flush=True,
    )

    # Cross-k: robust (≥90% stability, N_ref ≥ 10) with date span of reference regime
    robust_list: list[tuple[int, int, str, str]] = []
    for k in ks:
        r = results[k]
        ref = r["reference"]
        idx = r["index"]
        n_ref = r["n_ref"]
        stp = r["stability_pct"]
        for rid in range(k):
            nr = int(n_ref[rid])
            spx = stp[rid]
            if (
                np.isfinite(spx)
                and spx >= 90.0
                and nr >= 10
            ):
                msk = ref == rid
                dom = _format_date_ranges(idx, msk)
                robust_list.append(
                    (k, int(rid), dom, f"{spx:.1f}%")
                )
    print("\n" + "=" * 72)
    print("Cross-k robust regimes (Stability ≥ 90%, N_ref ≥ 10):")
    if not robust_list:
        print("  (none)\n", flush=True)
    else:
        for kk, drid, dom, sps in sorted(
            robust_list, key=lambda t: (t[0], -float(t[3].rstrip("%")))
        ):
            print(
                f"  k={kk}  Regime {drid}  |  {dom}  |  stability={sps}",
                flush=True,
            )
    print("=" * 72 + "\n", flush=True)

    return {
        "by_k": results,
        "summary": sum_df,
        "summary_path": spath,
        "robust_regimes": robust_list,
    }


def plot_crisis_era_alternation(
    output_dir: Path | str | None = None,
) -> Path:
    """Bar charts of gold returns in manual crisis-era windows with regime color-coding.

    Red = k=2 R0 (USD as safe haven); blue = k=3 R0 only (broader R0, not in k=2);
    light gray = neither within the window. No temporal ordering of regimes is implied.

    Args:
        output_dir: Base ``gmm_regime`` output folder (default :data:`OUTPUT_DIR`).

    Returns:
        Path to ``crisis_era_alternation.html``.
    """
    out_base = (
        Path(output_dir)
        if output_dir is not None
        else _ensure_output_dir(OUTPUT_DIR)
    )
    k2_path = out_base / "k2" / "gmm_regime_assignments.csv"
    k3_path = out_base / "k3" / "gmm_regime_assignments.csv"
    if not k2_path.is_file() or not k3_path.is_file():
        raise FileNotFoundError(
            f"Need both {k2_path} and {k3_path}. Run gmm_regime to generate them."
        )

    d2 = pd.read_csv(k2_path)
    d3 = pd.read_csv(k3_path)
    for name, d in (("k2", d2), ("k3", d3)):
        if "date" not in d.columns or "hard_label" not in d.columns:
            raise ValueError(
                f"{name} assignment CSV must include 'date' and 'hard_label'."
            )
    d2["date"] = pd.to_datetime(d2["date"], utc=True)
    d3["date"] = pd.to_datetime(d3["date"], utc=True)

    k2s = d2.rename(columns={"hard_label": "h2"})[
        ["date", "h2", "gold_log_return"]
    ]
    k3s = d3.rename(columns={"hard_label": "h3"})[["date", "h3"]]
    df = k2s.merge(k3s, on="date", how="inner").sort_values("date")
    if df.empty:
        raise ValueError("Empty merge between k2 and k3 assignment tables.")

    df = df.set_index("date", drop=False)
    c_red = "rgb(200, 40, 40)"
    c_blue = "rgb(25, 90, 200)"
    c_gray = "rgb(210, 210, 210)"
    y_r_min, y_r_max = -20.0, 15.0

    crisis_eras: list[tuple[pd.Timestamp, pd.Timestamp, str]] = [
        (
            pd.Timestamp("2007-07-01", tz="UTC"),
            pd.Timestamp("2010-07-31", tz="UTC"),
            "GFC + Eurozone 1.0",
        ),
        (
            pd.Timestamp("2011-08-01", tz="UTC"),
            pd.Timestamp("2012-06-30", tz="UTC"),
            "US downgrade + Euro 2.0",
        ),
        (
            pd.Timestamp("2013-04-01", tz="UTC"),
            pd.Timestamp("2013-06-30", tz="UTC"),
            "Taper Tantrum",
        ),
        (
            pd.Timestamp("2015-01-01", tz="UTC"),
            pd.Timestamp("2016-02-29", tz="UTC"),
            "CHF/oil/EM stress",
        ),
        (
            pd.Timestamp("2019-08-01", tz="UTC"),
            pd.Timestamp("2020-07-31", tz="UTC"),
            "Trade war + COVID",
        ),
        (
            pd.Timestamp("2022-03-01", tz="UTC"),
            pd.Timestamp("2022-10-31", tz="UTC"),
            "Russia + Fed tightening",
        ),
    ]

    def _month_end(ts_first: pd.Timestamp) -> pd.Timestamp:
        t = pd.Timestamp(ts_first)
        return pd.Timestamp(
            t.year,
            t.month,
            1,
            tz="UTC",
        ) + pd.offsets.MonthEnd(0)

    def _fmt_ym(t: pd.Timestamp) -> str:
        return f"{t.year:04d}-{t.month:02d}"

    subplot_titles: list[str] = []
    for i, (e0, e1, ename) in enumerate(crisis_eras, start=1):
        subplot_titles.append(
            f"Era {i}: {ename} ({_fmt_ym(e0)} to {_fmt_ym(e1)})"
        )

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=tuple(subplot_titles),
        vertical_spacing=0.09,
        horizontal_spacing=0.08,
    )

    for idx in range(len(crisis_eras)):
        e0, e1, _ename = crisis_eras[idx]
        row = idx // 2 + 1
        col = idx % 2 + 1
        month_starts = pd.date_range(
            e0,
            e1,
            freq="MS",
            inclusive="both",
        )
        x_dates: list[pd.Timestamp] = []
        y_pct: list[float] = []
        bar_colors: list[str] = []
        red_ret: list[float] = []
        blue_ret: list[float] = []
        gray_ret: list[float] = []
        for ms in month_starts:
            me = _month_end(ms)
            if me not in df.index:
                x_dates.append(me)
                y_pct.append(0.0)
                bar_colors.append(c_gray)
                continue
            row_ = df.loc[me]
            if isinstance(row_, pd.DataFrame):
                row_ = row_.iloc[0]
            h2 = int(row_["h2"])
            h3 = int(row_["h3"])
            gr = 100.0 * float(row_["gold_log_return"])
            x_dates.append(me)
            y_pct.append(gr)
            if h2 == 0:
                bar_colors.append(c_red)
                red_ret.append(gr)
            elif h3 == 0 and h2 != 0:
                bar_colors.append(c_blue)
                blue_ret.append(gr)
            else:
                bar_colors.append(c_gray)
                gray_ret.append(gr)

        n_tot = len(month_starts)
        n_red = int(np.sum([c == c_red for c in bar_colors]))
        n_blue = int(np.sum([c == c_blue for c in bar_colors]))
        n_gray = int(np.sum([c == c_gray for c in bar_colors]))
        m_red = float(np.nanmean(red_ret)) if red_ret else float("nan")
        m_bl = float(np.nanmean(blue_ret)) if blue_ret else float("nan")
        m_gy = float(np.nanmean(gray_ret)) if gray_ret else float("nan")

        def _mfmt(v: float) -> str:
            if not np.isfinite(v):
                return "n/a"
            return f"{v:+.2f}%"

        print(
            f"{subplot_titles[idx]}\n"
            f"  Total months in window: {n_tot}\n"
            f"  N red (k=2 R0, USD): {n_red}  |  N blue (k=3 R0 only): {n_blue}  |  N gray: {n_gray}\n"
            f"  Mean gold return — red: {_mfmt(m_red)}  |  blue: {_mfmt(m_bl)}  |  gray: {_mfmt(m_gy)}\n",
            flush=True,
        )

        fig.add_trace(
            go.Bar(
                x=x_dates,
                y=y_pct,
                showlegend=bool(idx == 0),
                name="Era return",
                marker_color=bar_colors,
                hovertemplate="%{x|%Y-%m}  %{y:.2f}%<extra></extra>",
            ),
            row=row,
            col=col,
        )
        fig.add_hline(
            y=0.0,
            line_dash="dash",
            line_color="gray",
            line_width=1,
            row=row,
            col=col,
        )
        fig.update_xaxes(
            range=[
                e0 - pd.Timedelta(days=5),
                e1 + pd.Timedelta(days=15),
            ],
            showgrid=True,
            tickformat="%Y-%m",
            row=row,
            col=col,
        )
        fig.update_yaxes(
            range=[y_r_min, y_r_max],
            showgrid=True,
            title_text="Gold monthly log return (%)"
            if col == 1
            else None,
            row=row,
            col=col,
        )

    sub_txt = (
        "Within each multi-year crisis era, the two regime types interleave month by month.<br>"
        "Red bars: gold sold for USD liquidity (k=2 R0, mean -0.93%/mo).<br>"
        "Blue bars: broader k=3 R0 only, factor pressures unwinding (mean +2.74%/mo)"
    )
    fig.update_layout(
        title=dict(
            text=(
                "Within-Era Alternation: USD-as-Safe-Haven (red) vs "
                "Gold-as-Safe-Haven Candidate (blue) Months<br><sup>" + sub_txt + "</sup>"
            ),
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        width=1200,
        height=1150,
        margin=dict(t=190, b=50),
        showlegend=False,
    )

    out = out_base / "crisis_era_alternation.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")
    print(f"Saved: {out}\n", flush=True)
    return out


def plot_k5_r0_r1_only_timeline(
    output_dir: Path | str | None = None,
) -> Path:
    """Stacked soft probabilities for k=5 R0 and R1 only (non-crisis regimes).

    Loads ``k5/gmm_regime_assignments.csv``, plots ``soft_prob_0`` and ``soft_prob_1``
    as stacked areas; remaining probability mass (R2/R3/R4) appears as empty band
    below 1.0.

    Args:
        output_dir: GMM chart root containing ``k5/gmm_regime_assignments.csv``.

    Returns:
        Path to ``k5_r0_r1_timeline.html``.
    """
    out_base = (
        Path(output_dir)
        if output_dir is not None
        else _ensure_output_dir(OUTPUT_DIR)
    )
    csv_path = out_base / "k5" / "gmm_regime_assignments.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing k=5 assignments CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    if "date" not in df.columns:
        raise ValueError("Assignments CSV must include 'date'.")
    if "soft_prob_0" not in df.columns or "soft_prob_1" not in df.columns:
        raise ValueError("Assignments CSV must include soft_prob_0 and soft_prob_1.")

    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date")
    dates = df["date"]
    p0 = df["soft_prob_0"].astype(float).to_numpy()
    p1 = df["soft_prob_1"].astype(float).to_numpy()
    p_stack_top = p0 + p1

    n_r0_dom = int(np.sum(p0 > 0.5))
    n_r1_dom = int(np.sum(p1 > 0.5))
    n_crisis_dom = int(np.sum(p_stack_top < 0.5))

    print(
        f"Months with prob_R0 > 0.5: {n_r0_dom}",
        flush=True,
    )
    print(
        f"Months with prob_R1 > 0.5: {n_r1_dom}",
        flush=True,
    )
    print(
        f"Months with prob_R0 + prob_R1 < 0.5 (crisis-dominant): {n_crisis_dom}",
        flush=True,
    )

    c_blue = "rgba(31, 119, 180, 0.6)"
    c_orange = "rgba(255, 127, 14, 0.6)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=p0,
            mode="lines",
            name="k=5 R0 (Pre-Crisis Calm)",
            fill="tozeroy",
            fillcolor=c_blue,
            line=dict(width=0),
            legendrank=1,
            hovertemplate=(
                "%{x|%Y-%m}<br>R0 prob %{y:.3f}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=p_stack_top,
            mode="lines",
            name="k=5 R1 (De-Dollarization Era)",
            fill="tonexty",
            fillcolor=c_orange,
            line=dict(width=0),
            legendrank=2,
            customdata=p1,
            hovertemplate=(
                "%{x|%Y-%m}<br>R1 prob %{customdata:.3f}<br>R0+R1 %{y:.3f}<extra></extra>"
            ),
        )
    )

    x_min = pd.Timestamp("2003-04-01", tz="UTC")
    x_max = pd.Timestamp("2026-02-28", tz="UTC")
    year_ticks = [
        pd.Timestamp(f"{y}-01-01", tz="UTC") for y in range(2003, 2028)
    ]

    fig.update_layout(
        title=dict(
            text="Soft Probability for k=5 Non-Crisis Regimes",
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        width=1200,
        height=500,
        margin=dict(t=72, b=120, l=60, r=30),
        legend=dict(
            orientation="h",
            traceorder="normal",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hovermode="x unified",
        showlegend=True,
    )
    fig.update_xaxes(
        range=[x_min, x_max],
        tickvals=year_ticks,
        tickformat="%Y",
        title="Date",
        showgrid=True,
    )
    fig.update_yaxes(
        range=[0.0, 1.05],
        title="Probability (R0 + R1)",
        showgrid=True,
    )
    fig.add_annotation(
        text=(
            "Stacked soft probabilities for k=5 R0 and R1.<br>"
            "Where the stack is below 1.0, the remaining probability mass is in the crisis regimes "
            "(R2/R3/R4)."
        ),
        xref="paper",
        yref="paper",
        x=0,
        y=-0.20,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(size=11),
    )

    out = out_base / "k5_r0_r1_timeline.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")
    print(f"Saved: {out}\n", flush=True)
    return out


def _resolve_hard_label_from_assignments(
    df: pd.DataFrame,
    anchor_months: list[str],
    regime_name: str,
) -> int:
    """Majority-vote ``hard_label`` at anchor calendar months in a saved assignments CSV."""
    if "date" not in df.columns or "hard_label" not in df.columns:
        raise ValueError("Assignments CSV must include 'date' and 'hard_label'.")
    work = df.copy()
    work["_date"] = pd.to_datetime(work["date"], utc=True)
    month_str = work["_date"].dt.strftime("%Y-%m")
    mask = month_str.isin(anchor_months)
    if not mask.any():
        raise ValueError(
            f"No anchor rows for {regime_name!r} (anchors={anchor_months})."
        )
    labels = work.loc[mask, "hard_label"].astype(int).to_numpy()
    unique_labels = np.unique(labels)
    counts = np.bincount(labels.astype(int))
    majority_label = int(np.argmax(counts))
    if len(unique_labels) > 1:
        msg = (
            f"WARNING: Anchor months for {regime_name} disagree: "
            f"{labels.tolist()}. Using majority vote → R{majority_label}."
        )
        print(msg, flush=True)
        logger.warning(msg)
    return majority_label


def _monthly_x_tick_labels_numeric(dates: pd.DatetimeIndex) -> list[str]:
    """Dense month tick labels: ``2``–``12``; January blank (year drawn via annotations)."""
    labels: list[str] = []
    for ts in dates:
        if ts.month == 1:
            labels.append("")
        else:
            labels.append(str(ts.month))
    return labels


def _add_january_year_xaxis_annotations(
    fig: go.Figure,
    dates: pd.DatetimeIndex,
    *,
    xref: str = "x",
) -> None:
    """Bold year labels at each January tick (month numbers use axis tickfont)."""
    for ts in dates:
        if ts.month != 1:
            continue
        fig.add_annotation(
            x=ts,
            xref=xref,
            yref="paper",
            y=0.01,
            yanchor="top",
            text=str(ts.year),
            showarrow=False,
            xanchor="center",
            font=dict(size=10, color="black", family="Arial Black, sans-serif"),
        )


def _regime_gold_return_bar_colors(
    in_regime: np.ndarray,
    gold_log_return: np.ndarray,
    *,
    pos_color: str,
    neg_color: str,
    off_color: str = "#e8e8e8",
) -> list[str]:
    """Map regime membership and return sign to bar fill colors."""
    colors: list[str] = []
    for active, ret in zip(in_regime, gold_log_return, strict=True):
        if not bool(active):
            colors.append(off_color)
        elif float(ret) >= 0.0:
            colors.append(pos_color)
        else:
            colors.append(neg_color)
    return colors


def plot_regime_gold_returns(
    output_dir: Path | str | None = None,
) -> Path:
    """Stacked bar charts of gold log returns for k=5 Pre-Crisis vs De-Dollarization months.

    Uses saved k=5 GMM assignment CSV (training through 2026-02) with per-regime anchor
    label resolution. The two non-crisis sub-regimes are mutually exclusive; crisis /
    outlier months appear gray in both panels.

    Args:
        output_dir: GMM chart root (default :data:`OUTPUT_DIR`).

    Returns:
        Path to ``regime_gold_returns.html``.
    """
    out_base = (
        Path(output_dir)
        if output_dir is not None
        else _ensure_output_dir(OUTPUT_DIR)
    )
    k5_path = out_base / "k5" / "gmm_regime_assignments.csv"
    if not k5_path.is_file():
        raise FileNotFoundError(
            f"Need {k5_path}. Run gmm_regime to generate it."
        )

    d5 = pd.read_csv(k5_path)
    for col in ("date", "hard_label", "gold_log_return"):
        if col not in d5.columns:
            raise ValueError(f"k=5 assignment CSV must include {col!r}.")

    pre_label = _resolve_hard_label_from_assignments(
        d5,
        ANCHOR_MONTHS_K5_STABLE[REGIME_PRE_CRISIS],
        REGIME_PRE_CRISIS,
    )
    de_label = _resolve_hard_label_from_assignments(
        d5,
        ANCHOR_MONTHS_K5_STABLE[REGIME_DE_DOLLAR],
        REGIME_DE_DOLLAR,
    )
    if pre_label == de_label:
        raise ValueError(
            f"k=5 anchor mapping collapsed: {REGIME_PRE_CRISIS} and "
            f"{REGIME_DE_DOLLAR} both map to R{pre_label}."
        )
    print(
        f"k=5 anchor mapping: R{pre_label} = {REGIME_PRE_CRISIS}, "
        f"R{de_label} = {REGIME_DE_DOLLAR}",
        flush=True,
    )

    d5["date"] = pd.to_datetime(d5["date"], utc=True)
    df = d5[["date", "hard_label", "gold_log_return"]].sort_values("date")
    if df.empty:
        raise ValueError("Empty k=5 assignment table.")

    dates = pd.DatetimeIndex(df["date"])
    returns = df["gold_log_return"].astype(float).to_numpy()
    h5 = df["hard_label"].astype(int).to_numpy()
    in_pre = h5 == pre_label
    in_de = h5 == de_label

    pre_colors = _regime_gold_return_bar_colors(
        in_pre,
        returns,
        pos_color="#2ca02c",
        neg_color="#d62728",
    )
    de_colors = _regime_gold_return_bar_colors(
        in_de,
        returns,
        pos_color="#1f77b4",
        neg_color="#ff7f0e",
    )

    n_pre = int(in_pre.sum())
    n_de = int(in_de.sum())
    n_both = int(np.sum(in_pre & in_de))
    print(
        f"Months in {REGIME_PRE_CRISIS} (R{pre_label}): {n_pre} / {len(df)}",
        flush=True,
    )
    print(
        f"Months in {REGIME_DE_DOLLAR} (R{de_label}): {n_de} / {len(df)}",
        flush=True,
    )
    if n_both != 0:
        logger.warning("Unexpected overlap between k=5 non-crisis regimes: %s months", n_both)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(
            f"Pre-Crisis Calm (k=5 R{pre_label}) — Gold Monthly Log Return",
            f"De-Dollarization Era (k=5 R{de_label}) — Gold Monthly Log Return",
        ),
    )
    hover = "%{x|%Y-%m}<br>log return %{y:.4f}<extra></extra>"
    fig.add_trace(
        go.Bar(
            x=dates,
            y=returns,
            marker_color=pre_colors,
            showlegend=False,
            hovertemplate=hover,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=dates,
            y=returns,
            marker_color=de_colors,
            showlegend=False,
            hovertemplate=hover,
        ),
        row=2,
        col=1,
    )
    for row in (1, 2):
        fig.add_hline(
            y=0.0,
            line_dash="dash",
            line_color="gray",
            line_width=1,
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="Log return", row=row, col=1)

    ticktext = _monthly_x_tick_labels_numeric(dates)
    fig.update_xaxes(
        tickvals=dates,
        ticktext=ticktext,
        tickangle=90,
        tickfont=dict(size=7, color="#999999"),
        showgrid=True,
        row=2,
        col=1,
    )
    # Shared bottom x-axis is ``xaxis2`` in a 2-row ``make_subplots`` figure.
    _add_january_year_xaxis_annotations(fig, dates, xref="x2")

    fig.update_layout(
        title=dict(
            text="Gold Monthly Log Return: Pre-Crisis Calm vs De-Dollarization Era",
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        width=1800,
        height=900,
        margin=dict(t=80, b=150, l=60, r=30),
        showlegend=False,
        barmode="overlay",
    )

    out = out_base / "regime_gold_returns.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")
    print(f"Saved: {out}\n", flush=True)
    return out


def regime_return_sharpe_table(
    assignments_path: str | Path | None = None,
    *,
    save_path: str | Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Sharpe by merged 3-regime structure (k=5 R0, R1; R2+R3+R4=Crisis).

    Args:
        assignments_path: CSV with ``hard_label``, ``gold_log_return``. Defaults to
            ``OUTPUT_DIR/k5/gmm_regime_assignments.csv``.
        save_path: HTML stem/path; default ``.../regime_return_sharpe``.

    Returns:
        ``(display DataFrame, path to written ``.html``)``.
    """
    csv_p = Path(
        assignments_path
        if assignments_path is not None
        else OUTPUT_DIR / K5_ASSIGNMENTS_FILENAME,
    )
    if not csv_p.is_file():
        raise FileNotFoundError(f"k=5 assignments CSV not found: {csv_p}")

    raw = pd.read_csv(csv_p)
    if "gold_log_return" not in raw.columns or "hard_label" not in raw.columns:
        raise ValueError(f"{csv_p} requires gold_log_return and hard_label")

    gle = pd.to_numeric(raw["gold_log_return"], errors="coerce")
    hl_raw = pd.to_numeric(raw["hard_label"], errors="coerce")

    footer = (
        "Crisis regime merges k=5 R2 (Dollar Liquidity Crisis, 46 months), "
        "R3 (2 months), and R4 (1 month) into a single cluster. "
        "Sharpe ratio assumes zero risk-free rate. Returns are monthly log returns."
    )
    title = "Gold Return and Sharpe Ratio by Regime (3-Regime Structure)"
    stem_default = OUTPUT_DIR / "regime_return_sharpe"

    rows: list[dict[str, str]] = []

    def append_stats_row(regime_name: str, rvals: np.ndarray) -> None:
        r = np.asarray(rvals, dtype=float)
        r = r[np.isfinite(r)]
        nmo = len(r)
        if nmo < 1:
            rows.append(
                {
                    "Regime": regime_name,
                    "N months": "0",
                    "Mean monthly return (%)": "—",
                    "Monthly std (%)": "—",
                    "Annualized return (%)": "—",
                    "Annualized vol (%)": "—",
                    "Sharpe ratio": "—",
                },
            )
            return
        mean_m = float(np.mean(r))
        std_m = float(np.std(r, ddof=1)) if nmo >= 2 else float("nan")
        ann_r = mean_m * 12.0
        ann_vol = std_m * float(np.sqrt(12.0)) if np.isfinite(std_m) else float("nan")
        sharpe = ann_r / ann_vol if np.isfinite(ann_vol) and ann_vol > 1e-12 else float(
            "nan",
        )
        rows.append(
            {
                "Regime": regime_name,
                "N months": str(int(nmo)),
                "Mean monthly return (%)": (
                    "—"
                    if not np.isfinite(mean_m)
                    else f"{mean_m * 100.0:.4f}%"
                ),
                "Monthly std (%)": (
                    "—"
                    if not np.isfinite(std_m)
                    else f"{std_m * 100.0:.4f}%"
                ),
                "Annualized return (%)": (
                    "—"
                    if not np.isfinite(ann_r)
                    else f"{ann_r * 100.0:.4f}%"
                ),
                "Annualized vol (%)": (
                    "—"
                    if not np.isfinite(ann_vol)
                    else f"{ann_vol * 100.0:.4f}%"
                ),
                "Sharpe ratio": "—"
                if not np.isfinite(sharpe)
                else f"{sharpe:.4f}",
            },
        )

    work = pd.DataFrame({"gold_log_return": gle, "hard_label": hl_raw}).dropna(
        subset=("gold_log_return", "hard_label"),
    )
    hl_i = pd.to_numeric(work["hard_label"], errors="coerce").astype(int)
    work["_merged"] = hl_i.map(_hard_k5_to_merged_regime)

    for mname in MERGED_3_SHARPE_REGIME_NAMES:
        sub_r = work.loc[work["_merged"] == mname, "gold_log_return"]
        append_stats_row(mname, sub_r.to_numpy())

    append_stats_row(FULL_SAMPLE_REGIME_ROW_LABEL, work["gold_log_return"].to_numpy())

    _cols = (
        "Regime",
        "N months",
        "Mean monthly return (%)",
        "Monthly std (%)",
        "Annualized return (%)",
        "Annualized vol (%)",
        "Sharpe ratio",
    )
    out_df = pd.DataFrame(rows, columns=list(_cols))
    stem = Path(save_path) if save_path is not None else stem_default
    column_align = ["left", "right", "right", "right", "right", "right", "right"]
    outp = _save_gmm_html_table_with_footer(
        out_df,
        title,
        stem,
        footer=footer,
        column_align=column_align,
        height=max(480, 40 + len(out_df) * 28),
    )

    print("\n=== Merged 3-regime gold return / Sharpe (k=5 hard labels) ===\n", flush=True)
    print(out_df.to_string(index=False), flush=True)
    print(f"\nSaved: {outp.resolve()}\n", flush=True)
    return out_df, outp


def latest_regime_probabilities(
    assignments_path: str | Path | None = None,
    *,
    n_tail: int = 3,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    """Last ``n_tail`` months of merged 3-regime posteriors (from k=5 soft probs)."""
    csv_p = Path(
        assignments_path
        if assignments_path is not None
        else OUTPUT_DIR / K5_ASSIGNMENTS_FILENAME,
    )
    if not csv_p.is_file():
        raise FileNotFoundError(f"k=5 assignments CSV not found: {csv_p}")

    df = pd.read_csv(csv_p)
    need = ["date"] + [f"soft_prob_{i}" for i in range(5)]
    if not set(need).issubset(df.columns):
        raise ValueError(f"{csv_p} missing required columns among {need}")

    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    if len(df) < n_tail:
        tail = df
    else:
        tail = df.iloc[-int(n_tail) :].copy()

    col_pre = MERGED_3_SOFT_COL_PRE
    col_dd = MERGED_3_SOFT_COL_DD
    col_crisis = MERGED_3_SOFT_COL_CRISIS
    dom_names = MERGED_3_DOMINANT_LABELS

    footer = (
        "Crisis probability combines k=5 R2/R3/R4. Based on GMM posterior "
        "probabilities fitted on 2003-2026 monthly data."
    )
    title = "Latest Regime Posterior Probabilities (3-Regime Structure)"
    stem_def = OUTPUT_DIR / "latest_regime_probabilities"

    out_rows: list[dict[str, str]] = []
    for _, row in tail.iterrows():
        d = pd.Timestamp(row["date"])
        pu = pd.to_numeric(row[[f"soft_prob_{k}" for k in range(5)]], errors="coerce").to_numpy(
            dtype=float,
        )
        p0, p1, p2, p3, p4 = (float(pu[i]) for i in range(5))
        p_crisis = p2 + p3 + p4
        vec3 = np.array([p0, p1, p_crisis], dtype=float)
        j = int(np.nanargmax(vec3)) if np.all(np.isfinite(vec3)) else -1
        dom = dom_names[j] if j >= 0 else "—"
        out_rows.append(
            {
                "Date": d.strftime("%Y-%m"),
                col_pre: f"{100.0 * p0:.1f}%",
                col_dd: f"{100.0 * p1:.1f}%",
                col_crisis: f"{100.0 * p_crisis:.1f}%",
                "Dominant regime": dom,
            },
        )

    display = pd.DataFrame(out_rows)

    stem = Path(save_path) if save_path is not None else stem_def
    column_align = ["left", "right", "right", "right", "left"]
    outp = _save_gmm_html_table_with_footer(
        display,
        title,
        stem,
        footer=footer,
        column_align=column_align,
        height=max(420, 40 + len(display) * 34),
    )

    print("\n=== Latest merged 3-regime posterior probabilities ===\n", flush=True)
    print(display.to_string(index=False), flush=True)

    latest = tail.iloc[-1]
    pdu = pd.to_numeric(latest[[f"soft_prob_{k}" for k in range(5)]], errors="coerce").to_numpy(
        dtype=float,
    )
    p0l, p1l, p2l, p3l, p4l = (float(pdu[i]) for i in range(5))
    vc = np.array([p0l, p1l, p2l + p3l + p4l], dtype=float)
    jl = int(np.nanargmax(vc))
    dom_latest = MERGED_3_DOMINANT_LABELS[jl]
    pct_latest = float(100.0 * vc[jl])
    summary = (
        f"Current regime (latest month): {dom_latest} with probability {pct_latest:.1f}%"
    )
    print(f"\n{summary}\n", flush=True)

    logger.info(summary)
    print(f"Saved: {outp.resolve()}\n", flush=True)
    return {
        "dataframe": display,
        "html_path": outp,
        "summary_line": summary,
        "latest_dominant": dom_latest,
        "latest_dominant_prob_pct": pct_latest,
    }


def _month_label(ts: pd.Timestamp) -> str:
    """Format a UTC month-end timestamp as ``YYYY-MM``."""
    return pd.Timestamp(ts).strftime("%Y-%m")


def _fred_panel_for_gmm() -> pd.DataFrame:
    """Month-end FRED panel with transforms (no DataManager GPR/CB dropna)."""
    panel = fetch_all_fred_data(start=config.SAMPLE_START, end=config.SAMPLE_END)
    panel = compute_transforms(panel)
    panel.index = (
        panel.index.tz_localize("UTC", ambiguous="infer")
        if panel.index.tz is None
        else panel.index.tz_convert("UTC")
    )
    return panel.resample("ME").last()


def _gmm_factor_panel_with_train_etf_zscore(
    etf_train_end: str = GMM_TRAINING_END,
) -> pd.DataFrame:
    """GMM factor panel; ``etf_flow_zscore`` uses mean/std from rows through ``etf_train_end``."""
    panel = _fred_panel_for_gmm()
    etf = load_etf_demand(config.ETF_DEMAND_PATH)
    if not etf.empty:
        if etf.index.tz is None:
            etf.index = etf.index.tz_localize("UTC")
        else:
            etf.index = etf.index.tz_convert("UTC")
        etf = etf.resample("ME").last()
        panel = panel.join(etf, how="left")
        panel["etf_demand_change"] = panel["etf_demand"].diff()

    br = load_buyer_ratio_monthly()
    df = pd.DataFrame(
        {
            "tips_change": panel["tips_change"].astype(float),
            "dxy_log_return": panel["dxy_log_return"].astype(float),
            "etf_demand_change": panel["etf_demand_change"].astype(float),
            "em_aaa_spread_change": panel["em_aaa_spread_change"].astype(float),
            "gold_log_return": panel["gold_log_return"].astype(float),
            "gold_price": panel["gold_price"].astype(float),
        }
    )
    df = df.join(br, how="inner").dropna()
    end_ts = pd.Timestamp(etf_train_end, tz="UTC")
    if df.index.tz is None:
        end_ts = end_ts.tz_localize(None)
    etf_train = df.loc[df.index <= end_ts, "etf_demand_change"].astype(float)
    etf_mu = float(etf_train.mean())
    etf_sig = float(etf_train.std(ddof=1))
    if not np.isfinite(etf_sig) or etf_sig == 0.0:
        raise ValueError("etf_demand_change has zero or invalid std for z-scoring")
    df["etf_flow_zscore"] = (df["etf_demand_change"] - etf_mu) / etf_sig
    return df[
        [
            "tips_change",
            "buyer_ratio",
            "dxy_log_return",
            "etf_flow_zscore",
            "em_aaa_spread_change",
            "gold_log_return",
            "gold_price",
        ]
    ].copy()


def map_labels_to_regime_names(
    gmm_model: GaussianMixture,
    scaler: StandardScaler,
    train_df: pd.DataFrame,
    anchor_months: dict[str, list[str]],
    factor_cols: list[str],
) -> dict[int, str]:
    """Map GMM integer labels to economic regime names via anchor-month majority vote.

    Args:
        gmm_model: Fitted sklearn ``GaussianMixture``.
        scaler: Fitted ``StandardScaler`` used on training features.
        train_df: Training DataFrame with DatetimeIndex and ``factor_cols``.
        anchor_months: ``{regime_name: [YYYY-MM, ...]}`` anchor calendar months.
        factor_cols: Feature column names fed to the GMM.

    Returns:
        Dict ``{gmm_int_label: regime_name}`` for all component labels.
    """
    missing = [c for c in factor_cols if c not in train_df.columns]
    if missing:
        raise ValueError(f"train_df missing factor columns: {missing}")

    work = train_df[factor_cols].astype(float).copy()
    if work.index.tz is None:
        work.index = work.index.tz_localize("UTC", ambiguous="infer")
    else:
        work.index = work.index.tz_convert("UTC")

    month_str = work.index.strftime("%Y-%m")
    regime_to_label: dict[str, int] = {}

    for regime_name, anchor_list in anchor_months.items():
        mask = month_str.isin(anchor_list)
        if not mask.any():
            msg = (
                f"WARNING: No anchor rows found for {regime_name!r} "
                f"(anchors={anchor_list}). Skipping."
            )
            print(msg, flush=True)
            logger.warning(msg)
            continue

        anchor_rows = work.loc[mask]
        x_std = scaler.transform(anchor_rows.values.astype(float))
        labels = gmm_model.predict(x_std)
        unique_labels = np.unique(labels)
        counts = np.bincount(labels.astype(int), minlength=int(gmm_model.n_components))
        majority_label = int(np.argmax(counts))

        if len(unique_labels) > 1:
            msg = (
                f"WARNING: Anchor months for {regime_name} disagree: "
                f"{labels.tolist()}. Using majority vote."
            )
            print(msg, flush=True)
            logger.warning(msg)

        regime_to_label[regime_name] = majority_label

    label_to_name: dict[int, str] = {}
    for regime_name, label in regime_to_label.items():
        if label in label_to_name and label_to_name[label] != regime_name:
            other = label_to_name[label]
            msg = (
                f"WARNING: {other!r} and {regime_name!r} both mapped to label "
                f"{label}. Model may have collapsed these regimes."
            )
            print(msg, flush=True)
            logger.warning(msg)
            continue
        label_to_name[label] = regime_name

    for label in range(int(gmm_model.n_components)):
        if label not in label_to_name:
            label_to_name[label] = f"Unidentified (R{label})"

    return label_to_name


def _resolve_regime_anchor_label(
    gmm_model: GaussianMixture,
    scaler: StandardScaler,
    train_df: pd.DataFrame,
    factor_cols: list[str],
    regime_name: str,
    anchor_months: list[str],
) -> int | None:
    """Majority-vote GMM label for a single named regime from its anchor months."""
    work = train_df[factor_cols].astype(float).copy()
    if work.index.tz is None:
        work.index = work.index.tz_localize("UTC", ambiguous="infer")
    else:
        work.index = work.index.tz_convert("UTC")

    mask = work.index.strftime("%Y-%m").isin(anchor_months)
    if not mask.any():
        msg = (
            f"WARNING: No anchor rows found for {regime_name!r} "
            f"(anchors={anchor_months})."
        )
        print(msg, flush=True)
        logger.warning(msg)
        return None

    anchor_rows = work.loc[mask]
    x_std = scaler.transform(anchor_rows.values.astype(float))
    labels = gmm_model.predict(x_std).astype(int)
    unique_labels = np.unique(labels)
    counts = np.bincount(labels, minlength=int(gmm_model.n_components))
    majority_label = int(np.argmax(counts))

    if len(unique_labels) > 1:
        msg = (
            f"WARNING: Anchor months for {regime_name} disagree: "
            f"{labels.tolist()}. Using majority vote."
        )
        print(msg, flush=True)
        logger.warning(msg)

    return majority_label


def _fit_gmm_on_train(
    train_df: pd.DataFrame,
    factor_cols: list[str],
    k: int,
    scaler: StandardScaler,
) -> GaussianMixture:
    """Fit a *k*-component GMM on standardized training features."""
    x_train = scaler.transform(train_df[factor_cols].values.astype(float))
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=GMM_N_INIT,
        random_state=GMM_RANDOM_STATE,
        max_iter=GMM_MAX_ITER,
    )
    gmm.fit(x_train)
    return gmm


def _prob_col_name(regime_name: str) -> str:
    """Sanitize regime name for a probability column header."""
    safe = regime_name.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
    return f"prob_{safe}"


def classify_months_with_names(
    months_df: pd.DataFrame,
    k: int,
    train_df: pd.DataFrame,
    factor_cols: list[str],
    *,
    anchor_months: dict[str, list[str]] | None = None,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Classify months using saved GMM + scaler and anchor-resolved regime names.

    Args:
        months_df: New months to classify (DatetimeIndex, ``factor_cols``).
        k: Number of GMM components / subdirectory ``k{k}``.
        train_df: Training panel for anchor label resolution.
        factor_cols: GMM feature columns.
        anchor_months: Anchor dict (default: :const:`ANCHOR_MONTHS`).
        output_dir: Base directory with ``k{k}/gmm_model.joblib``.

    Returns:
        DataFrame with ``date``, ``regime_name``, ``probability``, and
        ``prob_<regime>`` columns.
    """
    anchors = anchor_months if anchor_months is not None else ANCHOR_MONTHS
    gmm, scaler = _load_gmm_artifacts(k, output_dir)
    label_map = map_labels_to_regime_names(
        gmm, scaler, train_df, anchors, factor_cols
    )

    work = months_df[factor_cols].astype(float).copy()
    if work.index.tz is None:
        work.index = work.index.tz_localize("UTC", ambiguous="infer")
    else:
        work.index = work.index.tz_convert("UTC")

    x_std = scaler.transform(work.values.astype(float))
    hard = gmm.predict(x_std)
    soft = gmm.predict_proba(x_std)

    rows: list[dict[str, object]] = []
    name_set = sorted(set(label_map.values()))
    for i, dt in enumerate(work.index):
        label = int(hard[i])
        regime_name = label_map[label]
        prob = float(soft[i, label])
        row: dict[str, object] = {
            "date": dt,
            "regime_name": regime_name,
            "probability": prob,
            "hard_label": label,
        }
        for lbl, nm in label_map.items():
            row[_prob_col_name(nm)] = float(soft[i, lbl])
        rows.append(row)

    out = pd.DataFrame(rows)
    # Ensure all expected prob columns exist
    for nm in name_set:
        col = _prob_col_name(nm)
        if col not in out.columns:
            out[col] = 0.0
    return out


def _validated_regime_row_from_names(
    name_k2: str,
    name_k3: str,
    name_k5: str,
) -> dict[str, str]:
    """Five validated regimes using anchor-resolved regime names."""
    crisis_usd = "Crisis (USD-as-Haven)"
    steady = "Steady-State"
    crisis_gold = "Crisis (Gold-as-Haven)"
    pre_calm = "Pre-Crisis Calm"
    de_dollar = "De-Dollarization Era"
    return {
        VALIDATED_REGIME_2026_COLUMNS[0]: _yes_no_cell(name_k2 == crisis_usd),
        VALIDATED_REGIME_2026_COLUMNS[1]: _yes_no_cell(name_k2 == steady),
        VALIDATED_REGIME_2026_COLUMNS[2]: _yes_no_cell(
            name_k3 == crisis_gold and name_k2 != crisis_usd
        ),
        VALIDATED_REGIME_2026_COLUMNS[3]: _yes_no_cell(name_k5 == pre_calm),
        VALIDATED_REGIME_2026_COLUMNS[4]: _yes_no_cell(name_k5 == de_dollar),
    }


def _k5_probability_summary_row(
    soft_row: np.ndarray,
    label_map: dict[int, str],
) -> dict[str, str]:
    """Aggregate k=5 soft probs into Pre-Crisis / De-Dollarization / Crisis / other."""
    pre = de = crisis = other = 0.0
    for lbl, nm in label_map.items():
        p = float(soft_row[lbl])
        if nm == "Pre-Crisis Calm":
            pre += p
        elif nm == "De-Dollarization Era":
            de += p
        elif "Crisis" in nm:
            crisis += p
        else:
            other += p
    return {
        "P(Pre-Crisis Calm)": f"{100.0 * pre:.1f}%",
        "P(De-Dollarization)": f"{100.0 * de:.1f}%",
        "P(Crisis)": f"{100.0 * crisis:.1f}%",
        "P(other)": f"{100.0 * other:.1f}%",
    }


def classify_2026_with_names() -> dict[str, Any]:
    """Classify 2026 months with per-k anchor-based regime name resolution.

    k=2: Crisis (USD-as-Haven) vs Steady-State.
    k=3: Broader Crisis only (Crisis Gold-as-Haven = k3 Broader AND k2 Steady).
    k=5: Pre-Crisis Calm vs De-Dollarization only (outlier labels ignored).

    Returns:
        Dict with training/new panels, per-*k* mappings, validated table, and paths.
    """
    factor_cols = list(FACTOR_RAW)
    full = _gmm_factor_panel_with_train_etf_zscore()
    train_end = pd.Timestamp(GMM_TRAINING_END, tz="UTC")
    predict_start = pd.Timestamp("2026-01-01", tz="UTC")

    train = full.loc[full.index <= train_end, factor_cols].dropna()
    new = full.loc[full.index > train_end, factor_cols].dropna()
    months_2026 = full.loc[
        (full.index >= predict_start) & (full.index <= pd.Timestamp("2026-12-31", tz="UTC")),
        factor_cols,
    ].dropna()

    print(
        f"\nTraining sample: {_month_label(train.index.min())} to "
        f"{_month_label(train.index.max())}, N={len(train)}",
        flush=True,
    )
    print(
        f"New months: {[ _month_label(d) for d in new.index ]}",
        flush=True,
    )

    scaler = StandardScaler()
    scaler.fit(train[factor_cols].values.astype(float))
    x_2026 = scaler.transform(months_2026[factor_cols].values.astype(float))

    # ---- STEP 1: k=2 ----
    gmm_k2 = _fit_gmm_on_train(train, factor_cols, 2, scaler)
    _save_gmm_artifacts(2, gmm_k2, scaler, OUTPUT_DIR / "k2")

    k2_crisis = _resolve_regime_anchor_label(
        gmm_k2,
        scaler,
        train,
        factor_cols,
        REGIME_CRISIS_USD,
        ANCHOR_MONTHS_K2[REGIME_CRISIS_USD],
    )
    k2_steady = _resolve_regime_anchor_label(
        gmm_k2,
        scaler,
        train,
        factor_cols,
        REGIME_STEADY,
        ANCHOR_MONTHS_K2[REGIME_STEADY],
    )
    if k2_crisis is None or k2_steady is None:
        raise ValueError("k=2 anchor mapping failed: missing Crisis or Steady-State label")

    print(
        f"\nk=2 mapping: R{k2_crisis} = Crisis, R{k2_steady} = Steady-State",
        flush=True,
    )

    hard_k2 = gmm_k2.predict(x_2026).astype(int)
    for i, dt in enumerate(months_2026.index):
        lbl = int(hard_k2[i])
        tag = "training" if dt <= train_end else "predict"
        role = (
            REGIME_CRISIS_USD
            if lbl == k2_crisis
            else REGIME_STEADY
            if lbl == k2_steady
            else f"Other (R{lbl})"
        )
        print(f"  {_month_label(dt)} ({tag}) k=2: R{lbl} ({role})", flush=True)

    # ---- STEP 2: k=3 Broader Crisis ----
    gmm_k3 = _fit_gmm_on_train(train, factor_cols, 3, scaler)
    _save_gmm_artifacts(3, gmm_k3, scaler, OUTPUT_DIR / "k3")

    k3_broader = _resolve_regime_anchor_label(
        gmm_k3,
        scaler,
        train,
        factor_cols,
        REGIME_BROADER_CRISIS,
        ANCHOR_MONTHS_K3_BROADER_CRISIS[REGIME_BROADER_CRISIS],
    )
    if k3_broader is None:
        raise ValueError("k=3 anchor mapping failed: missing Broader Crisis label")

    print(f"\nk=3 mapping: R{k3_broader} = Broader Crisis", flush=True)

    hard_k3 = gmm_k3.predict(x_2026).astype(int)
    for i, dt in enumerate(months_2026.index):
        lbl = int(hard_k3[i])
        tag = "training" if dt <= train_end else "predict"
        in_broader = lbl == k3_broader
        print(
            f"  {_month_label(dt)} ({tag}) k=3: R{lbl} "
            f"({'Broader Crisis' if in_broader else 'Other'})",
            flush=True,
        )

    # ---- STEP 3: k=5 (two stable regimes only) ----
    gmm_k5 = _fit_gmm_on_train(train, factor_cols, 5, scaler)
    _save_gmm_artifacts(5, gmm_k5, scaler, OUTPUT_DIR / "k5")

    k5_pre = _resolve_regime_anchor_label(
        gmm_k5,
        scaler,
        train,
        factor_cols,
        REGIME_PRE_CRISIS,
        ANCHOR_MONTHS_K5_STABLE[REGIME_PRE_CRISIS],
    )
    k5_de = _resolve_regime_anchor_label(
        gmm_k5,
        scaler,
        train,
        factor_cols,
        REGIME_DE_DOLLAR,
        ANCHOR_MONTHS_K5_STABLE[REGIME_DE_DOLLAR],
    )

    k5_collapsed = (
        k5_pre is not None
        and k5_de is not None
        and k5_pre == k5_de
    )
    if k5_collapsed:
        print(
            "\nWARNING: k=5 collapsed, Pre-Crisis/De-Dollarization distinction "
            "unavailable this fit.",
            flush=True,
        )
        logger.warning(
            "k=5 collapsed: Pre-Crisis and De-Dollarization anchors mapped to R%s",
            k5_pre,
        )
    elif k5_pre is not None and k5_de is not None:
        print(
            f"\nk=5 mapping: R{k5_pre} = Pre-Crisis Calm, R{k5_de} = De-Dollarization",
            flush=True,
        )
    else:
        print("\nWARNING: k=5 anchor mapping incomplete.", flush=True)

    hard_k5 = gmm_k5.predict(x_2026).astype(int)
    for i, dt in enumerate(months_2026.index):
        lbl = int(hard_k5[i])
        tag = "training" if dt <= train_end else "predict"
        if k5_collapsed:
            role = "Other/Noise (k=5 collapsed)"
        elif lbl == k5_pre:
            role = REGIME_PRE_CRISIS
        elif lbl == k5_de:
            role = REGIME_DE_DOLLAR
        else:
            role = "Other/Noise"
        print(f"  {_month_label(dt)} ({tag}) k=5: R{lbl} ({role})", flush=True)

    # ---- STEP 4: Validated table ----
    validated_rows: list[dict[str, str]] = []
    for dt in months_2026.index.sort_values():
        i = int(months_2026.index.get_loc(dt))
        h2 = int(hard_k2[i])
        h3 = int(hard_k3[i])
        h5 = int(hard_k5[i])

        crisis_usd = h2 == k2_crisis
        steady = h2 == k2_steady
        crisis_gold = (h3 == k3_broader) and steady

        if k5_collapsed or k5_pre is None or k5_de is None:
            pre_calm = de_dollar = False
        else:
            pre_calm = h5 == k5_pre
            de_dollar = h5 == k5_de

        row = {
            "Month": _month_label(dt),
            VALIDATED_REGIME_2026_COLUMNS[0]: _yes_no_cell(crisis_usd),
            VALIDATED_REGIME_2026_COLUMNS[1]: _yes_no_cell(steady),
            VALIDATED_REGIME_2026_COLUMNS[2]: _yes_no_cell(crisis_gold),
            VALIDATED_REGIME_2026_COLUMNS[3]: _yes_no_cell(pre_calm),
            VALIDATED_REGIME_2026_COLUMNS[4]: _yes_no_cell(de_dollar),
        }
        validated_rows.append(row)

    validated_table = pd.DataFrame(validated_rows)

    print("\n--- 2026 Validated Regime Table (anchor-based) ---", flush=True)
    print(validated_table.to_string(index=False), flush=True)

    out_path = OUTPUT_DIR / "regime_classification_2026.html"
    _save_gmm_html_table_with_footer(
        validated_table if not validated_table.empty else pd.DataFrame({"Month": ["—"]}),
        "2026 Regime Classification (5 Validated Regimes, Anchor-Based Label Resolution)",
        out_path,
        footer=CLASSIFY_2026_ANCHOR_FOOTER,
        column_align=["left"] + ["center"] * len(VALIDATED_REGIME_2026_COLUMNS),
        height=max(320, 40 + len(validated_table) * 32),
    )
    print(f"\nSaved: {out_path.resolve()}", flush=True)

    return {
        "train": train,
        "new": new,
        "months_2026": months_2026,
        "k2_crisis_label": k2_crisis,
        "k2_steady_label": k2_steady,
        "k3_broader_label": k3_broader,
        "k5_pre_label": k5_pre,
        "k5_de_label": k5_de,
        "k5_collapsed": k5_collapsed,
        "hard_k2": hard_k2,
        "hard_k3": hard_k3,
        "hard_k5": hard_k5,
        "validated_table": validated_table,
        "html_path": out_path,
    }


def _gmm_feature_panel() -> pd.DataFrame:
    """GMM factors for all months with complete five-factor rows (incl. 2026-03+ if available)."""
    panel = _fred_panel_for_gmm()
    etf = load_etf_demand(config.ETF_DEMAND_PATH)
    if not etf.empty:
        if etf.index.tz is None:
            etf.index = etf.index.tz_localize("UTC")
        else:
            etf.index = etf.index.tz_convert("UTC")
        etf = etf.resample("ME").last()
        panel = panel.join(etf, how="left")
        panel["etf_demand_change"] = panel["etf_demand"].diff()

    br = load_buyer_ratio_monthly()
    df = pd.DataFrame(
        {
            "tips_change": panel["tips_change"].astype(float),
            "dxy_log_return": panel["dxy_log_return"].astype(float),
            "etf_demand_change": panel["etf_demand_change"].astype(float),
            "em_aaa_spread_change": panel["em_aaa_spread_change"].astype(float),
            "gold_log_return": panel["gold_log_return"].astype(float),
            "gold_price": panel["gold_price"].astype(float),
        }
    )
    df = df.join(br, how="inner").dropna()
    etf_chg = df["etf_demand_change"]
    etf_mu = float(etf_chg.mean())
    etf_sig = float(etf_chg.std(ddof=1))
    if not np.isfinite(etf_sig) or etf_sig == 0.0:
        raise ValueError("etf_demand_change has zero or invalid std for z-scoring")
    df["etf_flow_zscore"] = (etf_chg - etf_mu) / etf_sig
    return df[
        [
            "tips_change",
            "buyer_ratio",
            "dxy_log_return",
            "etf_flow_zscore",
            "em_aaa_spread_change",
            "gold_log_return",
            "gold_price",
        ]
    ].copy()


def _etf_demand_change_monthly() -> pd.Series:
    """Month-end ETF demand change (UTC), aligned with the GMM feature panel."""
    etf = load_etf_demand(config.ETF_DEMAND_PATH)
    if etf.empty:
        return pd.Series(dtype=float, name="etf_demand_change")
    if etf.index.tz is None:
        etf.index = etf.index.tz_localize("UTC")
    else:
        etf.index = etf.index.tz_convert("UTC")
    return etf.resample("ME").last().diff().rename("etf_demand_change")


def _refresh_2026_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 1: invalidate EM AAA cache, reload data, print DXY / EM AAA verification."""
    cache_dir = config.DATA_CACHE_DIR
    for path in glob.glob(str(cache_dir / "fred_BAMLEM1BRRAAA2ACRPIOAS_*.parquet")):
        Path(path).unlink(missing_ok=True)
        print(f"Deleted cache: {path}", flush=True)

    panel = _fred_panel_for_gmm()
    em_live = fetch_frozen_plus_fred(
        config.SAMPLE_START,
        config.SAMPLE_END,
        config.FRED_SERIES["em_aaa_spread"],
        config.PROJECT_ROOT / config.EM_AAA_SPREAD_HISTORICAL_PATH,
        "em_aaa_spread",
    )
    em_live = em_live.resample("ME").last()
    em_chg = em_live.diff().rename("em_aaa_spread_change")

    print("\n--- DXY: last 5 months ---", flush=True)
    print(panel[["dxy", "dxy_log_return"]].tail(5).to_string(), flush=True)
    print(f"DXY latest date: {panel['dxy'].dropna().index.max()}", flush=True)

    print("\n--- EM AAA spread: last 5 months ---", flush=True)
    em_show = pd.DataFrame({"em_aaa_spread": em_live, "em_aaa_spread_change": em_chg})
    print(em_show.tail(5).to_string(), flush=True)
    print(f"em_aaa_spread latest date: {em_live.dropna().index.max()}", flush=True)

    monthly = DataManager().load_monthly_dataset()
    print(
        f"\nDataManager monthly panel latest (GPR/CB core cols): {monthly.index.max()}",
        flush=True,
    )
    print("=== TASK 1 COMPLETE ===", flush=True)
    return monthly, panel


FACTOR_VALUES_2026_NUMERIC_COLS: tuple[str, ...] = (
    "tips_change",
    "buyer_ratio",
    "dxy_log_return",
    "etf_demand_change",
    "etf_flow_zscore",
    "em_aaa_spread_change",
    "gold_log_return",
    "gold_price",
)


def _round_factor_values_table_for_html(df: pd.DataFrame) -> pd.DataFrame:
    """Format numeric factor columns to two decimals for Plotly HTML tables."""
    out = df.copy()

    def _fmt_two_decimals(val: object) -> str:
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            return ""
        if pd.isna(val):
            return ""
        return f"{float(val):.2f}"

    for col in FACTOR_VALUES_2026_NUMERIC_COLS:
        if col not in out.columns:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce").map(_fmt_two_decimals)
    return out


def _compute_factor_values_2026(raw: pd.DataFrame) -> pd.DataFrame:
    """Task 2: build, print, and save ``factor_values_2026.html`` for 2026 months."""
    etf_chg = _etf_demand_change_monthly()
    etf_mu = float(etf_chg.mean())
    etf_sig = float(etf_chg.std(ddof=1))

    start_2026 = pd.Timestamp("2026-01-01", tz="UTC")
    end_2026 = pd.Timestamp("2026-12-31", tz="UTC")
    months_2026 = raw.index[(raw.index >= start_2026) & (raw.index <= end_2026)].sort_values()

    rows: list[dict[str, object]] = []
    for dt in months_2026:
        r = raw.loc[dt]
        etf_raw = (
            float(etf_chg.loc[dt])
            if dt in etf_chg.index and np.isfinite(etf_chg.loc[dt])
            else np.nan
        )
        etf_z = (etf_raw - etf_mu) / etf_sig if np.isfinite(etf_raw) and etf_sig else np.nan
        rows.append(
            {
                "Month": _month_label(dt),
                "tips_change": float(r["tips_change"]),
                "buyer_ratio": float(r["buyer_ratio"]),
                "dxy_log_return": float(r["dxy_log_return"]),
                "etf_demand_change": etf_raw,
                "etf_flow_zscore": float(r["etf_flow_zscore"]),
                "etf_flow_zscore_recomputed": etf_z,
                "em_aaa_spread_change": float(r["em_aaa_spread_change"]),
                "gold_log_return": float(r["gold_log_return"]),
                "gold_price": float(r["gold_price"]),
            }
        )

    if not rows:
        print("No complete 2026 rows in GMM feature panel.", flush=True)
        display = pd.DataFrame()
    else:
        display = pd.DataFrame(rows)
        print("\n--- 2026 GMM factor values ---", flush=True)
        show = display[
            [
                "Month",
                "tips_change",
                "buyer_ratio",
                "dxy_log_return",
                "etf_flow_zscore",
                "em_aaa_spread_change",
                "gold_log_return",
                "gold_price",
            ]
        ]
        print(show.to_string(index=False), flush=True)
        print("\n(etf_demand_change raw vs z-score side by side)", flush=True)
        print(
            display[
                [
                    "Month",
                    "etf_demand_change",
                    "etf_flow_zscore",
                    "etf_flow_zscore_recomputed",
                ]
            ].to_string(index=False),
            flush=True,
        )

    out_path = OUTPUT_DIR / "factor_values_2026.html"
    _ensure_output_dir(OUTPUT_DIR)
    if display.empty:
        display = pd.DataFrame({"Month": ["—"], "Note": ["No 2026 rows with complete factors"]})
    save_df = display.drop(columns=["etf_flow_zscore_recomputed"], errors="ignore")
    save_df = _round_factor_values_table_for_html(save_df)
    _save_gmm_html_table_with_footer(
        save_df,
        "GMM Factor Values — 2026",
        out_path,
        footer="etf_flow_zscore uses full-sample mean/std from the GMM feature panel.",
        column_align=["left"] + ["right"] * (len(save_df.columns) - 1),
        height=max(320, 40 + len(save_df) * 32),
    )
    print(f"\nSaved: {out_path.resolve()}", flush=True)
    print("=== TASK 2 COMPLETE ===", flush=True)
    return display


VALIDATED_REGIME_2026_COLUMNS: tuple[str, ...] = (
    "Crisis (USD-as-Haven)",
    "Steady-State",
    "Crisis (Gold-as-Haven)",
    "Pre-Crisis Calm",
    "De-Dollarization Era",
)

VALIDATED_REGIME_2026_FOOTER: str = (
    "Based on original GMM fits (seed=42, dated 2026-04-24). "
    "Regimes are hierarchical: Regime 1-3 from k=2/k=3 partition, "
    "Regimes 4-5 from k=5 sub-partition of Steady-State."
)


def _load_saved_gmm_hard_labels(k: int) -> pd.Series:
    """Load ``hard_label`` from a saved ``k<k>/gmm_regime_assignments.csv`` (UTC index)."""
    path = OUTPUT_DIR / f"k{k}" / "gmm_regime_assignments.csv"
    if not path.is_file():
        raise FileNotFoundError(f"GMM assignments CSV not found: {path}")
    df = pd.read_csv(path)
    if "date" not in df.columns or "hard_label" not in df.columns:
        raise ValueError(f"{path} must contain date and hard_label columns")
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    s = pd.to_numeric(df["hard_label"], errors="coerce").astype("Int64")
    s.index = pd.DatetimeIndex(df["date"])
    s.name = f"hard_label_k{k}"
    return s


def _yes_no_cell(condition: bool) -> str:
    """Membership indicator for validated regime tables."""
    return "Yes" if condition else "—"


def _validated_regime_row(h2: int, h3: int, h5: int) -> dict[str, str]:
    """Map k=2/k=3/k=5 hard labels to the five validated regime Yes/— columns."""
    return {
        VALIDATED_REGIME_2026_COLUMNS[0]: _yes_no_cell(h2 == 0),
        VALIDATED_REGIME_2026_COLUMNS[1]: _yes_no_cell(h2 == 1),
        VALIDATED_REGIME_2026_COLUMNS[2]: _yes_no_cell(h3 == 0 and h2 != 0),
        VALIDATED_REGIME_2026_COLUMNS[3]: _yes_no_cell(h5 == 0),
        VALIDATED_REGIME_2026_COLUMNS[4]: _yes_no_cell(h5 == 1),
    }


def classify_new_months(
    new_factor_df: pd.DataFrame,
    *,
    k_values: tuple[int, ...] = GMM_CLASSIFY_K,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Classify new months using persisted GMM models (no re-fit).

    Args:
        new_factor_df: Rows with columns in :const:`FACTOR_RAW` (raw factor levels,
            including ``etf_flow_zscore`` computed with training-sample ETF stats).
        k_values: Which fitted models to load (default: 2, 3, 5).
        output_dir: Base ``gmm_regime`` directory containing ``k<k>/`` artifacts.

    Returns:
        Dict with per-*k* hard labels and soft probabilities, plus
        ``validated_table`` (Yes/— for five validated regimes).
    """
    missing = [c for c in FACTOR_RAW if c not in new_factor_df.columns]
    if missing:
        raise ValueError(f"new_factor_df missing factor columns: {missing}")

    work = new_factor_df[list(FACTOR_RAW)].astype(float).copy()
    if work.index.tz is None:
        work.index = work.index.tz_localize("UTC", ambiguous="infer")
    else:
        work.index = work.index.tz_convert("UTC")

    base = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    predictions: dict[int, dict[str, Any]] = {}
    hard_by_k: dict[int, pd.Series] = {}

    for k in k_values:
        gmm, scaler = _load_gmm_artifacts(k, base)
        x_std = scaler.transform(work.values.astype(float))
        hard = gmm.predict(x_std)
        soft = gmm.predict_proba(x_std)
        hard_ser = pd.Series(hard, index=work.index, name=f"hard_label_k{k}")
        hard_by_k[k] = hard_ser
        soft_cols = {f"soft_prob_{j}": soft[:, j] for j in range(k)}
        soft_df = pd.DataFrame(soft_cols, index=work.index)
        predictions[k] = {
            "hard_label": hard_ser,
            "soft_prob": soft_df,
            "X_std": x_std,
        }

    if not all(k in hard_by_k for k in (2, 3, 5)):
        raise ValueError("classify_new_months requires k=2, k=3, and k=5 in k_values")

    validated_rows: list[dict[str, str]] = []
    detail_rows: list[dict[str, object]] = []
    for dt in work.index.sort_values():
        h2 = int(hard_by_k[2].loc[dt])
        h3 = int(hard_by_k[3].loc[dt])
        h5 = int(hard_by_k[5].loc[dt])
        row = {"Month": _month_label(dt)}
        row.update(_validated_regime_row(h2, h3, h5))
        validated_rows.append(row)
        detail_rows.append(
            {
                "Month": _month_label(dt),
                "hard_label_k2": h2,
                "hard_label_k3": h3,
                "hard_label_k5": h5,
                **_validated_regime_row(h2, h3, h5),
            }
        )

    validated_table = pd.DataFrame(validated_rows)
    detail = pd.DataFrame(detail_rows)

    print("\n--- classify_new_months (persisted GMM, no re-fit) ---", flush=True)
    print(validated_table.to_string(index=False), flush=True)
    for k in k_values:
        print(f"\nk={k} hard labels:\n{hard_by_k[k].to_string()}", flush=True)

    return {
        "predictions": predictions,
        "validated_table": validated_table,
        "detail": detail,
        "hard_labels": hard_by_k,
    }


def _classify_regimes_2026(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Task 3: five validated regimes for 2026 via persisted GMM models.

    Uses :func:`classify_new_months` on available 2026 rows in the feature panel
    (does not re-fit GMM).

    Args:
        raw: Extended feature panel; defaults to :func:`_gmm_feature_panel`.

    Returns:
        Display table with ``Yes`` / ``—`` membership by regime.
    """
    panel = raw if raw is not None else _gmm_feature_panel()
    predict_start = pd.Timestamp("2026-01-01", tz="UTC")
    predict_end = pd.Timestamp("2026-12-31", tz="UTC")
    new = panel.loc[
        (panel.index >= predict_start) & (panel.index <= predict_end),
        list(FACTOR_RAW),
    ].dropna()
    if new.empty:
        result = pd.DataFrame()
    else:
        out_cls = classify_new_months(new)
        result = out_cls["validated_table"]

    result = result.copy()
    print("\n--- 2026 Regime Classification (5 Validated Regimes) ---", flush=True)
    if result.empty:
        print("No 2026 months in saved k=2/k=3/k=5 assignment CSVs.", flush=True)
    else:
        print(result.to_string(index=False), flush=True)

    out_path = OUTPUT_DIR / "regime_classification_2026.html"
    _save_gmm_html_table_with_footer(
        result if not result.empty else pd.DataFrame({"Month": ["—"], "Note": ["No data"]}),
        "2026 Regime Classification (5 Validated Regimes)",
        out_path,
        footer=VALIDATED_REGIME_2026_FOOTER,
        column_align=["left"] + ["center"] * len(VALIDATED_REGIME_2026_COLUMNS),
        height=max(320, 40 + len(result) * 32),
    )
    print(f"\nSaved: {out_path.resolve()}", flush=True)
    print("=== TASK 3 COMPLETE ===", flush=True)
    return result


def refresh_and_classify_2026() -> dict[str, Any]:
    """Run all three tasks: refresh data, compute factor values, classify 2026 regimes.

    Task 1: delete EM AAA FRED cache, reload via :class:`DataManager` (DXY uses FRED
    ``DTWEXBGS`` fallback when yfinance fails), print verification tables.

    Task 2: compute five GMM factors for each available 2026 month; write
    ``outputs/charts/gmm_regime/factor_values_2026.html``.

    Task 3: map 2026 months to five validated regimes from saved k=2/k=3/k=5 assignment
    CSVs; write ``outputs/charts/gmm_regime/regime_classification_2026.html``.

    Returns:
        Dict with ``monthly``, ``fred_panel``, ``feature_panel``, ``factor_table``,
        ``regime_table``, and HTML paths.
    """
    _monthly, fred_panel = _refresh_2026_data()
    raw = _gmm_feature_panel()
    factor_table = _compute_factor_values_2026(raw)
    regime_table = _classify_regimes_2026(raw)
    return {
        "monthly": _monthly,
        "fred_panel": fred_panel,
        "feature_panel": raw,
        "factor_table": factor_table,
        "regime_table": regime_table,
        "factor_values_html": OUTPUT_DIR / "factor_values_2026.html",
        "regime_classification_html": OUTPUT_DIR / "regime_classification_2026.html",
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_gmm_regime_detection()
    list_regime_months()
    save_regime_month_timeline()
    compute_factor_correlations()
    gmm_seed_sensitivity_test()
    run_all_k_per_regime_stability()
    k5_merged_crisis_stability()
    regime_return_sharpe_table()
    latest_regime_probabilities()
    refresh_and_classify_2026()
    classify_2026_with_names()
    plot_regime_gold_returns()
