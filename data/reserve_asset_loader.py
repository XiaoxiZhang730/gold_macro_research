"""IMF central bank gold reserves by region (reserve asset identity data)."""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import pandas as pd

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

logger = logging.getLogger(__name__)

# CSV column headers for monthly observations (e.g. 1950-M12); must stay in sync with _IMF_MONTH_RE
_IMF_DATE_COL_PATTERN = re.compile(r"^\d{4}-M\d{1,2}$")

_REGION_RENAME: dict[str, str] = {
    "Advanced Economies": "dm",
    "Emerging Market and Developing Economies": "em_total",
    "Emerging and Developing Asia": "em_asia",
    "Emerging and Developing Europe": "em_europe",
}

# IMF values are in million fine troy ounces; 1 million troy oz = 31.1035 tonnes (per project convention)
_MILLION_TROY_OZ_TO_TONNES: float = 31.1035

_IMF_MONTH_RE = re.compile(r"^(\d{4})-M(\d{1,2})$")

# IMF total reserves CSV (USD millions): indicator labels on rows
_IMF_INDICATOR_GOLD_AT_MARKET: str = "Total reserves (gold at market value)"
_IMF_INDICATOR_EXCLUDING_GOLD: str = "Reserves excluding gold"

# Wide gold-stock CSV: drop metadata so only COUNTRY + YYYY-Mn columns remain
_IMF_METADATA_DROP: frozenset[str] = frozenset(
    {
        "DATASET",
        "SERIES_CODE",
        "OBS_MEASURE",
        "INDICATOR",
        "UNIT",
        "FREQUENCY",
        "SCALE",
    }
)

_IMF_RESERVES_TOTAL_COLUMNS: tuple[str, ...] = (
    "Advanced Economies",
    "Emerging and Developing Asia",
    "Emerging and Developing Europe",
    "Emerging Market and Developing Economies",
    "World",
)


def _resolve_path(filepath: str) -> Path:
    """Resolve filepath against project root if relative."""
    p = Path(filepath)
    if not p.is_absolute():
        p = config.PROJECT_ROOT / filepath
    return p


def _excel_index_to_utc_month_end(labels: pd.Index) -> pd.DatetimeIndex:
    """Parse Excel date labels to a UTC month-end :class:`~pandas.DatetimeIndex`."""
    parsed = pd.to_datetime(labels, errors="coerce", utc=True)
    # MonthEnd(0): last calendar day of the month containing each timestamp
    month_end = parsed + pd.offsets.MonthEnd(0)
    return pd.DatetimeIndex(month_end, name="date")


def load_wgc_country_reserves(filepath: str) -> pd.DataFrame:
    """Load WGC country-level central bank gold flows (or net changes) from Excel.

    Expected layout: ``Country`` column with one row per country; remaining columns
    are monthly date labels. Values are numeric (tonnes or other units as in file).

    Args:
        filepath: Path to ``.xlsx`` (relative to project root or absolute).

    Returns:
        DataFrame with countries as columns, monthly UTC month-end
        :class:`~pandas.DatetimeIndex`, values coerced with ``errors="coerce"``.
        Empty DataFrame if the file is missing or unparsable.
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.DataFrame()

    try:
        raw = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return pd.DataFrame()

    if raw.empty:
        return pd.DataFrame()

    raw.columns = raw.columns.astype(str).str.strip()
    country_col = next(
        (c for c in raw.columns if str(c).strip().lower() == "country"),
        None,
    )
    if country_col is None:
        logger.warning("No Country column in %s", path)
        return pd.DataFrame()

    wide = raw.set_index(country_col)
    wide.index = wide.index.astype(str).str.strip()
    out = wide.T.copy()
    out.columns = out.columns.astype(str).str.strip()

    out.index = _excel_index_to_utc_month_end(pd.Index(out.index))
    invalid = out.index.isna()
    if invalid.all():
        logger.warning("Could not parse any dates in %s", path)
        return pd.DataFrame()
    if invalid.any():
        out = out.loc[~invalid]

    out = out.sort_index()
    out = out.apply(pd.to_numeric, errors="coerce")

    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    return out


def _parse_imf_month_label(label: str) -> pd.Timestamp:
    """Parse ``YYYY-Mn`` (e.g. ``1957-M01``, ``1951-M1``) to UTC month-end timestamp."""
    s = str(label).strip()
    m = _IMF_MONTH_RE.match(s)
    if not m:
        raise ValueError(f"Unrecognized IMF month label: {label!r}")
    year = int(m.group(1))
    month = int(m.group(2))
    month_end = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return month_end.tz_localize("UTC")


def load_imf_gold_reserves(filepath: str) -> pd.DataFrame:
    """Load IMF central bank gold holdings by region.

    Format:
    - Columns: optional ``DATASET``, ``SERIES_CODE``, ``OBS_MEASURE``, ``COUNTRY``,
      ``INDICATOR``, ``UNIT``, ``FREQUENCY``, ``SCALE`` (or legacy ``Country``, etc.),
      then time columns like ``1950-M12``, ``1951-M1``, ...
    - Rows: region names (often Advanced Economies plus EM sub-regions; the aggregate
      ``Emerging Market and Developing Economies`` row may be absent)
    - Values: gold reserves in million fine troy ounces

    Args:
        filepath: Path to CSV (relative to project root or absolute).

    Returns:
        DataFrame with a subset of ``dm``, ``em_total``, ``em_asia``, ``em_europe``
        (only regions present in the file, after rename),
        monthly DatetimeIndex (UTC month-end), values in tonnes (stock levels).
        Empty DataFrame if file is missing or unparsable.
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.DataFrame()

    try:
        raw = pd.read_csv(path)
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return pd.DataFrame()

    if raw.empty:
        return pd.DataFrame()

    country_col = next(
        (c for c in ("Country", "COUNTRY") if c in raw.columns),
        raw.columns[0],
    )
    raw = raw.set_index(country_col)
    raw.index = raw.index.astype(str).str.strip()

    date_cols = [c for c in raw.columns if _IMF_DATE_COL_PATTERN.match(str(c).strip())]
    if not date_cols:
        logger.warning("No YYYY-Mnn date columns found in %s", path)
        return pd.DataFrame()

    df = raw[date_cols]

    # Transpose: rows=dates, cols=countries
    out = df.T.copy()
    out.columns = out.columns.astype(str).str.strip()
    try:
        parsed = [_parse_imf_month_label(x) for x in out.index]
    except ValueError as e:
        logger.warning("Month parse error in %s: %s", path, e)
        return pd.DataFrame()

    out.index = pd.DatetimeIndex(parsed, name="date")
    out = out.sort_index()
    out = out.apply(pd.to_numeric, errors="coerce")

    out = out * _MILLION_TROY_OZ_TO_TONNES

    rename = {k: v for k, v in _REGION_RENAME.items() if k in out.columns}
    out = out.rename(columns=rename)

    expected = list(_REGION_RENAME.values())
    missing = [c for c in expected if c not in out.columns]
    if missing:
        logger.debug("Missing expected region columns after rename: %s", missing)

    out = out[[c for c in expected if c in out.columns]]
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    return out


def load_imf_total_reserves_usd(filepath: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load IMF total reserves by indicator: gold at market value vs excluding gold.

    Uses the same parsing rules as :func:`load_imf_gold_reserves`: month columns
    ``YYYY-Mn`` (hyphen), ``COUNTRY`` (or ``Country``) as row key, metadata columns
    dropped in favor of ``INDICATOR`` + date columns only. Values are **USD
    millions** (no unit conversion).

    Args:
        filepath: Path to CSV (relative to project root or absolute).

    Returns:
        ``(reserves_gold_at_market, reserves_excluding_gold)`` — each DataFrame is
        monthly UTC index, columns = country/region names from the file. Empty
        DataFrames if the file is missing or unparsable.
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.DataFrame(), pd.DataFrame()

    try:
        raw = pd.read_csv(path)
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return pd.DataFrame(), pd.DataFrame()

    if raw.empty:
        return pd.DataFrame(), pd.DataFrame()

    raw.columns = raw.columns.astype(str).str.strip()

    country_col = next(
        (c for c in ("Country", "COUNTRY") if c in raw.columns),
        raw.columns[0],
    )
    indicator_col = next(
        (c for c in ("INDICATOR", "Indicator", "indicator") if c in raw.columns),
        None,
    )
    if indicator_col is None:
        logger.warning("No INDICATOR column in %s", path)
        return pd.DataFrame(), pd.DataFrame()

    date_cols = [c for c in raw.columns if _IMF_DATE_COL_PATTERN.match(str(c).strip())]
    if not date_cols:
        logger.warning("No YYYY-Mnn date columns found in %s", path)
        return pd.DataFrame(), pd.DataFrame()

    keep = [country_col, indicator_col] + date_cols
    keep = [c for c in keep if c in raw.columns]
    raw = raw[keep]

    def _panel_for_indicator(indicator_label: str) -> pd.DataFrame:
        sub = raw[raw[indicator_col].astype(str).str.strip() == indicator_label].copy()
        if sub.empty:
            return pd.DataFrame()
        sub = sub.drop_duplicates(subset=[country_col], keep="last")
        sub = sub.set_index(country_col)
        sub.index = sub.index.astype(str).str.strip()
        wide = sub[date_cols]
        out = wide.T.copy()
        out.columns = out.columns.astype(str).str.strip()
        try:
            parsed = [_parse_imf_month_label(x) for x in out.index]
        except ValueError as e:
            logger.warning("Month parse error in %s (%s): %s", path, indicator_label, e)
            return pd.DataFrame()

        out.index = pd.DatetimeIndex(parsed, name="date")
        out = out.sort_index()
        out = out.apply(pd.to_numeric, errors="coerce")

        if out.index.tz is None:
            out.index = out.index.tz_localize("UTC")
        else:
            out.index = out.index.tz_convert("UTC")

        return out

    gold_mv = _panel_for_indicator(_IMF_INDICATOR_GOLD_AT_MARKET)
    excl = _panel_for_indicator(_IMF_INDICATOR_EXCLUDING_GOLD)

    return gold_mv, excl


def load_imf_reserves_total(filepath: str) -> pd.DataFrame:
    """Load IMF central bank gold reserve stocks by region (tonnes).

    Same wide layout as :func:`load_imf_gold_reserves`: observation columns
    ``YYYY-Mn`` (hyphen), ``COUNTRY`` (or ``Country``) as row index. Drops
    metadata columns ``DATASET``, ``SERIES_CODE``, ``OBS_MEASURE``,
    ``INDICATOR``, ``UNIT``, ``FREQUENCY``, ``SCALE`` when present. File values
    are million troy ounces; output is tonnes (× ``_MILLION_TROY_OZ_TO_TONNES``).

    Args:
        filepath: Path to CSV (relative to project root or absolute).

    Returns:
        DataFrame with monthly UTC ``DatetimeIndex`` and up to five columns
        (``Advanced Economies``, ``Emerging and Developing Asia``, … ``World``),
        aligned to rows present in the source. Missing regions are all-NaN
        columns. Empty DataFrame if the file is missing or unparsable.
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.DataFrame()

    try:
        raw = pd.read_csv(path)
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return pd.DataFrame()

    if raw.empty:
        return pd.DataFrame()

    raw.columns = raw.columns.astype(str).str.strip()
    meta_drop = [c for c in raw.columns if c in _IMF_METADATA_DROP]
    if meta_drop:
        raw = raw.drop(columns=meta_drop)

    country_col = next(
        (c for c in ("Country", "COUNTRY") if c in raw.columns),
        raw.columns[0],
    )
    raw = raw.set_index(country_col)
    raw.index = raw.index.astype(str).str.strip()

    date_cols = [c for c in raw.columns if _IMF_DATE_COL_PATTERN.match(str(c).strip())]
    if not date_cols:
        logger.warning("No YYYY-Mnn date columns found in %s", path)
        return pd.DataFrame()

    df = raw[date_cols]
    out = df.T.copy()
    out.columns = out.columns.astype(str).str.strip()
    try:
        parsed = [_parse_imf_month_label(x) for x in out.index]
    except ValueError as e:
        logger.warning("Month parse error in %s: %s", path, e)
        return pd.DataFrame()

    out.index = pd.DatetimeIndex(parsed, name="date")
    out = out.sort_index()
    out = out.apply(pd.to_numeric, errors="coerce")
    out = out * _MILLION_TROY_OZ_TO_TONNES

    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    result = pd.DataFrame(index=out.index)
    for label in _IMF_RESERVES_TOTAL_COLUMNS:
        ac = _imf_region_column(label, out)
        if ac is None:
            result[label] = float("nan")
        else:
            result[label] = out[ac]

    if not result.notna().any().any():
        return pd.DataFrame()

    return result


def _imf_region_column(region_label: str, df: pd.DataFrame) -> str | None:
    """Return the actual column name for ``region_label`` (strip-wise exact match).

    IMF row labels sometimes differ only by surrounding whitespace; matching on
    ``str(c).strip() == region_label`` ensures e.g. ``World`` is found reliably.
    """
    for c in df.columns:
        if str(c).strip() == region_label:
            return str(c)
    return None


def compute_gold_share(
    reserves_gold_at_market: pd.DataFrame,
    reserves_excluding_gold: pd.DataFrame,
) -> pd.DataFrame:
    """Gold share of total reserves (%) for selected IMF regions.

    Computes::

        100 × gold_at_market / (gold_at_market + reserves_excluding_gold)

    for each region where both columns exist. Rows align on the intersection of
    the two indices.

    Args:
        reserves_gold_at_market: USD millions, gold at market value.
        reserves_excluding_gold: USD millions, reserves excluding gold.

    Returns:
        DataFrame (UTC monthly index) with columns only for regions present in
        both inputs among:
        Advanced Economies, Emerging and Developing Asia,
        Emerging and Developing Europe, World.
    """
    regions = (
        "Advanced Economies",
        "Emerging and Developing Asia",
        "Emerging and Developing Europe",
        "World",
    )
    cols: list[str] = []
    colmap_g: dict[str, str] = {}
    colmap_e: dict[str, str] = {}
    for r in regions:
        cg = _imf_region_column(r, reserves_gold_at_market)
        ce = _imf_region_column(r, reserves_excluding_gold)
        if cg is None or ce is None:
            continue
        cols.append(r)
        colmap_g[r] = cg
        colmap_e[r] = ce
    if not cols:
        return pd.DataFrame()

    idx = reserves_gold_at_market.index.intersection(reserves_excluding_gold.index)
    if len(idx) == 0:
        return pd.DataFrame()

    g = pd.DataFrame(
        {
            r: reserves_gold_at_market.loc[idx, colmap_g[r]]
            for r in cols
        },
        index=idx,
    ).apply(pd.to_numeric, errors="coerce").astype(float)
    e = pd.DataFrame(
        {
            r: reserves_excluding_gold.loc[idx, colmap_e[r]]
            for r in cols
        },
        index=idx,
    ).apply(pd.to_numeric, errors="coerce").astype(float)
    denom = g + e
    share = (g / denom) * 100.0
    share = share.mask(denom.abs() < 1e-12)
    return share


def compute_net_purchases(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly net purchases from stock data.

    Net purchases = first difference of stock levels.
    Positive = net buying, negative = net selling.

    Args:
        stock_df: Stock levels by month (same columns as loader output).

    Returns:
        DataFrame with same columns; first month is NaN (one fewer usable row for diffs).
    """
    return stock_df.diff()
