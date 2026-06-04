"""World Gold Council (WGC) and IMF COFER data loader.

Processes manually downloaded xlsx files for central bank purchases,
physical demand, and IMF Currency Composition of Official Foreign Exchange Reserves.
All files are in data_cache/manual/ (xlsx format).
"""

import logging
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

# Ensure gold_model dir is on path so config is found
_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

logger = logging.getLogger(__name__)

# Threshold for "long text" footnote rows (drop if country cell length exceeds this)
_COUNTRY_FOOTNOTE_LENGTH = 50


def _resolve_path(filepath: str) -> Path:
    """Resolve filepath against project root if relative."""
    p = Path(filepath)
    if not p.is_absolute():
        p = config.PROJECT_ROOT / filepath
    return p


def load_central_bank_purchases(filepath: str) -> pd.Series:
    """Load WGC central bank net purchases from xlsx.

    Format:
    - Column A: Country names
    - Column B: Comments (text, ignore)
    - Columns C onward: monthly data, headers like "Jan 2002", "Feb 2002"
    - Values in tonnes, some cells empty or contain footnote text

    Args:
        filepath: Path to xlsx file (relative to project root or absolute).

    Returns:
        pd.Series with DatetimeIndex (month-end), global monthly net CB purchases in tonnes.
        Empty Series if file not found or parse fails.
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.Series(dtype=float)

    try:
        df = pd.read_excel(path, engine="openpyxl", header=0)
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return pd.Series(dtype=float)

    if df.empty or df.shape[1] < 3:
        logger.warning("Unexpected format in %s: need at least 3 columns", path)
        return pd.Series(dtype=float)

    # Column A = country, B = comments, C+ = monthly data
    if len(df.columns) >= 2:
        df = df.drop(columns=df.columns[1], errors="ignore")  # Drop Comments column (B)

    # First column is country; set as index
    country_col = df.columns[0]
    df = df.set_index(country_col)

    # Drop rows where country is NaN or long text (footnotes)
    df = df[df.index.notna()]
    df = df[df.index.astype(str).str.len() <= _COUNTRY_FOOTNOTE_LENGTH]
    df = df[df.index.astype(str).str.strip() != ""]

    # Data columns (C onward)
    data_cols = [c for c in df.columns if c is not None]

    # Parse column headers to datetime (e.g. "Jan 2002", "Feb 2002")
    dates = []
    for col in data_cols:
        try:
            val = str(col).strip()
            if not val or val == "nan":
                continue
            parsed = pd.to_datetime(val, format="%b %Y", errors="coerce")
            if pd.isna(parsed):
                parsed = pd.to_datetime(val, format="%B %Y", errors="coerce")
            if pd.isna(parsed):
                parsed = pd.to_datetime(val, errors="coerce")
            if not pd.isna(parsed):
                dates.append((col, parsed))
        except Exception:
            continue

    if not dates:
        logger.warning("Could not parse date headers in %s", path)
        return pd.Series(dtype=float)

    # Build series: sum across countries for each date
    result = {}
    for col, dt in dates:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        total = vals.sum()
        if not pd.isna(total):
            month_end = dt + pd.offsets.MonthEnd(0)
            result[month_end] = total

    if not result:
        logger.warning("No valid numeric data in %s", path)
        return pd.Series(dtype=float)

    series = pd.Series(result).sort_index()
    series.name = "central_bank_purchases"

    # Filter to >= 2003-01-01
    sample_start = pd.Timestamp(config.SAMPLE_START)
    series = series[series.index >= sample_start]

    logger.info("Loaded central bank purchases: %d months from %s", len(series), path.name)
    return series


def load_gold_demand(filepath: str) -> pd.DataFrame:
    """Load WGC gold demand/supply data from xlsx.

    Format:
    - First column: category labels (Total Supply, Central Bank..., Jewellery, etc.)
    - Remaining columns: years (2010, 2011, ... 2025)
    - Values in tonnes (except LBMA Gold Price row in USD/oz)
    - Annual data; checks for quarterly sheet.

    Args:
        filepath: Path to xlsx file (relative to project root or absolute).

    Returns:
        pd.DataFrame with DatetimeIndex (year-end), columns:
        central_bank_purchases, bar_coin_demand, etf_demand, jewelry_demand.
        Empty DataFrame if file not found or parse fails.
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.DataFrame()

    try:
        xl = pd.ExcelFile(path, engine="openpyxl")
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return pd.DataFrame()

    # Prefer first sheet; check for "Quarterly" or "Q" in sheet names
    sheet_name = xl.sheet_names[0]
    for name in xl.sheet_names:
        if "quarter" in name.lower() or name.lower().startswith("q"):
            sheet_name = name
            break

    try:
        df = pd.read_excel(path, sheet_name=sheet_name, index_col=0, header=0)
    except Exception as e:
        logger.warning("Failed to parse sheet %s in %s: %s", sheet_name, path, e)
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    # Transpose so years become rows
    df = df.T

    # Convert year index to year-end datetime
    new_index = []
    for idx in df.index:
        try:
            y = int(idx)
            ts = pd.Timestamp(year=y, month=12, day=31)
            new_index.append(ts)
        except (ValueError, TypeError):
            new_index.append(pd.NaT)
    df.index = pd.DatetimeIndex(new_index)
    df = df[df.index.notna()]

    # Map WGC row labels to our column names (case-insensitive partial match)
    def _find_col(df_in: pd.DataFrame, patterns: list[str]) -> Optional[pd.Series]:
        for pat in patterns:
            for c in df_in.columns:
                if pat.lower() in str(c).lower():
                    return df_in[c]
        return None

    # Original data has years as columns, categories as rows; after transpose, categories are columns
    out = pd.DataFrame(index=df.index)
    out["central_bank_purchases"] = _find_col(
        df, ["Central Bank", "Central bank", "CB", "Official"]
    )
    out["bar_coin_demand"] = _find_col(
        df, ["Bar and Coin", "Bar & Coin", "Bar and coin", "Retail"]
    )
    out["etf_demand"] = _find_col(
        df, ["ETF", "ETFs", "Similar Products", "Exchange Traded"]
    )
    out["jewelry_demand"] = _find_col(
        df, ["Jewellery", "Jewelry", "Jewellery Fabrication"]
    )

    # Drop rows where all are NaN
    out = out.dropna(how="all")
    out = out.dropna(subset=out.columns.tolist(), how="all")

    logger.info(
        "Loaded gold demand: %d rows, columns %s from %s",
        len(out),
        list(out.columns),
        path.name,
    )
    return out


def load_cofer_data(filepath: str) -> pd.Series:
    """Load IMF COFER USD reserve share from xlsx.

    Format:
    - Header row contains quarter labels like "1995-Q1", "1995-Q2"
    - May have merged year headers above; use row with Q1/Q2/Q3/Q4
    - Data row: USD share values (percentages)

    Args:
        filepath: Path to xlsx file (relative to project root or absolute).

    Returns:
        pd.Series with DatetimeIndex (quarter-end), USD reserve share in percent.
        Empty Series if file not found or parse fails.
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.Series(dtype=float)

    try:
        df = pd.read_excel(path, engine="openpyxl", header=None)
    except Exception as e:
        logger.warning("Failed to read %s: %s", path, e)
        return pd.Series(dtype=float)

    if df.empty:
        return pd.Series(dtype=float)

    # Find header row containing Q1/Q2/Q3/Q4
    header_row = None
    for i, row in df.iterrows():
        row_str = " ".join(str(c) for c in row.values)
        if "Q1" in row_str or "Q2" in row_str or "Q3" in row_str or "Q4" in row_str:
            header_row = int(i)
            break

    if header_row is None:
        logger.warning("Could not find COFER header row with quarter labels in %s", path)
        return pd.Series(dtype=float)

    # Header row and next row (data)
    headers = df.iloc[header_row].values
    data_row = df.iloc[header_row + 1].values if header_row + 1 < len(df) else None

    if data_row is None:
        logger.warning("No data row below header in %s", path)
        return pd.Series(dtype=float)

    # Parse quarter strings to Timestamp
    result = {}
    for j, h in enumerate(headers):
        if j >= len(data_row):
            break
        h_str = str(h).strip()
        if not h_str or "Q" not in h_str:
            continue
        # Match "1995-Q1", "1995Q1", "1995 Q1"
        m = re.search(r"(\d{4})\s*[-]?\s*Q([1-4])", h_str, re.IGNORECASE)
        if m:
            year = int(m.group(1))
            q = int(m.group(2))
            month = q * 3  # Q1=3, Q2=6, Q3=9, Q4=12
            ts = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.QuarterEnd(0)
            val = pd.to_numeric(data_row[j], errors="coerce")
            if not pd.isna(val):
                result[ts] = val

    if not result:
        logger.warning("Could not parse COFER data in %s", path)
        return pd.Series(dtype=float)

    series = pd.Series(result).sort_index()
    series.name = "usd_share"

    # Filter to >= 2003-Q1
    sample_start = pd.Timestamp("2003-01-01")
    series = series[series.index >= sample_start]

    logger.info("Loaded COFER USD share: %d quarters from %s", len(series), path.name)
    return series
