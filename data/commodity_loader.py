"""Load WGC gold supply & demand (quarterly manual xlsx)."""

from __future__ import annotations

import calendar
import logging
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

logger = logging.getLogger(__name__)

# Excel row labels (indicator names) -> column names (insertion order = display order)
WGC_SUPPLY_DEMAND_RENAME: dict[str, str] = {
    "Total Supply": "total_supply",
    "Jewellery Fabrication": "jewellery_fabrication",
    "Technology": "technology",
    "Total Bar and Coin": "total_bar_coin",
    "ETFs and Similar Products": "etf_demand_wgc",
    "Central Bank and Other Institutions": "central_bank_demand",
    "OTC and other": "otc_other",
}

WGC_SUPPLY_DEMAND_COLUMNS: tuple[str, ...] = tuple(WGC_SUPPLY_DEMAND_RENAME.values())


def _resolve_path(filepath: str) -> Path:
    p = Path(filepath)
    if not p.is_absolute():
        p = config.PROJECT_ROOT / filepath
    return p


def _parse_quarter_label(label: str) -> pd.Timestamp:
    """Parse labels like ``Q1'10`` or ``Q2'2010`` to UTC quarter-end timestamps."""
    s = str(label).strip().replace("\u2019", "'")
    m = re.match(r"^Q([1-4])\s*['']?(\d{2}|\d{4})$", s, re.IGNORECASE)
    if not m:
        raise ValueError(f"Unrecognized quarter label: {label!r}")
    q = int(m.group(1))
    yr_raw = m.group(2)
    if len(yr_raw) == 2:
        year = 2000 + int(yr_raw)
    else:
        year = int(yr_raw)
    month = {1: 3, 2: 6, 3: 9, 4: 12}[q]
    last_day = calendar.monthrange(year, month)[1]
    return pd.Timestamp(year=year, month=month, day=last_day, tz="UTC")


def _parse_column_to_quarter_end(col: Any) -> pd.Timestamp:
    """Map Excel column header (string ``Q1'10`` or datetime) to UTC quarter-end."""
    if isinstance(col, str):
        return _parse_quarter_label(col)
    ts = pd.Timestamp(col)
    if pd.isna(ts):
        raise ValueError("NaT column")
    per = ts.to_period("Q")
    end = per.to_timestamp(how="end")
    if end.tzinfo is None:
        end = end.tz_localize("UTC")
    else:
        end = end.tz_convert("UTC")
    return end.normalize()


def load_wgc_supply_demand(filepath: str | None = None) -> pd.DataFrame:
    """Load WGC supply & demand table: indicators as rows, quarters as columns.

    Reads ``WGC_SUPPLY_DEMAND_PATH`` (or ``filepath``), transposes to quarter-end
    rows and renames indicators to snake_case columns.

    Args:
        filepath: Path to xlsx (relative to project root or absolute).
            Defaults to :data:`config.WGC_SUPPLY_DEMAND_PATH`.

    Returns:
        DataFrame indexed by UTC quarter-end DatetimeIndex. Empty if missing/unreadable.
    """
    path = _resolve_path(filepath or config.WGC_SUPPLY_DEMAND_PATH)
    if not path.exists():
        logger.warning("WGC supply/demand file not found: %s", path)
        return pd.DataFrame()

    try:
        raw = pd.read_excel(path, index_col=0, engine="openpyxl")
    except Exception as e:
        logger.warning("Failed to read WGC supply/demand %s: %s", path, e)
        return pd.DataFrame()

    if raw.empty:
        return pd.DataFrame()

    raw.index = raw.index.map(lambda x: str(x).strip())
    parsed_tuples: list[tuple[pd.Timestamp, str]] = []
    for c in raw.columns:
        try:
            parsed_tuples.append((_parse_column_to_quarter_end(c), str(c)))
        except (ValueError, TypeError) as err:
            logger.warning("Skipping column %r: %s", c, err)
    if not parsed_tuples:
        return pd.DataFrame()
    raw = raw[[t[1] for t in parsed_tuples]]
    raw.columns = [t[0] for t in parsed_tuples]

    out = raw.T
    out.index = pd.DatetimeIndex(out.index, tz="UTC")
    out = out.sort_index()
    out = out.resample("QE").last()

    rename_map: dict[str, str] = {}
    for c in out.columns:
        key = str(c).strip()
        if key in WGC_SUPPLY_DEMAND_RENAME:
            rename_map[c] = WGC_SUPPLY_DEMAND_RENAME[key]
        else:
            # Allow minor label drift (extra spaces)
            collapsed = " ".join(key.split())
            for k, v in WGC_SUPPLY_DEMAND_RENAME.items():
                if " ".join(k.split()) == collapsed:
                    rename_map[c] = v
                    break

    out = out.rename(columns=rename_map)
    present = [c for c in WGC_SUPPLY_DEMAND_COLUMNS if c in out.columns]
    if len(present) < len(WGC_SUPPLY_DEMAND_COLUMNS):
        missing = set(WGC_SUPPLY_DEMAND_COLUMNS) - set(out.columns)
        logger.warning("WGC supply/demand: missing expected columns: %s", sorted(missing))

    out = out[present]
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    logger.info(
        "Loaded WGC supply/demand: %d quarters, %d columns from %s",
        len(out),
        len(out.columns),
        path.name,
    )
    return out
