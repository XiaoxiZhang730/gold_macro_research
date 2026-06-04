"""International data: CPI from manual xlsx, gold in local currency from LBMA and FRED."""

import json
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure gold_model dir is on path so config is found
_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

import config

try:
    from .fred_loader import fetch_fred_series, load_gold_price_long_term
except ImportError:
    from fred_loader import fetch_fred_series, load_gold_price_long_term

logger = logging.getLogger(__name__)


def _series_utc_index(s: pd.Series) -> pd.Series:
    """Return a copy of ``s`` with a UTC DatetimeIndex."""
    out = s.copy()
    if out.index.tz is None:
        out.index = pd.DatetimeIndex(out.index).tz_localize("UTC", ambiguous="infer")
    else:
        out.index = out.index.tz_convert("UTC")
    return out


def compute_country_purchasing_power(
    gold_local: pd.Series,
    cpi: pd.Series,
    country_name: str,
) -> pd.DataFrame:
    """Compute purchasing power indices for a country (currency vs gold in real terms).

    Baseline is the first month on or after ``max(first valid gold, first valid CPI)``
    where both series are non-null.

    ``currency_pp_index_t = 100 × (CPI_base / CPI_t)`` (currency purchasing power vs base).
    ``gold_pp_index_t = 100 × (G_t / CPI_t) / (G_base / CPI_base)``.

    Args:
        gold_local: Gold price in local currency (month-end).
        cpi: Local CPI index (month-end).
        country_name: Label for logging only.

    Returns:
        DataFrame with columns ``currency_pp_index``, ``gold_pp_index`` (aligned index).
    """
    gold_local = _series_utc_index(gold_local)
    cpi = _series_utc_index(cpi)

    g = gold_local.dropna()
    c = cpi.dropna()
    if g.empty or c.empty:
        logger.warning("compute_country_purchasing_power: empty gold or CPI for %s", country_name)
        return pd.DataFrame(columns=["currency_pp_index", "gold_pp_index"])

    base_start = max(g.index.min(), c.index.min())
    merged = pd.DataFrame({"gold": gold_local, "cpi": cpi}).dropna()
    merged = merged[merged.index >= base_start]
    if merged.empty:
        logger.warning("compute_country_purchasing_power: no overlap for %s", country_name)
        return pd.DataFrame(columns=["currency_pp_index", "gold_pp_index"])

    g_base = float(merged["gold"].iloc[0])
    cpi_base = float(merged["cpi"].iloc[0])
    if cpi_base == 0 or g_base == 0:
        logger.warning("compute_country_purchasing_power: zero base CPI or gold for %s", country_name)
        return pd.DataFrame(columns=["currency_pp_index", "gold_pp_index"])

    out = pd.DataFrame(index=merged.index)
    out["currency_pp_index"] = 100.0 * (cpi_base / merged["cpi"])
    out["gold_pp_index"] = 100.0 * (merged["gold"] / merged["cpi"]) / (g_base / cpi_base)

    logger.info(
        "Purchasing power %s: base %s, %d months",
        country_name,
        merged.index[0],
        len(out),
    )
    return out


def _resolve_path(filepath: str) -> Path:
    """Resolve filepath against project root if relative."""
    p = Path(filepath)
    if not p.is_absolute():
        p = config.PROJECT_ROOT / filepath
    return p


def load_cpi_euro(filepath: str) -> pd.Series:
    """Load Euro-area CPI from horizontal annual xlsx.

    - Row 0: years (1996.0, NaN, 1997.0, NaN, ...)
    - Row 1: CPI values (71.74, NaN, 72.87, NaN, ...)
    - Extract non-NaN pairs of (year, value), build annual series, expand to
      monthly by forward-fill (same value for each month in a year).

    Args:
        filepath: Path to xlsx (relative to project root or absolute).

    Returns:
        Monthly Series named ``cpi_euro``, DatetimeIndex (month-end, UTC).
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.Series(dtype=float, name="cpi_euro")

    df = pd.read_excel(path, header=None, engine="openpyxl")
    if df.shape[0] < 2:
        logger.warning("Unexpected Euro CPI format in %s", path)
        return pd.Series(dtype=float, name="cpi_euro")

    row_years = df.iloc[0]
    row_vals = df.iloc[1]
    pairs: list[tuple[int, float]] = []
    for i in range(len(row_years)):
        y = row_years.iloc[i]
        v = row_vals.iloc[i]
        if pd.notna(y) and pd.notna(v):
            try:
                yi = int(float(y))
                pairs.append((yi, float(v)))
            except (TypeError, ValueError):
                continue

    if not pairs:
        logger.warning("No year/value pairs in Euro CPI %s", path)
        return pd.Series(dtype=float, name="cpi_euro")

    pairs.sort(key=lambda x: x[0])
    year_to_val = dict(pairs)
    y_min, y_max = pairs[0][0], pairs[-1][0]
    monthly_idx = pd.date_range(
        f"{y_min}-01-01",
        f"{y_max}-12-31",
        freq="ME",
        tz="UTC",
    )
    out = pd.Series(
        [year_to_val[ts.year] for ts in monthly_idx],
        index=monthly_idx,
        name="cpi_euro",
    )
    logger.info("Loaded Euro CPI: %d months from %s", len(out), path.name)
    return out


def load_cpi_uk(filepath: str) -> pd.Series:
    """Load UK CPI from wide xlsx (first two columns only).

    Column 0: dates like \"1989 JAN\", column 1: CPI values.

    Args:
        filepath: Path to xlsx (relative to project root or absolute).

    Returns:
        Monthly Series named ``cpi_uk``, DatetimeIndex (month-end, UTC).
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.Series(dtype=float, name="cpi_uk")

    df = pd.read_excel(path, header=None, usecols=[0, 1], engine="openpyxl")
    if df.empty:
        return pd.Series(dtype=float, name="cpi_uk")

    col0 = df.iloc[:, 0]
    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    if pd.api.types.is_datetime64_any_dtype(col0):
        dates = pd.to_datetime(col0, errors="coerce")
        idx = pd.DatetimeIndex(dates).to_period("M").to_timestamp(how="end")
    else:
        dates = pd.to_datetime(
            col0.astype(str).str.strip(), format="%Y %b", errors="coerce"
        )
        idx = pd.DatetimeIndex(dates + pd.offsets.MonthEnd(0))
    s = pd.Series(vals.values, index=idx, name="cpi_uk")
    s = s.loc[s.index.notna()]
    s.index = pd.DatetimeIndex(s.index).tz_localize("UTC")
    out = s.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    logger.info("Loaded UK CPI: %d months from %s", len(out), path.name)
    return out


def load_cpi_japan(filepath: str) -> pd.Series:
    """Load Japan CPI from YYYYMM integer column.

    Args:
        filepath: Path to xlsx (relative to project root or absolute).

    Returns:
        Monthly Series named ``cpi_japan``, DatetimeIndex (month-end, UTC).
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.Series(dtype=float, name="cpi_japan")

    df = pd.read_excel(path, header=None, usecols=[0, 1], engine="openpyxl")
    if df.empty:
        return pd.Series(dtype=float, name="cpi_japan")

    yymm = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    mask = yymm.notna() & vals.notna()
    yymm = yymm[mask].astype(int)
    vals = vals[mask]

    year = yymm // 100
    month = yymm % 100
    idx = pd.to_datetime(
        {"year": year.values, "month": month.values, "day": 1},
        errors="coerce",
    )
    idx = pd.DatetimeIndex(idx)
    idx = (idx.to_period("M").to_timestamp(how="end")).tz_localize("UTC")
    out = pd.Series(vals.values, index=idx, name="cpi_japan").sort_index()
    out.index = out.index.normalize()
    out = out[~out.index.duplicated(keep="last")]
    logger.info("Loaded Japan CPI: %d months from %s", len(out), path.name)
    return out


def load_cpi_australia(filepath: str) -> pd.Series:
    """Load Australia quarterly CPI and expand to monthly via forward-fill.

    Args:
        filepath: Path to xlsx (relative to project root or absolute).

    Returns:
        Monthly Series named ``cpi_australia``, DatetimeIndex (month-end, UTC).
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.Series(dtype=float, name="cpi_australia")

    df = pd.read_excel(path, header=None, usecols=[0, 1], engine="openpyxl")
    if df.empty:
        return pd.Series(dtype=float, name="cpi_australia")

    dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    values = df.iloc[:, 1]
    vals = pd.to_numeric(values, errors="coerce")
    mask = dates.notna() & vals.notna()
    dates = dates[mask]
    vals = vals[mask]

    s = pd.Series(vals.values, index=dates + pd.offsets.QuarterEnd(0), name="cpi_australia")
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.index = pd.DatetimeIndex(s.index).tz_localize("UTC")
    s = s.resample("ME").ffill()
    out = s
    out.name = "cpi_australia"
    logger.info("Loaded Australia CPI: %d months (quarterly -> monthly) from %s", len(out), path.name)
    return out


def load_cpi_canada(filepath: str) -> pd.Series:
    """Load Canada CPI from xlsx (monthly index level).

    Args:
        filepath: Path to xlsx (relative to project root or absolute).

    Returns:
        Monthly Series named ``cpi_canada``, DatetimeIndex (month-end, UTC).
    """
    path = _resolve_path(filepath)
    if not path.exists():
        logger.warning("File not found: %s", path)
        return pd.Series(dtype=float, name="cpi_canada")

    df = pd.read_excel(path, header=None, usecols=[0, 1], engine="openpyxl")
    if df.empty:
        return pd.Series(dtype=float, name="cpi_canada")

    col0 = df.iloc[:, 0]
    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    if pd.api.types.is_datetime64_any_dtype(col0):
        parsed = pd.to_datetime(col0, errors="coerce")
    else:
        parsed = pd.to_datetime(
            col0.astype(str).str.strip(), format="%Y-%m", errors="coerce"
        )
    mask = parsed.notna() & vals.notna()
    idx = pd.DatetimeIndex(parsed[mask]).to_period("M").to_timestamp(how="end")
    out = pd.Series(vals[mask].values, index=idx, name="cpi_canada").sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.index = pd.DatetimeIndex(out.index).tz_localize("UTC", ambiguous="infer")
    out.index = out.index.normalize()
    logger.info("Loaded Canada CPI: %d months from %s", len(out), path.name)
    return out


def load_cpi_china() -> pd.Series:
    """Fetch China CPI from FRED (OECD index, base 2015=100), monthly.

    Returns:
        Monthly Series named ``cpi_china``, DatetimeIndex (month-end, UTC).
    """
    start = "1970-01-01"
    s = fetch_fred_series(config.FRED_CHINA_CPI, start, None)
    s.name = "cpi_china"
    if s.index.freq is None or pd.infer_freq(s.index) not in ("M", "ME"):
        s = s.resample("ME").last().dropna()
    if s.index.tz is None:
        s.index = s.index.tz_localize("UTC", ambiguous="infer")
    else:
        s.index = s.index.tz_convert("UTC")
    logger.info("Loaded China CPI from FRED %s: %d months", config.FRED_CHINA_CPI, len(s))
    return s


def fetch_gold_gbp_eur() -> pd.DataFrame:
    """Fetch LBMA gold PM fix in GBP and EUR from JSON API.

    Returns:
        DataFrame with columns ``gold_gbp``, ``gold_eur``, DatetimeIndex (month-end, UTC).
        EUR is NaN before 1999 or when zero/missing (Euro pre-dates).
    """
    url = config.LBMA_GOLD_PM_JSON_URL
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gold-macro-research/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        logger.exception("LBMA gold JSON fetch failed: %s", e)
        raise RuntimeError(f"Failed to fetch LBMA gold PM JSON: {e}") from e

    if not isinstance(raw, list):
        raise RuntimeError("LBMA gold PM JSON must be a list")

    rows: list[dict[str, float]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        d_str = item.get("d")
        v = item.get("v")
        if not d_str or not isinstance(v, (list, tuple)) or len(v) < 2:
            continue
        try:
            ts = pd.Timestamp(d_str)
            gbp = float(v[1])
        except (TypeError, ValueError, IndexError):
            continue
        eur = np.nan
        if len(v) > 2:
            try:
                eur = float(v[2])
            except (TypeError, ValueError):
                eur = np.nan
        if ts.year < 1999 or eur == 0:
            eur = np.nan
        rows.append({"ts": ts, "gold_gbp": gbp, "gold_eur": eur})

    if not rows:
        return pd.DataFrame(columns=["gold_gbp", "gold_eur"])

    df = pd.DataFrame(rows).set_index("ts").sort_index()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC", ambiguous="infer")
    else:
        df.index = df.index.tz_convert("UTC")
    df = df.resample("ME").last()
    df = df.dropna(subset=["gold_gbp"])
    logger.info("Fetched LBMA gold GBP/EUR: %d month-end rows", len(df))
    return df[["gold_gbp", "gold_eur"]]


def fetch_gold_jpy_aud() -> pd.DataFrame:
    """Convert USD gold to JPY and AUD using FRED exchange rates.

    ``Gold_JPY = Gold_USD × DEXJPUS`` (JPY per USD).
    ``Gold_AUD = Gold_USD / DEXUSAL`` (USD per AUD from FRED).

    Returns:
        DataFrame with columns ``gold_jpy``, ``gold_aud`` from 1971-01-01 (month-end, UTC).
    """
    start = "1971-01-01"
    start_ts = pd.Timestamp(start, tz="UTC")

    gold_usd = load_gold_price_long_term()
    if gold_usd.index.tz is None:
        gold_usd.index = gold_usd.index.tz_localize("UTC", ambiguous="infer")
    else:
        gold_usd.index = gold_usd.index.tz_convert("UTC")
    gold_usd = gold_usd[gold_usd.index >= start_ts]
    gold_usd.name = "gold_usd"

    jpy_per_usd = fetch_fred_series(config.FRED_DEXJPUS, start, None)
    usd_per_aud = fetch_fred_series(config.FRED_DEXUSAL, start, None)

    jpy_m = jpy_per_usd.resample("ME").last()
    aud_m = usd_per_aud.resample("ME").last()

    mdf = pd.DataFrame({"gold_usd": gold_usd})
    mdf = mdf.join(jpy_m.rename("dex_jpus"), how="inner")
    mdf = mdf.join(aud_m.rename("dex_usal"), how="inner")

    mdf["gold_jpy"] = mdf["gold_usd"] * mdf["dex_jpus"]
    denom = mdf["dex_usal"].replace(0, np.nan)
    mdf["gold_aud"] = mdf["gold_usd"] / denom

    out = mdf[["gold_jpy", "gold_aud"]].replace([np.inf, -np.inf], np.nan).dropna(how="all")
    logger.info("Built gold JPY/AUD: %d months from %s", len(out), start)
    return out


def fetch_gold_cny_cad() -> pd.DataFrame:
    """Convert USD gold to CNY and CAD using FRED exchange rates.

    ``Gold_CNY = Gold_USD × DEXCHUS`` (CNY per USD; DEXCHUS from ~1981).
    ``Gold_CAD = Gold_USD × DEXCAUS`` (CAD per USD).

    Returns:
        DataFrame with columns ``gold_cny``, ``gold_cad`` (month-end, UTC). Sample
        aligns to overlap of gold, DEXCHUS, and DEXCAUS (China series starts ~1981).
    """
    start = "1971-01-01"
    start_ts = pd.Timestamp(start, tz="UTC")

    gold_usd = load_gold_price_long_term()
    if gold_usd.index.tz is None:
        gold_usd.index = gold_usd.index.tz_localize("UTC", ambiguous="infer")
    else:
        gold_usd.index = gold_usd.index.tz_convert("UTC")
    gold_usd = gold_usd[gold_usd.index >= start_ts]
    gold_usd.name = "gold_usd"

    cny_per_usd = fetch_fred_series(config.FRED_DEXCHUS, start, None)
    cad_per_usd = fetch_fred_series(config.FRED_DEXCAUS, start, None)

    cny_m = cny_per_usd.resample("ME").last()
    cad_m = cad_per_usd.resample("ME").last()

    mdf = pd.DataFrame({"gold_usd": gold_usd})
    mdf = mdf.join(cny_m.rename("dex_chus"), how="inner")
    mdf = mdf.join(cad_m.rename("dex_caus"), how="inner")

    mdf["gold_cny"] = mdf["gold_usd"] * mdf["dex_chus"]
    mdf["gold_cad"] = mdf["gold_usd"] * mdf["dex_caus"]

    out = mdf[["gold_cny", "gold_cad"]].replace([np.inf, -np.inf], np.nan).dropna(how="all")
    logger.info("Built gold CNY/CAD: %d months from %s", len(out), start)
    return out
