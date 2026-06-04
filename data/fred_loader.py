"""FRED data loader.

Generic functions to fetch macroeconomic data from the Federal Reserve Economic Data (FRED) API.
Handles gold price, 10Y TIPS, DXY, Fed balance sheet, Fed funds rate, and other series.
Supports local parquet caching with configurable expiry.
"""

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Ensure gold_model dir is on path so config is found
_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

from config import FRED_API_KEY
import config

logger = logging.getLogger(__name__)


def _series_from_yfinance_close(data: pd.DataFrame) -> pd.Series:
    """Extract Close column as a single Series (handles MultiIndex columns)."""
    close = data["Close"].squeeze()
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close


def _try_yfinance_download(
    tickers: list[str],
    start: str,
    end: Optional[str],
) -> Optional[pd.Series]:
    """Download month-end series from yfinance; try each ticker until one returns data."""
    import yfinance as yf

    for ticker in tickers:
        try:
            data = yf.download(ticker, start=start, end=end, progress=False)
            if data is None or data.empty:
                continue
            series = _series_from_yfinance_close(data)
            series = series.resample("ME").last().dropna()
            if series.empty or not series.notna().any():
                continue
            if series.index.tz is None:
                series.index = series.index.tz_localize("UTC", ambiguous="infer")
            else:
                series.index = series.index.tz_convert("UTC")
            return series
        except Exception as e:
            logger.warning("yfinance download failed for %s: %s", ticker, e)
            continue
    return None


def _read_yfinance_cache_parquet(
    cache_path: Path,
    start: str,
    end: Optional[str],
    name: str,
) -> Optional[pd.Series]:
    """Load cached parquet, apply date filters. Returns None if missing or invalid."""
    if not cache_path.exists():
        return None
    try:
        df = pd.read_parquet(cache_path)
        series = df.iloc[:, 0]
        series.name = name
        if series.index.tz is None:
            series.index = series.index.tz_localize("UTC", ambiguous="infer")
        else:
            series.index = series.index.tz_convert("UTC")
        start_ts = pd.Timestamp(start, tz="UTC")
        series = series[series.index >= start_ts]
        if end:
            end_ts = pd.Timestamp(end, tz="UTC")
            series = series[series.index <= end_ts]
        if series.empty or not series.notna().any():
            return None
        return series
    except Exception as e:
        logger.warning("Failed to read yfinance cache %s: %s", cache_path, e)
        return None


def _fetch_yfinance_cached(
    tickers: str | list[str],
    start: str,
    end: Optional[str],
    name: str,
) -> pd.Series:
    """Fetch from yfinance with resilient parquet cache.

    Flow: (1) Try fresh download from yfinance (each ticker in order until data).
    (2) On success with non-empty data: overwrite cache and return.
    (3) On failure or empty data: use any existing cache file (ignore age) and log.
    (4) No cache: log error and return empty Series.

    Cache path uses the first ticker (e.g. ``yf_GC=F_from_2003-01-01.parquet``).
    Stale cache is never discarded solely due to TTL; re-fetch is attempted on each call,
    but failed downloads always fall back to existing cache when present.
    """
    if isinstance(tickers, str):
        tickers_list = [tickers]
    else:
        tickers_list = list(tickers)
    primary = tickers_list[0]

    cache_dir = config.DATA_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"yf_{primary}_from_{start}.parquet"

    fresh = _try_yfinance_download(tickers_list, start, end)
    if fresh is not None and not fresh.empty and fresh.notna().any():
        fresh.name = name
        try:
            pd.DataFrame(fresh).to_parquet(cache_path, index=True)
            logger.info("Cached %s to %s", name, cache_path.name)
        except Exception as e:
            logger.warning("Failed to write yfinance cache for %s: %s", name, e)
        return fresh

    stale = _read_yfinance_cache_parquet(cache_path, start, end, name)
    if stale is not None:
        cache_date = datetime.fromtimestamp(
            cache_path.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC")
        logger.warning(
            "yfinance download failed, using cached data from %s",
            cache_date,
        )
        return stale

    logger.error(
        "yfinance download failed and no cache exists for %s (cache path %s)",
        primary,
        cache_path.name,
    )
    return pd.Series(dtype=float, name=name)


def fetch_gold_price(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.Series:
    """Fetch gold price from yfinance (GC=F futures). Resample to month-end.

    Uses parquet cache: fresh data overwrites cache; if download fails, any existing
    cache file is used (see ``_fetch_yfinance_cached``).

    Args:
        start: Start date YYYY-MM-DD. Defaults to config.SAMPLE_START.
        end: End date YYYY-MM-DD. Defaults to present.

    Returns:
        pd.Series with DatetimeIndex (UTC), month-end frequency, named gold_price.
    """
    start = start or config.SAMPLE_START
    return _fetch_yfinance_cached(
        config.GOLD_YFINANCE_TICKER,
        start,
        end,
        "gold_price",
    )


def _fetch_dxy_from_fred(
    start: str,
    end: Optional[str],
) -> pd.Series:
    """Fetch broad trade-weighted USD index from FRED (monthly, resampled to month-end)."""
    fred_start = max(
        pd.Timestamp(start),
        pd.Timestamp(config.DXY_FRED_FALLBACK_START),
    ).strftime("%Y-%m-%d")
    raw = fetch_fred_series(config.DXY_FRED_FALLBACK, start=fred_start, end=end)
    if raw is None or len(raw) == 0 or not raw.notna().any():
        return pd.Series(dtype=float, name="dxy")
    series = raw.resample("ME").last().dropna()
    series.name = "dxy"
    if series.index.tz is None:
        series.index = series.index.tz_localize("UTC", ambiguous="infer")
    else:
        series.index = series.index.tz_convert("UTC")
    return series


def fetch_dxy(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.Series:
    """Fetch dollar index (DXY) from yfinance, with FRED DTWEXBGS fallback.

    Tries :data:`config.DXY_TICKER` (``DX=F``) from yfinance. If that fails, fetches
    :data:`config.DXY_FRED_FALLBACK` from FRED (monthly from Jan 2006, resampled to
    month-end), then any existing yfinance parquet cache. Returns an empty Series if
    all sources fail.

    Args:
        start: Start date YYYY-MM-DD. Defaults to config.SAMPLE_START.
        end: End date YYYY-MM-DD. Defaults to present.

    Returns:
        pd.Series with DatetimeIndex (UTC), month-end frequency, named dxy; may be empty.
    """
    start = start or config.SAMPLE_START
    primary = config.DXY_TICKER
    tickers = [primary]
    cache_dir = config.DATA_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"yf_{primary}_from_{start}.parquet"

    fresh = _try_yfinance_download(tickers, start, end)
    if fresh is not None and not fresh.empty and fresh.notna().any():
        fresh.name = "dxy"
        try:
            pd.DataFrame(fresh).to_parquet(cache_path, index=True)
            logger.info("Cached dxy to %s", cache_path.name)
        except Exception as e:
            logger.warning("Failed to write yfinance cache for dxy: %s", e)
        return fresh

    fred_series = _fetch_dxy_from_fred(start, end)
    if len(fred_series) > 0 and fred_series.notna().any():
        msg = "yfinance DXY failed, using FRED DTWEXBGS as fallback"
        print(f"WARNING: {msg}", flush=True)
        logger.warning(msg)
        fred_start_ts = pd.Timestamp(config.DXY_FRED_FALLBACK_START, tz="UTC")
        stale = _read_yfinance_cache_parquet(cache_path, start, end, "dxy")
        if stale is not None and pd.Timestamp(start, tz="UTC") < fred_start_ts:
            pre_fred = stale[stale.index < fred_start_ts]
            if len(pre_fred) > 0 and pre_fred.notna().any():
                combined = pd.concat([pre_fred, fred_series[fred_series.index >= fred_start_ts]])
                combined = combined[~combined.index.duplicated(keep="last")].sort_index()
                combined.name = "dxy"
                return combined
        return fred_series

    stale = _read_yfinance_cache_parquet(cache_path, start, end, "dxy")
    if stale is not None:
        cache_date = datetime.fromtimestamp(
            cache_path.stat().st_mtime, tz=timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC")
        logger.warning(
            "yfinance download failed, using cached data from %s",
            cache_date,
        )
        return stale

    logger.warning(
        "DXY (yfinance and FRED fallback) returned no data; continuing with NaN dxy column."
    )
    return pd.Series(dtype=float, name="dxy")


def _load_fred_series_cache_fallback(
    series_id: str,
    start: str,
    end: Optional[str],
) -> Optional[pd.Series]:
    """Load ``series_id`` from the newest parquet under ``data_cache`` if present.

    Matches ``fred_{series_id}.parquet`` and ``fred_{series_id}_from_*.parquet``,
    prefers the file with the most recent modification time, and applies the same
    start/end window as :func:`fetch_fred_series`.

    Returns:
        Series or ``None`` if no readable non-empty cache exists.
    """
    cache_dir = config.DATA_CACHE_DIR
    if not cache_dir.is_dir():
        return None

    paths: list[Path] = []
    plain = cache_dir / f"fred_{series_id}.parquet"
    if plain.exists():
        paths.append(plain)
    paths.extend(cache_dir.glob(f"fred_{series_id}_from_*.parquet"))

    if not paths:
        return None

    paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") if end else None

    for cache_path in paths:
        try:
            df = pd.read_parquet(cache_path)
            if df.empty or df.shape[1] < 1:
                continue
            series = df.iloc[:, 0].copy()
            series.name = series_id
            if series.index.tz is None:
                series.index = series.index.tz_localize("UTC", ambiguous="infer")
            else:
                series.index = series.index.tz_convert("UTC")
            series = series[series.index >= start_ts]
            if end_ts is not None:
                series = series[series.index <= end_ts]
            if series.empty or not series.notna().any():
                continue
            logger.warning(
                "FRED API unavailable; using cached parquet %s (%d rows) for %s",
                cache_path.name,
                len(series),
                series_id,
            )
            return series
        except Exception as exc:
            logger.warning(
                "Fallback cache read failed for %s (%s): %s",
                cache_path.name,
                series_id,
                exc,
            )
            continue
    return None


def fetch_fred_series(
    series_id: str,
    start: str,
    end: Optional[str] = None,
) -> pd.Series:
    """Fetch a single series from FRED with local caching.

    Cache filename includes start date (e.g. fred_CPIAUCSL_from_1971-01-01.parquet).
    Cache is valid if: (1) file < 7 days old, (2) cached data starts on or before requested start.

    If the FRED API raises, loads from the newest matching parquet under
    ``data_cache/fred_{series_id}.parquet`` or ``data_cache/fred_{series_id}_from_*.parquet``
    when available; otherwise logs a warning and returns an empty series (UTC index)
    so callers can continue when a single series is unavailable.

    Args:
        series_id: FRED series identifier (e.g., 'CPIAUCSL').
        start: Start date in YYYY-MM-DD format.
        end: End date in YYYY-MM-DD format. Defaults to present.

    Returns:
        pd.Series with DatetimeIndex (UTC), named after series_id (possibly empty).

    Raises:
        ValueError: If FRED_API_KEY is not configured.
        ImportError: If ``fredapi`` is not installed.
    """
    if not FRED_API_KEY:
        raise ValueError(
            "FRED_API_KEY is not set. Add your key in config.py."
        )

    cache_dir = config.DATA_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"fred_{series_id}_from_{start}.parquet"

    # Check cache validity: (1) file < 7 days old, (2) cached data starts on or before requested start
    if cache_path.exists():
        mtime = datetime.fromtimestamp(
            cache_path.stat().st_mtime, tz=timezone.utc
        )
        cutoff = datetime.now(timezone.utc) - timedelta(
            days=config.FRED_CACHE_DAYS
        )
        if mtime > cutoff:
            try:
                df = pd.read_parquet(cache_path)
                series = df.iloc[:, 0]
                series.name = series_id
                start_ts = pd.Timestamp(start, tz="UTC")
                if series.index.tz is None:
                    series.index = series.index.tz_localize("UTC", ambiguous="infer")
                else:
                    series.index = series.index.tz_convert("UTC")
                cache_earliest = series.index.min()
                if cache_earliest <= start_ts:
                    series = series[series.index >= start_ts]
                    if end:
                        end_ts = pd.Timestamp(end, tz="UTC")
                        series = series[series.index <= end_ts]
                    logger.info(
                        "Loaded %s from cache (%s)", series_id, cache_path.name
                    )
                    return series
                else:
                    logger.info(
                        "Cache %s starts %s (requested %s); re-fetching.",
                        cache_path.name, cache_earliest, start,
                    )
            except Exception as e:
                logger.warning(
                    "Cache read failed for %s: %s. Fetching from FRED.",
                    series_id, e
                )

    # Fetch from FRED
    try:
        from fredapi import Fred
        fred = Fred(api_key=FRED_API_KEY)
        raw = fred.get_series(series_id, observation_start=start, observation_end=end)
    except ImportError as err:
        raise ImportError(
            "fredapi is required. Install with: pip install fredapi"
        ) from err
    except Exception as e:
        logger.warning("FRED fetch failed for %s: %s", series_id, e)
        cached = _load_fred_series_cache_fallback(series_id, start, end)
        if cached is not None:
            return cached
        logger.warning(
            "FRED fetch failed and no usable cache for %s; returning empty Series",
            series_id,
        )
        return pd.Series(
            [],
            dtype="float64",
            index=pd.DatetimeIndex([], tz="UTC"),
            name=series_id,
        )

    if raw is None or raw.empty:
        raise RuntimeError(f"FRED returned empty data for {series_id}")

    series = raw.copy()
    series.name = series_id

    # Ensure UTC timezone on index
    if series.index.tz is None:
        series.index = series.index.tz_localize("UTC", ambiguous="infer")
    else:
        series.index = series.index.tz_convert("UTC")

    # Save to cache
    try:
        pd.DataFrame(series).to_parquet(cache_path, index=True)
        logger.info("Cached %s to %s", series_id, cache_path.name)
    except Exception as e:
        logger.warning("Failed to cache %s: %s", series_id, e)

    return series


def _load_frozen_monthly_csv(
    frozen_csv_path: Path,
    value_column: str,
) -> Optional[pd.Series]:
    """Load a monthly series from ``date`` + value columns if the file exists."""
    if not frozen_csv_path.is_file():
        return None
    try:
        df = pd.read_csv(frozen_csv_path)
    except Exception as exc:
        logger.warning("Could not read frozen CSV %s: %s", frozen_csv_path, exc)
        return None
    if df.empty or "date" not in df.columns or value_column not in df.columns:
        logger.warning(
            "Frozen CSV missing date/%s columns: %s", value_column, frozen_csv_path
        )
        return None
    idx = pd.to_datetime(df["date"], utc=True)
    vals = pd.to_numeric(df[value_column], errors="coerce")
    s = pd.Series(vals.values, index=idx, name=value_column).sort_index()
    return s.dropna()


def fetch_frozen_plus_fred(
    start: str,
    end: Optional[str],
    fred_id: str,
    frozen_csv_path: Path,
    frozen_column_name: str,
) -> pd.Series:
    """Load frozen monthly history from CSV, append newer month-end FRED observations.

    Values in the frozen file are kept for all of its dates. Any month-end
    observation strictly after the frozen file's last date is taken from FRED
    (ICE retention truncates history, but recent months still publish).

    Args:
        start: Requested window start (YYYY-MM-DD), applied after merge.
        end: Requested window end, or ``None`` for latest.
        fred_id: FRED series identifier.
        frozen_csv_path: Path to CSV with ``date`` and ``frozen_column_name``.
        frozen_column_name: Value column name (also used as the returned Series name).

    Returns:
        Monthly series with UTC month-end index.
    """
    frozen = _load_frozen_monthly_csv(frozen_csv_path, frozen_column_name)
    fred_raw = fetch_fred_series(series_id=fred_id, start=start, end=end)
    try:
        inferred = pd.infer_freq(fred_raw.index)
    except (TypeError, ValueError):
        inferred = None
    if inferred != "M" and inferred != "ME":
        fred_m = fred_raw.resample("ME").last().dropna()
    else:
        fred_m = fred_raw.dropna()

    if frozen is None or frozen.empty:
        logger.warning(
            "Frozen series not found at %s; using FRED month-end only for %s.",
            frozen_csv_path,
            frozen_column_name,
        )
        combined = fred_m
    else:
        frozen = frozen.copy()
        if frozen.index.tz is None:
            frozen.index = frozen.index.tz_localize("UTC")
        else:
            frozen.index = frozen.index.tz_convert("UTC")
        frozen_last = frozen.index.max()
        fred_tail = fred_m[fred_m.index > frozen_last]
        combined = pd.concat([frozen, fred_tail]).sort_index()
        combined = combined[~combined.index.duplicated(keep="first")]

    combined.name = frozen_column_name
    start_ts = pd.Timestamp(start, tz="UTC")
    combined = combined.loc[combined.index >= start_ts]
    if end:
        end_ts = pd.Timestamp(end, tz="UTC")
        combined = combined.loc[combined.index <= end_ts]
    return combined


# ICE BofA OAS columns: local CSV + truncated FRED tail (see config * _HISTORICAL_PATH)
_FROZEN_FRED_SERIES: dict[str, Path] = {
    "em_aaa_spread": config.PROJECT_ROOT / config.EM_AAA_SPREAD_HISTORICAL_PATH,
    "em_corporate_spread": config.PROJECT_ROOT / config.EM_CORPORATE_SPREAD_HISTORICAL_PATH,
    "hy_spread": config.PROJECT_ROOT / config.HY_SPREAD_HISTORICAL_PATH,
}


def fetch_all_fred_data(
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Batch fetch all FRED series defined in config and resample to month-end.

    Fetches each series, resamples to month-end frequency (for daily data,
    takes last observation of each month), and returns a DataFrame with
    meaningful column names from config.FRED_SERIES.

    Args:
        start: Start date YYYY-MM-DD. Defaults to config.SAMPLE_START.
        end: End date YYYY-MM-DD. Defaults to config.SAMPLE_END (present).

    Returns:
        pd.DataFrame with DatetimeIndex (UTC), month-end frequency.
        Columns include gold_price, tips_10y, dxy, fed_balance_sheet, fed_funds_rate,
        and all series in ``config.FRED_SERIES``.
    """
    start = start or config.SAMPLE_START
    end = end or config.SAMPLE_END

    # Gold and DXY from yfinance (FRED series discontinued / limited history)
    gold_series = fetch_gold_price(start=start, end=end)
    dxy_series = fetch_dxy(start=start, end=end)
    result_dfs: list[pd.DataFrame] = [
        pd.DataFrame({"gold_price": gold_series}),
        pd.DataFrame({"dxy": dxy_series}),
    ]

    # FRED series (TIPS, Fed balance sheet, Fed funds rate, EPU)
    for col_name, series_id in config.FRED_SERIES.items():
        try:
            if col_name in _FROZEN_FRED_SERIES:
                series = fetch_frozen_plus_fred(
                    start=start,
                    end=end,
                    fred_id=series_id,
                    frozen_csv_path=_FROZEN_FRED_SERIES[col_name],
                    frozen_column_name=col_name,
                )
            else:
                series = fetch_fred_series(series_id=series_id, start=start, end=end)

                # Resample to month-end: take last observation of each month
                try:
                    inferred = pd.infer_freq(series.index)
                except (TypeError, ValueError):
                    inferred = None
                if inferred != "M" and inferred != "ME":
                    series = series.resample("ME").last().dropna()

            series.name = col_name
            result_dfs.append(pd.DataFrame({col_name: series}))
        except Exception as e:
            logger.exception("Failed to fetch %s (%s): %s", col_name, series_id, e)
            raise

    # Merge all series on index (outer join to preserve all dates)
    df = result_dfs[0]
    for other in result_dfs[1:]:
        df = df.join(other, how="outer")

    df.index = df.index.tz_localize("UTC", ambiguous="infer") if df.index.tz is None else df.index.tz_convert("UTC")
    logger.info(
        "Fetched gold_price, dxy (yfinance) + %d FRED series, %d month-end rows",
        len(config.FRED_SERIES), len(df)
    )
    return df


def load_gold_price_long_term() -> pd.Series:
    """Load long-term gold price combining Macrotrends historical + yfinance recent.

    1. Load data_cache/manual/gold_price_macrotrends.csv
       - Two columns: "Date" (format MM/DD/YYYY) and "Value" (USD per oz)
       - Row 0 might be a title row "chart_20260323T..." — skip it or handle it
       - Parse Date column with pd.to_datetime(format='%m/%d/%Y')
       - Resample to month-end
    2. For recent months after the last Macrotrends date,
       append yfinance GC=F data (no cache, fresh download)
    3. Concatenate, drop duplicate dates (keep Macrotrends where overlap),
       sort by date
    4. Return monthly Series named 'gold_price' with DatetimeIndex (month-end, UTC)
    """
    import yfinance as yf

    path = config.PROJECT_ROOT / config.GOLD_PRICE_MACROTRENDS_PATH
    if not path.exists():
        raise FileNotFoundError(f"Macrotrends gold file not found: {path}")

    df = pd.read_csv(path)
    if df.empty or "Date" not in df.columns or "Value" not in df.columns:
        raise ValueError(f"Macrotrends file missing Date/Value columns: {path}")

    # Parse dates; drop rows that don't parse (e.g. title row "chart_...")
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.set_index("Date")["Value"]
    df = pd.to_numeric(df, errors="coerce").dropna()

    # Resample to month-end; localize to UTC immediately (before any filtering/merging)
    mt_series = df.resample("ME").last().dropna()
    mt_series.name = "gold_price"
    if mt_series.index.tz is None:
        mt_series.index = mt_series.index.tz_localize("UTC", ambiguous="infer")
    else:
        mt_series.index = mt_series.index.tz_convert("UTC")

    if mt_series.empty:
        raise ValueError(f"No valid gold data in Macrotrends file: {path}")

    last_mt_date = mt_series.index.max()
    # Start yfinance from first day of next month after last Macrotrends
    yf_start = (last_mt_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    # Fresh yfinance download (no cache). Macrotrends is primary; yfinance is nice-to-have for recent months.
    try:
        data = yf.download(config.GOLD_YFINANCE_TICKER, start=yf_start, progress=False)
        if data.empty:
            out = mt_series
        else:
            yf_close = data["Close"].squeeze()
            if isinstance(yf_close, pd.DataFrame):
                yf_close = yf_close.iloc[:, 0]
            yf_series = yf_close.resample("ME").last().dropna()
            yf_series.name = "gold_price"
            if yf_series.index.tz is None:
                yf_series.index = yf_series.index.tz_localize("UTC", ambiguous="infer")
            else:
                yf_series.index = yf_series.index.tz_convert("UTC")

            out = pd.concat([mt_series, yf_series])
            out = out[~out.index.duplicated(keep="first")]
            out = out.sort_index()
    except Exception as e:
        logger.warning("yfinance append failed for recent gold: %s. Using Macrotrends only.", e)
        out = mt_series

    out.name = "gold_price"
    logger.info(
        "Loaded long-term gold: %d months from %s to %s",
        len(out),
        out.index.min(),
        out.index.max(),
    )
    return out


def fetch_long_term_real_gold() -> pd.DataFrame:
    """Fetch gold price and headline CPI from 1947-01-01 for long-term analysis.

    Gold: load_gold_price_long_term() (Macrotrends + yfinance recent).
    CPI: FRED CPIAUCSL via fetch_fred_series with start='1947-01-01'.
    Final DataFrame filtered to start from 1947-01-01.
    real_gold_index baseline = first month >= 1971-01-01 (Nixon Shock); index=100 there.
    Pre-1971 data shows gold below 100 (fixed price era); post-1971 shows performance vs that.

    Returns:
        pd.DataFrame with columns: gold_price, cpi_headline, gold_price_real, real_gold_index.
    """
    data_start_ts = pd.Timestamp("1947-01-01", tz="UTC")
    baseline_ts = pd.Timestamp("1971-01-01", tz="UTC")

    gold = load_gold_price_long_term()
    if gold.index.tz is None:
        gold.index = gold.index.tz_localize("UTC", ambiguous="infer")
    else:
        gold.index = gold.index.tz_convert("UTC")
    gold = gold[gold.index >= data_start_ts]

    cpi = fetch_fred_series("CPIAUCSL", "1947-01-01", None)
    cpi.name = "cpi_headline"
    if cpi.index.tz is None:
        cpi.index = cpi.index.tz_localize("UTC", ambiguous="infer")
    else:
        cpi.index = cpi.index.tz_convert("UTC")
    if cpi.index.freq is None or pd.infer_freq(cpi.index) not in ("M", "ME"):
        cpi = cpi.resample("ME").last().dropna()
    cpi = cpi[cpi.index >= data_start_ts]

    df = pd.DataFrame({"gold_price": gold, "cpi_headline": cpi}).dropna(how="all")
    df = df.resample("ME").last()

    cpi_latest = df["cpi_headline"].dropna().iloc[-1]
    df["gold_price_real"] = df["gold_price"] / (df["cpi_headline"] / cpi_latest)

    # Baseline for index = 100: first month >= 1971-01-01
    baseline_dates = df["gold_price_real"].dropna().index[df["gold_price_real"].dropna().index >= baseline_ts]
    if baseline_dates.empty:
        baseline_date = df["gold_price_real"].dropna().index[0]
    else:
        baseline_date = baseline_dates[0]
    base_val = df["gold_price_real"].loc[baseline_date]
    df["real_gold_index"] = (df["gold_price_real"] / base_val) * 100

    logger.info(
        "Fetched long-term real gold: %d months from %s (1971=100)",
        len(df.dropna(subset=["real_gold_index"])),
        str(baseline_date.date()) if hasattr(baseline_date, "date") else baseline_date,
    )
    return df[["gold_price", "cpi_headline", "gold_price_real", "real_gold_index"]]


def fetch_purchasing_power_data() -> pd.DataFrame:
    """Fetch gold price and CPI from 1947 for purchasing power analysis.

    - Gold: from Macrotrends CSV (load_gold_price_long_term())
    - CPI: from FRED CPIAUCSL, observation_start='1947-01-01'
    - Filter both to start from 1947-01-01
    - Merge on month-end date index

    Dollar PP Index_t = 100 × (CPI_1947 / CPI_t) — 1947 dollar's worth in today's goods.
    Gold PP Index_t = 100 × (G_t / CPI_t) / (G_1947 / CPI_1947) — gold's purchasing power vs 1947.

    CPI_1947 and G_1947 are the first valid joint row (January 1947 when available).

    Returns:
        DataFrame with columns: gold_price, cpi_headline, dollar_pp_index, gold_pp_index.
    """
    data_start_ts = pd.Timestamp("1947-01-01", tz="UTC")

    gold = load_gold_price_long_term()
    if gold.index.tz is None:
        gold.index = gold.index.tz_localize("UTC", ambiguous="infer")
    else:
        gold.index = gold.index.tz_convert("UTC")
    gold = gold[gold.index >= data_start_ts]

    cpi = fetch_fred_series("CPIAUCSL", "1947-01-01", None)
    cpi.name = "cpi_headline"
    if cpi.index.tz is None:
        cpi.index = cpi.index.tz_localize("UTC", ambiguous="infer")
    else:
        cpi.index = cpi.index.tz_convert("UTC")
    if cpi.index.freq is None or pd.infer_freq(cpi.index) not in ("M", "ME"):
        cpi = cpi.resample("ME").last().dropna()
    cpi = cpi[cpi.index >= data_start_ts]

    df = pd.DataFrame({"gold_price": gold, "cpi_headline": cpi}).dropna(how="all")
    df = df.resample("ME").last()
    df = df.dropna(subset=["gold_price", "cpi_headline"])

    if df.empty:
        return pd.DataFrame(
            columns=["gold_price", "cpi_headline", "dollar_pp_index", "gold_pp_index"]
        )

    cpi_0 = df["cpi_headline"].iloc[0]
    g_0 = df["gold_price"].iloc[0]
    if cpi_0 == 0 or g_0 == 0:
        raise ValueError("Zero CPI or gold at baseline row; cannot compute PP indices.")

    df["dollar_pp_index"] = 100.0 * (cpi_0 / df["cpi_headline"])
    gold_real_ratio = (df["gold_price"] / df["cpi_headline"]) / (g_0 / cpi_0)
    df["gold_pp_index"] = 100.0 * gold_real_ratio

    logger.info(
        "Purchasing power data: %d months from %s (1947=100)",
        len(df),
        df.index.min(),
    )
    return df[["gold_price", "cpi_headline", "dollar_pp_index", "gold_pp_index"]]


def compute_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived variables from raw FRED data.

    Adds transform columns while keeping original level columns:
    - gold_log_return: log return of gold price
    - tips_change: monthly change in 10Y TIPS (first difference)
    - tips_5y_change, tips_30y_change: first differences of ``tips_5y`` and ``tips_30y``
      when present (same construction as ``tips_change``)
    - breakeven_change, nominal_yield_change: first differences of T10YIE and DGS10
      (same construction as ``tips_change``)
    - dxy_log_return: log return of dollar index
    - fed_bs_change: monthly change in Fed balance sheet
    - fed_bs_yoy: year-over-year growth rate of Fed balance sheet
    - m2_growth: ``ln(M2_t / M2_{t-1})`` when ``m2`` is present
    - fed_funds_change: first difference of ``fed_funds_rate``
    - vix_change: first difference of ``vix`` when present
    - epu_global_change, epu_us_change: first differences of EPU levels when present
    - gpr_change: computed in ``DataManager.load_monthly_dataset`` after GPR join
    - hy_spread_change, em_corporate_spread_change, em_aaa_spread_change: first
      differences of HY / EM spread levels when present
    - cpi_headline_yoy_change: first difference of ``cpi_headline_yoy``

    Args:
        df: DataFrame from :func:`fetch_all_fred_data` (``gold_price``, ``tips_10y``,
            ``dxy``, ``fed_balance_sheet``, optional columns per ``config.FRED_SERIES``
            such as ``vix``, ``m2``, ``epu_us``, …).

    Returns:
        pd.DataFrame with original columns plus transform columns.
    """
    out = df.copy()

    required = {"gold_price", "tips_10y", "dxy", "fed_balance_sheet"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for transforms: {missing}")

    # gold_log_return = log(p_t / p_{t-1})
    if "gold_price" in df.columns:
        out["gold_log_return"] = np.log(
            df["gold_price"] / df["gold_price"].shift(1)
        )

    # tips_change = first difference (10Y TIPS real yield)
    if "tips_10y" in df.columns:
        out["tips_change"] = df["tips_10y"].diff()

    # tips_5y_change, tips_30y_change: same construction as tips_change
    if "tips_5y" in df.columns:
        out["tips_5y_change"] = df["tips_5y"].diff()
    if "tips_30y" in df.columns:
        out["tips_30y_change"] = df["tips_30y"].diff()

    # breakeven_change, nominal_yield_change: same as tips_change (monthly first difference)
    if "breakeven_10y" in df.columns:
        out["breakeven_change"] = df["breakeven_10y"].diff()
    if "nominal_yield_10y" in df.columns:
        out["nominal_yield_change"] = df["nominal_yield_10y"].diff()

    # dxy_log_return = log return of dollar index
    if "dxy" in df.columns:
        out["dxy_log_return"] = np.log(
            df["dxy"] / df["dxy"].shift(1)
        )
        # Null out 2006-01 splice artifact (ICE DXY → DTWEXBGS transition)
        out.loc[out.index.to_period("M") == "2006-01", "dxy_log_return"] = np.nan

    # fed_bs_change = monthly change
    if "fed_balance_sheet" in df.columns:
        out["fed_bs_change"] = df["fed_balance_sheet"].diff()
        # fed_bs_yoy = year-over-year growth rate
        out["fed_bs_yoy"] = (
            df["fed_balance_sheet"] / df["fed_balance_sheet"].shift(12) - 1
        )

    # Real (CPI-adjusted) gold price and return
    if "gold_price" in df.columns and "cpi_headline" in df.columns:
        cpi_latest = df["cpi_headline"].dropna().iloc[-1]
        cpi_ratio = df["cpi_headline"] / cpi_latest
        out["gold_price_real"] = df["gold_price"] / cpi_ratio
        out["gold_real_log_return"] = np.log(
            out["gold_price_real"] / out["gold_price_real"].shift(1)
        )

    # cpi_headline_yoy = year-over-year headline inflation (for scatter)
    if "cpi_headline" in df.columns:
        out["cpi_headline_yoy"] = df["cpi_headline"] / df["cpi_headline"].shift(12) - 1

    # cpi_headline_yoy_change = acceleration / deceleration of YoY inflation (first diff)
    if "cpi_headline_yoy" in out.columns:
        out["cpi_headline_yoy_change"] = out["cpi_headline_yoy"].diff()

    # m2_growth = log growth rate of M2 (monthly)
    if "m2" in out.columns:
        out["m2_growth"] = np.log(out["m2"] / out["m2"].shift(1))

    # fed_funds_change = first difference of effective fed funds rate
    if "fed_funds_rate" in out.columns:
        out["fed_funds_change"] = out["fed_funds_rate"].diff()

    # vix_change = monthly change in VIX (FRED VIXCLS resampled to month-end)
    if "vix" in out.columns:
        out["vix_change"] = out["vix"].diff()

    # EPU / GPR monthly changes (tail-risk; gpr_index may be added after GPR join in pipeline)
    if "epu_global" in out.columns:
        out["epu_global_change"] = out["epu_global"].diff()
    if "epu_us" in out.columns:
        out["epu_us_change"] = out["epu_us"].diff()

    # HY / EM corporate spread levels: monthly first differences (tail-risk factors)
    if "hy_spread" in out.columns:
        out["hy_spread_change"] = out["hy_spread"].diff()
    if "em_corporate_spread" in out.columns:
        out["em_corporate_spread_change"] = out["em_corporate_spread"].diff()
    if "em_aaa_spread" in out.columns:
        out["em_aaa_spread_change"] = out["em_aaa_spread"].diff()

    logger.info(
        "Computed transforms: gold_log_return, tips_change, tips_5y_change, "
        "tips_30y_change, breakeven_change, "
        "nominal_yield_change, dxy_log_return, fed_bs_change, fed_bs_yoy, "
        "gold_price_real, gold_real_log_return, cpi_headline_yoy, "
        "cpi_headline_yoy_change, m2_growth, fed_funds_change, vix_change, "
        "epu_global_change, epu_us_change, "
        "hy_spread_change, em_corporate_spread_change, em_aaa_spread_change"
    )
    return out
