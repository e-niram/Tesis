"""
_series.py — Shared helpers to put station series on a regular daily grid
before fitting weekly-seasonal Holt-Winters (seasonal_periods=7).

Holt-Winters indexes seasonality by *position*, so a series with missing dates
(e.g. weekends the pipeline skipped) shifts the weekly pattern after every gap.
These helpers keep one value per calendar day.
"""

import numpy as np
import pandas as pd

SEASONAL_LAGS = (7, -7, 14, -14, 21, -21)


def load_daily(csv_path) -> pd.DataFrame:
    """Read a data/final/ CSV onto a sorted, duplicate-free daily DatetimeIndex."""
    df = pd.read_csv(csv_path, sep=";", index_col=0)
    df.index = pd.to_datetime(df.index)
    df.columns = df.columns.astype(str)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.asfreq("D")


def fill_gaps(series: pd.Series) -> pd.Series:
    """
    Fill missing days in a daily series, without dropping them:
      1. trim leading NaNs (station not yet operating),
      2. same-weekday average of ±1..3 weeks, in the pressure domain
         (mirrors the imputation in 03_handle_missing.py / 04_fetch_api.py),
      3. linear interpolation for any longer interior gap,
      4. forward-fill a trailing gap so the series ends on the last date.
    """
    first = series.first_valid_index()
    if first is None:
        return series.iloc[0:0]
    s = series.loc[first:].astype(float)
    if not s.isna().any():
        return s

    pressure = 10 ** (s / 20)
    neighbours = pd.concat([pressure.shift(lag) for lag in SEASONAL_LAGS], axis=1).mean(axis=1)
    seasonal_db = 20 * np.log10(neighbours)

    return s.fillna(seasonal_db).interpolate(limit_area="inside").ffill()
