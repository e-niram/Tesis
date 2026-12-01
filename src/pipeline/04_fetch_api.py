"""
04_fetch_api.py — Fetch new noise data from the Madrid Open Data portal and
append it to data/final/daytime_final.csv & nighttime_final.csv.

Called daily by the GitHub Actions pipeline.

Source
------
The portal's accumulated daily CSV ("Ruido_diario_acumulado.csv"), served by
www.madrid.es behind Akamai. The CKAN datastore API for the same resource
(215885-0-contaminacion-ruido) is frozen (last record 2026-09-02), so the CSV is
the authoritative source.

Akamai answers requests that do not look like a browser with
"403 Access Denied" (an HTML page). Verified 2026-12-01: it requires HTTP/2
*and* browser-like headers (including Accept-Encoding); HTTP/1.1 clients such
as `requests` are always rejected. We therefore use httpx with http2=True and
a full browser header set, and treat any HTML response as a hard failure
(exit code 1), so the GitHub Action goes red instead of silently publishing
stale data.

Which dates are ingested
------------------------
The portal often publishes several days at once (e.g. Fri–Sun on Monday), so
we never take only the latest date. By default we ingest:
  - every portal date newer than the last date in data/final/, and
  - every portal date missing from data/final/ in the last LOOKBACK_DAYS days.
`--backfill-since YYYY-MM-DD` ingests every missing portal date from that day
onward; `--date YYYY-MM-DD` ingests a single date.

Raw CSV record example (Latin-1, ';' separated, comma decimals):
  Estación;Año;Mes;Día;Periodo;LAeq;L1;L10;L50;L90;L99
  86;2026;11;29;N;50,7;62,1;54,7;37,9;31,4;30,2

Transformations vs data/final/:
  - Separate Año/Mes/Día columns  → FECHA (ISO date)
  - Comma decimal separator       → dot decimal
  - Long format (station × period) → wide (stations as columns)
  - Daytime = Periodo D LAeq, Nighttime = Periodo N LAeq
  - Missing stations → seasonal imputation (same logic as 03_handle_missing.py)

Exit codes: 0 = success or nothing new; 1 = portal unreachable/blocked/unparseable.
"""

import argparse
import sys
import time
import unicodedata
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import httpx

# ── Paths ──────────────────────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).resolve().parents[2]
FINAL_DIR   = REPO_ROOT / "data" / "final"
DAYTIME_F   = FINAL_DIR / "daytime_final.csv"
NIGHTTIME_F = FINAL_DIR / "nighttime_final.csv"

# ── Source constants ───────────────────────────────────────────────────────────
# Direct file URL first; the datos.madrid.es download URL redirects to it.
CSV_URLS = [
    "https://www.madrid.es/UnidadesDescentralizadas/Sostenibilidad/Ruido/Publicaciones/Ruido_diario_acumulado.csv",
    "https://datos.madrid.es/dataset/215885-0-contaminacion-ruido/resource/215885-0-contaminacion-ruido/download/215885-0-contaminacion-ruido.csv",
]

# Akamai rejects non-browser clients (403). Sent over HTTP/2; verified to work.
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "es-ES,es;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Referer": "https://datos.madrid.es/",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "cross-site",
    "Upgrade-Insecure-Requests": "1",
}

MAX_ATTEMPTS    = 3
BACKOFF_SECONDS = (5, 15)
TIMEOUT_SECONDS = 90
LOOKBACK_DAYS   = 60     # default mode re-checks this window for gaps
IMPUTE_WINDOW   = 90     # days of history either side used for imputation (≥ 12 weeks)

# Valid station IDs (the stations present in data/final/)
VALID_STATIONS = {
    1, 2, 3, 5, 6, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20,
    24, 25, 26, 27, 28, 29, 30, 31, 47, 48, 50, 54, 55, 86,
}
# Stations explicitly excluded from data/final/ (e.g. Plaza de España — inconsistent coverage)
EXCLUDED_STATIONS = {4}

# Canonical column names, keyed by their accent-free lowercase form
CANONICAL_COLUMNS = {
    "estacion": "Estación",
    "ano":      "Año",
    "anio":     "Año",
    "year":     "Año",
    "mes":      "Mes",
    "dia":      "Día",
    "periodo":  "Periodo",
    "laeq":     "LAeq",
}


class PortalError(RuntimeError):
    """The portal could not be reached, blocked us, or returned unusable data."""


# ── Physical conversion (mirrors 03_handle_missing.py) ────────────────────────

def db_to_pressure(db: float | np.ndarray) -> float | np.ndarray:
    return 10 ** (db / 20)


def pressure_to_db(p: float | np.ndarray) -> float | np.ndarray:
    return 20 * np.log10(np.where(p > 0, p, 1e-12))


# ── CSV download ───────────────────────────────────────────────────────────────

def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
    )


def _decode(content: bytes) -> str:
    """The portal publishes Latin-1; accept UTF-8 too in case that changes."""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1")


def _fetch_text(client: httpx.Client, url: str) -> str:
    resp = client.get(url)
    content_type = resp.headers.get("Content-Type", "")
    head = resp.content[:200].lstrip().lower()

    if resp.status_code == 403 or b"access denied" in head:
        raise PortalError(
            f"HTTP {resp.status_code} from {resp.url}: blocked by the portal's CDN (Akamai)."
        )
    if resp.status_code != 200:
        raise PortalError(f"HTTP {resp.status_code} from {resp.url}.")
    if "text/html" in content_type or head.startswith(b"<"):
        raise PortalError(f"Expected CSV but got HTML from {resp.url}.")
    return _decode(resp.content)


def download_portal_csv() -> pd.DataFrame:
    """
    Download the portal CSV and return it with canonical column names and a
    parsed `_date` column. Raises PortalError if every attempt fails.
    """
    errors: list[str] = []
    text: str | None = None

    with httpx.Client(
        http2=True,
        headers=BROWSER_HEADERS,
        timeout=TIMEOUT_SECONDS,
        follow_redirects=True,
    ) as client:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            for url in CSV_URLS:
                try:
                    text = _fetch_text(client, url)
                    print(f"  Downloaded {len(text) / 1e6:.1f} MB from {url}")
                    break
                except (PortalError, httpx.HTTPError) as exc:
                    errors.append(f"attempt {attempt}: {exc}")
                    print(f"  WARNING: attempt {attempt}: {exc}")
            if text is not None:
                break
            if attempt < MAX_ATTEMPTS:
                time.sleep(BACKOFF_SECONDS[min(attempt - 1, len(BACKOFF_SECONDS) - 1)])

    if text is None:
        raise PortalError("Could not download the portal CSV:\n  " + "\n  ".join(errors))

    try:
        df = pd.read_csv(StringIO(text), sep=";", dtype=str)
    except Exception as exc:
        raise PortalError(f"Failed to parse CSV: {exc}") from exc

    rename = {}
    for col in df.columns:
        key = _strip_accents(col.strip()).lower()
        if key in CANONICAL_COLUMNS:
            rename[col] = CANONICAL_COLUMNS[key]
    df = df.rename(columns=rename)

    required = {"Estación", "Año", "Mes", "Día", "Periodo", "LAeq"}
    missing = required - set(df.columns)
    if missing:
        raise PortalError(f"CSV is missing columns {sorted(missing)}. Columns: {list(df.columns)}")

    df["_date"] = pd.to_datetime(
        {
            "year":  pd.to_numeric(df["Año"], errors="coerce"),
            "month": pd.to_numeric(df["Mes"], errors="coerce"),
            "day":   pd.to_numeric(df["Día"], errors="coerce"),
        },
        errors="coerce",
    ).dt.date
    df = df.dropna(subset=["_date"])
    if df.empty:
        raise PortalError("Could not parse any dates from the CSV.")
    return df


# ── Date selection ─────────────────────────────────────────────────────────────

def load_final(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=";", index_col=0)
    df.index = pd.to_datetime(df.index).strftime("%Y-%m-%d")
    df.columns = df.columns.astype(str)
    return df


def select_dates(
    final_dates: set[date],
    portal_dates: set[date],
    since: date | None = None,
    only: date | None = None,
) -> list[date]:
    """Return the sorted portal dates that should be appended to data/final/."""
    if only is not None:
        return [only] if only in portal_dates and only not in final_dates else []

    if since is None:
        last = max(final_dates)
        since = last - timedelta(days=LOOKBACK_DAYS)

    return sorted(d for d in portal_dates if d >= since and d not in final_dates)


# ── Cleaning ───────────────────────────────────────────────────────────────────

def clean_raw(raw: pd.DataFrame, target_date: date) -> dict[str, pd.Series]:
    """
    Transform one day of raw portal rows → {'daytime': Series, 'nighttime': Series}.

    Each Series is indexed by station_id (int) with float dB values.
    """
    df = raw.copy()

    # Station ID — keep only known valid stations, drop explicit exclusions
    df["Estación"] = pd.to_numeric(df["Estación"], errors="coerce").astype("Int64")
    df = df[df["Estación"].isin(VALID_STATIONS) & ~df["Estación"].isin(EXCLUDED_STATIONS)].copy()

    # Period type — only D (daytime) and N (nighttime); E and T are not used
    df["Periodo"] = df["Periodo"].str.strip().str.upper()
    df = df[df["Periodo"].isin({"D", "N"})].copy()

    # LAeq: comma decimal → float ("N/D" → NaN)
    df["LAeq"] = pd.to_numeric(
        df["LAeq"].astype(str).str.replace(",", ".", regex=False).str.strip(),
        errors="coerce",
    )
    df = df.dropna(subset=["Estación", "LAeq"])

    day_vals = {
        int(sid): float(grp["LAeq"].mean())
        for sid, grp in df[df["Periodo"] == "D"].groupby("Estación")
    }
    night_vals = {
        int(sid): float(grp["LAeq"].mean())
        for sid, grp in df[df["Periodo"] == "N"].groupby("Estación")
    }
    return {
        "daytime":   pd.Series(day_vals,   name=str(target_date), dtype=float),
        "nighttime": pd.Series(night_vals, name=str(target_date), dtype=float),
    }


# ── Seasonal imputation (mirrors 03_handle_missing.py) ────────────────────────

def impute_missing_stations(
    new_row: pd.Series,
    historical: pd.DataFrame,
    target_date: date,
    n_neighbors: int = 3,
    max_step: int = 12,
) -> pd.Series:
    """
    For any station missing in *new_row*, look for seasonal neighbors in
    *historical* at offsets of ±7, ±14, ±21, … days and average them.
    Falls back to the column median if no neighbors are found.

    Works in the pressure domain (mirrors 03_handle_missing.py).
    """
    historical_p = historical.apply(db_to_pressure)
    result = new_row.copy()

    for station in historical.columns:
        col_id = str(station)
        if col_id not in result.index or pd.isna(result[col_id]):
            neighbors: list[float] = []
            step = 1
            while len(neighbors) < n_neighbors and step <= max_step:
                for direction in [-1, 1]:
                    neighbor_date = target_date + timedelta(days=7 * step * direction)
                    neighbor_str = str(neighbor_date)
                    if neighbor_str in historical_p.index:
                        val = historical_p.loc[neighbor_str, station]
                        if not np.isnan(val):
                            neighbors.append(val)
                step += 1

            if neighbors:
                result[col_id] = float(
                    pressure_to_db(np.mean(neighbors[:n_neighbors]))
                )
            else:
                # Last resort: column median (in dB)
                result[col_id] = float(historical[station].median())

    return result


# ── Append to final CSVs ───────────────────────────────────────────────────────

def upsert_rows(
    rows_by_date: dict[date, pd.Series],
    csv_path: Path,
) -> list[tuple[str, int]]:
    """
    Add one row per date to *csv_path* (skipping dates already present),
    imputing missing stations from the history around each date, then write
    the file back sorted by date.

    Returns [(date_str, n_imputed_stations), …] for the rows actually added.
    """
    df = load_final(csv_path)
    added: list[tuple[str, int]] = []

    for target_date in sorted(rows_by_date):
        date_str = str(target_date)
        if date_str in df.index:
            continue

        period_data = rows_by_date[target_date]
        new_row = pd.Series(index=df.columns, dtype=float, name=date_str)
        for station_col in df.columns:
            sid = int(station_col)
            if sid in period_data.index:
                new_row[station_col] = period_data[sid]
        n_missing = int(new_row.isna().sum())

        # History around the target date (works for backfilled mid-history dates too)
        lo = str(target_date - timedelta(days=IMPUTE_WINDOW))
        hi = str(target_date + timedelta(days=IMPUTE_WINDOW))
        window = df[(df.index >= lo) & (df.index <= hi)]
        if n_missing:
            new_row = impute_missing_stations(new_row, window, target_date)

        df.loc[date_str] = new_row.round(1)
        added.append((date_str, n_missing))

    if added:
        df = df.sort_index()
        df.index.name = "FECHA"
        df.to_csv(csv_path, sep=";")
    return added


# ── Entry point ────────────────────────────────────────────────────────────────

def main(only: date | None = None, since: date | None = None) -> int:
    print("Downloading portal CSV …")
    try:
        portal = download_portal_csv()
    except PortalError as exc:
        print(f"ERROR: {exc}")
        return 1

    portal_dates = set(portal["_date"].unique())
    print(f"  Portal covers {min(portal_dates)} → {max(portal_dates)}")

    final_dates = {date.fromisoformat(d) for d in load_final(DAYTIME_F).index}
    final_dates &= {date.fromisoformat(d) for d in load_final(NIGHTTIME_F).index}
    print(f"  data/final/ ends at {max(final_dates)}")

    targets = select_dates(final_dates, portal_dates, since=since, only=only)
    if not targets:
        print("No new dates to ingest — data/final/ is up to date with the portal.")
        return 0
    print(f"Ingesting {len(targets)} date(s): {targets[0]} → {targets[-1]}")

    by_date = {d: grp for d, grp in portal[portal["_date"].isin(targets)].groupby("_date")}
    cleaned = {d: clean_raw(by_date[d], d) for d in targets}

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    for period, path in (("daytime", DAYTIME_F), ("nighttime", NIGHTTIME_F)):
        added = upsert_rows({d: c[period] for d, c in cleaned.items()}, path)
        imputed = [f"{d}({n})" for d, n in added if n]
        print(f"  {path.name}: +{len(added)} rows"
              + (f"; imputed stations: {', '.join(imputed)}" if imputed else ""))

    print("Done.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch new days from the Madrid noise portal.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--date", type=date.fromisoformat, default=None,
        help="Ingest a single ISO date (YYYY-MM-DD).",
    )
    group.add_argument(
        "--backfill-since", type=date.fromisoformat, default=None,
        help="Ingest every missing portal date from this ISO date onward.",
    )
    args = parser.parse_args()
    sys.exit(main(only=args.date, since=args.backfill_since))
