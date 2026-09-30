from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://reports-public.ieso.ca/public/Demand"

# IESO market time is Eastern Standard Time year-round.
EST = timezone(timedelta(hours=-5))

EXPECTED_COLUMNS = {
    "Date",
    "Hour",
    "Market Demand",
    "Ontario Demand",
}

KNOWN_INCOMPLETE_DAYS = {
    pd.Timestamp("2025-05-01"): {
        "missing_hour_endings": {1},
        "reason": (
            "Known source-data gap coinciding with the "
            "IESO Market Renewal transition."
        ),
    }
}

def create_session() -> requests.Session:
    """Create a requests session with retry logic."""
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )

    adapter = HTTPAdapter(max_retries=retry)

    session = requests.Session()
    session.mount("https://", adapter)

    session.headers.update(
        {
            "User-Agent": (
                "ontario-electricity-market-monitor/"
                "1.0 (research portfolio project)"
            )
        }
    )

    return session


def demand_url(year: int) -> str:
    """Return the stable annual IESO demand file URL."""
    return f"{BASE_URL}/PUB_Demand_{year}.csv"


def sha256_file(path: Path) -> str:
    """Calculate SHA256 checksum for reproducibility."""
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def download_year(
    year: int,
    raw_dir: Path,
    overwrite: bool = False,
) -> Path:
    """
    Download one annual IESO Hourly Demand report.

    Existing files are preserved unless overwrite=True.
    """

    raw_dir.mkdir(parents=True, exist_ok=True)

    output_path = raw_dir / f"PUB_Demand_{year}.csv"

    if output_path.exists() and not overwrite:
        print(f"[skip] {output_path}")
        return output_path

    url = demand_url(year)

    print(f"[download] {url}")

    session = create_session()

    response = session.get(url, timeout=30)
    response.raise_for_status()

    output_path.write_bytes(response.content)

    print(
        f"[saved] {output_path} "
        f"({len(response.content):,} bytes)"
    )

    return output_path


def find_header_row(text: str) -> int:
    """
    Find the CSV header dynamically.

    This makes the parser robust if IESO inserts metadata
    lines before the actual table.
    """

    for row_number, line in enumerate(text.splitlines()[:30]):

        columns = {
            col.strip().strip('"')
            for col in line.split(",")
        }

        if EXPECTED_COLUMNS.issubset(columns):
            return row_number

    raise ValueError(
        "Could not find expected IESO demand header. "
        f"Expected columns: {EXPECTED_COLUMNS}"
    )


def parse_demand_csv(
    path: Path,
    source_year: int,
) -> pd.DataFrame:
    """Parse and normalize a raw annual IESO demand file."""

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )

    header_row = find_header_row(text)

    df = pd.read_csv(
        StringIO(text),
        skiprows=header_row,
    )

    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    missing = EXPECTED_COLUMNS.difference(df.columns)

    if missing:
        raise ValueError(
            f"{path.name}: missing columns {missing}"
        )

    df = df[
        [
            "Date",
            "Hour",
            "Ontario Demand",
            "Market Demand",
        ]
    ].copy()

    df = df.dropna(how="all")

    df["market_date"] = pd.to_datetime(
        df["Date"],
        errors="coerce",
    ).dt.normalize()

    df["hour_ending_est"] = pd.to_numeric(
        df["Hour"],
        errors="coerce",
    )

    df["ontario_demand_mw"] = pd.to_numeric(
        df["Ontario Demand"],
        errors="coerce",
    )

    df["market_demand_mw"] = pd.to_numeric(
        df["Market Demand"],
        errors="coerce",
    )

    # Fail early if parsing produced invalid records.
    required = [
        "market_date",
        "hour_ending_est",
        "ontario_demand_mw",
        "market_demand_mw",
    ]

    bad_rows = df[required].isna().any(axis=1)

    if bad_rows.any():
        raise ValueError(
            f"{path.name}: "
            f"{bad_rows.sum()} rows could not be parsed."
        )

    df["hour_ending_est"] = (
        df["hour_ending_est"].astype("int16")
    )

    invalid_hours = ~df["hour_ending_est"].between(1, 24)

    if invalid_hours.any():
        raise ValueError(
            f"{path.name}: Hour must be between 1 and 24."
        )


    # --------------------------------------------------
    # IESO Hour Ending convention
    #
    # Example:
    # 2025-01-01 HE 1
    # represents the interval ending at
    # 2025-01-01 01:00 EST.
    #
    # HE 24 ends at midnight of the following date.
    # --------------------------------------------------

    interval_end_est = (
        df["market_date"]
        + pd.to_timedelta(
            df["hour_ending_est"],
            unit="h",
        )
    )

    interval_end_est = (
        interval_end_est
        .dt.tz_localize(EST)
    )

    df["interval_end_utc"] = (
        interval_end_est
        .dt.tz_convert("UTC")
    )

    df["interval_start_utc"] = (
        df["interval_end_utc"]
        - pd.Timedelta(hours=1)
    )

    df["source_year"] = source_year
    df["source_file"] = path.name

    result = df[
        [
            "market_date",
            "hour_ending_est",
            "interval_start_utc",
            "interval_end_utc",
            "ontario_demand_mw",
            "market_demand_mw",
            "source_year",
            "source_file",
        ]
    ].copy()

    return result


def validate_demand(
    df: pd.DataFrame,
    allow_partial_last_day: bool = True,
) -> None:
    """Run structural validation checks."""

    if df.empty:
        raise ValueError("Demand dataset is empty.")

    # Primary key must be unique.
    duplicates = df["interval_end_utc"].duplicated()

    if duplicates.any():
        raise ValueError(
            f"Found {duplicates.sum()} duplicated hourly timestamps."
        )

    if (
        df["ontario_demand_mw"].isna().any()
        or df["market_demand_mw"].isna().any()
    ):
        raise ValueError("Demand contains missing values.")

    if (
        (df["ontario_demand_mw"] <= 0).any()
        or (df["market_demand_mw"] <= 0).any()
    ):
        raise ValueError("Demand contains non-positive values.")

    # IESO EST market clock should normally contain
    # exactly 24 hour-ending records per market date.
    daily_counts = (
        df.groupby("market_date")
        .size()
        .sort_index()
    )

    bad_days = daily_counts[daily_counts != 24]

    unexpected_days = {}

    last_date = daily_counts.index.max()

    for date, count in bad_days.items():

        # ---------------------------------------------
        # Known historical source exceptions
        # ---------------------------------------------
        known_exception = KNOWN_INCOMPLETE_DAYS.get(date)

        if known_exception is not None:

            day_rows = df.loc[
                df["market_date"] == date,
                "hour_ending_est",
            ]

            observed_hours = set(day_rows.tolist())
            expected_hours = set(range(1, 25))

            missing_hours = expected_hours - observed_hours

            expected_missing = known_exception[
                "missing_hour_endings"
            ]

            if missing_hours == expected_missing:
                print(
                    f"[known gap] {date.date()}: "
                    f"missing HE {sorted(missing_hours)} — "
                    f"{known_exception['reason']}"
                )
                continue

        # ---------------------------------------------
        # Current/live file may contain a partial day
        # ---------------------------------------------
        if (
            allow_partial_last_day
            and date == last_date
            and count < 24
        ):
            print(
                f"[partial day] {date.date()}: "
                f"{count}/24 hourly records currently available."
            )
            continue

        # ---------------------------------------------
        # Any other incomplete day is unexpected
        # ---------------------------------------------
        unexpected_days[date] = count

    if unexpected_days:
        raise ValueError(
            "Unexpected number of hourly records:\n"
            + "\n".join(
                f"{date.date()}: {count}"
                for date, count in unexpected_days.items()
            )
        )

    if not df["interval_end_utc"].is_monotonic_increasing:
        raise ValueError(
            "interval_end_utc is not sorted."
        )


def build_demand_dataset(
    start_year: int = 2018,
    end_year: int = 2026,
    raw_dir: Path = Path("data/raw/ieso/demand"),
    output_path: Path = Path(
        "data/interim/demand_hourly.parquet"
    ),
    overwrite_current: bool = False,
) -> pd.DataFrame:
    """Download, normalize, validate and combine annual files."""

    frames = []

    for year in range(start_year, end_year + 1):

        path = download_year(
            year=year,
            raw_dir=raw_dir,
            overwrite=(
                overwrite_current
                and year == end_year
            ),
        )

        frame = parse_demand_csv(
            path=path,
            source_year=year,
        )

        frames.append(frame)

    demand = pd.concat(
        frames,
        ignore_index=True,
    )

    demand = demand.sort_values(
        "interval_end_utc"
    ).reset_index(drop=True)

    validate_demand(
        demand,
        allow_partial_last_day=True,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    demand.to_parquet(
        output_path,
        index=False,
    )

    print()
    print("Demand dataset built successfully")
    print("---------------------------------")
    print(f"Rows: {len(demand):,}")
    print(
        f"Start: {demand['interval_start_utc'].min()}"
    )
    print(
        f"End:   {demand['interval_end_utc'].max()}"
    )
    print(
        f"Ontario demand range: "
        f"{demand['ontario_demand_mw'].min():,.0f}–"
        f"{demand['ontario_demand_mw'].max():,.0f} MW"
    )
    print(f"Output: {output_path}")

    return demand


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start-year",
        type=int,
        default=2018,
    )

    parser.add_argument(
        "--end-year",
        type=int,
        default=2026,
    )

    parser.add_argument(
        "--refresh-current",
        action="store_true",
    )

    args = parser.parse_args()

    build_demand_dataset(
        start_year=args.start_year,
        end_year=args.end_year,
        overwrite_current=args.refresh_current,
    )


if __name__ == "__main__":
    main()