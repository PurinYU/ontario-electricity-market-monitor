from __future__ import annotations

import argparse
import calendar
import time
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = (
    "https://climate.weather.gc.ca/"
    "climate_data/bulk_data_e.html"
)

# All four MVP stations are represented in Eastern Standard Time.
# ECCC Date/Time (LST) is Local Standard Time, not daylight time.
EST = timezone(timedelta(hours=-5))

REQUEST_PAUSE_SECONDS = 0.20


EXPECTED_COLUMNS = {
    "Station Name",
    "Climate ID",
    "Date/Time (LST)",
    "Temp (°C)",
    "Dew Point Temp (°C)",
    "Rel Hum (%)",
    "Precip. Amount (mm)",
    "Wind Spd (km/h)",
    "Stn Press (kPa)",
}


WEATHER_COLUMN_MAP = {
    "Temp (°C)": "temperature_c",
    "Dew Point Temp (°C)": "dewpoint_c",
    "Rel Hum (%)": "relative_humidity_pct",
    "Precip. Amount (mm)": "precip_mm",
    "Wind Spd (km/h)": "wind_speed_kmh",
    "Stn Press (kPa)": "station_pressure_kpa",
}


def load_weather_config(
    config_path: Path = Path("config/data_sources.yaml"),
) -> dict:
    """Load observed-weather configuration."""

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        config = yaml.safe_load(f)

    return config["weather"]["observed"]


def create_session() -> requests.Session:
    """Create HTTP session with retry handling."""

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


def build_weather_url(
    station_id: int,
    year: int,
    month: int,
) -> str:
    """Create ECCC hourly bulk-download URL."""

    return (
        f"{BASE_URL}"
        f"?format=csv"
        f"&stationID={station_id}"
        f"&Year={year}"
        f"&Month={month}"
        f"&Day=1"
        f"&timeframe=1"
        f"&submit=Download+Data"
    )


def download_month(
    station_key: str,
    station_id: int,
    year: int,
    month: int,
    raw_dir: Path,
    overwrite: bool = False,
) -> Path:
    """Download one station-month ECCC hourly file."""

    station_dir = raw_dir / station_key
    station_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        station_dir
        / f"{station_key}_{year}_{month:02d}.csv"
    )

    if output_path.exists() and not overwrite:
        print(f"[skip] {output_path}")
        return output_path

    url = build_weather_url(
        station_id=station_id,
        year=year,
        month=month,
    )

    print(
        f"[download] {station_key} "
        f"{year}-{month:02d}"
    )

    session = create_session()

    response = session.get(
        url,
        timeout=45,
    )

    response.raise_for_status()

    # Fail if ECCC returns an unexpected HTML page.
    content_type = (
        response.headers
        .get("Content-Type", "")
        .lower()
    )

    text_preview = response.text[:200].lower()

    if (
        "text/html" in content_type
        and "<html" in text_preview
    ):
        raise ValueError(
            f"ECCC returned HTML instead of CSV for "
            f"{station_key} {year}-{month:02d}"
        )

    output_path.write_bytes(response.content)

    print(
        f"[saved] {output_path} "
        f"({len(response.content):,} bytes)"
    )

    time.sleep(REQUEST_PAUSE_SECONDS)

    return output_path


def parse_weather_csv(
    path: Path,
    station_key: str,
    station_id: int,
    region: str,
    source_year: int,
    source_month: int,
) -> pd.DataFrame:
    """Parse and normalize one ECCC station-month file."""

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    )

    df = pd.read_csv(
        StringIO(text)
    )

    missing_columns = (
        EXPECTED_COLUMNS.difference(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{path.name}: missing expected columns "
            f"{sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(
            f"{path.name}: downloaded file is empty."
        )

    result = df[
        [
            "Station Name",
            "Climate ID",
            "Date/Time (LST)",
            *WEATHER_COLUMN_MAP.keys(),
        ]
    ].copy()

    result = result.rename(
        columns=WEATHER_COLUMN_MAP
    )

    # ---------------------------------------------
    # Timestamp normalization
    # ---------------------------------------------

    result["timestamp_lst"] = pd.to_datetime(
        result["Date/Time (LST)"],
        errors="coerce",
    )

    if result["timestamp_lst"].isna().any():
        bad = result["timestamp_lst"].isna().sum()

        raise ValueError(
            f"{path.name}: {bad} timestamps "
            "could not be parsed."
        )

    # ECCC LST = Local Standard Time.
    # For these Ontario MVP stations we use fixed EST UTC-5.
    result["timestamp_utc"] = (
        result["timestamp_lst"]
        .dt.tz_localize(EST)
        .dt.tz_convert("UTC")
    )

    # ---------------------------------------------
    # Numeric weather variables
    # ---------------------------------------------

    numeric_columns = list(
        WEATHER_COLUMN_MAP.values()
    )

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    # ---------------------------------------------
    # Metadata
    # ---------------------------------------------

    result["station_key"] = station_key
    result["station_id"] = station_id
    result["region"] = region

    result["station_name"] = (
        result["Station Name"]
        .astype(str)
        .str.strip()
    )

    result["climate_id"] = (
        result["Climate ID"]
        .astype(str)
        .str.strip()
    )

    result["source_year"] = source_year
    result["source_month"] = source_month
    result["source_file"] = path.name

    result = result[
        [
            "timestamp_lst",
            "timestamp_utc",
            "station_key",
            "station_id",
            "station_name",
            "climate_id",
            "region",
            "temperature_c",
            "dewpoint_c",
            "relative_humidity_pct",
            "precip_mm",
            "wind_speed_kmh",
            "station_pressure_kpa",
            "source_year",
            "source_month",
            "source_file",
        ]
    ]

    return result


def remove_future_rows(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Remove future hourly placeholders that may appear
    in ECCC's current-month bulk file.
    """

    current_hour_utc = (
        pd.Timestamp.now(tz="UTC")
        .floor("h")
    )

    future_mask = (
        df["timestamp_utc"] > current_hour_utc
    )

    future_count = future_mask.sum()

    if future_count:
        print(
            f"[future placeholders] "
            f"removing {future_count} future hourly rows"
        )

    return (
        df.loc[~future_mask]
        .copy()
        .reset_index(drop=True)
    )

def validate_station_month(
    df: pd.DataFrame,
    year: int,
    month: int,
    allow_partial: bool = False,
) -> None:
    """Validate timestamp structure for one station-month."""

    if df.empty:
        raise ValueError(
            f"{year}-{month:02d}: empty dataframe."
        )

    duplicate_count = (
        df["timestamp_utc"]
        .duplicated()
        .sum()
    )

    if duplicate_count:
        raise ValueError(
            f"{year}-{month:02d}: "
            f"{duplicate_count} duplicate timestamps."
        )

    expected_hours = (
        calendar.monthrange(year, month)[1]
        * 24
    )

    observed_hours = len(df)

    if observed_hours != expected_hours:

        if (
            allow_partial
            and observed_hours < expected_hours
        ):
            print(
                f"[partial month] "
                f"{year}-{month:02d}: "
                f"{observed_hours}/{expected_hours} "
                "hourly rows currently available."
            )

        else:
            raise ValueError(
                f"{year}-{month:02d}: expected "
                f"{expected_hours} rows but found "
                f"{observed_hours}."
            )


def iter_year_months(
    start_year: int,
    end_year: int,
):
    """
    Yield months through the current EST month.

    Future months in the current year are skipped.
    """

    now_est = datetime.now(EST)

    for year in range(
        start_year,
        end_year + 1,
    ):

        final_month = 12

        if year == now_est.year:
            final_month = now_est.month

        if year > now_est.year:
            break

        for month in range(
            1,
            final_month + 1,
        ):
            yield year, month


def build_weather_dataset(
    config_path: Path = Path(
        "config/data_sources.yaml"
    ),
    output_path: Path = Path(
        "data/interim/weather_hourly.parquet"
    ),
    refresh_current: bool = False,
) -> pd.DataFrame:
    """Download, parse and combine configured stations."""

    config = load_weather_config(
        config_path
    )

    start_year = int(
        config["start_year"]
    )

    end_year = int(
        config["end_year"]
    )

    raw_dir = Path(
        config["raw_path"]
    )

    stations = config["stations"]

    now_est = datetime.now(EST)

    frames = []

    for station_key, metadata in stations.items():

        station_id = int(
            metadata["station_id"]
        )

        region = metadata["region"]

        print()
        print(
            f"=== {station_key} "
            f"(stationID={station_id}) ==="
        )

        for year, month in iter_year_months(
            start_year,
            end_year,
        ):

            is_current_month = (
                year == now_est.year
                and month == now_est.month
            )

            path = download_month(
                station_key=station_key,
                station_id=station_id,
                year=year,
                month=month,
                raw_dir=raw_dir,
                overwrite=(
                    refresh_current
                    and is_current_month
                ),
            )

            frame = parse_weather_csv(
                path=path,
                station_key=station_key,
                station_id=station_id,
                region=region,
                source_year=year,
                source_month=month,
            )

            if is_current_month:
                frame = remove_future_rows(frame)

            validate_station_month(
                frame,
                year=year,
                month=month,
                allow_partial=is_current_month,
            )

            
            frames.append(frame)

    weather = pd.concat(
        frames,
        ignore_index=True,
    )

    weather = weather.sort_values(
        [
            "timestamp_utc",
            "station_key",
        ]
    ).reset_index(drop=True)

    # One row per station per UTC hour.
    duplicates = weather.duplicated(
        subset=[
            "station_key",
            "timestamp_utc",
        ]
    )

    if duplicates.any():
        raise ValueError(
            "Combined weather dataset contains "
            f"{duplicates.sum()} duplicate "
            "station-hour records."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    weather.to_parquet(
        output_path,
        index=False,
    )

    print()
    print(
        "Weather dataset built successfully"
    )
    print(
        "----------------------------------"
    )
    print(
        f"Rows: {len(weather):,}"
    )
    print(
        f"Stations: "
        f"{weather['station_key'].nunique()}"
    )
    print(
        f"Start: "
        f"{weather['timestamp_utc'].min()}"
    )
    print(
        f"End:   "
        f"{weather['timestamp_utc'].max()}"
    )
    print(
        f"Output: {output_path}"
    )

    return weather


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--refresh-current",
        action="store_true",
        help=(
            "Re-download the current month "
            "for all configured stations."
        ),
    )

    args = parser.parse_args()

    build_weather_dataset(
        refresh_current=args.refresh_current
    )


if __name__ == "__main__":
    main()