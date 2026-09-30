from pathlib import Path

import pandas as pd

from ontario_market.ingestion.weather import (
    parse_weather_csv,
    remove_future_rows,
    validate_station_month,
)


def create_weather_file(
    tmp_path: Path,
    year: int = 2018,
    month: int = 1,
) -> Path:

    timestamps = pd.date_range(
        f"{year}-{month:02d}-01 00:00",
        periods=24,
        freq="h",
    )

    df = pd.DataFrame({
        "Station Name": ["TEST STATION"] * 24,
        "Climate ID": ["1234567"] * 24,
        "Date/Time (LST)": timestamps.strftime(
            "%Y-%m-%d %H:%M"
        ),
        "Temp (°C)": range(24),
        "Dew Point Temp (°C)": range(24),
        "Rel Hum (%)": [70] * 24,
        "Precip. Amount (mm)": [0.0] * 24,
        "Wind Spd (km/h)": [10] * 24,
        "Stn Press (kPa)": [100.0] * 24,
    })

    path = tmp_path / "weather.csv"

    df.to_csv(
        path,
        index=False,
    )

    return path


def test_parse_weather_csv(tmp_path):

    path = create_weather_file(tmp_path)

    df = parse_weather_csv(
        path=path,
        station_key="test",
        station_id=999,
        region="Test Region",
        source_year=2018,
        source_month=1,
    )

    assert len(df) == 24

    assert df["station_key"].eq("test").all()

    assert df["station_id"].eq(999).all()

    assert df["region"].eq("Test Region").all()


def test_lst_to_utc_conversion(tmp_path):

    path = create_weather_file(tmp_path)

    df = parse_weather_csv(
        path=path,
        station_key="test",
        station_id=999,
        region="Test Region",
        source_year=2018,
        source_month=1,
    )

    first = df.iloc[0]

    expected = pd.Timestamp(
        "2018-01-01 05:00:00",
        tz="UTC",
    )

    assert first["timestamp_utc"] == expected


def test_numeric_weather_fields(tmp_path):

    path = create_weather_file(tmp_path)

    df = parse_weather_csv(
        path=path,
        station_key="test",
        station_id=999,
        region="Test Region",
        source_year=2018,
        source_month=1,
    )

    assert df["temperature_c"].iloc[5] == 5

    assert df["relative_humidity_pct"].iloc[0] == 70

    assert df["station_pressure_kpa"].iloc[0] == 100.0


def test_remove_future_rows():

    now = pd.Timestamp.now(
        tz="UTC"
    ).floor("h")

    df = pd.DataFrame({
        "timestamp_utc": [
            now - pd.Timedelta(hours=1),
            now,
            now + pd.Timedelta(hours=1),
            now + pd.Timedelta(hours=2),
        ]
    })

    result = remove_future_rows(df)

    assert len(result) == 2

    assert (
        result["timestamp_utc"] <= now
    ).all()

def test_validate_complete_month():

    timestamps = pd.date_range(
        "2018-01-01 05:00:00",
        periods=744,
        freq="h",
        tz="UTC",
    )

    df = pd.DataFrame({
        "timestamp_utc": timestamps,
    })

    validate_station_month(
        df=df,
        year=2018,
        month=1,
        allow_partial=False,
    )

def test_validate_leap_year_february():

    timestamps = pd.date_range(
        "2020-02-01 05:00:00",
        periods=696,
        freq="h",
        tz="UTC",
    )

    df = pd.DataFrame({
        "timestamp_utc": timestamps,
    })

    validate_station_month(
        df=df,
        year=2020,
        month=2,
        allow_partial=False,
    )