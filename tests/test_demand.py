from datetime import timedelta, timezone
from pathlib import Path

import pandas as pd

from ontario_market.ingestion.ieso_demand import (
    parse_demand_csv,
    validate_demand,
)


def create_test_file(tmp_path: Path) -> Path:

    rows = [
        "Date,Hour,Market Demand,Ontario Demand"
    ]

    for hour in range(1, 25):
        rows.append(
            f"2025-07-01,{hour},20000,18000"
        )

    path = tmp_path / "PUB_Demand_2025.csv"
    path.write_text("\n".join(rows))

    return path


def test_parse_24_hours(tmp_path):

    path = create_test_file(tmp_path)

    df = parse_demand_csv(
        path,
        source_year=2025,
    )

    assert len(df) == 24

    validate_demand(
        df,
        allow_partial_last_day=False,
    )


def test_hour_ending_24_rolls_to_next_day(tmp_path):

    path = create_test_file(tmp_path)

    df = parse_demand_csv(
        path,
        source_year=2025,
    )

    row = df.loc[
        df["hour_ending_est"] == 24
    ].iloc[0]

    expected = pd.Timestamp(
        "2025-07-02 05:00:00",
        tz="UTC",
    )

    assert row["interval_end_utc"] == expected


def test_hour_ending_1(tmp_path):

    path = create_test_file(tmp_path)

    df = parse_demand_csv(
        path,
        source_year=2025,
    )

    row = df.loc[
        df["hour_ending_est"] == 1
    ].iloc[0]

    expected = pd.Timestamp(
        "2025-07-01 06:00:00",
        tz="UTC",
    )

    assert row["interval_end_utc"] == expected

def test_known_2025_market_renewal_gap_passes(tmp_path):

    rows = [
        "Date,Hour,Market Demand,Ontario Demand"
    ]

    # HE1 intentionally missing
    for hour in range(2, 25):
        rows.append(
            f"2025-05-01,{hour},20000,18000"
        )

    path = tmp_path / "PUB_Demand_2025.csv"
    path.write_text("\n".join(rows))

    df = parse_demand_csv(
        path,
        source_year=2025,
    )

    assert len(df) == 23

    validate_demand(
        df,
        allow_partial_last_day=False,
    )