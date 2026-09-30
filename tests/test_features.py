import numpy as np
import pandas as pd

from ontario_market.features.calendar import (
    add_calendar_features,
)
from ontario_market.features.demand import (
    add_demand_lag_features,
)
from ontario_market.features.splits import (
    add_data_split,
)


def make_hourly_demand(
    periods=300,
):
    timestamps = pd.date_range(
        "2025-01-01 01:00:00",
        periods=periods,
        freq="h",
        tz="UTC",
    )

    df = pd.DataFrame({
        "interval_end_utc": timestamps,
        "ontario_demand_mw": np.arange(
            periods,
            dtype=float,
        ),
    })

    return df


def test_exact_24h_lag():

    df = make_hourly_demand()

    result = add_demand_lag_features(
        df
    )

    # Target row 100 should use row 76
    # because 100 - 24 = 76.
    assert (
        result.loc[
            100,
            "demand_lag_24h"
        ]
        == 76.0
    )


def test_timestamp_safe_lag_with_gap():

    df = make_hourly_demand()

    # Remove one actual clock hour.
    missing_timestamp = (
        df.loc[
            100,
            "interval_end_utc"
        ]
    )

    df = df[
        df["interval_end_utc"]
        != missing_timestamp
    ].copy()

    result = add_demand_lag_features(
        df
    )

    # Exactly 24 hours after the missing timestamp.
    target_timestamp = (
        missing_timestamp
        + pd.Timedelta(hours=24)
    )

    value = result.loc[
        result["interval_end_utc"]
        == target_timestamp,
        "demand_lag_24h",
    ].iloc[0]

    # The exact t-24h observation is absent,
    # so the feature must remain missing.
    assert pd.isna(value)


def test_gap_does_not_shift_next_hour():

    df = make_hourly_demand()

    missing_timestamp = (
        df.loc[
            100,
            "interval_end_utc"
        ]
    )

    df = df[
        df["interval_end_utc"]
        != missing_timestamp
    ].copy()

    result = add_demand_lag_features(
        df
    )

    # One hour after the affected target,
    # the t-24h source exists again.
    target_timestamp = (
        missing_timestamp
        + pd.Timedelta(hours=25)
    )

    source_timestamp = (
        target_timestamp
        - pd.Timedelta(hours=24)
    )

    expected = df.loc[
        df["interval_end_utc"]
        == source_timestamp,
        "ontario_demand_mw",
    ].iloc[0]

    actual = result.loc[
        result["interval_end_utc"]
        == target_timestamp,
        "demand_lag_24h",
    ].iloc[0]

    assert actual == expected


def test_rolling_24h_uses_only_safe_history():

    df = make_hourly_demand()

    result = add_demand_lag_features(
        df
    )

    target_row = 100

    # At target t=100:
    #
    # rolling 24h window uses
    # original demand rows 53 through 76
    #
    # i.e. t-47h through t-24h.
    expected = np.mean(
        np.arange(
            53,
            77,
            dtype=float,
        )
    )

    actual = result.loc[
        target_row,
        "demand_roll_mean_24h",
    ]

    assert np.isclose(
        actual,
        expected,
    )


def test_no_unsafe_short_demand_lags():

    df = make_hourly_demand()

    result = add_demand_lag_features(
        df
    )

    forbidden = {
        "demand_lag_1h",
        "demand_lag_2h",
        "demand_lag_3h",
        "demand_lag_6h",
        "demand_lag_12h",
    }

    assert not forbidden.intersection(
        result.columns
    )


def test_calendar_hour_encoding():

    df = pd.DataFrame({
        "market_date": pd.to_datetime(
            [
                "2025-01-01",
                "2025-01-01",
            ]
        ),
        "hour_ending_est": [
            1,
            7,
        ],
    })

    result = add_calendar_features(
        df
    )

    # HE1 corresponds to zero angle.
    assert np.isclose(
        result.loc[0, "hour_sin"],
        0.0,
    )

    assert np.isclose(
        result.loc[0, "hour_cos"],
        1.0,
    )


def test_chronological_splits():

    df = pd.DataFrame({
        "market_date": pd.to_datetime(
            [
                "2023-12-31",
                "2024-01-01",
                "2025-01-01",
                "2026-01-01",
            ]
        )
    })

    result = add_data_split(
        df
    )

    assert result["split"].tolist() == [
        "train",
        "validation",
        "test",
        "live",
    ]