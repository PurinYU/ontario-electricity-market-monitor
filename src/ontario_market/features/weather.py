from __future__ import annotations

import pandas as pd


STATIONS = [
    "toronto",
    "london",
    "sudbury",
    "thunder_bay",
]


def add_weather_features(
    df: pd.DataFrame,
    balance_temperature_c: float = 18.0,
) -> pd.DataFrame:
    """
    Add regional aggregate and interpretable thermal features.

    NOTE:
    Weather in the current dataset consists of observed weather.
    These features are therefore suitable for retrospective EDA
    and an oracle-weather benchmark, but not yet a true
    operational day-ahead forecast.
    """

    result = df.copy()

    temperature_cols = [
        f"temperature_c_{station}"
        for station in STATIONS
    ]

    dewpoint_cols = [
        f"dewpoint_c_{station}"
        for station in STATIONS
    ]

    humidity_cols = [
        f"relative_humidity_pct_{station}"
        for station in STATIONS
    ]

    # ---------------------------------------------
    # Regional mean weather
    # ---------------------------------------------

    result[
        "temperature_on_mean_c"
    ] = (
        result[temperature_cols]
        .mean(
            axis=1,
            skipna=True,
        )
    )

    result[
        "dewpoint_on_mean_c"
    ] = (
        result[dewpoint_cols]
        .mean(
            axis=1,
            skipna=True,
        )
    )

    result[
        "humidity_on_mean_pct"
    ] = (
        result[humidity_cols]
        .mean(
            axis=1,
            skipna=True,
        )
    )

    # ---------------------------------------------
    # Spatial temperature spread
    # ---------------------------------------------

    result[
        "temperature_on_range_c"
    ] = (
        result[temperature_cols]
        .max(axis=1)
        -
        result[temperature_cols]
        .min(axis=1)
    )

    # ---------------------------------------------
    # Nonlinear thermal features
    # ---------------------------------------------

    temp = result[
        "temperature_on_mean_c"
    ]

    result[
        "temperature_on_sq"
    ] = temp ** 2

    result[
        "heating_degree_18c"
    ] = (
        balance_temperature_c
        - temp
    ).clip(lower=0)

    result[
        "cooling_degree_18c"
    ] = (
        temp
        - balance_temperature_c
    ).clip(lower=0)

    return result