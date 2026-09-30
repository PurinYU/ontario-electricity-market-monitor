from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


WEATHER_MODEL_VARIABLES = [
    "temperature_c",
    "dewpoint_c",
    "relative_humidity_pct",
    "wind_speed_kmh",
    "station_pressure_kpa",
]


def interpolate_short_gaps(
    series: pd.Series,
    max_gap: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """
    Linearly interpolate only internal missing runs whose
    complete gap length is <= max_gap.

    Longer gaps and edge gaps remain missing.

    Returns
    -------
    filled_series
        Series after permitted interpolation.

    imputed_flag
        Boolean flag identifying values actually imputed.
    """

    original = series.copy()

    missing = original.isna()

    # Identify consecutive missing/non-missing runs.
    run_id = missing.ne(
        missing.shift()
    ).cumsum()

    gap_lengths = (
        missing
        .groupby(run_id)
        .transform("sum")
    )

    # Candidate interpolation across all internal gaps.
    interpolated = original.interpolate(
        method="linear",
        limit_area="inside",
    )

    # Only permit missing runs up to max_gap hours.
    fill_mask = (
        missing
        & (gap_lengths <= max_gap)
        & interpolated.notna()
    )

    filled = original.copy()

    filled.loc[fill_mask] = (
        interpolated.loc[fill_mask]
    )

    imputed_flag = fill_mask.astype(bool)

    return filled, imputed_flag


def fill_short_weather_gaps(
    weather: pd.DataFrame,
    max_gap: int = 3,
) -> pd.DataFrame:
    """
    Fill short weather gaps independently within each station.

    Original missingness and actual imputation are both retained
    as traceability flags.
    """

    weather = (
        weather
        .copy()
        .sort_values(
            [
                "station_key",
                "timestamp_utc",
            ]
        )
        .reset_index(drop=True)
    )

    output_frames = []

    for station_key, station_df in weather.groupby(
        "station_key",
        sort=False,
    ):

        station_df = (
            station_df
            .copy()
            .sort_values("timestamp_utc")
            .reset_index(drop=True)
        )

        for variable in WEATHER_MODEL_VARIABLES:

            was_missing_col = (
                f"{variable}_was_missing"
            )

            was_imputed_col = (
                f"{variable}_was_imputed"
            )

            station_df[was_missing_col] = (
                station_df[variable].isna()
            )

            filled, imputed = (
                interpolate_short_gaps(
                    station_df[variable],
                    max_gap=max_gap,
                )
            )

            station_df[variable] = filled

            station_df[was_imputed_col] = (
                imputed
            )

        output_frames.append(
            station_df
        )

    result = pd.concat(
        output_frames,
        ignore_index=True,
    )

    result = (
        result
        .sort_values(
            [
                "timestamp_utc",
                "station_key",
            ]
        )
        .reset_index(drop=True)
    )

    return result


def build_weather_wide(
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert long station-level weather observations into
    one row per UTC hour with station-specific features.
    """

    value_columns = []

    for variable in WEATHER_MODEL_VARIABLES:

        value_columns.extend(
            [
                variable,
                f"{variable}_was_missing",
                f"{variable}_was_imputed",
            ]
        )

    wide = weather.pivot(
        index="timestamp_utc",
        columns="station_key",
        values=value_columns,
    )

    # Flatten pandas MultiIndex columns:
    # (temperature_c, toronto)
    # -> temperature_c_toronto
    wide.columns = [
        f"{variable}_{station}"
        for variable, station
        in wide.columns
    ]

    wide = (
        wide
        .reset_index()
        .sort_values("timestamp_utc")
        .reset_index(drop=True)
    )

    return wide


def join_demand_weather(
    demand: pd.DataFrame,
    weather_wide: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join ECCC weather at the start of each IESO hourly
    demand interval.

    Example:
        ECCC 00:00 EST
        -> IESO HE1 interval 00:00–01:00 EST
    """

    merged = demand.merge(
        weather_wide,
        left_on="interval_start_utc",
        right_on="timestamp_utc",
        how="left",
        validate="one_to_one",
    )

    return merged


def validate_merged_dataset(
    merged: pd.DataFrame,
    demand: pd.DataFrame,
) -> None:
    """Validate the demand-weather merge."""

    if len(merged) != len(demand):
        raise ValueError(
            "Merge changed the number of demand rows: "
            f"demand={len(demand):,}, "
            f"merged={len(merged):,}"
        )

    if (
        merged["interval_end_utc"]
        .duplicated()
        .any()
    ):
        raise ValueError(
            "Merged dataset contains duplicate "
            "demand timestamps."
        )

    if merged["timestamp_utc"].isna().any():

        missing = (
            merged["timestamp_utc"]
            .isna()
            .sum()
        )

        raise ValueError(
            f"{missing} demand rows did not match "
            "a weather timestamp."
        )


def build_demand_weather_dataset(
    demand_path: Path = Path(
        "data/interim/demand_hourly.parquet"
    ),
    weather_path: Path = Path(
        "data/interim/weather_hourly.parquet"
    ),
    output_path: Path = Path(
        "data/processed/demand_weather_hourly.parquet"
    ),
    max_gap: int = 3,
) -> pd.DataFrame:
    """
    Build the merged hourly demand-weather dataset.
    """

    print("Loading demand data...")

    demand = pd.read_parquet(
        demand_path
    )

    print(
        f"Demand rows: {len(demand):,}"
    )

    print("Loading weather data...")

    weather = pd.read_parquet(
        weather_path
    )

    print(
        f"Weather rows: {len(weather):,}"
    )

    # ---------------------------------------------
    # Weather gap treatment
    # ---------------------------------------------

    print()
    print(
        f"Interpolating weather gaps "
        f"up to {max_gap} hours..."
    )

    weather_clean = (
        fill_short_weather_gaps(
            weather,
            max_gap=max_gap,
        )
    )

    # ---------------------------------------------
    # Wide station features
    # ---------------------------------------------

    print(
        "Building station-level wide features..."
    )

    weather_wide = (
        build_weather_wide(
            weather_clean
        )
    )

    print(
        f"Weather-wide rows: "
        f"{len(weather_wide):,}"
    )

    # ---------------------------------------------
    # Demand-weather merge
    # ---------------------------------------------

    print(
        "Joining weather to IESO demand..."
    )

    merged = join_demand_weather(
        demand,
        weather_wide,
    )

    validate_merged_dataset(
        merged,
        demand,
    )

    # ---------------------------------------------
    # Output
    # ---------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    merged.to_parquet(
        output_path,
        index=False,
    )

    # ---------------------------------------------
    # Summary
    # ---------------------------------------------

    weather_feature_columns = [
        col
        for col in merged.columns
        if col.startswith(
            (
                "temperature_c_",
                "dewpoint_c_",
                "relative_humidity_pct_",
                "wind_speed_kmh_",
                "station_pressure_kpa_",
            )
        )
        and not col.endswith(
            (
                "_was_missing",
                "_was_imputed",
            )
        )
    ]

    remaining_missing = (
        merged[
            weather_feature_columns
        ]
        .isna()
        .sum()
        .sum()
    )

    print()
    print(
        "Demand-weather dataset built successfully"
    )
    print(
        "-----------------------------------------"
    )
    print(
        f"Rows: {len(merged):,}"
    )
    print(
        f"Columns: {len(merged.columns):,}"
    )
    print(
        f"Start: "
        f"{merged['interval_start_utc'].min()}"
    )
    print(
        f"End:   "
        f"{merged['interval_end_utc'].max()}"
    )
    print(
        f"Remaining missing weather cells: "
        f"{remaining_missing:,}"
    )
    print(
        f"Output: {output_path}"
    )

    return merged


def main() -> None:

    build_demand_weather_dataset(
        max_gap=3
    )


if __name__ == "__main__":
    main()