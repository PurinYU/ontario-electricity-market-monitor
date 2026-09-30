from __future__ import annotations

from pathlib import Path

import pandas as pd

from ontario_market.features.calendar import (
    add_calendar_features,
)

from ontario_market.features.demand import (
    add_demand_lag_features,
)

from ontario_market.features.weather import (
    add_weather_features,
)

from ontario_market.features.splits import (
    add_data_split,
)


INPUT_PATH = Path(
    "data/processed/demand_weather_hourly.parquet"
)

OUTPUT_PATH = Path(
    "data/processed/demand_model_dataset.parquet"
)


def validate_feature_table(
    df: pd.DataFrame,
) -> None:

    if df.empty:
        raise ValueError(
            "Feature table is empty."
        )

    duplicates = (
        df["interval_end_utc"]
        .duplicated()
        .sum()
    )

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate target timestamps."
        )

    if df[
        "ontario_demand_mw"
    ].isna().any():
        raise ValueError(
            "Target contains missing values."
        )

    # Explicit leakage guard:
    forbidden_features = {
        "demand_lag_1h",
        "demand_lag_2h",
        "demand_lag_3h",
        "demand_lag_6h",
        "demand_lag_12h",
    }

    present_forbidden = (
        forbidden_features
        .intersection(df.columns)
    )

    if present_forbidden:
        raise ValueError(
            "Unsafe features detected for "
            "24-hour-ahead forecasting: "
            f"{sorted(present_forbidden)}"
        )


def build_model_table() -> pd.DataFrame:

    print(
        "Loading merged demand-weather dataset..."
    )

    df = pd.read_parquet(
        INPUT_PATH
    )

    print(
        f"Input rows: {len(df):,}"
    )

    # ---------------------------------------------
    # Feature engineering
    # ---------------------------------------------

    print(
        "Adding calendar features..."
    )

    df = add_calendar_features(
        df
    )

    print(
        "Adding weather features..."
    )

    df = add_weather_features(
        df
    )

    print(
        "Adding leakage-safe demand history..."
    )

    df = add_demand_lag_features(
        df
    )

    print(
        "Assigning chronological splits..."
    )

    df = add_data_split(
        df
    )

    # ---------------------------------------------
    # Validation
    # ---------------------------------------------

    validate_feature_table(
        df
    )

    # ---------------------------------------------
    # Save
    # ---------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print(
        "Demand model dataset built successfully"
    )
    print(
        "---------------------------------------"
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns):,}"
    )

    print()
    print(
        "Split counts:"
    )

    print(
        df["split"]
        .value_counts()
        .to_string()
    )

    print()
    print(
        "Feature missingness after lag construction:"
    )

    lag_columns = [
        col
        for col in df.columns
        if col.startswith(
            "demand_lag_"
        )
        or col.startswith(
            "demand_roll_"
        )
    ]

    print(
        df[lag_columns]
        .isna()
        .sum()
        .to_string()
    )

    print()
    print(
        f"Output: {OUTPUT_PATH}"
    )

    return df


def main() -> None:

    build_model_table()


if __name__ == "__main__":
    main()