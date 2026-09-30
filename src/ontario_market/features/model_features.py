from __future__ import annotations

from pathlib import Path

import pandas as pd


INPUT_PATH = Path(
    "data/processed/demand_model_dataset.parquet"
)

OUTPUT_PATH = Path(
    "data/processed/demand_model_ready.parquet"
)


TARGET = "ontario_demand_mw"


METADATA_COLUMNS = [
    "market_date",
    "hour_ending_est",
    "interval_start_utc",
    "interval_end_utc",
    "split",
]


CALENDAR_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "day_of_year_sin",
    "day_of_year_cos",
]


DEMAND_HISTORY_FEATURES = [
    "demand_lag_24h",
    "demand_lag_48h",
    "demand_lag_72h",
    "demand_lag_168h",
    "demand_roll_mean_24h",
    "demand_roll_std_24h",
]


WEATHER_FEATURES = [
    "temperature_on_mean_c",
    "temperature_on_sq",
    "dewpoint_on_mean_c",
    "humidity_on_mean_pct",
]


MODEL_FEATURES = (
    CALENDAR_FEATURES
    + DEMAND_HISTORY_FEATURES
    + WEATHER_FEATURES
)


def build_model_ready_dataset(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """
    Build the compact final modelling dataset.

    Station-level weather variables and QA columns remain
    available upstream but are excluded from the model matrix.
    """

    df = pd.read_parquet(
        input_path
    )

    required = (
        METADATA_COLUMNS
        + [TARGET]
        + MODEL_FEATURES
    )

    missing_columns = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required model columns: "
            f"{missing_columns}"
        )

    model = df[
        required
    ].copy()

    # A row is model-ready only if the target and all
    # selected predictors are available.
    model["model_ready"] = (
        model[
            [TARGET] + MODEL_FEATURES
        ]
        .notna()
        .all(axis=1)
    )

    # ---------------------------------------------
    # Validation
    # ---------------------------------------------

    if model[
        "interval_end_utc"
    ].duplicated().any():

        raise ValueError(
            "Duplicate target timestamps detected."
        )

    if model[TARGET].isna().any():

        raise ValueError(
            "Target contains missing values."
        )

    # ---------------------------------------------
    # Save
    # ---------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.to_parquet(
        output_path,
        index=False,
    )

    print()
    print(
        "Final model-ready dataset built successfully"
    )
    print(
        "--------------------------------------------"
    )

    print(
        f"Rows: {len(model):,}"
    )

    print(
        f"Model features: {len(MODEL_FEATURES)}"
    )

    print()
    print(
        "Selected features:"
    )

    for feature in MODEL_FEATURES:
        print(
            f"  - {feature}"
        )

    print()
    print(
        "Model-ready rows by split:"
    )

    ready_counts = (
        model[
            model["model_ready"]
        ]
        .groupby("split")
        .size()
    )

    print(
        ready_counts.to_string()
    )

    print()
    print(
        "Rows excluded because of missing predictors:"
    )

    excluded_counts = (
        model[
            ~model["model_ready"]
        ]
        .groupby("split")
        .size()
    )

    print(
        excluded_counts.to_string()
    )

    print()
    print(
        "Missingness among selected predictors:"
    )

    missingness = (
        model[MODEL_FEATURES]
        .isna()
        .sum()
    )

    print(
        missingness[
            missingness > 0
        ].to_string()
    )

    print()
    print(
        f"Output: {output_path}"
    )

    return model


def main() -> None:

    build_model_ready_dataset()


if __name__ == "__main__":
    main()