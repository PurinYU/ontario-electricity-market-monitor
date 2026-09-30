from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

XGBOOST_PATH = Path(
    "reports/model_results/xgboost_final_test_predictions.csv"
)

MODEL_DATA_PATH = Path(
    "data/processed/demand_model_ready.parquet"
)

LFDA_PATH = Path(
    "data/interim/lfda_hourly.parquet"
)

GENERATION_PATH = Path(
    "data/interim/generation_by_fuel_hourly.parquet"
)

INTERTIE_PATH = Path(
    "data/interim/intertie_hourly.parquet"
)

OUTPUT_PATH = Path(
    "data/processed/market_monitor_hourly.parquet"
)


ANALYSIS_START = pd.Timestamp(
    "2025-05-03"
)


CORE_GENERATION_COLUMNS = [
    "generation_nuclear_mwh",
    "generation_gas_mwh",
    "generation_hydro_mwh",
    "generation_wind_mwh",
    "generation_solar_mwh",
    "generation_biofuel_mwh",
]


def load_forecast_data() -> pd.DataFrame:

    forecast = pd.read_csv(
        XGBOOST_PATH,
        parse_dates=[
            "interval_end_utc",
            "market_date",
        ],
    )

    required = {
        "market_date",
        "hour_ending_est",
        "interval_end_utc",
        "ontario_demand_mw",
        "prediction_mw",
        "error_mw",
        "absolute_error_mw",
    }

    missing = (
        required
        - set(forecast.columns)
    )

    if missing:
        raise ValueError(
            "Forecast file missing columns: "
            f"{sorted(missing)}"
        )

    forecast = forecast.rename(
        columns={
            "prediction_mw":
                "forecast_demand_mw",

            "error_mw":
                "forecast_deviation_mw",

            "absolute_error_mw":
                "absolute_forecast_deviation_mw",
        }
    )

    # Positive deviation = actual demand exceeded forecast.
    forecast[
        "forecast_deviation_pct_of_actual"
    ] = (
        forecast[
            "forecast_deviation_mw"
        ]
        / forecast[
            "ontario_demand_mw"
        ]
        * 100
    )

    return forecast


def add_weather_context(
    forecast: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add Ontario-level temperature for later stratified
    market analysis.

    It is contextual only; no model is refit here.
    """

    model_data = pd.read_parquet(
        MODEL_DATA_PATH,
        columns=[
            "interval_end_utc",
            "temperature_on_mean_c",
        ],
    )

    result = forecast.merge(
        model_data,
        on="interval_end_utc",
        how="left",
        validate="one_to_one",
    )

    return result


def prepare_generation(
    generation: pd.DataFrame,
) -> pd.DataFrame:

    required = (
        {
            "interval_end_utc",
        }
        | set(
            CORE_GENERATION_COLUMNS
        )
    )

    missing = (
        required
        - set(generation.columns)
    )

    if missing:
        raise ValueError(
            "Generation table missing columns: "
            f"{sorted(missing)}"
        )

    keep = [
        "interval_end_utc",
        *CORE_GENERATION_COLUMNS,
    ]

    # Keep QA columns if present.
    if (
        "generation_quality_issue_count"
        in generation.columns
    ):
        keep.append(
            "generation_quality_issue_count"
        )

    if (
        "generation_missing_output_count"
        in generation.columns
    ):
        keep.append(
            "generation_missing_output_count"
        )

    result = generation[
        keep
    ].copy()

    # Rename the earlier QA field more neutrally.
    if (
        "generation_quality_issue_count"
        in result.columns
    ):
        result = result.rename(
            columns={
                "generation_quality_issue_count":
                    "generation_nonzero_quality_flag_count"
            }
        )

    # --------------------------------------------------
    # Core reported generation
    #
    # OTHER is intentionally excluded from the primary
    # denominator because its availability is inconsistent.
    # --------------------------------------------------

    result[
        "reported_core_generation_mwh"
    ] = (
        result[
            CORE_GENERATION_COLUMNS
        ]
        .sum(
            axis=1,
            min_count=len(
                CORE_GENERATION_COLUMNS
            ),
        )
    )

    result[
        "gas_share_core_pct"
    ] = (
        result[
            "generation_gas_mwh"
        ]
        / result[
            "reported_core_generation_mwh"
        ]
        * 100
    )

    return result


def build_market_monitor() -> pd.DataFrame:

    # ========================================================
    # Load
    # ========================================================

    print(
        "Loading final XGBoost forecasts..."
    )

    forecast = (
        load_forecast_data()
    )

    forecast = add_weather_context(
        forecast
    )

    lfda = pd.read_parquet(
        LFDA_PATH
    )

    generation = pd.read_parquet(
        GENERATION_PATH
    )

    intertie = pd.read_parquet(
        INTERTIE_PATH
    )

    generation = (
        prepare_generation(
            generation
        )
    )

    # ========================================================
    # Filter to renewed-market analysis period
    # ========================================================

    forecast = forecast[
        forecast["market_date"]
        >= ANALYSIS_START
    ].copy()

    print(
        f"Forecast rows from "
        f"{ANALYSIS_START.date()}: "
        f"{len(forecast):,}"
    )

    # ========================================================
    # LFDA
    # ========================================================

    monitor = forecast.merge(
        lfda[
            [
                "interval_end_utc",
                "lfda_status",
                "lfda_cad_per_mwh",
            ]
        ],
        on="interval_end_utc",
        how="left",
        validate="one_to_one",
    )

    monitor[
        "lfda_available"
    ] = (
        monitor[
            "lfda_cad_per_mwh"
        ]
        .notna()
    )

    # ========================================================
    # Generation
    # ========================================================

    monitor = monitor.merge(
        generation,
        on="interval_end_utc",
        how="left",
        validate="one_to_one",
    )

    # ========================================================
    # Intertie
    # ========================================================

    monitor = monitor.merge(
        intertie[
            [
                "interval_end_utc",
                "scheduled_import_mw",
                "scheduled_export_mw",
                "scheduled_net_import_mw",
                "actual_net_import_mw",
            ]
        ],
        on="interval_end_utc",
        how="left",
        validate="one_to_one",
    )

    # ========================================================
    # Derived operational variables
    # ========================================================

    monitor[
        "is_underforecast"
    ] = (
        monitor[
            "forecast_deviation_mw"
        ]
        > 0
    )

    monitor[
        "is_overforecast"
    ] = (
        monitor[
            "forecast_deviation_mw"
        ]
        < 0
    )

    # Actual minus scheduled net imports.
    monitor[
        "net_import_deviation_mw"
    ] = (
        monitor[
            "actual_net_import_mw"
        ]
        - monitor[
            "scheduled_net_import_mw"
        ]
    )

    # ========================================================
    # Validation
    # ========================================================

    if (
        monitor[
            "interval_end_utc"
        ]
        .duplicated()
        .any()
    ):
        raise ValueError(
            "Duplicate monitor timestamps."
        )

    if (
        monitor[
            "ontario_demand_mw"
        ]
        .isna()
        .any()
    ):
        raise ValueError(
            "Actual demand missing."
        )

    if (
        monitor[
            "forecast_demand_mw"
        ]
        .isna()
        .any()
    ):
        raise ValueError(
            "Forecast demand missing."
        )

    generation_missing = (
        monitor[
            CORE_GENERATION_COLUMNS
        ]
        .isna()
        .sum()
    )

    intertie_missing = (
        monitor[
            [
                "scheduled_net_import_mw",
                "actual_net_import_mw",
            ]
        ]
        .isna()
        .sum()
    )

    # ========================================================
    # Save
    # ========================================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    monitor = (
        monitor
        .sort_values(
            "interval_end_utc"
        )
        .reset_index(
            drop=True
        )
    )

    monitor.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    # ========================================================
    # Diagnostics
    # ========================================================

    print()
    print(
        "Market monitor table built"
    )
    print(
        "=========================="
    )

    print(
        f"Rows: "
        f"{len(monitor):,}"
    )

    print(
        "Date range:",
        monitor[
            "market_date"
        ].min(),
        "→",
        monitor[
            "market_date"
        ].max(),
    )

    print()
    print(
        "Forecast deviation"
    )
    print(
        "------------------"
    )

    print(
        "Mean deviation:",
        round(
            monitor[
                "forecast_deviation_mw"
            ].mean(),
            1,
        ),
        "MW",
    )

    print(
        "Mean absolute deviation:",
        round(
            monitor[
                "absolute_forecast_deviation_mw"
            ].mean(),
            1,
        ),
        "MW",
    )

    print(
        "Underforecast rate:",
        round(
            monitor[
                "is_underforecast"
            ].mean()
            * 100,
            2,
        ),
        "%",
    )

    print()
    print(
        "LFDA"
    )
    print(
        "----"
    )

    print(
        "Available hours:",
        int(
            monitor[
                "lfda_available"
            ].sum()
        ),
    )

    print(
        "Missing hours:",
        int(
            (
                ~monitor[
                    "lfda_available"
                ]
            ).sum()
        ),
    )

    missing_lfda_dates = (
        monitor.loc[
            ~monitor[
                "lfda_available"
            ],
            "market_date",
        ]
        .dt.strftime(
            "%Y-%m-%d"
        )
        .value_counts()
        .sort_index()
    )

    print(
        "Missing LFDA dates:"
    )

    if (
        missing_lfda_dates.empty
    ):
        print(
            "  None"
        )
    else:
        print(
            missing_lfda_dates
            .to_string()
        )

    print()
    print(
        "Generation missingness"
    )
    print(
        "----------------------"
    )

    print(
        generation_missing
        .to_string()
    )

    print()
    print(
        "Intertie missingness"
    )
    print(
        "--------------------"
    )

    print(
        intertie_missing
        .to_string()
    )

    print()
    print(
        "Gas share summary (%)"
    )
    print(
        "---------------------"
    )

    print(
        monitor[
            "gas_share_core_pct"
        ]
        .describe()
        .round(2)
        .to_string()
    )

    print()
    print(
        "Actual net import summary (MW)"
    )
    print(
        "------------------------------"
    )

    print(
        monitor[
            "actual_net_import_mw"
        ]
        .describe()
        .round(2)
        .to_string()
    )

    # --------------------------------------------------------
    # Known largest forecast miss sanity check
    # --------------------------------------------------------

    sanity = monitor[
        (
            monitor[
                "market_date"
            ]
            == pd.Timestamp(
                "2025-07-30"
            )
        )
        &
        (
            monitor[
                "hour_ending_est"
            ]
            == 13
        )
    ][
        [
            "market_date",
            "hour_ending_est",
            "ontario_demand_mw",
            "forecast_demand_mw",
            "forecast_deviation_mw",
            "lfda_cad_per_mwh",
            "generation_gas_mwh",
            "gas_share_core_pct",
            "actual_net_import_mw",
        ]
    ]

    print()
    print(
        "Sanity check: "
        "2025-07-30 HE13"
    )
    print(
        "---------------------------"
    )

    print(
        sanity
        .round(2)
        .to_string(
            index=False
        )
    )

    print()
    print(
        f"Output: {OUTPUT_PATH}"
    )

    return monitor


def main():

    build_market_monitor()


if __name__ == "__main__":
    main()