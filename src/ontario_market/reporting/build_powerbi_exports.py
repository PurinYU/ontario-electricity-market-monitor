from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[3]
)


MODEL_READY_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand_model_ready.parquet"
)

WEATHER_FORECAST_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_results"
    / "xgboost_final_test_predictions.csv"
)

# We have not generated this yet.
# The export script will work without it.
CORE_FORECAST_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_results"
    / "xgboost_core_final_test_predictions.csv"
)

MARKET_MONITOR_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "market_stress_monitor_hourly.parquet"
)


OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "bi"
)

DEMAND_OUTPUT = (
    OUTPUT_DIR
    / "fact_demand_weather.parquet"
)

FORECAST_OUTPUT = (
    OUTPUT_DIR
    / "fact_forecast_2025.parquet"
)

MARKET_OUTPUT = (
    OUTPUT_DIR
    / "fact_market_monitor.parquet"
)
DEMAND_CSV_OUTPUT = (
    OUTPUT_DIR
    / "fact_demand_weather.csv"
)

FORECAST_CSV_OUTPUT = (
    OUTPUT_DIR
    / "fact_forecast_2025.csv"
)

MARKET_CSV_OUTPUT = (
    OUTPUT_DIR
    / "fact_market_monitor.csv"
)

# ============================================================
# Shared helpers
# ============================================================

def temperature_band(
    series: pd.Series,
) -> pd.Categorical:
    """
    Hourly temperature regimes used in forecast diagnostics.
    """

    return pd.cut(
        series,
        bins=[
            -np.inf,
            0,
            8,
            14,
            22,
            np.inf,
        ],
        labels=[
            "≤0°C",
            "0–8°C",
            "8–14°C",
            "14–22°C",
            "≥22°C",
        ],
        include_lowest=True,
        right=True,
    )


def thermal_regime(
    series: pd.Series,
) -> pd.Series:
    """
    Daily temperature regime used for Page 1 load-profile EDA.
    """

    result = pd.Series(
        "Other",
        index=series.index,
        dtype="object",
    )

    result.loc[
        series <= 0
    ] = "Cold (≤0°C)"

    result.loc[
        series.between(
            8,
            14,
            inclusive="both",
        )
    ] = "Mild (8–14°C)"

    result.loc[
        series >= 22
    ] = "Hot (≥22°C)"

    return result


def save_powerbi_csv(
    df: pd.DataFrame,
    path: Path,
) -> None:
    """
    Save a Power BI-friendly CSV.

    - market_date: YYYY-MM-DD
    - interval_end_utc: ISO UTC timestamp
    - UTF-8 with BOM for robust Power BI import
    """

    output = df.copy()

    if "market_date" in output.columns:
        output["market_date"] = (
            pd.to_datetime(
                output["market_date"]
            )
            .dt.strftime("%Y-%m-%d")
        )

    if "interval_end_utc" in output.columns:

        ts = pd.to_datetime(
            output["interval_end_utc"],
            utc=True,
        )

        output["interval_end_utc"] = (
            ts.dt.strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        )

    output.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )

# ============================================================
# Fact 1
# Demand + Weather EDA
# ============================================================

def build_demand_weather_fact() -> pd.DataFrame:

    source = pd.read_parquet(
        MODEL_READY_PATH
    ).copy()

    required = [
        "market_date",
        "hour_ending_est",
        "interval_end_utc",
        "ontario_demand_mw",
        "temperature_on_mean_c",
    ]

    missing = [
        column
        for column in required
        if column not in source.columns
    ]

    if missing:
        raise ValueError(
            "Demand model table missing columns: "
            f"{missing}"
        )

    df = source[
        required
    ].copy()

    df[
        "market_date"
    ] = (
        pd.to_datetime(
            df[
                "market_date"
            ]
        )
        .dt.normalize()
    )

    # --------------------------------------------------------
    # Complete-day flag
    #
    # Needed because:
    # - 2025-05-01 has one source hour missing
    # - current 2026 snapshot ends on a partial day
    # --------------------------------------------------------

    hours_per_day = (
        df
        .groupby(
            "market_date"
        )[
            "hour_ending_est"
        ]
        .transform(
            "count"
        )
    )

    df[
        "is_complete_market_day"
    ] = (
        hours_per_day
        == 24
    )

    # --------------------------------------------------------
    # Daily mean temperature
    # --------------------------------------------------------

    df[
        "daily_mean_temperature_c"
    ] = (
        df
        .groupby(
            "market_date"
        )[
            "temperature_on_mean_c"
        ]
        .transform(
            "mean"
        )
    )

    df[
        "thermal_regime"
    ] = thermal_regime(
        df[
            "daily_mean_temperature_c"
        ]
    )

    # --------------------------------------------------------
    # Simple 2°C bins for temperature-demand EDA
    # --------------------------------------------------------

    df[
        "temperature_bin_2c"
    ] = (
        np.floor(
            df[
                "temperature_on_mean_c"
            ]
            / 2
        )
        * 2
    )

    df[
        "temperature_bin_label"
    ] = (
        df[
            "temperature_bin_2c"
        ]
        .map(
            lambda value:
                (
                    f"{value:.0f} to "
                    f"{value + 2:.0f}°C"
                )
        )
    )

    # Useful for Power BI KPI logic.
    df[
        "calendar_year"
    ] = (
        df[
            "market_date"
        ]
        .dt.year
    )

    df[
        "month_number"
    ] = (
        df[
            "market_date"
        ]
        .dt.month
    )

    df[
        "day_of_year"
    ] = (
        df[
            "market_date"
        ]
        .dt.dayofyear
    )

    df[
        "day_of_week_number"
    ] = (
        df[
            "market_date"
        ]
        .dt.dayofweek
        + 1
    )

    df[
        "day_type"
    ] = np.where(
        df[
            "day_of_week_number"
        ]
        >= 6,
        "Weekend",
        "Weekday",
    )

    df = (
        df
        .sort_values(
            "interval_end_utc"
        )
        .reset_index(
            drop=True
        )
    )

    return df


# ============================================================
# Fact 2
# Forecast comparison + diagnostics
# ============================================================

def load_prediction_file(
    path: Path,
    model_name: str,
) -> pd.DataFrame:

    df = pd.read_csv(
        path,
        parse_dates=[
            "market_date",
            "interval_end_utc",
        ],
    )

    required = [
        "market_date",
        "hour_ending_est",
        "interval_end_utc",
        "ontario_demand_mw",
        "prediction_mw",
        "error_mw",
        "absolute_error_mw",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{model_name} prediction file "
            f"missing columns: {missing}"
        )

    result = df[
        required
    ].copy()

    result[
        "model"
    ] = model_name

    result = result.rename(
        columns={
            "ontario_demand_mw":
                "actual_demand_mw",

            "prediction_mw":
                "forecast_demand_mw",

            "error_mw":
                "forecast_deviation_mw",

            "absolute_error_mw":
                "absolute_forecast_error_mw",
        }
    )

    result[
        "squared_error_mw2"
    ] = (
        result[
            "forecast_deviation_mw"
        ]
        ** 2
    )

    result[
        "absolute_percentage_error_pct"
    ] = (
        result[
            "absolute_forecast_error_mw"
        ]
        / result[
            "actual_demand_mw"
        ]
        * 100
    )

    result[
        "forecast_direction"
    ] = np.select(
        [
            result[
                "forecast_deviation_mw"
            ]
            > 0,

            result[
                "forecast_deviation_mw"
            ]
            < 0,
        ],
        [
            "Underforecast",
            "Overforecast",
        ],
        default="Exact",
    )

    return result


def build_forecast_fact(
    demand_fact: pd.DataFrame,
) -> pd.DataFrame:

    frames = []

    # --------------------------------------------------------
    # Weather-aware XGBoost
    # --------------------------------------------------------

    weather = load_prediction_file(
        WEATHER_FORECAST_PATH,
        "XGBoost-Weather",
    )

    frames.append(
        weather
    )

    # --------------------------------------------------------
    # Core model is optional for now.
    #
    # Later we will run the frozen Core model on 2025,
    # save predictions to CORE_FORECAST_PATH, rerun this
    # script, and simply Refresh Power BI.
    # --------------------------------------------------------

    if CORE_FORECAST_PATH.exists():

        core = load_prediction_file(
            CORE_FORECAST_PATH,
            "XGBoost-Core",
        )

        frames.append(
            core
        )

    else:

        print(
            "NOTE: Core 2025 prediction file not found."
        )

        print(
            "FactForecast will currently contain "
            "XGBoost-Weather only."
        )

    forecast = pd.concat(
        frames,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Add weather context
    # --------------------------------------------------------

    context = (
        demand_fact[
            [
                "interval_end_utc",
                "temperature_on_mean_c",
            ]
        ]
        .drop_duplicates(
            subset=[
                "interval_end_utc"
            ]
        )
    )

    forecast = forecast.merge(
        context,
        on="interval_end_utc",
        how="left",
        validate="many_to_one",
    )

    forecast[
        "temperature_band"
    ] = temperature_band(
        forecast[
            "temperature_on_mean_c"
        ]
    ).astype(
        "object"
    )

    # --------------------------------------------------------
    # Top-10% realized demand threshold
    #
    # Calculate once using unique test hours so adding a
    # second model does not duplicate the distribution.
    # --------------------------------------------------------

    unique_test_hours = (
        weather[
            [
                "interval_end_utc",
                "actual_demand_mw",
            ]
        ]
        .drop_duplicates()
    )

    high_demand_threshold = (
        unique_test_hours[
            "actual_demand_mw"
        ]
        .quantile(
            0.90
        )
    )

    forecast[
        "high_demand_flag"
    ] = (
        forecast[
            "actual_demand_mw"
        ]
        >= high_demand_threshold
    )

    forecast[
        "demand_regime"
    ] = np.where(
        forecast[
            "high_demand_flag"
        ],
        "Top 10% demand",
        "Other 90%",
    )

    forecast = (
        forecast
        .sort_values(
            [
                "interval_end_utc",
                "model",
            ]
        )
        .reset_index(
            drop=True
        )
    )

    return forecast


# ============================================================
# Fact 3
# Market Monitor
# ============================================================

def build_market_monitor_fact() -> pd.DataFrame:

    source = pd.read_parquet(
        MARKET_MONITOR_PATH
    ).copy()

    desired = [
        "market_date",
        "hour_ending_est",
        "interval_end_utc",
        "ontario_demand_mw",
        "forecast_demand_mw",
        "forecast_deviation_mw",
        "absolute_forecast_deviation_mw",
        "temperature_on_mean_c",
        "lfda_cad_per_mwh",
        "generation_gas_mwh",
        "gas_share_core_pct",
        "scheduled_net_import_mw",
        "actual_net_import_mw",
        "flag_high_demand",
        "flag_large_forecast_miss",
        "flag_extreme_temperature",
        "flag_high_gas_share",
        "flag_large_lfda",
        "operational_signal_count",
        "operational_signal_share_pct",
    ]

    available = [
        column
        for column in desired
        if column in source.columns
    ]

    missing = [
        column
        for column in desired
        if column not in source.columns
    ]

    if missing:
        print(
            "NOTE: Market monitor missing optional columns:"
        )

        for column in missing:
            print(
                f"  {column}"
            )

    df = source[
        available
    ].copy()

    df[
        "market_date"
    ] = (
        pd.to_datetime(
            df[
                "market_date"
            ]
        )
        .dt.normalize()
    )

    # --------------------------------------------------------
    # Operational context
    # --------------------------------------------------------

    df[
        "net_import_position"
    ] = np.where(
        df[
            "actual_net_import_mw"
        ]
        > 0,
        "Net Import",
        "Net Export",
    )

    df[
        "absolute_lfda_cad_per_mwh"
    ] = (
        df[
            "lfda_cad_per_mwh"
        ]
        .abs()
    )

    df[
        "forecast_direction"
    ] = np.select(
        [
            df[
                "forecast_deviation_mw"
            ]
            > 0,

            df[
                "forecast_deviation_mw"
            ]
            < 0,
        ],
        [
            "Underforecast",
            "Overforecast",
        ],
        default="Exact",
    )

    df = (
        df
        .sort_values(
            "interval_end_utc"
        )
        .reset_index(
            drop=True
        )
    )

    return df


# ============================================================
# Validation + Save
# ============================================================

def describe_table(
    name: str,
    df: pd.DataFrame,
) -> None:

    print()
    print(
        name
    )

    print(
        "-" * len(name)
    )

    print(
        f"Rows: {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns):,}"
    )

    if (
        "market_date"
        in df.columns
    ):

        print(
            "Date range:",
            df[
                "market_date"
            ].min(),
            "→",
            df[
                "market_date"
            ].max(),
        )


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Building Power BI export layer"
    )

    print(
        "=============================="
    )

    demand = (
        build_demand_weather_fact()
    )

    forecast = (
        build_forecast_fact(
            demand
        )
    )

    market = (
        build_market_monitor_fact()
    )

    demand.to_parquet(
        DEMAND_OUTPUT,
        index=False,
    )

    forecast.to_parquet(
        FORECAST_OUTPUT,
        index=False,
    )

    market.to_parquet(
        MARKET_OUTPUT,
        index=False,
    )

    save_powerbi_csv(
        demand,
        DEMAND_CSV_OUTPUT,
    )

    save_powerbi_csv(
        forecast,
        FORECAST_CSV_OUTPUT,
    )

    save_powerbi_csv(
        market,
        MARKET_CSV_OUTPUT,
    )

    describe_table(
        "FactDemandWeather",
        demand,
    )

    describe_table(
        "FactForecast",
        forecast,
    )

    describe_table(
        "FactMarketMonitor",
        market,
    )

    print()

    print(
        "Outputs:"
    )

    for path in [
        DEMAND_OUTPUT,
        FORECAST_OUTPUT,
        MARKET_OUTPUT,
        DEMAND_CSV_OUTPUT,
        FORECAST_CSV_OUTPUT,
        MARKET_CSV_OUTPUT,
    ]:

        print(
            path.relative_to(
                PROJECT_ROOT
            )
        )


if __name__ == "__main__":
    main()