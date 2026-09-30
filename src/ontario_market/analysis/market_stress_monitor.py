from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "reports/market_analysis/market_response_analysis.parquet"
)

HOURLY_OUTPUT = Path(
    "data/processed/market_stress_monitor_hourly.parquet"
)

DAILY_OUTPUT = Path(
    "reports/market_analysis/daily_market_stress_summary.csv"
)


def main():

    df = pd.read_parquet(
        INPUT_PATH
    ).copy()

    df["market_date"] = pd.to_datetime(
        df["market_date"]
    )

    # ========================================================
    # Thresholds
    # ========================================================

    high_demand_threshold = (
        df["ontario_demand_mw"]
        .quantile(0.90)
    )

    high_gas_share_threshold = (
        df["gas_share_core_pct"]
        .quantile(0.90)
    )

    abs_lfda = (
        df["lfda_cad_per_mwh"]
        .abs()
    )

    large_lfda_threshold = (
        abs_lfda
        .dropna()
        .quantile(0.90)
    )

    # ========================================================
    # Transparent operational flags
    # ========================================================

    df["flag_high_demand"] = (
        df["ontario_demand_mw"]
        >= high_demand_threshold
    )

    df["flag_large_forecast_miss"] = (
        df["forecast_deviation_mw"]
        .abs()
        > 1000
    )

    df["flag_extreme_temperature"] = (
        (df["temperature_on_mean_c"] <= 0)
        |
        (df["temperature_on_mean_c"] >= 22)
    )

    df["flag_high_gas_share"] = (
        df["gas_share_core_pct"]
        >= high_gas_share_threshold
    )

    # LFDA may be unavailable on 2025-05-22.
    df["flag_large_lfda"] = np.where(
        df["lfda_cad_per_mwh"].notna(),
        (
            abs_lfda
            >= large_lfda_threshold
        ).astype(float),
        np.nan,
    )

    # ========================================================
    # Signal count
    #
    # This is descriptive, not a calibrated probability
    # or causal risk score.
    # ========================================================

    always_available_flags = [
        "flag_high_demand",
        "flag_large_forecast_miss",
        "flag_extreme_temperature",
        "flag_high_gas_share",
    ]

    df["operational_signal_count"] = (
        df[
            always_available_flags
        ]
        .astype(int)
        .sum(axis=1)
        +
        pd.Series(
            df["flag_large_lfda"]
        )
        .fillna(0)
    )

    df[
        "operational_signal_available"
    ] = (
        4
        + df[
            "lfda_cad_per_mwh"
        ].notna().astype(int)
    )

    df[
        "operational_signal_share_pct"
    ] = (
        df[
            "operational_signal_count"
        ]
        / df[
            "operational_signal_available"
        ]
        * 100
    )

    # ========================================================
    # Extra contextual indicators
    # ========================================================

    df["is_net_importer"] = (
        df["actual_net_import_mw"]
        > 0
    )

    df["absolute_lfda_cad_per_mwh"] = (
        df["lfda_cad_per_mwh"]
        .abs()
    )

    # ========================================================
    # Daily operational summary
    # ========================================================

    daily = (
        df
        .groupby(
            "market_date",
            as_index=False,
        )
        .agg(
            peak_demand_mw=(
                "ontario_demand_mw",
                "max",
            ),

            mean_demand_mw=(
                "ontario_demand_mw",
                "mean",
            ),

            max_absolute_forecast_miss_mw=(
                "absolute_forecast_deviation_mw",
                "max",
            ),

            mean_absolute_forecast_miss_mw=(
                "absolute_forecast_deviation_mw",
                "mean",
            ),

            max_gas_share_pct=(
                "gas_share_core_pct",
                "max",
            ),

            mean_gas_share_pct=(
                "gas_share_core_pct",
                "mean",
            ),

            max_absolute_lfda=(
                "absolute_lfda_cad_per_mwh",
                "max",
            ),

            mean_actual_net_import_mw=(
                "actual_net_import_mw",
                "mean",
            ),

            net_import_hours=(
                "is_net_importer",
                "sum",
            ),

            max_signal_count=(
                "operational_signal_count",
                "max",
            ),

            mean_signal_share_pct=(
                "operational_signal_share_pct",
                "mean",
            ),
        )
    )

    # Ranking is descriptive only.
    daily = (
        daily
        .sort_values(
            [
                "max_signal_count",
                "mean_signal_share_pct",
            ],
            ascending=[
                False,
                False,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    # ========================================================
    # Save
    # ========================================================

    HOURLY_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    DAILY_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_parquet(
        HOURLY_OUTPUT,
        index=False,
    )

    daily.to_csv(
        DAILY_OUTPUT,
        index=False,
    )

    # ========================================================
    # Console summary
    # ========================================================

    print(
        "Market Stress Monitor"
    )
    print(
        "====================="
    )

    print()
    print(
        "Thresholds"
    )
    print(
        "----------"
    )

    print(
        f"High demand (P90): "
        f"{high_demand_threshold:,.1f} MW"
    )

    print(
        f"Large forecast miss: "
        f"> 1,000 MW absolute error"
    )

    print(
        f"Extreme temperature: "
        f"≤0°C or ≥22°C"
    )

    print(
        f"High gas share (P90): "
        f"{high_gas_share_threshold:.2f}%"
    )

    print(
        f"Large |LFDA| (P90): "
        f"${large_lfda_threshold:.2f}/MWh"
    )

    print()
    print(
        "Hourly flag counts"
    )
    print(
        "------------------"
    )

    for column in [
        "flag_high_demand",
        "flag_large_forecast_miss",
        "flag_extreme_temperature",
        "flag_high_gas_share",
    ]:

        print(
            f"{column:30s} "
            f"{int(df[column].sum()):,}"
        )

    print(
        f"{'flag_large_lfda':30s} "
        f"{int(np.nansum(df['flag_large_lfda'])):,}"
    )

    print()
    print(
        "Operational signal-count distribution"
    )
    print(
        "-------------------------------------"
    )

    print(
        df[
            "operational_signal_count"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print(
        "Top 10 monitored dates"
    )
    print(
        "----------------------"
    )

    numeric_columns = (
        daily
        .select_dtypes(
            include="number"
        )
        .columns
    )

    display = daily.head(
        10
    ).copy()

    display[
        numeric_columns
    ] = (
        display[
            numeric_columns
        ]
        .round(2)
    )

    print(
        display.to_string(
            index=False
        )
    )

    print()
    print(
        f"Hourly output: {HOURLY_OUTPUT}"
    )

    print(
        f"Daily output:  {DAILY_OUTPUT}"
    )


if __name__ == "__main__":
    main()