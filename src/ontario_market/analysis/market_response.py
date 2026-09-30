from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(
    "data/processed/market_monitor_hourly.parquet"
)

OUTPUT_DIR = Path(
    "reports/market_analysis"
)


REGIME_ORDER = [
    "Large overforecast (≤-500 MW)",
    "Small overforecast (-500 to 0 MW)",
    "Small underforecast (0 to 500 MW)",
    "Moderate underforecast (500 to 1000 MW)",
    "Large underforecast (>1000 MW)",
]


def add_deviation_regime(
    df: pd.DataFrame,
) -> pd.DataFrame:

    result = df.copy()

    result[
        "forecast_deviation_regime"
    ] = pd.cut(
        result[
            "forecast_deviation_mw"
        ],
        bins=[
            -np.inf,
            -500,
            0,
            500,
            1000,
            np.inf,
        ],
        labels=REGIME_ORDER,
        include_lowest=True,
        right=True,
    )

    return result


def spearman_pair(
    df: pd.DataFrame,
    x: str,
    y: str,
) -> dict:

    subset = df[
        [
            x,
            y,
        ]
    ].dropna()

    return {
        "x": x,
        "y": y,
        "n": len(subset),
        "spearman_r": (
            subset[x]
            .corr(
                subset[y],
                method="spearman",
            )
        ),
    }


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_parquet(
        DATA_PATH
    )

    df = add_deviation_regime(
        df
    )

    # ---------------------------------------------
    # Derived outcomes
    # ---------------------------------------------

    df[
        "absolute_lfda_cad_per_mwh"
    ] = (
        df[
            "lfda_cad_per_mwh"
        ]
        .abs()
    )

    # Positive:
    # actual imports were more import-oriented
    # than the day-ahead schedule.
    df[
        "actual_minus_scheduled_net_import_mw"
    ] = (
        df[
            "actual_net_import_mw"
        ]
        - df[
            "scheduled_net_import_mw"
        ]
    )

    # ---------------------------------------------
    # Regime counts
    # ---------------------------------------------

    regime_counts = (
        df[
            "forecast_deviation_regime"
        ]
        .value_counts(
            sort=False
        )
        .reindex(
            REGIME_ORDER
        )
    )

    print(
        "Forecast deviation regimes"
    )
    print(
        "=========================="
    )

    print(
        regime_counts.to_string()
    )

    # ---------------------------------------------
    # Aggregate market outcomes by regime
    # ---------------------------------------------

    summary = (
        df
        .groupby(
            "forecast_deviation_regime",
            observed=True,
        )
        .agg(
            n=(
                "forecast_deviation_mw",
                "size",
            ),

            mean_forecast_deviation_mw=(
                "forecast_deviation_mw",
                "mean",
            ),

            mean_actual_demand_mw=(
                "ontario_demand_mw",
                "mean",
            ),

            mean_temperature_c=(
                "temperature_on_mean_c",
                "mean",
            ),

            mean_lfda_cad_per_mwh=(
                "lfda_cad_per_mwh",
                "mean",
            ),

            median_lfda_cad_per_mwh=(
                "lfda_cad_per_mwh",
                "median",
            ),

            mean_absolute_lfda_cad_per_mwh=(
                "absolute_lfda_cad_per_mwh",
                "mean",
            ),

            mean_gas_generation_mwh=(
                "generation_gas_mwh",
                "mean",
            ),

            mean_gas_share_pct=(
                "gas_share_core_pct",
                "mean",
            ),

            mean_actual_net_import_mw=(
                "actual_net_import_mw",
                "mean",
            ),

            mean_net_import_deviation_mw=(
                "actual_minus_scheduled_net_import_mw",
                "mean",
            ),
        )
        .reindex(
            REGIME_ORDER
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_DIR
        / "market_response_by_deviation_regime.csv",
        index=False,
    )

    print()
    print(
        "Market outcomes by forecast-deviation regime"
    )
    print(
        "============================================"
    )

    display = summary.copy()

    numeric_cols = (
        display
        .select_dtypes(
            include="number"
        )
        .columns
    )

    display[
        numeric_cols
    ] = (
        display[
            numeric_cols
        ]
        .round(2)
    )

    print(
        display.to_string(
            index=False
        )
    )

    # ---------------------------------------------
    # Continuous association screening
    # ---------------------------------------------

    outcomes = [
        "lfda_cad_per_mwh",
        "absolute_lfda_cad_per_mwh",
        "generation_gas_mwh",
        "gas_share_core_pct",
        "actual_net_import_mw",
        "actual_minus_scheduled_net_import_mw",
    ]

    correlation_rows = []

    for outcome in outcomes:

        correlation_rows.append(
            spearman_pair(
                df,
                "forecast_deviation_mw",
                outcome,
            )
        )

    correlations = pd.DataFrame(
        correlation_rows
    )

    correlations.to_csv(
        OUTPUT_DIR
        / "forecast_deviation_market_correlations.csv",
        index=False,
    )

    print()
    print(
        "Spearman associations with forecast deviation"
    )
    print(
        "============================================="
    )

    print(
        correlations
        .round(3)
        .to_string(
            index=False
        )
    )

    # ---------------------------------------------
    # Large-underforecast comparison
    # ---------------------------------------------

    large_under = df[
        df[
            "forecast_deviation_mw"
        ]
        > 1000
    ]

    non_large_under = df[
        df[
            "forecast_deviation_mw"
        ]
        <= 1000
    ]

    print()
    print(
        "Large underforecast (>1000 MW)"
    )
    print(
        "================================"
    )

    print(
        f"Hours: "
        f"{len(large_under):,}"
    )

    print(
        "Share of analysis hours: "
        f"{len(large_under) / len(df) * 100:.2f}%"
    )

    for variable in [
        "lfda_cad_per_mwh",
        "absolute_lfda_cad_per_mwh",
        "generation_gas_mwh",
        "gas_share_core_pct",
        "actual_net_import_mw",
        "actual_minus_scheduled_net_import_mw",
    ]:

        under_mean = (
            large_under[
                variable
            ].mean()
        )

        comparison_mean = (
            non_large_under[
                variable
            ].mean()
        )

        print()
        print(
            variable
        )

        print(
            f"  >1000 MW underforecast: "
            f"{under_mean:,.2f}"
        )

        print(
            f"  Other hours:            "
            f"{comparison_mean:,.2f}"
        )

    # ---------------------------------------------
    # Save enriched analytical table
    # ---------------------------------------------

    df.to_parquet(
        OUTPUT_DIR
        / "market_response_analysis.parquet",
        index=False,
    )

    print()
    print(
        "Outputs:"
    )

    print(
        OUTPUT_DIR
        / "market_response_by_deviation_regime.csv"
    )

    print(
        OUTPUT_DIR
        / "forecast_deviation_market_correlations.csv"
    )


if __name__ == "__main__":
    main()