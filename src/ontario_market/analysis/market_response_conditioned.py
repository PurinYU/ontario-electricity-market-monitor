from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression


DATA_PATH = Path(
    "reports/market_analysis/market_response_analysis.parquet"
)

OUTPUT_PATH = Path(
    "reports/market_analysis/conditioned_market_associations.csv"
)


def residualize(
    df: pd.DataFrame,
    target: str,
    controls: pd.DataFrame,
) -> pd.Series:
    """
    Remove linear / calendar-associated variation from a variable.

    Returned values are residuals only; this is descriptive
    adjustment, not causal identification.
    """

    valid = (
        df[target].notna()
        & controls.notna().all(axis=1)
    )

    residuals = pd.Series(
        np.nan,
        index=df.index,
        dtype=float,
    )

    model = LinearRegression()

    model.fit(
        controls.loc[valid],
        df.loc[valid, target],
    )

    fitted = model.predict(
        controls.loc[valid]
    )

    residuals.loc[valid] = (
        df.loc[valid, target]
        - fitted
    )

    return residuals


def main():

    df = pd.read_parquet(
        DATA_PATH
    ).copy()

    # --------------------------------------------------
    # Calendar controls
    # --------------------------------------------------

    df["market_date"] = pd.to_datetime(
        df["market_date"]
    )

    df["month"] = (
        df["market_date"]
        .dt.month
    )

    df["day_of_week"] = (
        df["market_date"]
        .dt.dayofweek
    )

    hour_zero_based = (
        df["hour_ending_est"] - 1
    )

    df["hour_sin_control"] = np.sin(
        2 * np.pi
        * hour_zero_based
        / 24
    )

    df["hour_cos_control"] = np.cos(
        2 * np.pi
        * hour_zero_based
        / 24
    )

    # Nonlinear load / temperature terms.
    df["demand_sq_control"] = (
        df["ontario_demand_mw"] ** 2
    )

    df["temperature_sq_control"] = (
        df["temperature_on_mean_c"] ** 2
    )

    # Month + DOW categorical controls.
    month_dummies = pd.get_dummies(
        df["month"],
        prefix="month",
        drop_first=True,
        dtype=float,
    )

    dow_dummies = pd.get_dummies(
        df["day_of_week"],
        prefix="dow",
        drop_first=True,
        dtype=float,
    )

    controls = pd.concat(
        [
            df[
                [
                    "ontario_demand_mw",
                    "demand_sq_control",
                    "temperature_on_mean_c",
                    "temperature_sq_control",
                    "hour_sin_control",
                    "hour_cos_control",
                ]
            ],
            month_dummies,
            dow_dummies,
        ],
        axis=1,
    )

    # --------------------------------------------------
    # Signed deviation associations
    # --------------------------------------------------

    signed_outcomes = [
        "generation_gas_mwh",
        "gas_share_core_pct",
        "actual_net_import_mw",
        "actual_minus_scheduled_net_import_mw",
        "lfda_cad_per_mwh",
    ]

    forecast_residual = residualize(
        df,
        "forecast_deviation_mw",
        controls,
    )

    rows = []

    for outcome in signed_outcomes:

        outcome_residual = residualize(
            df,
            outcome,
            controls,
        )

        valid = (
            forecast_residual.notna()
            & outcome_residual.notna()
        )

        raw = (
            df.loc[
                valid,
                "forecast_deviation_mw"
            ]
            .corr(
                df.loc[
                    valid,
                    outcome
                ],
                method="spearman",
            )
        )

        conditioned = (
            forecast_residual.loc[
                valid
            ]
            .corr(
                outcome_residual.loc[
                    valid
                ],
                method="spearman",
            )
        )

        rows.append({
            "relationship":
                f"forecast_deviation -> {outcome}",

            "n":
                int(valid.sum()),

            "raw_spearman":
                raw,

            "conditioned_spearman":
                conditioned,
        })

    # --------------------------------------------------
    # Magnitude relationship:
    # absolute forecast miss vs absolute LFDA
    # --------------------------------------------------

    df[
        "absolute_forecast_deviation_mw"
    ] = (
        df[
            "forecast_deviation_mw"
        ]
        .abs()
    )

    df[
        "absolute_lfda_cad_per_mwh"
    ] = (
        df[
            "lfda_cad_per_mwh"
        ]
        .abs()
    )

    abs_forecast_residual = residualize(
        df,
        "absolute_forecast_deviation_mw",
        controls,
    )

    abs_lfda_residual = residualize(
        df,
        "absolute_lfda_cad_per_mwh",
        controls,
    )

    valid = (
        abs_forecast_residual.notna()
        & abs_lfda_residual.notna()
    )

    raw_abs = (
        df.loc[
            valid,
            "absolute_forecast_deviation_mw"
        ]
        .corr(
            df.loc[
                valid,
                "absolute_lfda_cad_per_mwh"
            ],
            method="spearman",
        )
    )

    conditioned_abs = (
        abs_forecast_residual.loc[
            valid
        ]
        .corr(
            abs_lfda_residual.loc[
                valid
            ],
            method="spearman",
        )
    )

    rows.append({
        "relationship":
            "|forecast_deviation| -> |LFDA|",

        "n":
            int(valid.sum()),

        "raw_spearman":
            raw_abs,

        "conditioned_spearman":
            conditioned_abs,
    })

    results = pd.DataFrame(
        rows
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(
        "Conditioned market associations"
    )
    print(
        "==============================="
    )

    print(
        results
        .round(3)
        .to_string(
            index=False
        )
    )

    print()
    print(
        f"Output: {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()