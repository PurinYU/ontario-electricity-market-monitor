from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ontario_market.evaluation.forecast_metrics import (
    regression_metrics,
    skill_vs_baseline,
)

from ontario_market.features.model_features import (
    CALENDAR_FEATURES,
    WEATHER_FEATURES,
    TARGET,
)


DATA_PATH = Path(
    "data/processed/demand_model_ready.parquet"
)

RESULTS_DIR = Path(
    "reports/model_results"
)


SARIMAX_FEATURES = (
    CALENDAR_FEATURES
    + WEATHER_FEATURES
)


# Step 5A primary benchmark
NAIVE_24_VALIDATION = {
    "mae_mw": 751.2,
    "rmse_mw": 1029.2,
    "mape_pct": 4.69,
}


ORDER = (
    1,
    0,
    1,
)

SEASONAL_ORDER = (
    1,
    0,
    0,
    24,
)


def load_data():

    df = pd.read_parquet(
        DATA_PATH
    )

    train = df[
        (df["split"] == "train")
        & (df["model_ready"])
    ].copy()

    validation = df[
        (df["split"] == "validation")
        & (df["model_ready"])
    ].copy()

    train = (
        train
        .sort_values(
            "interval_end_utc"
        )
        .reset_index(drop=True)
    )

    validation = (
        validation
        .sort_values(
            "interval_end_utc"
        )
        .reset_index(drop=True)
    )

    return train, validation


def main():

    train, validation = (
        load_data()
    )

    print(
        "SARIMAX day-ahead benchmark"
    )
    print(
        "---------------------------"
    )

    print(
        f"Train rows:      "
        f"{len(train):,}"
    )

    print(
        f"Validation rows: "
        f"{len(validation):,}"
    )

    print(
        f"Exogenous features: "
        f"{len(SARIMAX_FEATURES)}"
    )

    print(
        f"Order: {ORDER}"
    )

    print(
        f"Seasonal order: "
        f"{SEASONAL_ORDER}"
    )

    # -------------------------------------------------
    # Standardize exogenous variables
    #
    # Fit scaler ONLY on training data.
    # -------------------------------------------------

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train[
            SARIMAX_FEATURES
        ]
    )

    X_valid = scaler.transform(
        validation[
            SARIMAX_FEATURES
        ]
    )

    y_train = (
        train[TARGET]
        .to_numpy(
            dtype=float
        )
    )

    y_valid = (
        validation[TARGET]
        .to_numpy(
            dtype=float
        )
    )

    # -------------------------------------------------
    # Fit model on 2018–2023
    # -------------------------------------------------

    print()
    print(
        "Fitting SARIMAX..."
    )

    start = perf_counter()

    model = SARIMAX(
        endog=y_train,
        exog=X_train,
        order=ORDER,
        seasonal_order=SEASONAL_ORDER,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )

    fitted = model.fit(
        method="lbfgs",
        maxiter=100,
        disp=False,
    )

    elapsed = (
        perf_counter()
        - start
    )

    print(
        f"Fit completed in "
        f"{elapsed:.1f} seconds."
    )

    print(
        f"Converged: "
        f"{fitted.mle_retvals.get('converged')}"
    )

    # -------------------------------------------------
    # Rolling 24-hour-ahead validation
    #
    # Forecast one 24h block.
    # Then reveal actual demand and update state.
    # No parameter refitting.
    # -------------------------------------------------

    print()
    print(
        "Running rolling "
        "24-hour-ahead validation..."
    )

    predictions = []

    current_results = fitted

    horizon = 24

    total_blocks = int(
        np.ceil(
            len(validation)
            / horizon
        )
    )

    for block_number, start_idx in enumerate(
        range(
            0,
            len(validation),
            horizon,
        ),
        start=1,
    ):

        end_idx = min(
            start_idx + horizon,
            len(validation),
        )

        X_block = X_valid[
            start_idx:end_idx
        ]

        y_block = y_valid[
            start_idx:end_idx
        ]

        forecast = (
            current_results
            .get_forecast(
                steps=len(y_block),
                exog=X_block,
            )
            .predicted_mean
        )

        predictions.extend(
            np.asarray(
                forecast,
                dtype=float,
            )
        )

        # Once the forecast period has passed,
        # actual demand becomes available.
        #
        # Update the model state without
        # re-estimating parameters.
        current_results = (
            current_results.extend(
                endog=y_block,
                exog=X_block,
            )
        )

        if (
            block_number == 1
            or block_number % 50 == 0
            or block_number == total_blocks
        ):
            print(
                f"  block "
                f"{block_number}/"
                f"{total_blocks}"
            )

    predictions = np.asarray(
        predictions
    )

    if (
        len(predictions)
        != len(validation)
    ):
        raise ValueError(
            "Prediction length does not "
            "match validation rows."
        )

    # -------------------------------------------------
    # Evaluation
    # -------------------------------------------------

    metrics = regression_metrics(
        y_valid,
        predictions,
    )

    mae_skill = skill_vs_baseline(
        model_metric=metrics[
            "mae_mw"
        ],
        baseline_metric=(
            NAIVE_24_VALIDATION[
                "mae_mw"
            ]
        ),
    )

    rmse_skill = skill_vs_baseline(
        model_metric=metrics[
            "rmse_mw"
        ],
        baseline_metric=(
            NAIVE_24_VALIDATION[
                "rmse_mw"
            ]
        ),
    )

    print()
    print(
        "Validation performance"
    )
    print(
        "----------------------"
    )

    print(
        f"MAE:  "
        f"{metrics['mae_mw']:,.1f} MW"
    )

    print(
        f"RMSE: "
        f"{metrics['rmse_mw']:,.1f} MW"
    )

    print(
        f"MAPE: "
        f"{metrics['mape_pct']:.2f}%"
    )

    print()
    print(
        "Improvement vs Naive-24h"
    )
    print(
        "-------------------------"
    )

    print(
        f"MAE improvement:  "
        f"{mae_skill:+.2f}%"
    )

    print(
        f"RMSE improvement: "
        f"{rmse_skill:+.2f}%"
    )

    # -------------------------------------------------
    # Save validation predictions
    # -------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = validation[
        [
            "market_date",
            "hour_ending_est",
            "interval_end_utc",
            TARGET,
        ]
    ].copy()

    output[
        "prediction_mw"
    ] = predictions

    output[
        "error_mw"
    ] = (
        output[TARGET]
        - output[
            "prediction_mw"
        ]
    )

    output[
        "absolute_error_mw"
    ] = (
        output[
            "error_mw"
        ]
        .abs()
    )

    output.to_csv(
        RESULTS_DIR
        / "sarimax_validation_predictions.csv",
        index=False,
    )

    metrics_output = pd.DataFrame(
        [
            {
                "model": (
                    "SARIMAX"
                    "(1,0,1)"
                    "x"
                    "(1,0,0,24)"
                ),
                "split": "validation",
                "n": len(validation),
                "mae_mw": metrics[
                    "mae_mw"
                ],
                "rmse_mw": metrics[
                    "rmse_mw"
                ],
                "mape_pct": metrics[
                    "mape_pct"
                ],
                "mae_skill_vs_naive24_pct":
                    mae_skill,
                "rmse_skill_vs_naive24_pct":
                    rmse_skill,
                "fit_seconds": elapsed,
                "converged": (
                    fitted
                    .mle_retvals
                    .get(
                        "converged"
                    )
                ),
            }
        ]
    )

    metrics_output.to_csv(
        RESULTS_DIR
        / "sarimax_validation_metrics.csv",
        index=False,
    )

    print()
    print(
        "2025 test has NOT "
        "been evaluated."
    )


if __name__ == "__main__":
    main()