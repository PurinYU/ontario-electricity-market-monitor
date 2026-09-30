from __future__ import annotations

from datetime import timedelta, timezone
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


READY_PATH = Path(
    "data/processed/demand_model_ready.parquet"
)

FULL_FEATURE_PATH = Path(
    "data/processed/demand_model_dataset.parquet"
)

WEATHER_PATH = Path(
    "data/interim/weather_hourly.parquet"
)

RESULTS_DIR = Path(
    "reports/model_results"
)


SARIMAX_FEATURES = (
    CALENDAR_FEATURES
    + WEATHER_FEATURES
)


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


NAIVE_24_TEST = {
    "mae_mw": 759.2,
    "rmse_mw": 1031.6,
    "mape_pct": 4.58,
}


# IESO source gap already validated earlier.
KNOWN_GAP_END_UTC = pd.Timestamp(
    "2025-05-01 06:00:00",
    tz="UTC",
)


# IESO market time is fixed EST (UTC-5),
# not daylight-saving America/Toronto time.
FIXED_EST = timezone(
    timedelta(hours=-5)
)


def calendar_features_for_timestamp(
    timestamp_utc: pd.Timestamp,
) -> dict:
    """
    Reconstruct the calendar features for one target
    interval end timestamp.
    """

    market_end = (
        timestamp_utc
        .tz_convert(FIXED_EST)
    )

    # HE24 ends at midnight of the following
    # calendar day.
    if market_end.hour == 0:

        hour_ending = 24

        market_date = (
            pd.Timestamp(
                market_end.date()
            )
            - pd.Timedelta(days=1)
        )

    else:

        hour_ending = (
            market_end.hour
        )

        market_date = pd.Timestamp(
            market_end.date()
        )

    day_of_week = (
        market_date.dayofweek
    )

    day_of_year = (
        market_date.dayofyear
    )

    hour_zero_based = (
        hour_ending - 1
    )

    return {
        "hour_sin": np.sin(
            2 * np.pi
            * hour_zero_based
            / 24
        ),

        "hour_cos": np.cos(
            2 * np.pi
            * hour_zero_based
            / 24
        ),

        "dow_sin": np.sin(
            2 * np.pi
            * day_of_week
            / 7
        ),

        "dow_cos": np.cos(
            2 * np.pi
            * day_of_week
            / 7
        ),

        "is_weekend": int(
            day_of_week >= 5
        ),

        "day_of_year_sin": np.sin(
            2 * np.pi
            * day_of_year
            / 365.25
        ),

        "day_of_year_cos": np.cos(
            2 * np.pi
            * day_of_year
            / 365.25
        ),
    }


def weather_features_for_target(
    timestamp_end_utc: pd.Timestamp,
    weather: pd.DataFrame,
) -> dict:
    """
    Reconstruct Ontario-level aggregate weather for the
    missing demand hour.

    Weather timestamp corresponds to the interval START,
    while demand is indexed by interval END.
    """

    weather_timestamp = (
        timestamp_end_utc
        - pd.Timedelta(hours=1)
    )

    snapshot = weather[
        weather["timestamp_utc"]
        == weather_timestamp
    ].copy()

    if snapshot.empty:
        raise ValueError(
            "No weather observations available "
            f"for {weather_timestamp}."
        )

    # One record per representative station.
    snapshot = (
        snapshot
        .drop_duplicates(
            subset="station_key",
            keep="last",
        )
    )

    temperature = (
        snapshot["temperature_c"]
        .mean(skipna=True)
    )

    dewpoint = (
        snapshot["dewpoint_c"]
        .mean(skipna=True)
    )

    humidity = (
        snapshot[
            "relative_humidity_pct"
        ]
        .mean(skipna=True)
    )

    if pd.isna(
        [
            temperature,
            dewpoint,
            humidity,
        ]
    ).any():

        raise ValueError(
            "Unable to reconstruct weather "
            "features for missing target hour."
        )

    return {
        "temperature_on_mean_c":
            temperature,

        "temperature_on_sq":
            temperature ** 2,

        "dewpoint_on_mean_c":
            dewpoint,

        "humidity_on_mean_pct":
            humidity,
    }


def build_full_test_grid(
    full_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a complete 2025 hourly grid.

    The known missing IESO hour is represented by a
    NaN target rather than removed from the sequence.
    """

    test = full_features[
        full_features["split"]
        == "test"
    ][
        [
            "interval_end_utc",
            TARGET,
            *SARIMAX_FEATURES,
        ]
    ].copy()

    test = (
        test
        .sort_values(
            "interval_end_utc"
        )
        .set_index(
            "interval_end_utc"
        )
    )

    full_index = pd.date_range(
        start=test.index.min(),
        end=test.index.max(),
        freq="h",
    )

    test = test.reindex(
        full_index
    )

    test.index.name = (
        "interval_end_utc"
    )

    missing_target_times = (
        test.index[
            test[TARGET].isna()
        ]
    )

    print()
    print(
        "Full 2025 state-space grid"
    )
    print(
        "--------------------------"
    )

    print(
        f"Full hourly rows: "
        f"{len(test):,}"
    )

    print(
        "Missing target observations: "
        f"{len(missing_target_times)}"
    )

    print(
        "Missing timestamps:"
    )

    for timestamp in (
        missing_target_times
    ):
        print(
            f"  {timestamp}"
        )

    if len(
        missing_target_times
    ) != 1:

        raise ValueError(
            "Expected exactly one known "
            "2025 demand gap."
        )

    if (
        missing_target_times[0]
        != KNOWN_GAP_END_UTC
    ):

        raise ValueError(
            "The missing timestamp does not "
            "match the known IESO source gap."
        )

    return test


def bridge_missing_exog(
    test: pd.DataFrame,
) -> pd.DataFrame:
    """
    Fill exogenous features for the known missing
    demand hour while leaving the target itself NaN.

    This row is used only to preserve state-space
    clock continuity and is never scored.
    """

    result = test.copy()

    weather = pd.read_parquet(
        WEATHER_PATH
    )

    missing_rows = (
        result[
            SARIMAX_FEATURES
        ]
        .isna()
        .any(axis=1)
    )

    missing_times = (
        result.index[
            missing_rows
        ]
    )

    for timestamp in missing_times:

        calendar = (
            calendar_features_for_timestamp(
                timestamp
            )
        )

        weather_features = (
            weather_features_for_target(
                timestamp,
                weather,
            )
        )

        reconstructed = {
            **calendar,
            **weather_features,
        }

        for feature, value in (
            reconstructed.items()
        ):

            result.loc[
                timestamp,
                feature,
            ] = value

    remaining_missing_exog = (
        result[
            SARIMAX_FEATURES
        ]
        .isna()
        .sum()
    )

    remaining_missing_exog = (
        remaining_missing_exog[
            remaining_missing_exog > 0
        ]
    )

    if not remaining_missing_exog.empty:

        raise ValueError(
            "SARIMAX exogenous variables still "
            "contain missing values:\n"
            f"{remaining_missing_exog}"
        )

    return result


def main():

    ready = pd.read_parquet(
        READY_PATH
    )

    full_features = pd.read_parquet(
        FULL_FEATURE_PATH
    )

    # -------------------------------------------------
    # Frozen development sample: 2018–2024
    # -------------------------------------------------

    development = ready[
        ready["split"].isin(
            [
                "train",
                "validation",
            ]
        )
        & ready["model_ready"]
    ].copy()

    development = (
        development
        .sort_values(
            "interval_end_utc"
        )
        .reset_index(drop=True)
    )

    # -------------------------------------------------
    # Complete 2025 state-space grid
    # -------------------------------------------------

    full_test = build_full_test_grid(
        full_features
    )

    full_test = bridge_missing_exog(
        full_test
    )

    # -------------------------------------------------
    # Common scored test universe
    #
    # Exactly the same model-ready timestamps used
    # for the final XGBoost evaluation.
    # -------------------------------------------------

    scored_test = ready[
        (ready["split"] == "test")
        & ready["model_ready"]
    ][
        [
            "interval_end_utc",
            TARGET,
        ]
    ].copy()

    print()
    print(
        "Final SARIMAX held-out test"
    )
    print(
        "----------------------------"
    )

    print(
        f"Development rows: "
        f"{len(development):,}"
    )

    print(
        f"Full test grid:   "
        f"{len(full_test):,}"
    )

    print(
        f"Scored test rows: "
        f"{len(scored_test):,}"
    )

    print(
        f"Order: "
        f"{ORDER}"
    )

    print(
        f"Seasonal order: "
        f"{SEASONAL_ORDER}"
    )

    # -------------------------------------------------
    # Scale exogenous variables
    #
    # Fit ONLY on 2018–2024 development data.
    # -------------------------------------------------

    scaler = StandardScaler()

    X_dev = scaler.fit_transform(
        development[
            SARIMAX_FEATURES
        ]
    )

    X_test = scaler.transform(
        full_test[
            SARIMAX_FEATURES
        ]
    )

    y_dev = (
        development[
            TARGET
        ]
        .to_numpy(
            dtype=float
        )
    )

    y_test_full = (
        full_test[
            TARGET
        ]
        .to_numpy(
            dtype=float
        )
    )

    # -------------------------------------------------
    # Fit frozen SARIMAX specification
    # -------------------------------------------------

    print()
    print(
        "Fitting frozen SARIMAX "
        "on 2018–2024..."
    )

    start = perf_counter()

    model = SARIMAX(
        endog=y_dev,
        exog=X_dev,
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

    converged = (
        fitted
        .mle_retvals
        .get("converged")
    )

    print(
        f"Fit completed in "
        f"{elapsed:.1f} seconds."
    )

    print(
        f"Converged: "
        f"{converged}"
    )

    # -------------------------------------------------
    # Rolling 24-hour test
    # -------------------------------------------------

    print()
    print(
        "Running rolling "
        "24-hour-ahead 2025 test..."
    )

    predictions = []

    current_results = fitted

    horizon = 24

    total_blocks = int(
        np.ceil(
            len(full_test)
            / horizon
        )
    )

    for block_number, start_idx in enumerate(
        range(
            0,
            len(full_test),
            horizon,
        ),
        start=1,
    ):

        end_idx = min(
            start_idx + horizon,
            len(full_test),
        )

        X_block = (
            X_test[
                start_idx:end_idx
            ]
        )

        y_block = (
            y_test_full[
                start_idx:end_idx
            ]
        )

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

        # y_block may contain NaN for the known
        # missing IESO observation.
        #
        # State-space models handle missing endog
        # by propagating the state without an
        # observation update at that timestamp.
        current_results = (
            current_results.extend(
                endog=y_block,
                exog=X_block,
            )
        )

        if (
            block_number == 1
            or block_number % 50 == 0
            or block_number
            == total_blocks
        ):

            print(
                f"  block "
                f"{block_number}/"
                f"{total_blocks}"
            )

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if (
        len(predictions)
        != len(full_test)
    ):

        raise ValueError(
            "Prediction length mismatch."
        )

    # -------------------------------------------------
    # Attach predictions to complete time grid
    # -------------------------------------------------

    prediction_grid = (
        full_test[
            [TARGET]
        ]
        .copy()
    )

    prediction_grid[
        "prediction_mw"
    ] = predictions

    prediction_grid = (
        prediction_grid
        .reset_index()
    )

    # -------------------------------------------------
    # Score ONLY the common 8,732 timestamps
    # -------------------------------------------------

    scored = scored_test.merge(
        prediction_grid[
            [
                "interval_end_utc",
                "prediction_mw",
            ]
        ],
        on="interval_end_utc",
        how="left",
        validate="one_to_one",
    )

    if (
        scored[
            "prediction_mw"
        ]
        .isna()
        .any()
    ):

        raise ValueError(
            "Missing predictions in "
            "scored test sample."
        )

    metrics = regression_metrics(
        scored[TARGET],
        scored[
            "prediction_mw"
        ],
    )

    mae_skill = skill_vs_baseline(
        model_metric=metrics[
            "mae_mw"
        ],
        baseline_metric=(
            NAIVE_24_TEST[
                "mae_mw"
            ]
        ),
    )

    rmse_skill = skill_vs_baseline(
        model_metric=metrics[
            "rmse_mw"
        ],
        baseline_metric=(
            NAIVE_24_TEST[
                "rmse_mw"
            ]
        ),
    )

    print()
    print(
        "2025 held-out performance"
    )
    print(
        "-------------------------"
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
    # Save outputs
    # -------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    scored[
        "error_mw"
    ] = (
        scored[TARGET]
        - scored[
            "prediction_mw"
        ]
    )

    scored[
        "absolute_error_mw"
    ] = (
        scored[
            "error_mw"
        ]
        .abs()
    )

    scored.to_csv(
        RESULTS_DIR
        / "sarimax_final_test_predictions.csv",
        index=False,
    )

    # Full grid retained for state-space audit.
    prediction_grid.to_csv(
        RESULTS_DIR
        / "sarimax_final_test_full_grid.csv",
        index=False,
    )

    metrics_output = pd.DataFrame(
        [
            {
                "model":
                    "SARIMAX"
                    "(1,0,1)x"
                    "(1,0,0,24)",

                "split": "test",

                "n": len(scored),

                **metrics,

                "mae_skill_vs_naive24_pct":
                    mae_skill,

                "rmse_skill_vs_naive24_pct":
                    rmse_skill,

                "fit_seconds":
                    elapsed,

                "converged":
                    converged,
            }
        ]
    )

    metrics_output.to_csv(
        RESULTS_DIR
        / "sarimax_final_test_metrics.csv",
        index=False,
    )


if __name__ == "__main__":
    main()