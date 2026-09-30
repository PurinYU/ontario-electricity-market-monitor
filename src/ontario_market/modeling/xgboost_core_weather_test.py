from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
)
from xgboost import XGBRegressor


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[3]
)

MODEL_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "demand_model_ready.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "model_results"
)

CORE_PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "xgboost_core_final_test_predictions.csv"
)

WEATHER_PREDICTIONS_PATH = (
    OUTPUT_DIR
    / "xgboost_final_test_predictions.csv"
)

METRICS_PATH = (
    OUTPUT_DIR
    / "xgboost_core_vs_weather_final_test_metrics.csv"
)


# ============================================================
# Frozen feature sets
# ============================================================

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

CORE_FEATURES = (
    CALENDAR_FEATURES
    + DEMAND_HISTORY_FEATURES
)

WEATHER_AWARE_FEATURES = (
    CORE_FEATURES
    + WEATHER_FEATURES
)


# ============================================================
# Frozen XGBoost specification
# ============================================================

FROZEN_PARAMS = {
    "max_depth": 6,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_weight": 10,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "random_state": 42,
    "objective": "reg:squarederror",
    "n_jobs": -1,
}


TARGET = "ontario_demand_mw"


# ============================================================
# Metrics
# ============================================================

def regression_metrics(
    actual: pd.Series,
    prediction: np.ndarray,
) -> dict[str, float]:

    y_true = actual.to_numpy(
        dtype=float
    )

    y_pred = np.asarray(
        prediction,
        dtype=float,
    )

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred,
        )
    )

    mape = np.mean(
        np.abs(
            (
                y_true
                - y_pred
            )
            / y_true
        )
    ) * 100

    bias = np.mean(
        y_true
        - y_pred
    )

    underforecast_rate = np.mean(
        y_true
        > y_pred
    ) * 100

    return {
        "mae_mw": float(mae),
        "rmse_mw": float(rmse),
        "mape_pct": float(mape),
        "bias_actual_minus_forecast_mw": float(
            bias
        ),
        "underforecast_rate_pct": float(
            underforecast_rate
        ),
    }


# ============================================================
# Prediction export
# ============================================================

def build_prediction_table(
    test: pd.DataFrame,
    prediction: np.ndarray,
) -> pd.DataFrame:

    output = test[
        [
            "market_date",
            "hour_ending_est",
            "interval_end_utc",
            TARGET,
        ]
    ].copy()

    output[
        "prediction_mw"
    ] = prediction

    # Positive = actual demand exceeded forecast
    output[
        "error_mw"
    ] = (
        output[
            TARGET
        ]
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

    return output


# ============================================================
# Model fit
# ============================================================

def fit_and_score(
    model_name: str,
    features: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[
    dict[str, float],
    pd.DataFrame,
]:

    print()
    print(
        model_name
    )

    print(
        "-" * len(
            model_name
        )
    )

    print(
        f"Features: {len(features)}"
    )

    model = XGBRegressor(
        **FROZEN_PARAMS
    )

    model.fit(
        train[
            features
        ],
        train[
            TARGET
        ],
    )

    prediction = model.predict(
        test[
            features
        ]
    )

    metrics = regression_metrics(
        test[
            TARGET
        ],
        prediction,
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

    print(
        "Bias "
        "(Actual - Forecast): "
        f"{metrics['bias_actual_minus_forecast_mw']:,.1f} MW"
    )

    print(
        "Underforecast rate: "
        f"{metrics['underforecast_rate_pct']:.1f}%"
    )

    predictions = (
        build_prediction_table(
            test,
            prediction,
        )
    )

    return (
        metrics,
        predictions,
    )


# ============================================================
# Main
# ============================================================

def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Frozen XGBoost Core vs Weather"
    )

    print(
        "=============================="
    )

    df = pd.read_parquet(
        MODEL_DATA_PATH
    ).copy()

    df[
        "market_date"
    ] = pd.to_datetime(
        df[
            "market_date"
        ]
    )

    # --------------------------------------------------------
    # Column audit
    # --------------------------------------------------------

    required_columns = [
        "market_date",
        "hour_ending_est",
        "interval_end_utc",
        "model_ready",
        TARGET,
        *WEATHER_AWARE_FEATURES,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(
                missing_columns
            )
        )

    # --------------------------------------------------------
    # Frozen chronological split
    #
    # Refit:
    # 2018–2024
    #
    # Held-out test:
    # 2025
    # --------------------------------------------------------

    usable = df[
        df[
            "model_ready"
        ].astype(bool)
    ].copy()

    train = usable[
        (
            usable[
                "market_date"
            ]
            >= pd.Timestamp(
                "2018-01-01"
            )
        )
        &
        (
            usable[
                "market_date"
            ]
            < pd.Timestamp(
                "2025-01-01"
            )
        )
    ].copy()

    test = usable[
        (
            usable[
                "market_date"
            ]
            >= pd.Timestamp(
                "2025-01-01"
            )
        )
        &
        (
            usable[
                "market_date"
            ]
            < pd.Timestamp(
                "2026-01-01"
            )
        )
    ].copy()

    train = (
        train
        .sort_values(
            "interval_end_utc"
        )
        .reset_index(
            drop=True
        )
    )

    test = (
        test
        .sort_values(
            "interval_end_utc"
        )
        .reset_index(
            drop=True
        )
    )

    print()
    print(
        "Data split"
    )

    print(
        "----------"
    )

    print(
        f"Train/refit rows: "
        f"{len(train):,}"
    )

    print(
        f"Test rows:        "
        f"{len(test):,}"
    )

    print(
        "Train:"
        f" {train['market_date'].min().date()}"
        " → "
        f"{train['market_date'].max().date()}"
    )

    print(
        "Test:"
        f"  {test['market_date'].min().date()}"
        " → "
        f"{test['market_date'].max().date()}"
    )

    # --------------------------------------------------------
    # Fair-comparison audit
    # --------------------------------------------------------

    for feature_set_name, features in [
        (
            "Core",
            CORE_FEATURES,
        ),
        (
            "Weather",
            WEATHER_AWARE_FEATURES,
        ),
    ]:

        train_missing = (
            train[
                features
            ]
            .isna()
            .sum()
            .sum()
        )

        test_missing = (
            test[
                features
            ]
            .isna()
            .sum()
            .sum()
        )

        print(
            f"{feature_set_name} missing "
            f"cells — "
            f"train: {train_missing:,}, "
            f"test: {test_missing:,}"
        )

        if (
            train_missing > 0
            or test_missing > 0
        ):
            raise ValueError(
                f"{feature_set_name} contains "
                "unexpected missing predictors."
            )

    # ========================================================
    # Core
    # ========================================================

    (
        core_metrics,
        core_predictions,
    ) = fit_and_score(
        model_name="XGBoost-Core",
        features=CORE_FEATURES,
        train=train,
        test=test,
    )

    # ========================================================
    # Weather
    # ========================================================

    (
        weather_metrics,
        weather_predictions,
    ) = fit_and_score(
        model_name="XGBoost-Weather",
        features=WEATHER_AWARE_FEATURES,
        train=train,
        test=test,
    )

    # --------------------------------------------------------
    # Incremental weather value
    # --------------------------------------------------------

    rmse_improvement_pct = (
        (
            core_metrics[
                "rmse_mw"
            ]
            - weather_metrics[
                "rmse_mw"
            ]
        )
        / core_metrics[
            "rmse_mw"
        ]
        * 100
    )

    mae_improvement_pct = (
        (
            core_metrics[
                "mae_mw"
            ]
            - weather_metrics[
                "mae_mw"
            ]
        )
        / core_metrics[
            "mae_mw"
        ]
        * 100
    )

    print()
    print(
        "Incremental Weather Value"
    )

    print(
        "-------------------------"
    )

    print(
        "RMSE reduction: "
        f"{rmse_improvement_pct:.2f}%"
    )

    print(
        "MAE reduction:  "
        f"{mae_improvement_pct:.2f}%"
    )

    # --------------------------------------------------------
    # Metrics table
    # --------------------------------------------------------

    metrics_table = pd.DataFrame(
        [
            {
                "model":
                    "XGBoost-Core",

                "n_features":
                    len(
                        CORE_FEATURES
                    ),

                "test_rows":
                    len(
                        test
                    ),

                **core_metrics,
            },
            {
                "model":
                    "XGBoost-Weather",

                "n_features":
                    len(
                        WEATHER_AWARE_FEATURES
                    ),

                "test_rows":
                    len(
                        test
                    ),

                **weather_metrics,
            },
        ]
    )

    metrics_table[
        "rmse_improvement_vs_core_pct"
    ] = [
        0.0,
        rmse_improvement_pct,
    ]

    metrics_table[
        "mae_improvement_vs_core_pct"
    ] = [
        0.0,
        mae_improvement_pct,
    ]

    metrics_table.to_csv(
        METRICS_PATH,
        index=False,
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    core_predictions.to_csv(
        CORE_PREDICTIONS_PATH,
        index=False,
    )

    weather_predictions.to_csv(
        WEATHER_PREDICTIONS_PATH,
        index=False,
    )

    print()
    print(
        "Saved:"
    )

    for path in [
        METRICS_PATH,
        CORE_PREDICTIONS_PATH,
        WEATHER_PREDICTIONS_PATH,
    ]:

        print(
            path.relative_to(
                PROJECT_ROOT
            )
        )


if __name__ == "__main__":
    main()