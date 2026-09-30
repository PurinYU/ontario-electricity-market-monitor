from __future__ import annotations

from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from ontario_market.evaluation.forecast_metrics import (
    regression_metrics,
    skill_vs_baseline,
)

from ontario_market.features.model_features import (
    MODEL_FEATURES,
    TARGET,
)


DATA_PATH = Path(
    "data/processed/demand_model_ready.parquet"
)

RESULTS_DIR = Path(
    "reports/model_results"
)

MODEL_DIR = Path(
    "models"
)


# Naive-24h validation benchmark from Step 5A
NAIVE_24_VALIDATION = {
    "mae_mw": 751.2,
    "rmse_mw": 1029.2,
    "mape_pct": 4.69,
}


def load_model_data():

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

    return train, validation


def build_xgboost_baseline():

    model = XGBRegressor(

        # Regression objective
        objective="reg:squarederror",

        # Moderate baseline complexity
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,

        # Regularization / robustness
        min_child_weight=5,
        subsample=0.9,
        colsample_bytree=0.9,

        reg_alpha=0.0,
        reg_lambda=1.0,

        # Reproducibility
        random_state=42,

        # Use available CPU cores
        n_jobs=-1,

        # Evaluation metric
        eval_metric="rmse",
    )

    return model


def run_xgboost_baseline():

    train, validation = (
        load_model_data()
    )

    print(
        "XGBoost baseline"
    )
    print(
        "----------------"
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
        f"Features:        "
        f"{len(MODEL_FEATURES)}"
    )

    X_train = train[
        MODEL_FEATURES
    ]

    y_train = train[
        TARGET
    ]

    X_valid = validation[
        MODEL_FEATURES
    ]

    y_valid = validation[
        TARGET
    ]

    model = (
        build_xgboost_baseline()
    )

    print()
    print(
        "Training model..."
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (
                X_valid,
                y_valid,
            )
        ],
        verbose=False,
    )

    print(
        "Generating validation predictions..."
    )

    predictions = model.predict(
        X_valid
    )

    metrics = regression_metrics(
        y_valid,
        predictions,
    )

    # ---------------------------------------------
    # Skill relative to Naive-24h
    # ---------------------------------------------

    rmse_skill = skill_vs_baseline(
        model_metric=metrics[
            "rmse_mw"
        ],
        baseline_metric=NAIVE_24_VALIDATION[
            "rmse_mw"
        ],
    )

    mae_skill = skill_vs_baseline(
        model_metric=metrics[
            "mae_mw"
        ],
        baseline_metric=NAIVE_24_VALIDATION[
            "mae_mw"
        ],
    )

    # ---------------------------------------------
    # Save predictions
    # ---------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    prediction_output = validation[
        [
            "market_date",
            "hour_ending_est",
            "interval_end_utc",
            TARGET,
        ]
    ].copy()

    prediction_output[
        "prediction_mw"
    ] = predictions

    prediction_output[
        "error_mw"
    ] = (
        prediction_output[TARGET]
        - prediction_output[
            "prediction_mw"
        ]
    )

    prediction_output[
        "absolute_error_mw"
    ] = (
        prediction_output[
            "error_mw"
        ]
        .abs()
    )

    prediction_output.to_csv(
        RESULTS_DIR
        / "xgboost_baseline_validation_predictions.csv",
        index=False,
    )

    # ---------------------------------------------
    # Save metrics
    # ---------------------------------------------

    metrics_output = pd.DataFrame(
        [
            {
                "model": "XGBoost-Baseline",
                "split": "validation",
                "n": len(validation),
                **metrics,
                "mae_skill_vs_naive24_pct": mae_skill,
                "rmse_skill_vs_naive24_pct": rmse_skill,
            }
        ]
    )

    metrics_output.to_csv(
        RESULTS_DIR
        / "xgboost_baseline_metrics.csv",
        index=False,
    )

    # ---------------------------------------------
    # Feature importance
    # ---------------------------------------------

    importance = pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "importance": (
                model.feature_importances_
            ),
        }
    ).sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        RESULTS_DIR
        / "xgboost_baseline_feature_importance.csv",
        index=False,
    )

    # ---------------------------------------------
    # Save model
    # ---------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_model(
        MODEL_DIR
        / "xgboost_baseline.json"
    )

    # ---------------------------------------------
    # Print results
    # ---------------------------------------------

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

    print()
    print(
        "Top 10 feature importances"
    )
    print(
        "--------------------------"
    )

    print(
        importance
        .head(10)
        .to_string(
            index=False
        )
    )

    return (
        model,
        metrics_output,
        importance,
        prediction_output,
    )


def main():

    run_xgboost_baseline()


if __name__ == "__main__":
    main()