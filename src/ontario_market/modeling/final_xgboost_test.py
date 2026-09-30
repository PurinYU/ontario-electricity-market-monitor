from __future__ import annotations

from pathlib import Path
import json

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

PARAMS_PATH = Path(
    "models/xgboost_best_params.json"
)

RESULTS_DIR = Path(
    "reports/model_results"
)


# Test baseline established in Step 5A.
NAIVE_24_TEST = {
    "mae_mw": 759.2,
    "rmse_mw": 1031.6,
    "mape_pct": 4.58,
}


def main():

    df = pd.read_parquet(
        DATA_PATH
    )

    # -----------------------------------------
    # Final training data:
    # 2018–2023 train + 2024 validation
    # -----------------------------------------

    development = df[
        (
            df["split"].isin(
                [
                    "train",
                    "validation",
                ]
            )
        )
        & df["model_ready"]
    ].copy()

    # -----------------------------------------
    # Held-out 2025 test
    # -----------------------------------------

    test = df[
        (df["split"] == "test")
        & df["model_ready"]
    ].copy()

    print(
        "Final XGBoost held-out test"
    )
    print(
        "----------------------------"
    )

    print(
        f"Development rows: "
        f"{len(development):,}"
    )

    print(
        f"Test rows:        "
        f"{len(test):,}"
    )

    print(
        f"Features:         "
        f"{len(MODEL_FEATURES)}"
    )

    with open(
        PARAMS_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        params = json.load(f)

    print()
    print(
        "Frozen parameters:"
    )

    print(
        json.dumps(
            params,
            indent=2,
        )
    )

    model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_jobs=-1,
        **params,
    )

    X_dev = development[
        MODEL_FEATURES
    ]

    y_dev = development[
        TARGET
    ]

    X_test = test[
        MODEL_FEATURES
    ]

    y_test = test[
        TARGET
    ]

    print()
    print(
        "Training frozen specification "
        "on 2018–2024..."
    )

    model.fit(
        X_dev,
        y_dev,
        verbose=False,
    )

    print(
        "Generating 2025 predictions..."
    )

    predictions = model.predict(
        X_test
    )

    metrics = regression_metrics(
        y_test,
        predictions,
    )

    mae_skill = skill_vs_baseline(
        model_metric=metrics[
            "mae_mw"
        ],
        baseline_metric=NAIVE_24_TEST[
            "mae_mw"
        ],
    )

    rmse_skill = skill_vs_baseline(
        model_metric=metrics[
            "rmse_mw"
        ],
        baseline_metric=NAIVE_24_TEST[
            "rmse_mw"
        ],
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

    # -----------------------------------------
    # Save predictions
    # -----------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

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
        ].abs()
    )

    output.to_csv(
        RESULTS_DIR
        / "xgboost_final_test_predictions.csv",
        index=False,
    )

    metrics_output = pd.DataFrame(
        [
            {
                "model": "XGBoost-Final",
                "split": "test",
                "n": len(test),
                **metrics,
                "mae_skill_vs_naive24_pct":
                    mae_skill,
                "rmse_skill_vs_naive24_pct":
                    rmse_skill,
            }
        ]
    )

    metrics_output.to_csv(
        RESULTS_DIR
        / "xgboost_final_test_metrics.csv",
        index=False,
    )

    model.save_model(
        "models/xgboost_final.json"
    )


if __name__ == "__main__":
    main()