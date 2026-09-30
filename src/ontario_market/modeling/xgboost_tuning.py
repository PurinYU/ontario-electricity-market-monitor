from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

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

RESULTS_PATH = Path(
    "reports/model_results/xgboost_tuning_validation.csv"
)

BEST_PARAMS_PATH = Path(
    "models/xgboost_best_params.json"
)


NAIVE_24_VALIDATION_RMSE = 1029.2
NAIVE_24_VALIDATION_MAE = 751.2


# Small, predefined tuning search.
#
# Baseline configuration is intentionally included:
# depth=6, lr=0.05, trees=500, child_weight=5
#
CANDIDATES = [
    {
        "max_depth": 4,
        "learning_rate": 0.03,
        "n_estimators": 800,
        "min_child_weight": 5,
    },
    {
        "max_depth": 4,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_weight": 5,
    },
    {
        "max_depth": 4,
        "learning_rate": 0.08,
        "n_estimators": 300,
        "min_child_weight": 5,
    },

    {
        "max_depth": 6,
        "learning_rate": 0.03,
        "n_estimators": 800,
        "min_child_weight": 5,
    },
    {
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_weight": 5,
    },
    {
        "max_depth": 6,
        "learning_rate": 0.08,
        "n_estimators": 300,
        "min_child_weight": 5,
    },

    {
        "max_depth": 8,
        "learning_rate": 0.03,
        "n_estimators": 800,
        "min_child_weight": 5,
    },
    {
        "max_depth": 8,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_weight": 5,
    },
    {
        "max_depth": 8,
        "learning_rate": 0.08,
        "n_estimators": 300,
        "min_child_weight": 5,
    },

    {
        "max_depth": 4,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_weight": 10,
    },
    {
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_weight": 10,
    },
    {
        "max_depth": 8,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_weight": 10,
    },
]


def build_model(params):

    return XGBRegressor(
        objective="reg:squarederror",

        n_estimators=params[
            "n_estimators"
        ],
        learning_rate=params[
            "learning_rate"
        ],
        max_depth=params[
            "max_depth"
        ],
        min_child_weight=params[
            "min_child_weight"
        ],

        # Keep these fixed during the small search.
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,

        random_state=42,
        n_jobs=-1,
        eval_metric="rmse",
    )


def main():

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

    print(
        "XGBoost validation tuning"
    )
    print(
        "-------------------------"
    )

    print(
        f"Train rows:      {len(train):,}"
    )

    print(
        f"Validation rows: {len(validation):,}"
    )

    print(
        f"Candidates:      {len(CANDIDATES)}"
    )

    print()

    results = []

    for i, params in enumerate(
        CANDIDATES,
        start=1,
    ):

        print(
            f"[{i:02d}/{len(CANDIDATES)}] "
            f"depth={params['max_depth']} | "
            f"lr={params['learning_rate']} | "
            f"trees={params['n_estimators']} | "
            f"child={params['min_child_weight']}"
        )

        model = build_model(
            params
        )

        start = perf_counter()

        model.fit(
            X_train,
            y_train,
            verbose=False,
        )

        elapsed = (
            perf_counter()
            - start
        )

        predictions = model.predict(
            X_valid
        )

        metrics = regression_metrics(
            y_valid,
            predictions,
        )

        rmse_skill = skill_vs_baseline(
            model_metric=metrics[
                "rmse_mw"
            ],
            baseline_metric=(
                NAIVE_24_VALIDATION_RMSE
            ),
        )

        mae_skill = skill_vs_baseline(
            model_metric=metrics[
                "mae_mw"
            ],
            baseline_metric=(
                NAIVE_24_VALIDATION_MAE
            ),
        )

        results.append({
            "candidate": i,
            **params,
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
            "training_seconds": elapsed,
        })

    results = pd.DataFrame(
        results
    ).sort_values(
        [
            "rmse_mw",
            "mae_mw",
        ]
    ).reset_index(
        drop=True
    )

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        RESULTS_PATH,
        index=False,
    )

    print()
    print(
        "Validation ranking"
    )
    print(
        "------------------"
    )

    display = results.copy()

    for column in [
        "mae_mw",
        "rmse_mw",
        "mape_pct",
        "mae_skill_vs_naive24_pct",
        "rmse_skill_vs_naive24_pct",
        "training_seconds",
    ]:
        display[column] = (
            display[column]
            .round(2)
        )

    print(
        display.to_string(
            index=False
        )
    )

    # -----------------------------------------
    # Freeze the best specification
    # -----------------------------------------

    best = results.iloc[0]

    best_params = {
        "max_depth": int(
            best["max_depth"]
        ),
        "learning_rate": float(
            best["learning_rate"]
        ),
        "n_estimators": int(
            best["n_estimators"]
        ),
        "min_child_weight": int(
            best["min_child_weight"]
        ),
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "random_state": 42,
    }

    BEST_PARAMS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        BEST_PARAMS_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            best_params,
            f,
            indent=2,
        )

    print()
    print(
        "Best validation configuration"
    )
    print(
        "-----------------------------"
    )

    print(
        json.dumps(
            best_params,
            indent=2,
        )
    )

    print()
    print(
        f"Validation RMSE: "
        f"{best['rmse_mw']:,.1f} MW"
    )

    print(
        f"Validation MAE:  "
        f"{best['mae_mw']:,.1f} MW"
    )

    print(
        f"Validation MAPE: "
        f"{best['mape_pct']:.2f}%"
    )

    print()
    print(
        "2025 test has NOT been evaluated."
    )


if __name__ == "__main__":
    main()