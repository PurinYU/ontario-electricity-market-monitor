from __future__ import annotations

from pathlib import Path

import pandas as pd
from xgboost import XGBRegressor

from ontario_market.evaluation.forecast_metrics import (
    regression_metrics,
    skill_vs_baseline,
)

from ontario_market.features.model_features import (
    CALENDAR_FEATURES,
    DEMAND_HISTORY_FEATURES,
    WEATHER_FEATURES,
    TARGET,
)


DATA_PATH = Path(
    "data/processed/demand_model_ready.parquet"
)

OUTPUT_PATH = Path(
    "reports/model_results/xgboost_feature_ablation.csv"
)


def build_model():
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        eval_metric="rmse",
    )


def evaluate_feature_set(
    train,
    validation,
    feature_set,
    model_name,
):

    model = build_model()

    model.fit(
        train[feature_set],
        train[TARGET],
        eval_set=[
            (
                validation[feature_set],
                validation[TARGET],
            )
        ],
        verbose=False,
    )

    pred = model.predict(
        validation[feature_set]
    )

    metrics = regression_metrics(
        validation[TARGET],
        pred,
    )

    return {
        "model": model_name,
        "n_features": len(feature_set),
        "n": len(validation),
        **metrics,
    }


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

    core_features = (
        CALENDAR_FEATURES
        + DEMAND_HISTORY_FEATURES
    )

    weather_aware_features = (
        core_features
        + WEATHER_FEATURES
    )

    results = []

    results.append(
        evaluate_feature_set(
            train,
            validation,
            core_features,
            "XGBoost-Core",
        )
    )

    results.append(
        evaluate_feature_set(
            train,
            validation,
            weather_aware_features,
            "XGBoost-Weather",
        )
    )

    results = pd.DataFrame(
        results
    )

    core_rmse = results.loc[
        results["model"] == "XGBoost-Core",
        "rmse_mw",
    ].iloc[0]

    weather_rmse = results.loc[
        results["model"] == "XGBoost-Weather",
        "rmse_mw",
    ].iloc[0]

    weather_skill = skill_vs_baseline(
        model_metric=weather_rmse,
        baseline_metric=core_rmse,
    )

    core_mae = results.loc[
        results["model"] == "XGBoost-Core",
        "mae_mw",
    ].iloc[0]

    weather_mae = results.loc[
        results["model"] == "XGBoost-Weather",
        "mae_mw",
    ].iloc[0]

    weather_mae_skill = skill_vs_baseline(
        model_metric=weather_mae,
        baseline_metric=core_mae,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print()
    print("XGBoost feature ablation")
    print("------------------------")

    display = results.copy()

    for col in [
        "mae_mw",
        "rmse_mw",
        "mape_pct",
    ]:
        display[col] = display[col].round(2)

    print(
        display.to_string(
            index=False
        )
    )

    print()
    print("Incremental value of weather")
    print("----------------------------")

    print(
        f"MAE improvement:  "
        f"{weather_mae_skill:+.2f}%"
    )

    print(
        f"RMSE improvement: "
        f"{weather_skill:+.2f}%"
    )


if __name__ == "__main__":
    main()