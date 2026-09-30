from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(
    "data/processed/demand_model_ready.parquet"
)

OUTPUT_PATH = Path(
    "reports/model_results/naive_baselines.csv"
)

TARGET = "ontario_demand_mw"


def regression_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict:
    """
    Compute forecasting metrics in MW and percentage terms.
    """

    error = y_true - y_pred

    mae = np.mean(
        np.abs(error)
    )

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    mape = np.mean(
        np.abs(error / y_true)
    ) * 100

    return {
        "mae_mw": mae,
        "rmse_mw": rmse,
        "mape_pct": mape,
    }


def evaluate_baseline(
    df: pd.DataFrame,
    prediction_column: str,
    model_name: str,
    split: str,
) -> dict:

    subset = df[
        (df["split"] == split)
        &
        (df["model_ready"])
    ].copy()

    y_true = subset[TARGET]

    y_pred = subset[
        prediction_column
    ]

    if y_pred.isna().any():
        raise ValueError(
            f"{model_name} contains missing "
            f"predictions in {split}."
        )

    metrics = regression_metrics(
        y_true,
        y_pred,
    )

    return {
        "model": model_name,
        "split": split,
        "n": len(subset),
        **metrics,
    }


def run_naive_baselines() -> pd.DataFrame:

    df = pd.read_parquet(
        DATA_PATH
    )

    print(
        f"Loaded rows: {len(df):,}"
    )

    results = []

    baseline_definitions = {
        "Naive-24h": "demand_lag_24h",
        "Naive-168h": "demand_lag_168h",
    }

    for split in [
        "validation",
        "test",
    ]:

        for model_name, column in (
            baseline_definitions.items()
        ):

            result = evaluate_baseline(
                df=df,
                prediction_column=column,
                model_name=model_name,
                split=split,
            )

            results.append(
                result
            )

    results = pd.DataFrame(
        results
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
    print(
        "Naive baseline results"
    )
    print(
        "----------------------"
    )

    display = results.copy()

    for col in [
        "mae_mw",
        "rmse_mw",
        "mape_pct",
    ]:
        display[col] = (
            display[col]
            .round(2)
        )

    print(
        display.to_string(
            index=False
        )
    )

    print()
    print(
        f"Output: {OUTPUT_PATH}"
    )

    return results


def main() -> None:

    run_naive_baselines()


if __name__ == "__main__":
    main()