from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(
    "data/processed/demand_model_ready.parquet"
)

XGB_PATH = Path(
    "reports/model_results/xgboost_final_test_predictions.csv"
)

SARIMAX_PATH = Path(
    "reports/model_results/sarimax_final_test_predictions.csv"
)

OUTPUT_DIR = Path(
    "reports/model_results/diagnostics"
)

TARGET = "ontario_demand_mw"


MODELS = {
    "Naive-24h": "naive_prediction_mw",
    "SARIMAX": "sarimax_prediction_mw",
    "XGBoost": "xgboost_prediction_mw",
}


def metric_summary(
    y_true,
    y_pred,
):
    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    error = (
        y_true
        - y_pred
    )

    mae = np.mean(
        np.abs(error)
    )

    rmse = np.sqrt(
        np.mean(
            error ** 2
        )
    )

    mape = (
        np.mean(
            np.abs(
                error / y_true
            )
        )
        * 100
    )

    bias = np.mean(
        error
    )

    underforecast_rate = (
        np.mean(
            error > 0
        )
        * 100
    )

    return {
        "mae_mw": mae,
        "rmse_mw": rmse,
        "mape_pct": mape,
        "bias_mw": bias,
        "underforecast_rate_pct":
            underforecast_rate,
    }


def summarize_by_group(
    df,
    group_column,
):
    rows = []

    for group_value, group in (
        df.groupby(
            group_column,
            observed=True,
        )
    ):

        for model_name, pred_col in (
            MODELS.items()
        ):

            metrics = metric_summary(
                group[TARGET],
                group[pred_col],
            )

            rows.append({
                group_column:
                    group_value,

                "model":
                    model_name,

                "n":
                    len(group),

                **metrics,
            })

    return pd.DataFrame(
        rows
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------
    # Base test sample
    # -----------------------------------------

    base = pd.read_parquet(
        DATA_PATH
    )

    base = base[
        (base["split"] == "test")
        & base["model_ready"]
    ][
        [
            "interval_end_utc",
            "market_date",
            "hour_ending_est",
            TARGET,
            "demand_lag_24h",
            "temperature_on_mean_c",
        ]
    ].copy()

    base = base.rename(
        columns={
            "demand_lag_24h":
                "naive_prediction_mw"
        }
    )

    # -----------------------------------------
    # XGBoost predictions
    # -----------------------------------------

    xgb = pd.read_csv(
        XGB_PATH,
        parse_dates=[
            "interval_end_utc"
        ],
    )[
        [
            "interval_end_utc",
            "prediction_mw",
        ]
    ].rename(
        columns={
            "prediction_mw":
                "xgboost_prediction_mw"
        }
    )

    # -----------------------------------------
    # SARIMAX predictions
    # -----------------------------------------

    sarimax = pd.read_csv(
        SARIMAX_PATH,
        parse_dates=[
            "interval_end_utc"
        ],
    )[
        [
            "interval_end_utc",
            "prediction_mw",
        ]
    ].rename(
        columns={
            "prediction_mw":
                "sarimax_prediction_mw"
        }
    )

    df = (
        base
        .merge(
            xgb,
            on="interval_end_utc",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            sarimax,
            on="interval_end_utc",
            how="inner",
            validate="one_to_one",
        )
    )

    if len(df) != 8732:
        raise ValueError(
            f"Expected 8,732 common test rows, "
            f"found {len(df):,}."
        )

    # -----------------------------------------
    # Derived diagnostic dimensions
    # -----------------------------------------

    df[
        "market_date"
    ] = pd.to_datetime(
        df["market_date"]
    )

    df[
        "month"
    ] = (
        df["market_date"]
        .dt.month
    )

    # Hourly temperature categories.
    #
    # These are for error stratification only,
    # not the daily thermal-regime definition
    # used earlier in the EDA.
    df[
        "temperature_band"
    ] = pd.cut(
        df[
            "temperature_on_mean_c"
        ],
        bins=[
            -np.inf,
            0,
            8,
            14,
            22,
            np.inf,
        ],
        labels=[
            "≤0°C",
            "0–8°C",
            "8–14°C",
            "14–22°C",
            "≥22°C",
        ],
        include_lowest=True,
    )

    # -----------------------------------------
    # High-demand definition
    # -----------------------------------------

    high_demand_threshold = (
        df[TARGET]
        .quantile(0.90)
    )

    df[
        "demand_regime"
    ] = np.where(
        df[TARGET]
        >= high_demand_threshold,
        "Top 10% demand",
        "Other 90%",
    )

    print(
        "Forecast diagnostics"
    )
    print(
        "--------------------"
    )

    print(
        f"Common test rows: "
        f"{len(df):,}"
    )

    print(
        f"Top-10% demand threshold: "
        f"{high_demand_threshold:,.1f} MW"
    )

    # =========================================
    # Overall metrics
    # =========================================

    overall_rows = []

    for model_name, pred_col in (
        MODELS.items()
    ):

        metrics = metric_summary(
            df[TARGET],
            df[pred_col],
        )

        overall_rows.append({
            "model":
                model_name,
            "n":
                len(df),
            **metrics,
        })

    overall = pd.DataFrame(
        overall_rows
    )

    overall.to_csv(
        OUTPUT_DIR
        / "overall_metrics.csv",
        index=False,
    )

    print()
    print(
        "Overall metrics"
    )
    print(
        "---------------"
    )

    print(
        overall
        .round(2)
        .to_string(
            index=False
        )
    )

    # =========================================
    # Hour Ending
    # =========================================

    by_hour = summarize_by_group(
        df,
        "hour_ending_est",
    )

    by_hour.to_csv(
        OUTPUT_DIR
        / "metrics_by_hour.csv",
        index=False,
    )

    # =========================================
    # Month
    # =========================================

    by_month = summarize_by_group(
        df,
        "month",
    )

    by_month.to_csv(
        OUTPUT_DIR
        / "metrics_by_month.csv",
        index=False,
    )

    # =========================================
    # Temperature
    # =========================================

    by_temperature = (
        summarize_by_group(
            df,
            "temperature_band",
        )
    )

    by_temperature.to_csv(
        OUTPUT_DIR
        / "metrics_by_temperature.csv",
        index=False,
    )

    # =========================================
    # High-demand regime
    # =========================================

    by_demand = summarize_by_group(
        df,
        "demand_regime",
    )

    by_demand.to_csv(
        OUTPUT_DIR
        / "metrics_by_demand_regime.csv",
        index=False,
    )

    # =========================================
    # XGBoost largest misses
    # =========================================

    df[
        "xgboost_error_mw"
    ] = (
        df[TARGET]
        - df[
            "xgboost_prediction_mw"
        ]
    )

    df[
        "xgboost_absolute_error_mw"
    ] = (
        df[
            "xgboost_error_mw"
        ]
        .abs()
    )

    largest_errors = (
        df
        .sort_values(
            "xgboost_absolute_error_mw",
            ascending=False,
        )
        .head(20)
        [
            [
                "market_date",
                "hour_ending_est",
                TARGET,
                "xgboost_prediction_mw",
                "xgboost_error_mw",
                "xgboost_absolute_error_mw",
                "temperature_on_mean_c",
            ]
        ]
    )

    largest_errors.to_csv(
        OUTPUT_DIR
        / "xgboost_largest_errors.csv",
        index=False,
    )

    # =========================================
    # Console summaries for XGBoost
    # =========================================

    print()
    print(
        "XGBoost RMSE by Hour Ending"
    )
    print(
        "---------------------------"
    )

    print(
        by_hour[
            by_hour["model"]
            == "XGBoost"
        ][
            [
                "hour_ending_est",
                "n",
                "mae_mw",
                "rmse_mw",
                "bias_mw",
            ]
        ]
        .round(2)
        .to_string(
            index=False
        )
    )

    print()
    print(
        "XGBoost RMSE by month"
    )
    print(
        "---------------------"
    )

    print(
        by_month[
            by_month["model"]
            == "XGBoost"
        ][
            [
                "month",
                "n",
                "mae_mw",
                "rmse_mw",
                "bias_mw",
            ]
        ]
        .round(2)
        .to_string(
            index=False
        )
    )

    print()
    print(
        "XGBoost performance by "
        "temperature band"
    )
    print(
        "-----------------------"
    )

    print(
        by_temperature[
            by_temperature["model"]
            == "XGBoost"
        ]
        .round(2)
        .to_string(
            index=False
        )
    )

    print()
    print(
        "XGBoost performance by "
        "demand regime"
    )
    print(
        "---------------------"
    )

    print(
        by_demand[
            by_demand["model"]
            == "XGBoost"
        ]
        .round(2)
        .to_string(
            index=False
        )
    )

    print()
    print(
        "Largest XGBoost misses"
    )
    print(
        "----------------------"
    )

    print(
        largest_errors
        .round(2)
        .to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()