from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict:
    """
    Standard forecasting metrics.
    """

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    error = y_true - y_pred

    mae = np.mean(
        np.abs(error)
    )

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    mape = (
        np.mean(
            np.abs(
                error / y_true
            )
        )
        * 100
    )

    return {
        "mae_mw": float(mae),
        "rmse_mw": float(rmse),
        "mape_pct": float(mape),
    }


def skill_vs_baseline(
    model_metric: float,
    baseline_metric: float,
) -> float:
    """
    Percentage improvement relative to a baseline.

    Positive values mean improvement.
    """

    return (
        (
            baseline_metric
            - model_metric
        )
        / baseline_metric
        * 100
    )