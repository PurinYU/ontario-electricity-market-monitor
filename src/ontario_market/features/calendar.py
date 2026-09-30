from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add deterministic calendar and cyclical features.

    These features are known in advance and therefore safe
    for day-ahead forecasting.
    """

    result = df.copy()

    result["year"] = (
        result["market_date"].dt.year
    )

    result["month"] = (
        result["market_date"].dt.month
    )

    result["day_of_week"] = (
        result["market_date"].dt.dayofweek
    )

    result["day_of_year"] = (
        result["market_date"].dt.dayofyear
    )

    # ---------------------------------------------
    # Cyclical day-of-week encoding
    # ---------------------------------------------

    result["dow_sin"] = np.sin(
        2 * np.pi
        * result["day_of_week"]
        / 7
    )

    result["dow_cos"] = np.cos(
        2 * np.pi
        * result["day_of_week"]
        / 7
    )

    result["is_weekend"] = (
        result["day_of_week"] >= 5
    ).astype("int8")

    # Hour Ending: 1–24
    result["hour"] = (
        result["hour_ending_est"]
    )

    # ---------------------------------------------
    # Cyclical hour encoding
    # ---------------------------------------------

    hour_zero_based = (
        result["hour_ending_est"] - 1
    )

    result["hour_sin"] = np.sin(
        2 * np.pi
        * hour_zero_based
        / 24
    )

    result["hour_cos"] = np.cos(
        2 * np.pi
        * hour_zero_based
        / 24
    )

    # ---------------------------------------------
    # Cyclical annual encoding
    # ---------------------------------------------

    result["day_of_year_sin"] = np.sin(
        2 * np.pi
        * result["day_of_year"]
        / 365.25
    )

    result["day_of_year_cos"] = np.cos(
        2 * np.pi
        * result["day_of_year"]
        / 365.25
    )

    return result